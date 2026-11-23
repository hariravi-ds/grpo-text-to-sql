"""Generate SQL for the eval set with any backend, then score by execution.

Examples:
  # base model, fast (GPU)
  python scripts/evaluate.py --data data/dev.jsonl --backend vllm --model Qwen/Qwen3-1.7B --name base
  # base + GRPO LoRA adapter
  python scripts/evaluate.py --data data/dev.jsonl --backend vllm --model Qwen/Qwen3-1.7B \
      --adapter outputs/grpo-qwen3-1.7b/final --name grpo
  # API reference line (any OpenAI-compatible endpoint)
  python scripts/evaluate.py --data data/dev.jsonl --backend openai --model gpt-4.1-mini --name gpt-ref
  # re-score saved outputs without a model (also what the tests use)
  python scripts/evaluate.py --data data/dev.jsonl --backend preds --preds my_outputs.jsonl --name replay
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grposql.data import read_jsonl  # noqa: E402
from grposql.evaluate import metrics, score, write_report  # noqa: E402
from grposql.prompts import build_messages  # noqa: E402


def gen_preds(args, examples, msgs):
    rows = read_jsonl(args.preds)
    by_id = {r["question_id"]: r["completion"] for r in rows}
    return [by_id.get(ex["question_id"], "") for ex in examples]


def gen_vllm(args, examples, msgs):
    from vllm import LLM, SamplingParams

    kw = {"model": args.model, "max_model_len": args.max_model_len, "seed": 0}
    lora = None
    if args.adapter:
        from vllm.lora.request import LoRARequest

        kw.update(enable_lora=True, max_lora_rank=args.max_lora_rank)
        lora = LoRARequest("grpo", 1, args.adapter)
    llm = LLM(**kw)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    # vLLM rejects a prompt longer than max_model_len and would abort the whole batch.
    # Skip those (scored as no_sql) so every model is penalized identically on huge schemas.
    tok = llm.get_tokenizer()
    budget = args.max_model_len - args.max_new_tokens
    fits = []
    for m in msgs:
        text = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=args.enable_thinking)
        fits.append(len(tok(text, add_special_tokens=False)["input_ids"]) <= budget)
    if not all(fits):
        print(f"  skipping {fits.count(False)} prompts longer than {budget} tokens (scored as no_sql)", flush=True)
    outs = llm.chat(
        [m for m, ok in zip(msgs, fits) if ok],
        sp,
        lora_request=lora,
        chat_template_kwargs={"enable_thinking": args.enable_thinking},
    )
    texts = iter(o.outputs[0].text for o in outs)
    return [next(texts) if ok else "" for ok in fits]


def gen_hf(args, examples, msgs):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", device_map="auto")
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    texts = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=args.enable_thinking)
        for m in msgs
    ]
    out = []
    for i in range(0, len(texts), args.batch_size):
        enc = tok(texts[i : i + args.batch_size], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        print(f"  generated {len(out)}/{len(texts)}", flush=True)
    return out


def gen_openai(args, examples, msgs):
    from openai import OpenAI

    client = OpenAI(base_url=args.base_url) if args.base_url else OpenAI()

    def one(m):
        kw = {"model": args.model, "messages": m}
        if not args.omit_temperature:  # some reasoning models reject the param
            kw["temperature"] = args.temperature
        try:
            return client.chat.completions.create(**kw).choices[0].message.content or ""
        except Exception as e:  # noqa: BLE001 - a failed call is scored as no_sql, and logged
            print(f"  api error: {e}", file=sys.stderr)
            return ""

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        return list(pool.map(one, msgs))


BACKENDS = {"preds": gen_preds, "vllm": gen_vllm, "hf": gen_hf, "openai": gen_openai}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--backend", choices=BACKENDS, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--model")
    ap.add_argument("--adapter", help="LoRA adapter dir from train_grpo.py")
    ap.add_argument("--preds", help="JSONL with question_id + completion (backend=preds)")
    ap.add_argument("--base-url", help="OpenAI-compatible endpoint (backend=openai)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--omit-temperature", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--enable-thinking", action="store_true", help="Must match how the model was trained")
    args = ap.parse_args()

    examples = read_jsonl(args.data)[: args.limit]
    msgs = [build_messages(ex["db_path"], ex["question"], ex["evidence"]) for ex in examples]
    print(f"[{args.name}] generating {len(examples)} with backend={args.backend}", flush=True)
    outs = BACKENDS[args.backend](args, examples, msgs)
    completions = {ex["question_id"]: o for ex, o in zip(examples, outs)}

    rows = score(examples, completions, workers=args.workers)
    m = metrics(rows)
    out_dir = Path(args.out_dir) / args.name
    write_report(rows, m, out_dir, args.name)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"[{args.name}] exec_acc={m['exec_accuracy']:.1%} valid={m['valid_sql_rate']:.1%} -> {out_dir}")


if __name__ == "__main__":
    main()

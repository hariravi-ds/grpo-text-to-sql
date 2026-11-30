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


def gen_vllm_agent(args, examples, msgs):
    """Multi-turn run_sql agent on vLLM. Tool calls are parsed with TRL's own parser,
    and the prompt is rendered with the same tool schema TRL uses in training."""
    from transformers import AutoTokenizer
    from trl.chat_template_utils import add_response_schema, parse_response
    from vllm import LLM, SamplingParams

    from grposql.agent import run_agent
    from grposql.env import SQLEnv

    kw = {"model": args.model, "max_model_len": args.max_model_len, "seed": 0}
    lora = None
    if args.adapter:
        from vllm.lora.request import LoRARequest

        kw.update(enable_lora=True, max_lora_rank=args.max_lora_rank)
        lora = LoRARequest("grpo", 1, args.adapter)
    llm = LLM(**kw)
    tok = add_response_schema(AutoTokenizer.from_pretrained(args.model))
    tools = [SQLEnv().run_sql]
    start_len = {}  # conversation index -> prompt length before the first turn

    def render(conv):
        text = tok.apply_chat_template(
            conv, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=args.enable_thinking
        )
        return tok(text, add_special_tokens=False)["input_ids"]

    def generate(batch):
        reqs, slots = [], []
        for i, conv in batch:
            ids = render(conv)
            start_len.setdefault(i, len(ids))
            # Same limit as training: all turns plus tool results share one completion budget.
            room = min(
                args.max_new_tokens,
                args.agent_max_completion - (len(ids) - start_len[i]),
                args.max_model_len - len(ids),
            )
            if room < 16:
                slots.append(None)
                continue
            slots.append(len(reqs))
            reqs.append((ids, room))
        outs = []
        if reqs:
            outs = llm.generate(
                [{"prompt_token_ids": ids} for ids, _ in reqs],
                [SamplingParams(temperature=0.0, max_tokens=room) for _, room in reqs],
                lora_request=lora,
            )
        return [None if s is None else (list(outs[s].outputs[0].token_ids), reqs[s][0]) for s in slots]

    def parse(out):
        ids, prefix = out
        return parse_response(tok, ids, prefix=prefix, tools=tools)

    results = run_agent(msgs, [ex["db_path"] for ex in examples], generate, parse)
    completions = [r.pop("completion") for r in results]
    return completions, results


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


BACKENDS = {"preds": gen_preds, "vllm": gen_vllm, "vllm-agent": gen_vllm_agent, "hf": gen_hf, "openai": gen_openai}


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
    ap.add_argument("--agent-max-completion", type=int, default=1536,
                    help="vllm-agent: token budget for all turns + tool results (match training)")
    args = ap.parse_args()
    agent = args.backend == "vllm-agent"

    examples = read_jsonl(args.data)[: args.limit]
    msgs = [build_messages(ex["db_path"], ex["question"], ex["evidence"], agent=agent) for ex in examples]
    print(f"[{args.name}] generating {len(examples)} with backend={args.backend}", flush=True)
    outs = BACKENDS[args.backend](args, examples, msgs)
    extras = None
    if agent:
        outs, per_q = outs
        extras = {ex["question_id"]: x for ex, x in zip(examples, per_q)}
    completions = {ex["question_id"]: o for ex, o in zip(examples, outs)}

    rows = score(examples, completions, workers=args.workers, extras=extras)
    m = metrics(rows)
    out_dir = Path(args.out_dir) / args.name
    write_report(rows, m, out_dir, args.name)
    (out_dir / "run_args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"[{args.name}] exec_acc={m['exec_accuracy']:.1%} valid={m['valid_sql_rate']:.1%} -> {out_dir}")


if __name__ == "__main__":
    main()

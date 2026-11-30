"""GRPO fine-tuning with TRL on text-to-SQL, rewarded by execution against gold.

Single GPU (A100/H100 80GB, vLLM colocated with the trainer):
  python scripts/train_grpo.py --train data/train.jsonl --model Qwen/Qwen3-1.7B

Quick sanity run (a few minutes, checks the plumbing before spending GPU hours):
  python scripts/train_grpo.py --train data/train.jsonl --model Qwen/Qwen3-0.6B --max-steps 10 --run-name smoke

Written against TRL 1.18 (GRPOConfig/GRPOTrainer, vllm_mode="colocate").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grposql.data import read_jsonl  # noqa: E402
from grposql.prompts import build_messages  # noqa: E402
from grposql.env import MAX_CALLS, SQLEnv  # noqa: E402
from grposql.reward import REWARD_FUNCS, REWARD_WEIGHTS  # noqa: E402


def build_dataset(path, tokenizer, max_prompt_tokens, enable_thinking, limit=None, agent=False):
    from datasets import Dataset

    rows, dropped = [], 0
    for ex in read_jsonl(path)[:limit]:
        msgs = build_messages(ex["db_path"], ex["question"], ex["evidence"], agent=agent)
        text = tokenizer.apply_chat_template(
            msgs,
            tools=[SQLEnv().run_sql] if agent else None,  # the tool schema is part of the prompt in agent mode
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        n_tok = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if n_tok > max_prompt_tokens:  # huge schemas: skip rather than truncate the schema mid-table
            dropped += 1
            continue
        rows.append({"prompt": msgs, "db_path": ex["db_path"], "gold_sql": ex["gold_sql"], "db_id": ex["db_id"]})
    print(f"train examples: {len(rows)} kept, {dropped} dropped for prompt length > {max_prompt_tokens}")
    return Dataset.from_list(rows)


# Changing any of these mid-run changes what a "step" means, so resuming would silently mix two setups.
RESUME_LOCKED = ["agent", "model", "train_sha256", "limit", "max_steps", "epochs", "lr", "lora_r", "num_generations",
                 "batch_size", "grad_accum", "max_prompt_tokens", "max_completion_length", "seed", "enable_thinking"]


def check_resume(args, out_dir: Path, get_last_checkpoint) -> str | None:
    args_file = out_dir / "train_args.json"
    last = get_last_checkpoint(str(out_dir)) if out_dir.is_dir() else None
    if last and not args.resume:
        raise SystemExit(f"{out_dir} already has checkpoints ({last}). Pass --resume, or use a new --run-name.")
    if last and args_file.exists():
        saved = json.loads(args_file.read_text())
        # Runs saved before --agent existed were single-turn runs.
        saved.setdefault("agent", False)
        diff = {k: (saved.get(k), getattr(args, k)) for k in RESUME_LOCKED if saved.get(k) != getattr(args, k)}
        if diff:
            raise SystemExit(f"Can't resume {out_dir}: settings changed since the run started: {diff}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (last and args_file.exists()):
        args_file.write_text(json.dumps(vars(args), indent=2))
    if last:
        print(f"resuming from {last}")
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--run-name", default="grpo-qwen3-1.7b")
    ap.add_argument("--output-root", default="outputs")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-steps", type=int, default=500, help="-1 = full epochs. 500 steps x 4 prompts = 2k prompts")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8, help="per-device prompts*generations per step")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-prompt-tokens", type=int, default=4096)
    ap.add_argument("--max-completion-length", type=int, default=None,
                    help="Default 512, or 1536 with --agent (all turns + tool results share it)")
    ap.add_argument("--agent", action="store_true",
                    help="Phase 2: the model can call run_sql up to 4 times before answering (TRL environment_factory)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.0, help="KL coef; 0 skips the reference model")
    ap.add_argument("--vllm-mem", type=float, default=0.35)
    ap.add_argument("--no-vllm", action="store_true", help="Generate with HF generate (slow; debugging only)")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--report-to", default="none", help="wandb | trackio | none")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--resume", action="store_true", help="Continue from the latest checkpoint in the run dir, if any")
    args = ap.parse_args()
    if args.max_completion_length is None:
        args.max_completion_length = 1536 if args.agent else 512

    import torch
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    # Lock on the data's content, not its path: on Colab the path can change between sessions.
    args.train_sha256 = hashlib.sha256(Path(args.train).read_bytes()).hexdigest()[:16]
    out_dir = Path(args.output_root) / args.run_name
    resume_from = check_resume(args, out_dir, get_last_checkpoint)

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    dataset = build_dataset(
        args.train, tokenizer, args.max_prompt_tokens, args.enable_thinking, args.limit, agent=args.agent
    )

    config = GRPOConfig(
        output_dir=str(out_dir),
        run_name=args.run_name,
        seed=args.seed,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=0.03,  # transformers 5.x: a float < 1 is a ratio of total steps
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_tool_calling_iterations=MAX_CALLS if args.agent else None,
        temperature=args.temperature,
        beta=args.beta,
        loss_type="dapo",  # TRL default; token-level normalization, no length bias
        mask_truncated_completions=True,  # cut-off completions shouldn't be scored as if finished
        reward_weights=REWARD_WEIGHTS,
        chat_template_kwargs={"enable_thinking": args.enable_thinking},
        use_vllm=not args.no_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_max_model_length=args.max_prompt_tokens + args.max_completion_length,
        bf16=torch.cuda.is_available(),  # CPU smoke runs stay in fp32
        gradient_checkpointing=True,
        logging_steps=1,
        log_completions=True,
        num_completions_to_print=2,
        save_steps=args.save_steps,
        save_total_limit=4,
        report_to=args.report_to,
    )
    peft_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"
    )

    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=REWARD_FUNCS,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        # One SQLEnv per rollout; its run_sql method becomes the model's tool. Reward is unchanged.
        environment_factory=SQLEnv if args.agent else None,
    )
    trainer.train(resume_from_checkpoint=resume_from)
    trainer.save_model(str(out_dir / "final"))
    print(f"saved adapter to {out_dir / 'final'}")


if __name__ == "__main__":
    main()

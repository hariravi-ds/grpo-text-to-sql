# GPU runbook

Target: one 80GB GPU (A100 or H100) on RunPod, Lambda, Modal or similar. For Qwen3-1.7B, plan on a few hours of GPU time end to end. Do the smoke run first so a config mistake costs minutes, not hours.

## 1. Environment

```bash
git clone <this repo> && cd grpo-sql
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
huggingface-cli login   # only needed if you want to push the adapter
```

## 2. Data (BIRD)

```bash
mkdir -p data/bird && cd data/bird
wget https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip
wget https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip
unzip train.zip && unzip dev.zip
# The releases nest a databases zip inside. Unzip those too, then arrange it like this:
#   data/bird/train.json   data/bird/train_databases/<db_id>/<db_id>.sqlite
#   data/bird/dev.json     data/bird/dev_databases/<db_id>/<db_id>.sqlite
cd ../..
python scripts/prepare_bird.py --bird-root data/bird --out-dir data
cat data/prep_stats.json   # check gold_error / gold_empty counts and that db_overlap is []
```

The train databases are large (BIRD totals ~33 GB). Pick a pod with enough disk.

## 3. Baseline eval (before)

```bash
python scripts/evaluate.py --data data/dev.jsonl --backend vllm --model Qwen/Qwen3-1.7B --name base
```

Optional reference line from an API model:
```bash
OPENAI_API_KEY=... python scripts/evaluate.py --data data/dev.jsonl --backend openai --model gpt-4.1-mini --name api-ref
```

## 4. Smoke run

```bash
python scripts/train_grpo.py --train data/train.jsonl --model Qwen/Qwen3-0.6B --max-steps 10 --run-name smoke
```

Check:
- `rewards/execution_reward/mean` is above 0. If it's 0 everywhere, the model never gets a query right and GRPO has nothing to learn from.
- `frac_reward_zero_std` is well below 1.0. This is the share of prompts where all 8 samples got the same reward. Those prompts contribute no gradient.
- The printed completions contain a ```` ```sql ```` block.

## 5. Real run

```bash
python scripts/train_grpo.py --train data/train.jsonl --model Qwen/Qwen3-1.7B --run-name grpo-qwen3-1.7b --report-to wandb
```

Default is 500 steps. Each step is 4 prompts x 8 samples, so about 2k training questions. A full BIRD-train epoch would be ~2.2k steps, which isn't worth it on a budget until the 500-step run shows a held-out gain.

Watch during training:
- `rewards/execution_reward/mean` should trend up. That is the actual goal.
- `rewards/valid_sql_reward/mean` and `format_reward` should saturate early. If they climb while execution stays flat, the shaping terms are carrying the run. Lower their weights.
- `completions/mean_length` should not collapse to a bare minimum or blow up to the cap.
- `completions/clipped_ratio` should stay low. If it doesn't, raise `--max-completion-length`.

If you run out of memory: lower `--vllm-mem`, `--batch-size`, or `--max-prompt-tokens`.

## 6. After eval + comparison

```bash
python scripts/evaluate.py --data data/dev.jsonl --backend vllm --model Qwen/Qwen3-1.7B \
    --adapter outputs/grpo-qwen3-1.7b/final --name grpo
python scripts/compare.py results/base results/grpo results/api-ref --out results/comparison.md
```

Also evaluate one or two intermediate checkpoints (`outputs/grpo-qwen3-1.7b/checkpoint-*`). That shows whether held-out accuracy tracks the training reward or the model is overfitting to the train schemas.

## Notes

- Train and eval must use the same `--enable-thinking` setting. The default is off for both, which keeps completions short.
- Execution match normalizes floats (1 == 1.0, rounds to 6 places). That makes it slightly more lenient than the official BIRD script. Say so if you compare against leaderboard numbers.

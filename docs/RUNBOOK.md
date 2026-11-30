# GPU runbook

## Colab Pro (recommended path)

Open `colab/run.ipynb` in Colab, choose **Runtime > Change runtime type > A100**, set `REPO_URL` (or drop `grpo-sql.zip` into `MyDrive/grpo-sql/`), and run all cells.

- **GPU:** On an A100 it trains Qwen3-1.7B. If Colab only gives you an L4, it falls back to Qwen3-0.6B. It stops on a T4.
- **Drive holds everything that has to survive a dead runtime:** a trimmed data bundle (only the databases used, not the full ~33 GB), checkpoints every 25 steps, and all eval results.
- **Disconnects:** if the runtime dies, run all cells again. Finished steps (data, baseline eval) are skipped, and training resumes from the last checkpoint.
- **Resume safety:** a run started on an A100 won't resume on an L4, because the model and settings differ. `train_grpo.py --resume` refuses rather than mixing two setups. 40GB and 80GB A100s use the same settings, so either works.
- **Compute units:** an A100 burns roughly 5–8 units/hr. The 500-step run plus three evals should fit in a month of Pro units, but check the usage meter after the smoke run.

The rest of this file is the same flow done by hand on any GPU box.

## Phase 2 on Colab

Open `colab/phase2.ipynb` on an A100 after phase 1 has finished. It reuses the data bundle and phase 1 results on Drive. It has two stop-and-look points:
1. **Tool-format check:** the untrained base model on 50 questions with the tool. If "Questions where the tool was used" is 0%, the model's tool calls aren't parsing; don't train.
2. **Smoke run:** 10 agent steps. Check for tool calls in the rollouts and a non-zero execution reward.

Multi-turn rollouts are slower than phase 1. Read the per-step time early and multiply by 500 before committing compute units.

By hand, on any GPU box:
```bash
python scripts/evaluate.py --data data/dev.jsonl --backend vllm-agent --model Qwen/Qwen3-1.7B --name base-agent
python scripts/train_grpo.py --train data/train.jsonl --model Qwen/Qwen3-1.7B --agent --run-name grpo-agent
python scripts/evaluate.py --data data/dev.jsonl --backend vllm-agent --model Qwen/Qwen3-1.7B \
    --adapter outputs/grpo-agent/final --name grpo-agent
python scripts/compare.py results/base results/base-agent results/grpo results/grpo-agent
```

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
python scripts/fetch_bird.py --out data/bird          # downloads, unpacks nested zips, cleans up
python scripts/prepare_bird.py --bird-root data/bird --out-dir data
cat data/prep_stats.json   # check gold_error / gold_empty counts and that db_overlap is []
# optional: a portable bundle with only the databases you'll use
python scripts/make_bundle.py --data-dir data --out bundle --max-train-questions 3000
```

The train databases are large (BIRD totals ~33 GB). Pick a box with enough disk.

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

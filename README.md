# grpo-sql

RL fine-tuning of a small open model for text-to-SQL. The model gets rewarded only when its query returns the same result as the gold query on a real SQLite database.

- **Method:** GRPO via Hugging Face TRL, LoRA, vLLM for rollouts
- **Model:** Qwen3-1.7B (Qwen3-0.6B for fast runs)
- **Data:** BIRD. Train on `train`, evaluate on `dev`. The dev databases never appear in training, so every eval question is on an unseen schema.
- **Reward:** execution match against gold, plus small shaping terms. No LLM judge anywhere.

## Results

_To be filled from `results/comparison.md` after the GPU run. No numbers here until they come from an actual run._

| run | exec acc (BIRD dev) | valid SQL | delta vs base | 95% CI |
|---|---:|---:|---:|---:|
| Qwen3-1.7B base | – | – | – | – |
| Qwen3-1.7B + GRPO | – | – | – | – |
| API reference model | – | – | – | – |

## How the reward works

`src/grposql/reward.py` has three separate reward functions. TRL logs each one on its own, so you can see when one term starts carrying the run.

| term | weight | gives 1.0 when |
|---|---:|---|
| `execution_reward` | 1.0 | the predicted result set equals the gold result set (order-insensitive, like BIRD EX) |
| `valid_sql_reward` | 0.1 | the query runs and returns at least one row |
| `format_reward` | 0.05 | exactly one ```` ```sql ```` block and no rambling |

Guards against reward hacking:
- **Empty-gold questions are dropped from training.** Otherwise any broken query that returns nothing would "match" them.
- **Valid-SQL credit needs a non-empty result**, so `SELECT 1 WHERE 0` earns nothing.
- **Only one read-only `SELECT`/`WITH` statement is allowed.** The DB is opened `mode=ro`, and multi-statement, `PRAGMA`, `ATTACH` and writes are all rejected.
- **Per-query timeout** (5s in training, 30s in eval) via the SQLite progress handler, plus a row cap.
- **Truncated completions are masked** (`mask_truncated_completions=True`), so half-written SQL doesn't get scored.

## Eval harness

`scripts/evaluate.py` runs any model through the same prompt and scoring. Backends: `vllm`, `hf`, an OpenAI-compatible API, or saved predictions. It reports:
- execution accuracy, overall and on non-empty-gold questions only
- valid-SQL rate
- accuracy by BIRD difficulty
- an outcome breakdown grounded in execution: `no_sql`, `syntax`, `no_such_table`, `no_such_column`, `timeout`, `wrong_ncols`, `empty_result`, `too_many_rows`, `too_few_rows`, `wrong_values`

`scripts/compare.py` builds the before/after table. On the same questions it reports a paired bootstrap 95% CI on the delta, an exact McNemar test, and how many questions were fixed vs broken.

## Layout

```
src/grposql/   sqlexec.py (safe execution)  reward.py  prompts.py  data.py  evaluate.py
scripts/       fetch_bird.py  prepare_bird.py  make_bundle.py  train_grpo.py  evaluate.py  compare.py
colab/run.ipynb  the whole loop on Colab, with Drive-backed checkpoints and resume
tests/         fixture DB + 30 tests: reward, guards, categories, CLI pipeline, bundle portability, resume guards
               smoke/ tiny local model for a CPU run of the trainer
docs/RUNBOOK.md  Colab and plain-GPU instructions
```

## Quick check (CPU, no downloads)

```bash
pip install pytest && pytest -q
```

Full run: open `colab/run.ipynb` on an A100, or see [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Roadmap

- [x] Phase 1: single-turn text-to-SQL, execution reward, eval harness
- [ ] Phase 2: multi-turn agent with a `run_sql` tool (TRL `environment_factory`). The model can inspect data and fix its query before answering. Compare against single-turn on the same eval.

# grpo-sql

RL fine-tuning of a small open model for text-to-SQL. The model gets rewarded only when its query returns the same result as the gold query on a real SQLite database.

- **Method:** GRPO via Hugging Face TRL, LoRA, vLLM for rollouts
- **Model:** Qwen3-1.7B (Qwen3-0.6B for fast runs)
- **Result:** 26.2% → 29.4% execution accuracy on held-out BIRD dev (+3.3 pts, 95% CI [+1.1, +5.4])
- **Data:** BIRD. Train on `train`, evaluate on `dev`. The dev databases never appear in training, so every eval question is on an unseen schema.
- **Reward:** execution match against gold, plus small shaping terms. No LLM judge anywhere.

## Results

All 1,532 BIRD dev questions, on 11 databases never seen in training. Greedy decoding, same prompt for both runs. Full tables: [`results/comparison_all.md`](results/comparison_all.md).

| run | exec acc | valid SQL | delta vs base | 95% CI (paired bootstrap) | McNemar p |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B base | 26.2% | 66.3% | – | – | – |
| Qwen3-1.7B + GRPO (step 500) | **29.4%** | **86.7%** | **+3.3 pts** | [+1.1, +5.4] | 0.004 |

Compared with the base model, GRPO fixed 167 questions and broke 117.

**By difficulty:**

| | challenging (n=144) | moderate (n=463) | simple (n=925) |
|---|---:|---:|---:|
| base | 11.8% | 12.7% | 35.1% |
| GRPO | 21.5% | 15.6% | 37.6% |

The challenging-question gain looks big, but it rests on only 144 questions, so treat it as noisy.

### What changed

Most of the gain is the model learning to write SQL that **runs**, not SQL that is **right**:

| outcome | base | GRPO |
|---|---:|---:|
| correct | 401 | 451 |
| no_such_column (hallucinated or unquoted column) | 376 | 154 |
| runtime error | 86 | 5 |
| syntax error | 40 | 20 |
| runs, wrong values | 227 | 429 |
| runs, too many rows | 49 | 102 |
| runs, wrong column count | 112 | 141 |
| runs, empty result | 166 | 139 |

About 230 more queries execute after training: column hallucinations fell 59% and runtime errors almost vanished. Most of those newly-running queries still return the wrong rows. So the next gains have to come from getting the logic right, not from getting the query to run.

### Training run

- **Model and adapter:** Qwen3-1.7B, LoRA r=32 on all linear layers, learning rate 2e-5
- **GRPO setup:** TRL 1.18 (DAPO loss, β=0), 8 samples per prompt, temperature 1.0, vLLM colocated
- **Scale:** 500 steps of 4 prompts each (about 2,000 prompts, under one pass over the data)
- **Training data:** 2,580 BIRD train questions, after dropping prompts over 4,096 tokens
- **Hardware:** a single A100 40GB on Colab Pro

### Caveats

- **Checkpoint choice:** I evaluated checkpoints at steps 425–500 on the same dev set. Step 450 scored highest (+4.9), but I report step 500, the planned end of training. Picking the best checkpoint on the eval set would inflate the result. The curve is flat within noise (+3.1 to +4.9, overlapping CIs).
- **Eval noise:** the final adapter and checkpoint-500 have identical weights but scored 0.1 pts apart in valid SQL. That's vLLM batching nondeterminism, so differences that small mean nothing.
- **A possible side effect of the reward:** `too_many_rows` doubled. The `valid_sql_reward` term only pays when a query returns at least one row, which may push the model toward looser filters. This is a hypothesis, untested. The test is to retrain with that term's weight set to 0.
- **Lenient matching:** execution match normalizes floats, so it's slightly more lenient than the official BIRD script. Don't compare these numbers directly to the leaderboard.
- **Single run:** one seed, no variance across training runs.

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

- [x] Phase 1: single-turn text-to-SQL, execution reward, eval harness (+3.3 pts held-out)
- [ ] Ablation: valid_sql_reward weight 0 (tests the too_many_rows hypothesis)
- [ ] Phase 2: multi-turn agent with a `run_sql` tool (TRL `environment_factory`). The model can inspect data and fix its query before answering. Compare against single-turn on the same eval.

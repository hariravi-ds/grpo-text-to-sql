# Before / after

| run | exec acc | valid SQL | challenging | moderate | simple |
|---|---:|---:|---:|---:|---:|
| base-qwen3-1.7b | 26.2% | 66.3% | 11.8% | 12.7% | 35.1% |
| grpo-qwen3-1.7b-checkpoint-425 | 30.6% | 84.7% | 16.0% | 17.3% | 39.6% |
| grpo-qwen3-1.7b-checkpoint-450 | 31.1% | 85.7% | 19.4% | 16.2% | 40.3% |
| grpo-qwen3-1.7b-checkpoint-475 | 29.3% | 86.2% | 20.1% | 15.6% | 37.6% |
| grpo-qwen3-1.7b-checkpoint-500 | 29.4% | 86.6% | 22.2% | 15.6% | 37.5% |
| grpo-qwen3-1.7b | 29.4% | 86.7% | 21.5% | 15.6% | 37.6% |

## Paired vs `base-qwen3-1.7b` (n=1532)

| run | delta | 95% CI | fixed | broke | McNemar p |
|---|---:|---:|---:|---:|---:|
| grpo-qwen3-1.7b-checkpoint-425 | +4.4% | [+2.3%, +6.5%] | 172 | 104 | 5.08e-05 |
| grpo-qwen3-1.7b-checkpoint-450 | +4.9% | [+2.7%, +7.0%] | 181 | 106 | 1.13e-05 |
| grpo-qwen3-1.7b-checkpoint-475 | +3.1% | [+0.9%, +5.3%] | 173 | 125 | 0.00638 |
| grpo-qwen3-1.7b-checkpoint-500 | +3.3% | [+1.0%, +5.4%] | 168 | 118 | 0.00369 |
| grpo-qwen3-1.7b | +3.3% | [+1.1%, +5.4%] | 167 | 117 | 0.00357 |

## Outcome categories

| category | base-qwen3-1.7b | grpo-qwen3-1.7b-checkpoint-425 | grpo-qwen3-1.7b-checkpoint-450 | grpo-qwen3-1.7b-checkpoint-475 | grpo-qwen3-1.7b-checkpoint-500 | grpo-qwen3-1.7b |
|---|---:|---:|---:|---:|---:|---:|
| correct | 401 | 469 | 476 | 449 | 451 | 451 |
| no_sql | 3 | 6 | 8 | 6 | 13 | 10 |
| syntax | 40 | 20 | 27 | 22 | 22 | 20 |
| no_such_table | 6 | 3 | 4 | 2 | 5 | 4 |
| no_such_column | 376 | 185 | 168 | 164 | 151 | 154 |
| timeout | 5 | 9 | 6 | 9 | 10 | 11 |
| runtime | 86 | 11 | 6 | 9 | 5 | 5 |
| wrong_ncols | 112 | 123 | 124 | 127 | 139 | 141 |
| empty_result | 166 | 123 | 134 | 126 | 144 | 139 |
| too_many_rows | 49 | 103 | 111 | 130 | 100 | 102 |
| too_few_rows | 61 | 71 | 61 | 70 | 62 | 66 |
| wrong_values | 227 | 409 | 407 | 418 | 430 | 429 |

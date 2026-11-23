#!/usr/bin/env bash
# CPU smoke test of the full train -> eval loop with a tiny random model. Needs torch/trl installed, no Hub access.
# It proves the wiring (dataset -> GRPOTrainer -> reward funcs -> adapter -> eval), not that anything is learned.
set -euo pipefail
cd "$(dirname "$0")/../.."
T=$(mktemp -d)
python tests/smoke/make_tiny_model.py "$T/model"
python tests/fixtures/make_fixture.py "$T/bird"
python scripts/prepare_bird.py --bird-root "$T/bird" --out-dir "$T/data" > /dev/null
python scripts/train_grpo.py --train "$T/data/train.jsonl" --model "$T/model" --no-vllm --max-steps 3 \
  --batch-size 4 --num-generations 4 --grad-accum 1 --max-completion-length 32 --output-root "$T/out" --run-name smoke
python scripts/evaluate.py --data "$T/data/dev.jsonl" --backend hf --model "$T/model" \
  --adapter "$T/out/smoke/final" --max-new-tokens 16 --name smoke --out-dir "$T/results"
echo "smoke OK: $T"

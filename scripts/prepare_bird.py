"""Turn the unzipped BIRD release into train/eval JSONL.

  python scripts/prepare_bird.py --bird-root data/bird --out-dir data

Writes data/train.jsonl (gold-checked, empty-gold dropped) and data/dev.jsonl
(gold-checked, empty-gold kept but flagged so the eval can report both ways).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grposql.data import check_gold, load_bird, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bird-root", required=True)
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--eval-split", default="dev")
    ap.add_argument("--max-train", type=int, help="Subsample training questions")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    stats = {}

    train = load_bird(args.bird_root, args.train_split)
    train, stats["train"] = check_gold(train, drop_empty=True)
    if args.max_train and len(train) > args.max_train:
        random.Random(args.seed).shuffle(train)
        train = train[: args.max_train]
        stats["train"]["subsampled_to"] = len(train)
    write_jsonl(train, out / "train.jsonl")

    dev = load_bird(args.bird_root, args.eval_split)
    dev, stats["dev"] = check_gold(dev, drop_empty=False)
    write_jsonl(dev, out / "dev.jsonl")

    overlap = {e["db_id"] for e in train} & {e["db_id"] for e in dev}
    stats["db_overlap"] = sorted(overlap)
    if overlap:
        print(f"WARNING: train and eval share databases: {sorted(overlap)}")
    (out / "prep_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

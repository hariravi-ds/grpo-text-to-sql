"""Pack a small, portable data bundle: the JSONL files plus only the databases they use.

  python scripts/make_bundle.py --data-dir data --out /content/drive/MyDrive/grpo-sql/bundle \
      --max-train-questions 3000 --max-db-mb 1500

BIRD's train databases total tens of GB, far too much to keep on Drive or re-download
every Colab session. Sampling *questions* uniformly would still touch nearly every
database, so this samples *whole databases* (random order, fixed seed) until the
question budget is met. Databases over --max-db-mb are skipped. That biases training
slightly toward smaller schemas; the skipped list is recorded in bundle_stats.json.

Output layout (db_path in the JSONL is relative, so the folder can move anywhere):
  <out>/train.jsonl  <out>/dev.jsonl  <out>/databases/{train,dev}/<db_id>/<db_id>.sqlite
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grposql.data import read_jsonl, write_jsonl  # noqa: E402


def mb(p: Path) -> float:
    return p.stat().st_size / 1e6


def pack(rows: list[dict], split: str, out: Path) -> list[dict]:
    packed = []
    for db_path in sorted({r["db_path"] for r in rows}):
        src = Path(db_path)
        dst = out / "databases" / split / src.parent.name / src.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    for r in rows:
        src = Path(r["db_path"])
        packed.append({**r, "db_path": f"databases/{split}/{src.parent.name}/{src.name}"})
    return packed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="Output of prepare_bird.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-train-questions", type=int, default=3000)
    ap.add_argument("--max-db-mb", type=float, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data, out = Path(args.data_dir), Path(args.out)
    train, dev = read_jsonl(data / "train.jsonl"), read_jsonl(data / "dev.jsonl")

    by_db = defaultdict(list)
    for r in train:
        by_db[r["db_path"]].append(r)
    order = sorted(by_db)
    random.Random(args.seed).shuffle(order)

    chosen, skipped, n = [], [], 0
    for db in order:
        if n >= args.max_train_questions:
            break
        if mb(Path(db)) > args.max_db_mb:
            skipped.append(Path(db).parent.name)
            continue
        chosen.append(db)
        n += len(by_db[db])
    train_sel = [r for db in chosen for r in by_db[db]]

    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(pack(train_sel, "train", out), out / "train.jsonl")
    write_jsonl(pack(dev, "dev", out), out / "dev.jsonl")

    size = sum(f.stat().st_size for f in (out / "databases").rglob("*.sqlite")) / 1e9
    stats = {
        "train_questions": len(train_sel),
        "train_dbs": [Path(d).parent.name for d in chosen],
        "skipped_large_dbs": skipped,
        "dev_questions": len(dev),
        "dev_dbs": len({r["db_id"] for r in dev}),
        "bundle_gb": round(size, 2),
    }
    (out / "bundle_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "train_dbs"} | {"n_train_dbs": len(chosen)}, indent=2))


if __name__ == "__main__":
    main()

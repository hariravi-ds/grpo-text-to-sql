"""Load BIRD from its official folder layout and write clean JSONL for train/eval.

Expected layout (as unzipped from the BIRD downloads):
    <root>/train.json   <root>/train_databases/<db_id>/<db_id>.sqlite
    <root>/dev.json     <root>/dev_databases/<db_id>/<db_id>.sqlite

BIRD dev databases don't overlap with train databases, so train-on-train /
eval-on-dev is already a held-out-schema split.
"""

from __future__ import annotations

import json
from pathlib import Path

from .sqlexec import execute


def load_bird(root: str | Path, split: str) -> list[dict]:
    root = Path(root)
    raw = json.loads((root / f"{split}.json").read_text())
    db_dir = root / f"{split}_databases"
    out = []
    for i, ex in enumerate(raw):
        db_path = db_dir / ex["db_id"] / f"{ex['db_id']}.sqlite"
        out.append(
            {
                "question_id": ex.get("question_id", i),
                "db_id": ex["db_id"],
                "db_path": str(db_path.resolve()),
                "question": ex["question"],
                "evidence": ex.get("evidence", "") or "",
                "gold_sql": ex.get("SQL") or ex.get("sql") or ex["query"],
                "difficulty": ex.get("difficulty", "unknown"),
            }
        )
    return out


def check_gold(examples: list[dict], drop_empty: bool, timeout_s: float = 30.0) -> tuple[list[dict], dict]:
    """Run every gold query once. Drop ones that error/time out; optionally drop empty results.

    Empty-gold examples are dropped from TRAINING because any query that returns
    nothing would "match" them, which hands the policy free reward for broken SQL.
    """
    kept, stats = [], {"total": len(examples), "gold_error": 0, "gold_empty": 0, "kept": 0}
    for ex in examples:
        if not Path(ex["db_path"]).exists():
            stats["gold_error"] += 1
            continue
        res = execute(ex["db_path"], ex["gold_sql"], timeout_s=timeout_s, max_rows=100_000)
        if not res.ok:
            stats["gold_error"] += 1
            continue
        ex = {**ex, "gold_empty": len(res.rows) == 0}
        if ex["gold_empty"]:
            stats["gold_empty"] += 1
            if drop_empty:
                continue
        kept.append(ex)
    stats["kept"] = len(kept)
    return kept, stats


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

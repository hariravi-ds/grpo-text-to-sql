"""Before/after comparison on the same eval set, with paired statistics.

  python scripts/compare.py results/base results/grpo [results/gpt-ref ...] --out results/comparison.md

The first run is the baseline. For each other run we report the accuracy delta,
a paired bootstrap 95% CI, an exact McNemar test, and how many questions flipped
each way. Small eval sets can show a few points of noise; the CI tells you
whether a gain is real.
"""

from __future__ import annotations

import argparse
import json
import random
from math import comb
from pathlib import Path


def load(run_dir):
    run_dir = Path(run_dir)
    m = json.loads((run_dir / "metrics.json").read_text())
    rows = [json.loads(line) for line in open(run_dir / "predictions.jsonl")]
    return m, {r["question_id"]: r for r in rows}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def bootstrap_ci(a: list[int], b: list[int], iters: int = 10_000, seed: int = 0):
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(b[i] - a[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()

    loaded = [load(r) for r in args.runs]
    base_m, base_rows = loaded[0]
    ids = sorted(base_rows, key=str)
    for m, rows in loaded[1:]:
        if set(rows) != set(base_rows):
            raise SystemExit(f"{m['name']} was scored on a different question set than {base_m['name']}")

    diffs = sorted({d for m, _ in loaded for d in m["by_difficulty"]})
    lines = ["# Before / after", "", "| run | exec acc | valid SQL | " + " | ".join(diffs) + " |"]
    lines.append("|---|---:|---:|" + "---:|" * len(diffs))
    for m, _ in loaded:
        per = " | ".join(f"{m['by_difficulty'].get(d, {}).get('acc', 0):.1%}" for d in diffs)
        lines.append(f"| {m['name']} | {m['exec_accuracy']:.1%} | {m['valid_sql_rate']:.1%} | {per} |")

    lines += ["", f"## Paired vs `{base_m['name']}` (n={len(ids)})", ""]
    lines += ["| run | delta | 95% CI | fixed | broke | McNemar p |", "|---|---:|---:|---:|---:|---:|"]
    a = [int(base_rows[i]["correct"]) for i in ids]
    for m, rows in loaded[1:]:
        b = [int(rows[i]["correct"]) for i in ids]
        fixed = sum(1 for x, y in zip(a, b) if not x and y)
        broke = sum(1 for x, y in zip(a, b) if x and not y)
        lo, hi = bootstrap_ci(a, b)
        delta = (sum(b) - sum(a)) / len(ids)
        lines.append(
            f"| {m['name']} | {delta:+.1%} | [{lo:+.1%}, {hi:+.1%}] | {fixed} | {broke} | {mcnemar_exact(fixed, broke):.3g} |"
        )

    lines += ["", "## Outcome categories", ""]
    cats = list(dict.fromkeys(c for m, _ in loaded for c in m["categories"]))
    lines.append("| category | " + " | ".join(m["name"] for m, _ in loaded) + " |")
    lines.append("|---|" + "---:|" * len(loaded))
    for c in cats:
        lines.append(f"| {c} | " + " | ".join(str(m["categories"].get(c, 0)) for m, _ in loaded) + " |")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()

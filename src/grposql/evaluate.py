"""Scoring and reporting. Generation backends live in scripts/evaluate.py."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .reward import extract_sql
from .sqlexec import execute, execute_gold, results_match

EVAL_TIMEOUT_S = 30.0

# Ordered roughly from "never got off the ground" to "ran but answered wrong".
CATEGORIES = [
    "correct",
    "no_sql",
    "forbidden",
    "syntax",
    "no_such_table",
    "no_such_column",
    "timeout",
    "runtime",
    "wrong_ncols",
    "empty_result",
    "too_many_rows",
    "too_few_rows",
    "wrong_values",
]


def categorize(completion: str, db_path: str, gold_sql: str) -> dict:
    sql = extract_sql(completion)
    if sql is None:
        return {"pred_sql": None, "category": "no_sql", "correct": False, "valid": False, "error": None}
    pred = execute(db_path, sql, timeout_s=EVAL_TIMEOUT_S)
    gold = execute_gold(db_path, gold_sql, timeout_s=EVAL_TIMEOUT_S)
    base = {"pred_sql": sql, "valid": pred.ok, "error": pred.error}
    if not pred.ok:
        return {**base, "category": pred.error_kind or "runtime", "correct": False}
    if results_match(pred, gold):
        return {**base, "category": "correct", "correct": True}
    if not gold.ok:  # shouldn't happen after data prep, but don't crash the run
        cat = "runtime"
    elif pred.ncols != gold.ncols and pred.rows and gold.rows:
        cat = "wrong_ncols"
    elif not pred.rows:
        cat = "empty_result"
    elif len(set(pred.rows)) > len(set(gold.rows)):
        cat = "too_many_rows"
    elif len(set(pred.rows)) < len(set(gold.rows)):
        cat = "too_few_rows"
    else:
        cat = "wrong_values"
    return {**base, "category": cat, "correct": False}


def score(examples: list[dict], completions: dict, workers: int = 8, extras: dict | None = None) -> list[dict]:
    """examples: eval rows. completions: question_id -> raw model output.
    extras: optional question_id -> dict of per-question fields to keep (agent tool stats, transcript)."""
    extras = extras or {}

    def one(ex):
        comp = completions.get(ex["question_id"], "")
        return {
            **extras.get(ex["question_id"], {}),
            "question_id": ex["question_id"],
            "db_id": ex["db_id"],
            "difficulty": ex.get("difficulty", "unknown"),
            "gold_empty": ex.get("gold_empty", False),
            "question": ex["question"],
            "gold_sql": ex["gold_sql"],
            "completion": comp,
            **categorize(comp, ex["db_path"], ex["gold_sql"]),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, examples))


def metrics(rows: list[dict]) -> dict:
    n = len(rows)
    by_diff = defaultdict(list)
    for r in rows:
        by_diff[r["difficulty"]].append(r["correct"])
    non_empty = [r["correct"] for r in rows if not r["gold_empty"]]
    cats = Counter(r["category"] for r in rows)
    return {
        "n": n,
        "exec_accuracy": sum(r["correct"] for r in rows) / n if n else 0.0,
        "exec_accuracy_nonempty_gold": sum(non_empty) / len(non_empty) if non_empty else 0.0,
        "valid_sql_rate": sum(r["valid"] for r in rows) / n if n else 0.0,
        "by_difficulty": {k: {"n": len(v), "acc": sum(v) / len(v)} for k, v in sorted(by_diff.items())},
        "categories": {c: cats.get(c, 0) for c in CATEGORIES if cats.get(c, 0)},
        **tool_metrics(rows),
    }


def tool_metrics(rows: list[dict]) -> dict:
    """Agent runs only: how the model used run_sql, and accuracy by number of calls."""
    if not rows or "n_calls" not in rows[0]:
        return {}
    n = len(rows)
    used = [r for r in rows if r["n_calls"] > 0]
    by_calls = defaultdict(list)
    for r in rows:
        by_calls[min(r["n_calls"], 4)].append(r["correct"])
    return {
        "tool": {
            "mean_calls": sum(r["n_calls"] for r in rows) / n,
            "share_using_tool": len(used) / n,
            "share_hit_budget": sum(r["hit_budget"] for r in rows) / n,
            "share_changed_after_tool": (sum(r["changed_after_tool"] for r in used) / len(used)) if used else 0.0,
            "acc_by_calls": {
                (f"{k}+" if k == 4 else str(k)): {"n": len(v), "acc": sum(v) / len(v)} for k, v in sorted(by_calls.items())
            },
        }
    }


def write_report(rows: list[dict], m: dict, out_dir: str | Path, name: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "metrics.json").write_text(json.dumps({"name": name, **m}, indent=2))

    lines = [
        f"# Eval: {name}",
        "",
        f"- Examples: {m['n']}",
        f"- Execution accuracy: **{m['exec_accuracy']:.1%}**",
        f"- Execution accuracy (non-empty gold only): {m['exec_accuracy_nonempty_gold']:.1%}",
        f"- Valid SQL rate: {m['valid_sql_rate']:.1%}",
        "",
        "## By difficulty",
        "",
        "| difficulty | n | exec acc |",
        "|---|---:|---:|",
    ]
    for k, v in m["by_difficulty"].items():
        lines.append(f"| {k} | {v['n']} | {v['acc']:.1%} |")
    lines += ["", "## Outcome breakdown", "", "| category | count | share |", "|---|---:|---:|"]
    for c, k in m["categories"].items():
        lines.append(f"| {c} | {k} | {k / m['n']:.1%} |")
    if "tool" in m:
        t = m["tool"]
        lines += [
            "",
            "## Tool use",
            "",
            f"- Mean run_sql calls per question: {t['mean_calls']:.2f}",
            f"- Questions where the tool was used: {t['share_using_tool']:.1%}",
            f"- Final query differs from the first query tested (of questions using the tool): "
            f"{t['share_changed_after_tool']:.1%}",
            f"- Still asking for the tool after the budget ran out: {t['share_hit_budget']:.1%}",
            "",
            "| calls | n | exec acc |",
            "|---|---:|---:|",
        ]
        for k, v in t["acc_by_calls"].items():
            lines.append(f"| {k} | {v['n']} | {v['acc']:.1%} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")

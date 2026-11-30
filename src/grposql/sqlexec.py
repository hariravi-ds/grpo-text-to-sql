"""Safe, bounded SQLite execution used by both the reward and the eval harness."""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from functools import lru_cache

# Statements we refuse to run even though the DB is opened read-only.
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|analyze)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExecResult:
    ok: bool
    rows: tuple | None = None  # tuple of row tuples
    ncols: int = 0
    error: str | None = None
    error_kind: str | None = None  # syntax | no_such_column | no_such_table | timeout | forbidden | runtime
    truncated: bool = False
    columns: tuple = ()  # column names, used by the run_sql tool


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return sql.strip()


def check_readonly_select(sql: str) -> str | None:
    """Return an error string if the query isn't a single read-only SELECT/WITH."""
    body = _strip_comments(sql).rstrip(";").strip()
    if not body:
        return "empty query"
    if ";" in body:
        return "multiple statements"
    if not re.match(r"^(select|with)\b", body, re.IGNORECASE):
        return "not a SELECT"
    # Ignore keywords inside string literals before scanning.
    no_strings = re.sub(r"'(?:[^']|'')*'", "''", body)
    if _FORBIDDEN.search(no_strings):
        return "forbidden keyword"
    return None


def _classify(msg: str) -> str:
    m = msg.lower()
    if "no such column" in m or "ambiguous column" in m:
        return "no_such_column"
    if "no such table" in m:
        return "no_such_table"
    if "syntax error" in m or "incomplete input" in m or "unrecognized token" in m:
        return "syntax"
    if "interrupted" in m:
        return "timeout"
    return "runtime"


def execute(db_path: str, sql: str, timeout_s: float = 5.0, max_rows: int = 10_000) -> ExecResult:
    bad = check_readonly_select(sql)
    if bad:
        return ExecResult(ok=False, error=bad, error_kind="forbidden" if bad == "forbidden keyword" else "syntax")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        cur = conn.execute(_strip_comments(sql).rstrip(";"))
        rows = cur.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        rows = rows[:max_rows]
        cols = tuple(d[0] for d in cur.description) if cur.description else ()
        return ExecResult(ok=True, rows=tuple(tuple(r) for r in rows), ncols=len(cols), truncated=truncated, columns=cols)
    except sqlite3.Error as e:
        return ExecResult(ok=False, error=str(e), error_kind=_classify(str(e)))
    except Exception as e:  # noqa: BLE001 - surface anything odd as a runtime failure
        return ExecResult(ok=False, error=repr(e), error_kind="runtime")
    finally:
        conn.close()


@lru_cache(maxsize=50_000)
def execute_gold(db_path: str, sql: str, timeout_s: float = 30.0) -> ExecResult:
    """Gold queries are executed once per (db, sql) and cached for the whole run."""
    return execute(db_path, sql, timeout_s=timeout_s, max_rows=100_000)


def _norm(v):
    # Treat 1 and 1.0 the same; round floats to dodge representation noise.
    if isinstance(v, float):
        return round(v, 6) if not v.is_integer() else int(v)
    return v


def results_match(pred: ExecResult, gold: ExecResult) -> bool:
    """BIRD-style execution match: compare result rows as sets (order-insensitive)."""
    if not (pred.ok and gold.ok) or pred.truncated:
        return False
    p = {tuple(_norm(v) for v in r) for r in pred.rows}
    g = {tuple(_norm(v) for v in r) for r in gold.rows}
    return p == g

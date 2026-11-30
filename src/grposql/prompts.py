"""Schema serialization and prompt construction. Train and eval must use the same prompt."""

from __future__ import annotations

import sqlite3
from functools import lru_cache

SYSTEM_PROMPT = (
    "You are an expert SQLite analyst. Given a database schema, optional external knowledge, "
    "and a question, write one SQLite query that answers the question. "
    "Think briefly if you need to, then give the final query in a single ```sql code block."
)


def _short(v, n: int = 40) -> str:
    s = repr(v)
    return s if len(s) <= n else s[: n - 3] + "..."


@lru_cache(maxsize=512)
def schema_text(db_path: str, sample_rows: int = 2) -> str:
    """CREATE TABLE statements plus a couple of example rows per table."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        parts = []
        for name, ddl in tables:
            parts.append(ddl.strip() + ";")
            if sample_rows:
                try:
                    rows = conn.execute(f'SELECT * FROM "{name}" LIMIT {sample_rows}').fetchall()
                except sqlite3.Error:
                    rows = []
                for r in rows:
                    parts.append(f"-- example row: ({', '.join(_short(v) for v in r)})")
            parts.append("")
        return "\n".join(parts).strip()
    finally:
        conn.close()


AGENT_SYSTEM_PROMPT = (
    "You are an expert SQLite analyst. Given a database schema, optional external knowledge, "
    "and a question, write one SQLite query that answers the question. "
    "You can call the run_sql tool up to 4 times to look at the data or test a query. "
    "Keep explanations short. Your last message must be the final query in a single ```sql code block."
)


def build_messages(db_path: str, question: str, evidence: str = "", agent: bool = False) -> list[dict]:
    user = f"Database schema:\n{schema_text(db_path)}\n\n"
    if evidence:
        user += f"External knowledge: {evidence}\n\n"
    user += f"Question: {question}"
    system = AGENT_SYSTEM_PROMPT if agent else SYSTEM_PROMPT
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]

"""Reward functions for GRPO on text-to-SQL.

Each function follows TRL's custom reward contract:
    fn(prompts, completions, **dataset_columns) -> list[float | None]
Keeping them separate (instead of one summed score) means TRL logs each
component on its own, which is what you want when checking for reward hacking.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from .sqlexec import ExecResult, execute, execute_gold, results_match

_SQL_BLOCK = re.compile(r"```sql\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)

TRAIN_TIMEOUT_S = 5.0
_pool = ThreadPoolExecutor(max_workers=16)  # sqlite3 releases the GIL while a query runs


def completion_text(completion) -> str:
    """The text the answer is read from.

    TRL passes plain strings for standard datasets and message lists for conversational
    ones. In agent mode the list holds every turn (assistant, tool, assistant, ...); the
    answer must be in the *last assistant* message, so SQL the model only ran through the
    tool earlier never counts as its answer.
    """
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        for msg in reversed(completion):
            if msg.get("role", "assistant") == "assistant":
                return msg.get("content") or ""
    return ""


def extract_sql(text: str) -> str | None:
    """Take the last ```sql block after dropping any <think> section. No block, no SQL."""
    text = _THINK.sub("", text)
    blocks = _SQL_BLOCK.findall(text)
    if not blocks:
        return None
    sql = blocks[-1].strip()
    return sql or None


@lru_cache(maxsize=20_000)
def _cached_execute(db_path: str, sql: str) -> ExecResult:
    # execution_reward and valid_sql_reward see the same completions; run each query once.
    return execute(db_path, sql, timeout_s=TRAIN_TIMEOUT_S)


def _score_one(text: str, db_path: str, gold_sql: str) -> tuple[ExecResult | None, bool]:
    sql = extract_sql(text)
    if sql is None:
        return None, False
    pred = _cached_execute(db_path, sql)
    gold = execute_gold(db_path, gold_sql)
    return pred, results_match(pred, gold)


def _batch(completions, db_path, gold_sql):
    texts = [completion_text(c) for c in completions]
    return list(_pool.map(_score_one, texts, db_path, gold_sql))


# ---- reward components -------------------------------------------------------


def execution_reward(prompts, completions, db_path, gold_sql, **kwargs) -> list[float]:
    """1.0 if the predicted query returns the same result set as gold, else 0.0. The main signal."""
    return [1.0 if match else 0.0 for _, match in _batch(completions, db_path, gold_sql)]


def valid_sql_reward(prompts, completions, db_path, gold_sql, **kwargs) -> list[float]:
    """Small shaping term: the query ran without error and returned at least one row.

    Requiring a non-empty result stops the model from farming this term with
    queries like `SELECT 1 WHERE 0`. Weighted low so it can't compete with correctness.
    """
    out = []
    for pred, _ in _batch(completions, db_path, gold_sql):
        out.append(1.0 if pred is not None and pred.ok and pred.rows else 0.0)
    return out


def format_reward(prompts, completions, **kwargs) -> list[float]:
    """Exactly one ```sql block, and not a wall of text around it."""
    out = []
    for c in completions:
        text = _THINK.sub("", completion_text(c))
        n = len(_SQL_BLOCK.findall(text))
        out.append(1.0 if n == 1 and len(text) < 4000 else 0.0)
    return out


REWARD_FUNCS = [execution_reward, valid_sql_reward, format_reward]
REWARD_WEIGHTS = [1.0, 0.1, 0.05]

"""Phase 2: a SQL tool environment for multi-turn GRPO (TRL `environment_factory`).

TRL creates one SQLEnv per rollout, calls `reset(**dataset_row)` before generation,
and exposes every public method other than `reset` as a tool. `run_sql` is the only
tool. The reward is unchanged from phase 1 and is computed by the reward functions on
the final ```sql block, so calling the tool earns nothing by itself.
"""

from __future__ import annotations

from .sqlexec import execute

MAX_CALLS = 4  # per question; matches max_tool_calling_iterations in training and the eval loop
MAX_ROWS_SHOWN = 20
MAX_ROWS_COUNTED = 1000
MAX_CHARS = 1500
TOOL_TIMEOUT_S = 5.0


def _cell(v) -> str:
    s = "NULL" if v is None else str(v)
    return s if len(s) <= 60 else s[:57] + "..."


def format_result(res) -> str:
    """Compact text table the model reads back. Errors come back as text so it can fix them."""
    if not res.ok:
        return f"Error: {res.error}"
    n = len(res.rows)
    total = f"{MAX_ROWS_COUNTED}+" if res.truncated else str(n)
    lines = [" | ".join(res.columns)]
    lines += [" | ".join(_cell(v) for v in row) for row in res.rows[:MAX_ROWS_SHOWN]]
    shown = min(n, MAX_ROWS_SHOWN)
    lines.append(f"({total} rows{'' if shown == n else f', showing first {shown}'})")
    text = "\n".join(lines)
    if len(text) > MAX_CHARS:
        text = text[: MAX_CHARS - 40].rsplit("\n", 1)[0] + f"\n... (output cut; {total} rows)"
    return text


def reminder(left: int) -> str:
    """Appended to every tool result. The untrained model kept exploring and never answered
    (72% no final query on a 50-question check), so each result says how much budget is left
    and how to finish. It's tool output, so it is masked from the loss like the rest."""
    if left <= 0:
        return "(No calls left. Reply now with the final query in a ```sql block.)"
    return f"({left} call{'s' if left != 1 else ''} left. When ready, reply with the final query in a ```sql block.)"


class SQLEnv:
    def reset(self, db_path: str = "", **kwargs) -> None:
        # Only the database path is kept. The gold query never enters the environment.
        self.db_path = db_path
        self.calls = 0
        return None

    def run_sql(self, query: str) -> str:
        """
        Run a read-only SQLite query on the question's database and see the result. Use it to inspect values or test a query before answering.

        Args:
            query: A single SQLite SELECT statement.

        Returns:
            The result as a text table (up to 20 rows plus the total row count), or the error message.
        """
        self.calls += 1
        if self.calls > MAX_CALLS:
            return f"Tool budget used up ({MAX_CALLS} calls). Give your final query in a ```sql block now."
        res = execute(self.db_path, query, timeout_s=TOOL_TIMEOUT_S, max_rows=MAX_ROWS_COUNTED)
        return format_result(res) + "\n" + reminder(MAX_CALLS - self.calls)

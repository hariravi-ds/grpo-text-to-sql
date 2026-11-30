"""Multi-turn eval loop for the run_sql agent.

Mirrors TRL's training loop: generate, run any tool calls, append the results, generate
again. At most MAX_CALLS rounds of tool execution; if the model still asks for a tool
after that, the calls aren't run and the turn is its last. The answer is read from the
last assistant message, as in training.

The model and the tool-call parser are passed in, so tests can run this on CPU with a
scripted fake model and the GPU eval can plug in vLLM + TRL's own `parse_response`.
"""

from __future__ import annotations

import re
from typing import Callable

from .env import MAX_CALLS, SQLEnv
from .reward import completion_text, extract_sql

# generate(batch of (conversation index, messages so far)) -> raw outputs (None = out of budget)
GenerateFn = Callable[[list[tuple[int, list[dict]]]], list]
ParseFn = Callable[[object], dict]


def _norm_sql(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().rstrip(";")).lower()


def run_agent(
    prompts: list[list[dict]],
    db_paths: list[str],
    generate: GenerateFn,
    parse: ParseFn,
    max_calls: int = MAX_CALLS,
) -> list[dict]:
    envs = [SQLEnv() for _ in prompts]
    for env, db in zip(envs, db_paths):
        env.reset(db_path=db)
    convs = [list(p) for p in prompts]
    first_tool_query: list[str | None] = [None] * len(prompts)
    hit_budget = [False] * len(prompts)
    active = list(range(len(prompts)))

    for round_num in range(max_calls + 1):
        if not active:
            break
        outs = generate([(i, convs[i]) for i in active])
        still_active = []
        for i, out in zip(active, outs):
            msg = parse(out) if out is not None else {"role": "assistant", "content": ""}
            convs[i].append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                continue
            if round_num == max_calls:  # out of rounds: same as training, calls are not run
                hit_budget[i] = True
                continue
            for call in calls:
                fn = call.get("function", {})
                name, args = fn.get("name"), fn.get("arguments") or {}
                if name == "run_sql" and isinstance(args, dict) and isinstance(args.get("query"), str):
                    if first_tool_query[i] is None:
                        first_tool_query[i] = args["query"]
                    result = envs[i].run_sql(args["query"])
                else:
                    result = f"Error: unknown tool or bad arguments: {name} {args}"
                convs[i].append({"role": "tool", "name": name or "unknown", "content": result})
            still_active.append(i)
        active = still_active

    results = []
    for i, p in enumerate(prompts):
        turns = convs[i][len(p):]
        final = completion_text(turns)
        final_sql = extract_sql(final)
        results.append(
            {
                "completion": final,
                "n_calls": envs[i].calls,
                "hit_budget": hit_budget[i],
                "changed_after_tool": (
                    first_tool_query[i] is not None
                    and final_sql is not None
                    and _norm_sql(final_sql) != _norm_sql(first_tool_query[i])
                ),
                "transcript": turns,
            }
        )
    return results

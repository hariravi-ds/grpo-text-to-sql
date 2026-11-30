"""Phase 2: run_sql environment, multi-turn eval loop, and tool-use metrics."""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))

from grposql.agent import run_agent  # noqa: E402
from grposql.env import MAX_CALLS, SQLEnv, format_result  # noqa: E402
from grposql.evaluate import metrics, score, write_report  # noqa: E402
from grposql.prompts import build_messages  # noqa: E402
from grposql.reward import execution_reward  # noqa: E402
from grposql.sqlexec import execute  # noqa: E402
from make_fixture import build  # noqa: E402


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    root = build(tmp_path_factory.mktemp("bird"))
    return str(root / "train_databases" / "school_a" / "school_a.sqlite")


# ---- environment ------------------------------------------------------------------


def test_tool_output_has_header_rows_and_count(db):
    env = SQLEnv()
    env.reset(db_path=db, gold_sql="SELECT 1", question="ignored")
    out = env.run_sql("SELECT name, year FROM students ORDER BY id")
    assert out.splitlines()[0] == "name | year"
    assert "Asha | 1" in out and "(5 rows)" in out
    assert out.endswith("(3 calls left. When ready, reply with the final query in a ```sql block.)")
    assert not hasattr(env, "gold_sql")  # the gold query never enters the environment


def test_tool_output_is_bounded(db):
    res = execute(db, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 5000) SELECT x, "
                      "'padding padding padding padding' FROM c", max_rows=1000)
    out = format_result(res)
    assert "1000+ rows" in out and len(out) <= 1500
    assert len([line for line in out.splitlines()[1:] if "padding" in line]) <= 20  # header excluded


def test_tool_errors_come_back_as_text_and_writes_are_blocked(db):
    env = SQLEnv()
    env.reset(db_path=db)
    assert env.run_sql("SELECT nm FROM students").startswith("Error: no such column")
    assert env.run_sql("DELETE FROM students").startswith("Error:")
    assert "5 rows" in env.run_sql("SELECT * FROM students")  # table untouched


def test_call_budget(db):
    env = SQLEnv()
    env.reset(db_path=db)
    outs = [env.run_sql("SELECT 1") for _ in range(MAX_CALLS)]
    assert all("budget" not in o for o in outs)
    assert outs[-2].endswith("(1 call left. When ready, reply with the final query in a ```sql block.)")
    assert outs[-1].endswith("(No calls left. Reply now with the final query in a ```sql block.)")
    assert "budget used up" in env.run_sql("SELECT 1")
    env.reset(db_path=db)  # TRL reuses instances across rollouts; reset must clear the count
    assert "budget" not in env.run_sql("SELECT 1")


def test_agent_prompt_mentions_tool(db):
    sys_msg = build_messages(db, "q", agent=True)[0]["content"]
    assert "run_sql" in sys_msg and "```sql" in sys_msg and "last message must be the final query" in sys_msg
    assert "run_sql" not in build_messages(db, "q")[0]["content"]  # phase 1 prompt unchanged


def test_answer_is_read_from_last_assistant_turn_only(db):
    gold = "SELECT COUNT(*) FROM students WHERE year = 2"
    ran_it_but_never_answered = [
        {"role": "assistant", "content": "```sql\n" + gold + "\n```", "tool_calls": [{"type": "function"}]},
        {"role": "tool", "name": "run_sql", "content": "COUNT(*)\n2\n(1 rows)"},
        {"role": "assistant", "content": "I think it's 2."},
    ]
    answered = ran_it_but_never_answered[:2] + [{"role": "assistant", "content": "```sql\n" + gold + "\n```"}]
    r = execution_reward(None, [ran_it_but_never_answered, answered], db_path=[db, db], gold_sql=[gold, gold])
    assert r == [0.0, 1.0]


# ---- multi-turn eval loop with a scripted model ----------------------------------------


def tool(q):
    return f'<tool_call>{{"name": "run_sql", "arguments": {{"query": {json.dumps(q)}}}}}</tool_call>'


def fake_parse(text):
    """Minimal stand-in for TRL's Qwen3 parser (the real one is tested below when TRL is installed)."""
    calls = [json.loads(m) for m in re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)]
    content = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"type": "function", "function": c} for c in calls]
    return msg


def scripted(scripts):
    """Each question gets a list of turns; the model says turn k on its k-th generation."""
    def generate(batch):
        out = []
        for i, conv in batch:
            k = sum(1 for m in conv if m["role"] == "assistant")
            seen = [m["content"] for m in conv if m["role"] == "tool"]
            text = scripts[i][min(k, len(scripts[i]) - 1)]
            out.append(text(seen) if callable(text) else text)
        return out
    return generate


def test_agent_loop_end_to_end(db, tmp_path):
    gold = "SELECT name FROM students WHERE year = 2"
    scripts = [
        # 0: looks at the data, fixes its query, answers right
        [tool("SELECT DISTINCT year FROM students"),
         lambda seen: "```sql\n" + gold + "\n```" if "2" in seen[-1] else "no"],
        # 1: answers straight away, right
        ["```sql\n" + gold + "\n```"],
        # 2: never stops calling the tool -> runs out of rounds, no answer
        [tool("SELECT 1")],
        # 3: calls a tool that doesn't exist, then answers wrong
        ['<tool_call>{"name": "drop_db", "arguments": {}}</tool_call>', "```sql\nSELECT 1\n```"],
    ]
    prompts = [build_messages(db, "q", agent=True) for _ in scripts]
    res = run_agent(prompts, [db] * 4, scripted(scripts), fake_parse)

    assert [r["n_calls"] for r in res] == [1, 0, MAX_CALLS + 0, 0]
    assert [r["hit_budget"] for r in res] == [False, False, True, False]
    assert res[0]["changed_after_tool"] is True
    assert "unknown tool" in res[3]["transcript"][1]["content"]
    # round count matches training: 4 rounds of tool execution, 5 generations at most
    assert sum(1 for m in res[2]["transcript"] if m["role"] == "assistant") == MAX_CALLS + 1

    examples = [{"question_id": i, "db_id": "a", "db_path": db, "question": "q", "gold_sql": gold,
                 "difficulty": "simple"} for i in range(4)]
    completions = {i: r.pop("completion") for i, r in enumerate(res)}
    rows = score(examples, completions, extras=dict(enumerate(res)))
    assert [r["correct"] for r in rows] == [True, True, False, False]
    assert rows[2]["category"] == "no_sql"

    m = metrics(rows)
    t = m["tool"]
    assert t["share_using_tool"] == 0.5 and t["share_hit_budget"] == 0.25
    assert t["acc_by_calls"]["0"] == {"n": 2, "acc": 0.5} and t["acc_by_calls"]["1"]["acc"] == 1.0
    write_report(rows, m, tmp_path, "agent")
    assert "## Tool use" in (tmp_path / "report.md").read_text()
    json.loads((tmp_path / "predictions.jsonl").read_text().splitlines()[0])  # transcripts serialize


def test_phase1_metrics_have_no_tool_section(db):
    ex = [{"question_id": 0, "db_id": "a", "db_path": db, "question": "q", "gold_sql": "SELECT 1"}]
    assert "tool" not in metrics(score(ex, {0: "```sql\nSELECT 1\n```"}))


# ---- the real parser, on Qwen3's real chat template -------------------------------------


def test_trl_qwen3_parser_round_trip(db, tmp_path):
    pytest.importorskip("trl")
    pytest.importorskip("tokenizers")
    import subprocess

    from transformers import AutoTokenizer
    from trl.chat_template_utils import add_response_schema, parse_response

    model_dir = tmp_path / "tiny"
    subprocess.run([sys.executable, ROOT / "tests/smoke/make_tiny_model.py", model_dir], check=True,
                   capture_output=True)
    tok = add_response_schema(AutoTokenizer.from_pretrained(model_dir))
    tools = [SQLEnv().run_sql]

    def generate(batch):  # "model" output as token ids, exactly what vLLM would hand back
        out = []
        for i, conv in batch:
            k = sum(1 for m in conv if m["role"] == "assistant")
            text = [tool("SELECT name FROM students WHERE year = 2"),
                    "```sql\nSELECT name FROM students WHERE year = 2\n```"][k] + "<|im_end|>"
            prefix = tok(tok.apply_chat_template(conv, tools=tools, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False), add_special_tokens=False)["input_ids"]
            out.append((tok(text, add_special_tokens=False)["input_ids"], prefix))
        return out

    res = run_agent([build_messages(db, "q", agent=True)], [db], generate,
                    lambda o: parse_response(tok, o[0], prefix=o[1], tools=tools))
    assert res[0]["n_calls"] == 1
    assert "Ben" in res[0]["transcript"][1]["content"]  # tool result fed back
    assert res[0]["completion"].strip().startswith("```sql")

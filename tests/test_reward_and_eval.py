import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))

from grposql.data import check_gold, load_bird  # noqa: E402
from grposql.evaluate import categorize, metrics, score  # noqa: E402
from grposql.prompts import build_messages  # noqa: E402
from grposql.reward import execution_reward, extract_sql, format_reward, valid_sql_reward  # noqa: E402
from grposql.sqlexec import check_readonly_select, execute, results_match  # noqa: E402
from make_fixture import build  # noqa: E402


@pytest.fixture(scope="session")
def bird(tmp_path_factory):
    return build(tmp_path_factory.mktemp("bird"))


@pytest.fixture(scope="session")
def db(bird):
    return str(bird / "train_databases" / "school_a" / "school_a.sqlite")


def msg(text):  # conversational completion, as TRL passes it
    return [{"role": "assistant", "content": text}]


# ---- extraction & safety ------------------------------------------------------


def test_extract_takes_last_block_and_ignores_think():
    text = "<think>```sql\nSELECT 0\n```</think>draft:\n```sql\nSELECT 1\n```\nfinal:\n```sql\nSELECT 2;\n```"
    assert extract_sql(text) == "SELECT 2;"
    assert extract_sql("SELECT 1") is None  # no block, no credit
    assert extract_sql("```sql\n\n```") is None


@pytest.mark.parametrize(
    "sql,ok",
    [
        ("SELECT * FROM students", True),
        ("WITH x AS (SELECT 1) SELECT * FROM x", True),
        ("SELECT name FROM students WHERE name = 'drop table'", True),
        ("DROP TABLE students", False),
        ("SELECT 1; DELETE FROM students", False),
        ("PRAGMA table_info(students)", False),
        ("SELECT 1 -- ; DROP TABLE x", True),
    ],
)
def test_readonly_guard(sql, ok):
    assert (check_readonly_select(sql) is None) == ok


def test_timeout_kills_runaway_query(db):
    r = execute(db, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT max(x) FROM c", timeout_s=0.5)
    assert not r.ok and r.error_kind == "timeout"


def test_result_match_is_order_insensitive_and_float_tolerant(db):
    a = execute(db, "SELECT name FROM students ORDER BY name")
    b = execute(db, "SELECT name FROM students ORDER BY name DESC")
    assert results_match(a, b)
    assert results_match(execute(db, "SELECT 2"), execute(db, "SELECT 2.0"))
    assert not results_match(execute(db, "SELECT 1"), execute(db, "SELECT 2"))


# ---- rewards ------------------------------------------------------------------


def test_rewards_on_a_group(db):
    gold = "SELECT COUNT(*) FROM students WHERE year = 2"
    comps = [
        msg("```sql\nSELECT COUNT(id) FROM students WHERE year = 2\n```"),  # correct, different SQL
        msg("```sql\nSELECT COUNT(*) FROM students\n```"),  # runs, wrong
        msg("```sql\nSELECT COUNT(*) FROM studnts\n```"),  # error
        msg("the answer is 2"),  # no sql
        msg("```sql\nSELECT 1 WHERE 0\n```"),  # empty result: must not farm valid_sql
    ]
    n = len(comps)
    kw = dict(prompts=[None] * n, completions=comps, db_path=[db] * n, gold_sql=[gold] * n)
    assert execution_reward(**kw) == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert valid_sql_reward(**kw) == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert format_reward(prompts=[None] * n, completions=comps) == [1.0, 1.0, 1.0, 0.0, 1.0]


def test_plain_string_completions_also_work(db):
    gold = "SELECT title FROM courses WHERE dept = 'CS'"
    r = execution_reward([None], ["```sql\nSELECT title FROM courses WHERE dept='CS'\n```"], db_path=[db], gold_sql=[gold])
    assert r == [1.0]


# ---- data prep ----------------------------------------------------------------


def test_check_gold_drops_errors_and_empty_for_train(bird):
    train, stats = check_gold(load_bird(bird, "train"), drop_empty=True)
    assert stats == {"total": 6, "gold_error": 1, "gold_empty": 1, "kept": 4}
    dev, dstats = check_gold(load_bird(bird, "dev"), drop_empty=False)
    assert dstats["kept"] == 5 and sum(e["gold_empty"] for e in dev) == 1


def test_prompt_contains_schema_evidence_and_question(db):
    m = build_messages(db, "How many?", "CS refers to dept = 'CS'")
    user = m[1]["content"]
    assert "CREATE TABLE students" in user and "example row" in user
    assert "External knowledge: CS refers" in user and user.endswith("Question: How many?")


# ---- eval categories ------------------------------------------------------------


@pytest.mark.parametrize(
    "pred,cat",
    [
        ("```sql\nSELECT name FROM students WHERE year = 2\n```", "correct"),
        ("no sql here", "no_sql"),
        ("```sql\nSELEC name FROM students\n```", "syntax"),
        ("```sql\nSELECT nm FROM students\n```", "no_such_column"),
        ("```sql\nSELECT name FROM pupils\n```", "no_such_table"),
        ("```sql\nSELECT name, gpa FROM students WHERE year = 2\n```", "wrong_ncols"),
        ("```sql\nSELECT name FROM students WHERE year = 7\n```", "empty_result"),
        ("```sql\nSELECT name FROM students\n```", "too_many_rows"),
        ("```sql\nSELECT name FROM students WHERE id = 2\n```", "too_few_rows"),
        ("```sql\nSELECT name FROM students WHERE year = 3 OR id = 1\n```", "wrong_values"),
        ("```sql\nDELETE FROM students\n```", "syntax"),
    ],
)
def test_categorize(db, pred, cat):
    assert categorize(pred, db, "SELECT name FROM students WHERE year = 2")["category"] == cat


# ---- end to end through the CLIs ------------------------------------------------


def test_cli_pipeline(bird, tmp_path):
    py = sys.executable
    data = tmp_path / "data"
    subprocess.run([py, ROOT / "scripts/prepare_bird.py", "--bird-root", bird, "--out-dir", data], check=True)
    dev = [json.loads(line) for line in open(data / "dev.jsonl")]

    def write_preds(path, good_ids):
        with open(path, "w") as f:
            for ex in dev:
                sql = ex["gold_sql"] if ex["question_id"] in good_ids else "SELECT 1"
                f.write(json.dumps({"question_id": ex["question_id"], "completion": f"```sql\n{sql}\n```"}) + "\n")

    write_preds(tmp_path / "base.jsonl", {0})
    write_preds(tmp_path / "grpo.jsonl", {0, 1, 2, 3})
    res = tmp_path / "results"
    for name in ("base", "grpo"):
        subprocess.run(
            [py, ROOT / "scripts/evaluate.py", "--data", data / "dev.jsonl", "--backend", "preds",
             "--preds", tmp_path / f"{name}.jsonl", "--name", name, "--out-dir", res],
            check=True,
        )
    m = json.loads((res / "grpo" / "metrics.json").read_text())
    assert m["exec_accuracy"] == pytest.approx(4 / 5)
    out = subprocess.run(
        [py, ROOT / "scripts/compare.py", res / "base", res / "grpo"], check=True, capture_output=True, text=True
    ).stdout
    assert "| grpo | +60.0%" in out and "| 3 | 0 |" in out


def test_metrics_split_empty_gold(db):
    exs = [
        {"question_id": 0, "db_id": "a", "db_path": db, "question": "q", "gold_sql": "SELECT 1", "gold_empty": False},
        {"question_id": 1, "db_id": "a", "db_path": db, "question": "q", "gold_sql": "SELECT 1 WHERE 0", "gold_empty": True},
    ]
    rows = score(exs, {0: "```sql\nSELECT 1\n```", 1: "```sql\nSELECT 2 WHERE 0\n```"})
    m = metrics(rows)
    assert m["exec_accuracy"] == 1.0 and m["exec_accuracy_nonempty_gold"] == 1.0

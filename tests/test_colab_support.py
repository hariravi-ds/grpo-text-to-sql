"""Data fetch/bundle portability and resume safety (the Colab-specific pieces)."""

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))
sys.path.insert(0, str(ROOT / "scripts"))

from grposql.data import read_jsonl  # noqa: E402
from make_fixture import build  # noqa: E402
from train_grpo import check_resume  # noqa: E402

PY = sys.executable


def run(*args):
    subprocess.run([PY, *map(str, args)], check=True, capture_output=True, text=True)


def make_bird_like_zips(tmp: Path) -> Path:
    """Mimic the official release: outer zip -> <split>.json + nested <split>_databases.zip, plus __MACOSX junk."""
    src = build(tmp / "src")
    zips = tmp / "zips"
    zips.mkdir()
    for split, folder in [("train", "train"), ("dev", "dev_20240627")]:
        inner = tmp / f"{split}_databases.zip"
        with zipfile.ZipFile(inner, "w") as z:
            for f in (src / f"{split}_databases").rglob("*"):
                if f.is_file():
                    z.write(f, f"{split}_databases/{f.relative_to(src / f'{split}_databases')}")
        with zipfile.ZipFile(zips / f"{split}.zip", "w") as z:
            z.write(src / f"{split}.json", f"{folder}/{split}.json")
            z.write(inner, f"{folder}/{split}_databases.zip")
            z.writestr(f"__MACOSX/{folder}/._{split}.json", "junk")
    return zips


def test_fetch_normalizes_nested_release(tmp_path):
    zips = make_bird_like_zips(tmp_path)
    out = tmp_path / "bird"
    run(ROOT / "scripts/fetch_bird.py", "--out", out, "--from-zips", zips)
    assert (out / "train.json").exists() and (out / "dev.json").exists()
    assert (out / "train_databases/school_a/school_a.sqlite").exists()
    assert (out / "dev_databases/school_b/school_b.sqlite").exists()
    assert not list(out.glob("_work_*"))  # scratch cleaned up
    assert (zips / "train.zip").exists()  # user's own zips are left alone


def test_bundle_is_portable_and_byte_stable(tmp_path):
    bird = build(tmp_path / "bird")
    run(ROOT / "scripts/prepare_bird.py", "--bird-root", bird, "--out-dir", tmp_path / "data")
    b1 = tmp_path / "bundle"
    run(ROOT / "scripts/make_bundle.py", "--data-dir", tmp_path / "data", "--out", b1, "--max-train-questions", 2)

    raw = [json.loads(line) for line in open(b1 / "train.jsonl")]
    assert all(not Path(r["db_path"]).is_absolute() for r in raw)
    stats = json.loads((b1 / "bundle_stats.json").read_text())
    assert stats["train_questions"] == 4  # whole DB taken even though budget was 2
    assert stats["dev_questions"] == 5

    # Move the bundle somewhere else (like Drive -> /content); paths still resolve, bytes unchanged.
    b2 = tmp_path / "elsewhere" / "bundle"
    shutil.copytree(b1, b2)
    shutil.rmtree(b1)
    rows = read_jsonl(b2 / "train.jsonl")
    assert all(Path(r["db_path"]).exists() for r in rows)
    assert (b2 / "train.jsonl").read_bytes() == "".join(json.dumps(r) + "\n" for r in raw).encode()

    # And the eval CLI runs straight off the moved bundle.
    preds = tmp_path / "p.jsonl"
    preds.write_text("".join(json.dumps({"question_id": r["question_id"], "completion": f"```sql\n{r['gold_sql']}\n```"}) + "\n"
                             for r in read_jsonl(b2 / "dev.jsonl")))
    run(ROOT / "scripts/evaluate.py", "--data", b2 / "dev.jsonl", "--backend", "preds", "--preds", preds,
        "--name", "x", "--out-dir", tmp_path / "res")
    assert json.loads((tmp_path / "res/x/metrics.json").read_text())["exec_accuracy"] == 1.0


def _args(**kw):
    base = dict(model="m", train_sha256="abc", limit=None, max_steps=500, epochs=1.0, lr=2e-5, lora_r=32,
                num_generations=8, batch_size=8, grad_accum=4, max_prompt_tokens=4096, max_completion_length=512,
                seed=42, enable_thinking=False, resume=False, agent=False)
    return argparse.Namespace(**{**base, **kw})


def test_resume_guards(tmp_path):
    run_dir = tmp_path / "run"
    no_ckpt = lambda d: None  # noqa: E731
    assert check_resume(_args(), run_dir, no_ckpt) is None  # fresh run writes train_args.json
    assert (run_dir / "train_args.json").exists()

    ckpt = lambda d: str(run_dir / "checkpoint-50")  # noqa: E731
    with pytest.raises(SystemExit, match="Pass --resume"):
        check_resume(_args(), run_dir, ckpt)  # never silently overwrite a run
    with pytest.raises(SystemExit, match="batch_size"):
        check_resume(_args(resume=True, batch_size=4), run_dir, ckpt)  # e.g. got an L4 this session
    assert check_resume(_args(resume=True), run_dir, ckpt).endswith("checkpoint-50")

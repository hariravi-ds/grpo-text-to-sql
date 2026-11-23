"""Download BIRD and flatten it into the layout prepare_bird.py expects.

  python scripts/fetch_bird.py --out data/bird            # train + dev
  python scripts/fetch_bird.py --out data/bird --from-zips ~/Downloads   # already downloaded

The official zips nest a second zip of databases (and add __MACOSX junk). This
extracts everything, deletes each zip as soon as it's unpacked to keep peak disk
down, and ends with:
  <out>/train.json  <out>/train_databases/<db_id>/<db_id>.sqlite
  <out>/dev.json    <out>/dev_databases/<db_id>/<db_id>.sqlite
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URLS = {
    "train": "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip",
    "dev": "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip",
}


def download(url: str, dst: Path) -> None:
    print(f"downloading {url}", flush=True)

    def hook(blocks, bs, total):
        if total > 0 and blocks % 2000 == 0:
            print(f"  {blocks * bs / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)

    urllib.request.urlretrieve(url, dst, reporthook=hook)


def extract_all(zip_path: Path, into: Path, keep_zip: bool) -> None:
    """Unzip, then unzip any zips that came out of it. Skips macOS resource forks."""
    pending = [zip_path]
    while pending:
        z = pending.pop()
        print(f"extracting {z.name}", flush=True)
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():
                if m.filename.startswith("__MACOSX") or "/._" in m.filename:
                    continue
                zf.extract(m, into)
                if m.filename.lower().endswith(".zip"):
                    pending.append(into / m.filename)
        if z != zip_path or not keep_zip:
            z.unlink()


def normalize(split: str, work: Path, out: Path) -> None:
    jsons = [p for p in work.rglob(f"{split}.json") if "__MACOSX" not in p.parts]
    if not jsons:
        raise SystemExit(f"no {split}.json found under {work}")
    shutil.move(str(jsons[0]), out / f"{split}.json")

    # The databases folder is whichever dir named <split>_databases actually holds .sqlite files.
    cands = [d for d in work.rglob(f"{split}_databases") if d.is_dir() and any(d.glob("*/*.sqlite"))]
    if not cands:
        raise SystemExit(f"no {split}_databases/<db>/<db>.sqlite found under {work}")
    dst = out / f"{split}_databases"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(str(cands[0]), dst)
    n = len(list(dst.glob("*/*.sqlite")))
    print(f"{split}: {n} databases -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--from-zips", help="Folder that already has train.zip / dev.zip")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        work = out / f"_work_{split}"
        work.mkdir(exist_ok=True)
        if args.from_zips:
            z, keep = Path(args.from_zips) / f"{split}.zip", True
        else:
            z, keep = work / f"{split}.zip", False
            download(URLS[split], z)
        extract_all(z, work, keep_zip=keep)
        normalize(split, work, out)
        shutil.rmtree(work)
    print(f"done. disk used: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e9:.1f} GB")


if __name__ == "__main__":
    sys.exit(main())

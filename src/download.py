"""Fetch the AHEPA EEG dataset (OpenNeuro ds004504 v1.0.9) with no credential gate.

Why this file exists
--------------------
The dataset's GitHub mirror (OpenNeuroDatasets/ds004504) is a git-annex /
DataLad superdataset: the repo is ~316 KB and every subject file is a ~100 byte
symlink into the annex. A "plain file fetch" from raw.githubusercontent.com
therefore succeeds with HTTP 200 and hands you a text pointer, not EEG data.
The retrievable route is OpenNeuro's snapshot file endpoint, used below:

    https://openneuro.org/crn/datasets/ds004504/snapshots/1.0.9/files/sub-001:eeg:sub-001_task-eyesclosed_eeg.set

Each subject is a single `.set` (data stored inline; there is no .fdt sidecar, which
404s). Measured at 88/88: mean 32.2 MB, range 12.3-51.7 MB, ~2.83 GB total.

Usage
    python src/download.py --subjects 1 2 3        # smoke test
    python src/download.py --all                   # full dataset
    python src/download.py --all --workers 6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATASET = "ds004504"
VERSION = "1.0.9"
BASE = f"https://openneuro.org/crn/datasets/{DATASET}/snapshots/{VERSION}/files"
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MIN_PLAUSIBLE_BYTES = 1_000_000  # a git-annex pointer is ~130 bytes


def sub_id(n: int) -> str:
    return f"sub-{n:03d}"


def url_for(sub: str, suffix: str) -> str:
    return f"{BASE}/{sub}:eeg:{sub}_task-eyesclosed_eeg.{suffix}"


def fetch(url: str, dest: Path, retries: int = 3) -> int:
    """Download url -> dest. Returns bytes written. Resumable-ish: temp then rename."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as fh:
                expected = int(r.headers.get("Content-Length") or 0)
                written = 0
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
                    written += len(chunk)
            if expected and written != expected:
                raise IOError(f"short read {written}/{expected}")
            tmp.replace(dest)
            return written
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            if attempt == retries:
                tmp.unlink(missing_ok=True)
                raise
            print(f"  retry {attempt}/{retries - 1} for {dest.name}: {exc}", file=sys.stderr)
            time.sleep(2 * attempt)
    return 0


def download_subject(n: int) -> tuple[str, int]:
    sub = sub_id(n)
    dest = RAW / sub / f"{sub}_task-eyesclosed_eeg.set"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > MIN_PLAUSIBLE_BYTES:
        return sub, dest.stat().st_size
    return sub, fetch(url_for(sub, "set"), dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true", help="download all 88 subjects")
    g.add_argument("--subjects", nargs="+", type=int, help="explicit subject numbers, e.g. 1 2 3")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    nums = list(range(1, 89)) if args.all else args.subjects
    RAW.mkdir(parents=True, exist_ok=True)

    # participants.tsv: the label table (Group in {A, F, C}, plus Age, Gender, MMSE).
    pt = RAW / "participants.tsv"
    if not pt.exists():
        fetch(f"https://raw.githubusercontent.com/OpenNeuroDatasets/{DATASET}/main/participants.tsv", pt)

    t0 = time.time()
    total = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_subject, n): n for n in nums}
        for done, fut in enumerate(as_completed(futures), 1):
            sub, nbytes = fut.result()
            total += nbytes
            print(f"[{done}/{len(nums)}] {sub} {nbytes / 1e6:.1f} MB  (running {total / 1e9:.2f} GB)")

    bad = [p for p in RAW.glob("sub-*/**/*.set") if p.stat().st_size < MIN_PLAUSIBLE_BYTES]
    if bad:
        print(f"ERROR: {len(bad)} files look like annex pointers: {[p.name for p in bad]}", file=sys.stderr)
        return 1
    print(f"ok: {len(nums)} subjects, {total / 1e9:.2f} GB in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

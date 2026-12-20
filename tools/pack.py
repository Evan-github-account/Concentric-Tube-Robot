"""Pack the project into a zip next to the project folder (run by pack.bat in the
project folder).

Output: <parent folder>/CTR_YYYYMMDD_HHMM.zip (a new file each time, never overwritten).
Left out: the virtual environment, Python / numba caches, logs and zip files.
Edit EXCLUDE_DIRS / EXCLUDE_EXT / EXCLUDE_FILES below to change what is packed.
"""
from __future__ import annotations

import os
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder
NAME = os.path.basename(ROOT)

EXCLUDE_DIRS = {".venv", "venv", "__pycache__", ".git", ".idea", ".vscode", ".pytest_cache"}
EXCLUDE_EXT = (".pyc", ".pyo", ".nbi", ".nbc", ".log", ".zip", ".tmp")
EXCLUDE_FILES: set[str] = set()   # relative paths, e.g. "data/examples/ctr_samples.csv"


def collect():
    for root, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDE_DIRS)
        for f in sorted(files):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
            if f.lower().endswith(EXCLUDE_EXT) or rel in EXCLUDE_FILES:
                continue
            yield p, rel


def main() -> int:
    out_dir = os.path.dirname(ROOT)
    stamp = time.strftime("%Y%m%d_%H%M")
    out = os.path.join(out_dir, f"{NAME}_{stamp}.zip")
    k = 1
    while os.path.exists(out):                      # never overwrite an earlier pack
        k += 1
        out = os.path.join(out_dir, f"{NAME}_{stamp}_{k}.zip")

    files = list(collect())
    total = sum(os.path.getsize(p) for p, _ in files)
    print(f"Packing {len(files)} files ({total / 1e6:.1f} MB) from {ROOT}")
    tmp = out + ".part"
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for i, (p, rel) in enumerate(files, 1):
                z.write(p, f"{NAME}/{rel}")
                if i % 10 == 0 or i == len(files):
                    print(f"\r  {i}/{len(files)}", end="", flush=True)
        print()
        with zipfile.ZipFile(tmp) as z:
            bad = z.testzip()
        if bad is not None:
            raise RuntimeError(f"zip check failed at {bad}")
        os.replace(tmp, out)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        print(f"[error] {e}")
        return 1
    print(f"Done: {out}  ({os.path.getsize(out) / 1e6:.1f} MB, checked OK)")
    print("Not included: .venv (run.bat recreates it), caches, logs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run notebook sources in smoke mode (SMOKE=1): the main repository's smoke split files, a few real
frames, one epoch, CPU. Adapted from the main repository's tools/run_smoke.py.

Each source runs in its own process from the repository root, with this Python (02 needs Ultralytics
installed in it). The run fails on the first source that exits with an error.

Usage: python tools/run_smoke.py [name ...]   (names such as 01_prepare; all by default)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(names):
    sources = sorted((ROOT / "notebooks" / "src").glob("*.py"))
    if names:
        sources = [s for s in sources if s.stem in names]
    env = dict(os.environ, SMOKE="1", PYTHONPATH=str(ROOT), MPLBACKEND="Agg")
    for src in sources:
        start = time.time()
        print(f"--- {src.stem} (smoke)", flush=True)
        done = subprocess.run([sys.executable, str(src)], cwd=ROOT, env=env)
        if done.returncode != 0:
            print(f"FAILED: {src.stem} (exit {done.returncode})")
            return done.returncode
        print(f"ok: {src.stem} in {time.time() - start:.0f} s", flush=True)
    print(f"all {len(sources)} smoke runs passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

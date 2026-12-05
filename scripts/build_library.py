"""Build the kDB from the library: ingest every paper of library.yaml except the ones marked ingest_last,
in arXiv order (oldest first, so a contested row's claim is always the older paper), and commit the
kDB after each paper. A paper that already has its row in papers is skipped, so the build can be
stopped and started again.

    uv run python scripts/build_library.py            # the 30 papers of Submission 1
    uv run python scripts/build_library.py 2406.09246 # only these papers
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def ingested(arxiv: str) -> bool:
    from kdbagent.lake import find_config, open_context

    ctx = open_context(find_config(ROOT), ROOT / "kdb")
    try:
        return ctx.lake.con.execute("SELECT count(*) FROM papers WHERE arxiv_id = ?", [arxiv]).fetchone()[0] > 0
    finally:
        ctx.lake.close()


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout


def main(argv: list[str]) -> int:
    lib = yaml.safe_load((ROOT / "library.yaml").read_text(encoding="utf-8"))
    last = set(lib.get("ingest_last") or [])
    papers = sorted(argv) if argv else sorted(a for a in lib["papers"] if a not in last)
    t0 = time.time()
    for n, arxiv in enumerate(papers, 1):
        title = lib["papers"].get(arxiv, {}).get("title", arxiv)
        if ingested(arxiv):
            print(f"[{n}/{len(papers)}] {arxiv} already ingested; skipped", flush=True)
            continue
        print(f"[{n}/{len(papers)}] {arxiv} {title}", flush=True)
        t = time.time()
        code = subprocess.run([sys.executable, "-m", "kdbagent.cli", "ingest", f"kdb/papers/{arxiv}.pdf"],
                              cwd=ROOT).returncode
        print(f"[{n}/{len(papers)}] {arxiv} done in {time.time() - t:.0f}s (exit {code}); "
              f"{(time.time() - t0) / 60:.0f} min so far", flush=True)
        git("add", "kdb")
        if git("diff", "--cached", "--name-only").strip():
            git("commit", "-q", "-m", f"Ingest {arxiv}: {title}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

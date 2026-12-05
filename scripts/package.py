"""Pack one submission into a zip: the repository at a git tag and the lake export made at that tag.

    uv run python scripts/package.py submission-1 "<export folder>/simran-<snapshot>" ../simran-submission-1.zip

The zip holds `repo/` (git archive of the tag: code, kDB pages, ontology, papers, annotated PDFs,
history, reports) and `lake-export/simran-<snapshot>/` (the folder `kdb export` wrote, byte for byte,
with its manifest.json). Before packing, every file of the export is checked against the sha256 in its
manifest, the way okf-restore checks it.
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(tag: str, export: str, out: str) -> int:
    export_dir = Path(export).resolve()
    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    hashes = manifest["files"]  # relative path -> sha256, as kdb export writes it
    bad = [p for p, d in hashes.items() if not (export_dir / p).is_file() or sha256(export_dir / p) != d]
    if not hashes or bad:
        print(f"export check failed: {len(hashes)} hashes in the manifest, {len(bad)} missing or changed: {bad[:5]}")
        return 1
    print(f"export {export_dir.name}: {len(hashes)} files match manifest.json")

    archive = subprocess.run(["git", "archive", "--format=zip", f"refs/tags/{tag}"], cwd=ROOT,
                             capture_output=True, check=True).stdout
    commit = subprocess.run(["git", "rev-list", "-n", "1", f"refs/tags/{tag}"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    out_path = Path(out).resolve()
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        with zipfile.ZipFile(io.BytesIO(archive)) as src:
            for info in src.infolist():
                if not info.is_dir():
                    z.writestr(f"repo/{info.filename}", src.read(info))
        for p in sorted(export_dir.rglob("*")):
            if p.is_file():
                z.write(p, f"lake-export/{export_dir.name}/{p.relative_to(export_dir).as_posix()}")
        e = export_dir.name
        z.writestr("SUBMISSION.txt",
                   f"Team simran, {tag}\nrepository commit: {commit}\nlake export: lake-export/{e} "
                   f"(snapshot {manifest['snapshot']}, {len(hashes)} files, the sha256 of each in manifest.json)\n\n"
                   "Restore and check, from the folder this zip was unpacked into:\n"
                   "  cd repo && uv sync && cd ..\n"
                   f"  uv run --project repo okf-restore lake-export/{e} restored\n"
                   "  uv run --project repo okf-validate repo/kdb --lake-config restored/kdb.toml\n"
                   "  uv run --project repo okf-ground  repo/kdb --lake-config restored/kdb.toml\n\n"
                   "To ask questions with it, see repo/SUBMISSION.md (restore into repo/lake-restored and point\n"
                   "the [lake] table of repo/kdb.toml at it).\n")
    print(f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB), repo at {commit[:10]}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(*sys.argv[1:]))

"""`kdb export`: kdb_tools.export.export with the catalog copied after the lake is closed.

On Windows DuckDB holds the catalog file with an exclusive lock while the lake is open, so
kdb_tools.export.export, which reads the catalog before it closes the lake, fails with "Permission
denied". This runs the same steps with kdb_tools' own helpers, in the same order, except that the
catalog is read once the lake is checkpointed and closed. The folder it writes is the same:
<team>-<snapshot>/ with catalog/, data/, media/ and manifest.json, which okf-restore checks.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def export(cfg, bundle: Path, out: Path) -> Path:
    from kdb_tools import export as X

    lake = X.Lake.open(cfg)
    try:
        snapshot = lake.snapshot()
        dest = Path(out) / f"{cfg.team}-{snapshot}"
        if dest.exists() and any(dest.iterdir()):
            raise X.ExportError(f"{dest} is not empty; export into a fresh folder")
        files: dict[str, bytes] = {}
        prefix = cfg.data_path.rstrip("/") + "/"
        for path in X.data_files(lake, snapshot):
            if not path.startswith(prefix):
                raise X.ExportError(f"data file {path} is outside the data path {cfg.data_path}")
            try:
                files["data/" + path[len(prefix):]] = X._read(cfg, path)
            except OSError as e:
                raise X.ExportError(f"cannot read data file {path}: {e}")
        store = X.store_for(cfg)
        for sha, key in lake.con.execute(
                f"SELECT sha256, object_key FROM kdb.media AT (VERSION => {int(snapshot)})").fetchall():
            data = store.get(key)
            if X._sha(data) != sha:
                raise X.ExportError(f"media object {key} does not match its sha256 {sha}")
            files["media/" + key.removeprefix("media/")] = data
        lake.con.execute("CHECKPOINT __ducklake_metadata_lake")  # fold the write-ahead log into the file we copy
    finally:
        lake.close()
    files["catalog/" + Path(cfg.catalog).name] = Path(cfg.catalog).read_bytes()  # now that the lock is released
    dest.mkdir(parents=True, exist_ok=True)
    for rel, data in files.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    manifest = {"team": cfg.team, "snapshot": snapshot, "iri_base": cfg.iri_base,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "files": {rel: X._sha(data) for rel, data in sorted(files.items())}}
    (dest / X.MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return dest

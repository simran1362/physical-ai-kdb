"""Draft the findings report of an incremental ingest from the lake and git, never from memory.

    uv run python scripts/findings.py <snapshot before> <snapshot after> <git rev before> <git rev after> > out/findings-draft.md

It lists every row inserted, updated or deleted between the two lake snapshots (with the changed
columns and the actions that made each change), every media file registered, every page and file of
the kDB that changed between the two commits, and every contested row the ingest wrote, with both
sources (paper, page and value). The draft is the raw material of reports/findings.md.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TABLES = ["papers", "models", "datasets", "trained_on", "results", "contested", "analyses", "computations"]
SKIP = {"evidence"}


def rows_at(con, table: str, snap: int) -> dict[str, dict]:
    try:
        cur = con.execute(f'SELECT * FROM "{table}" AT (VERSION => {int(snap)})')
    except Exception:  # the table did not exist yet
        return {}
    names = [d[0] for d in cur.description]
    return {r[names.index("iri")]: dict(zip(names, r)) for r in cur.fetchall()}


def short(iri: str) -> str:
    return re.sub(r"^https://data\.aegean\.ai/vla/[^/]+/", "", str(iri))


def label(iri) -> str:
    if not isinstance(iri, str):
        return str(iri)
    return iri.rsplit("/", 1)[-1] if iri.startswith("https://kdb.aegean.ai/") else short(iri)


def ev_where(con, ev) -> str:
    ev = json.loads(ev) if isinstance(ev, str) else (ev or [])
    out = []
    for e in ev[:1]:
        name = con.execute("SELECT name FROM kdb.media WHERE sha256 = ? LIMIT 1", [e.get("sha256")]).fetchone()
        what = f'value {e["value"]}' if e.get("value") is not None else f'"{str(e.get("quote"))[:90]}"'
        out.append(f"{Path(name[0]).stem if name else '?'} p.{e.get('page')} {what}")
    return "; ".join(out)


def main(a: int, b: int, rev_a: str, rev_b: str) -> None:
    from kdb_tools.lake import Lake, load_config

    lake = Lake.open(load_config(ROOT / "kdb.toml"))
    con = lake.con
    print(f"# Findings draft: lake snapshots {a} → {b}, kDB {rev_a[:10]} → {rev_b[:10]}\n")
    acts = con.execute('SELECT action_id, action_type, "at", row_edits FROM kdb.action_log ORDER BY "at"').fetchall()
    by_row: dict[tuple[str, str], list[str]] = {}
    snap_time = {s: con.execute("SELECT snapshot_time FROM ducklake_snapshots('lake') WHERE snapshot_id = ?", [s]).fetchone()[0]
                 for s in (a, b)}
    for aid, kind, at, edits in acts:
        if not (snap_time[a] < at <= snap_time[b]):
            continue
        for e in json.loads(edits or "[]"):
            by_row.setdefault((e["table"], e["iri"]), []).append(f"{kind} {aid}")
    total = 0
    for t in TABLES:
        old, new = rows_at(con, t, a), rows_at(con, t, b)
        ins = sorted(set(new) - set(old))
        dele = sorted(set(old) - set(new))
        upd = sorted(i for i in set(new) & set(old) if {k: v for k, v in new[i].items() if k not in ("type",)} !=
                     {k: v for k, v in old[i].items() if k not in ("type",)})
        if not (ins or dele or upd):
            continue
        total += len(ins) + len(dele) + len(upd)
        print(f"## {t}: {len(ins)} inserted, {len(upd)} updated, {len(dele)} deleted\n")
        for i in ins:
            r = new[i]
            cols = ", ".join(f"{k}={label(v) if not isinstance(v, list) else [label(x) for x in v]}"
                             for k, v in r.items() if k not in SKIP | {"iri", "type", "team"} and v not in (None, [], ""))
            print(f"- + `{short(i)}` {cols[:400]} — evidence: {ev_where(con, r.get('evidence'))} — {', '.join(by_row.get((t, i), ['?']))}")
        for i in upd:
            ch = [k for k in new[i] if new[i][k] != old[i].get(k) and k != "type"]
            parts = [f"{k}: {old[i].get(k) if k not in SKIP else '…'} → {new[i][k] if k not in SKIP else '…'}" for k in ch]
            print(f"- ~ `{short(i)}` " + "; ".join(str(p)[:300] for p in parts) + f" — {', '.join(by_row.get((t, i), ['?']))}")
        for i in dele:
            print(f"- − `{short(i)}`")
        print()
    media = con.execute("SELECT name, sha256, annotates FROM kdb.media").fetchall()
    print(f"## media\n")
    old_media = {r[0] for r in con.execute(f"SELECT sha256 FROM kdb.media AT (VERSION => {a})").fetchall()} \
        if True else set()
    for name, sha, ann in media:
        if sha not in old_media:
            print(f"- + {name} {sha[:12]}" + (f" (annotated copy of {ann[:12]})" if ann else ""))
    print("\n## kDB pages and files (git)\n")
    out = subprocess.run(["git", "-C", str(ROOT), "diff", "--name-status", rev_a, rev_b, "--", "kdb"],
                         capture_output=True, text=True).stdout.strip()
    print("\n".join(f"- {l}" for l in out.splitlines()) or "- none")
    print(f"\n{total} row changes in all.")
    lake.close()


if __name__ == "__main__":
    a, b, ra, rb = sys.argv[1:5]
    main(int(a), int(b), ra, rb)

"""The question history: a SQLite file next to the kDB (history.sqlite beside the kdb folder).

Each ask stores the question, the answer, every citation, the model, the token counts, the git commit
of the kDB and the snapshot of the lake at the time, and the full conversation with the model. The
commit and the snapshot say which version of the kDB an answer used, so when a later ingest changes a
row, `history` shows which earlier answers relied on the old version.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS asks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,                 -- ISO 8601, UTC
    question TEXT NOT NULL,
    answerable INTEGER NOT NULL,      -- 0 when the program said the kDB does not contain the answer
    answer TEXT NOT NULL,             -- the answer as one text
    answer_json TEXT NOT NULL,        -- the claims, each with its row and evidence indexes
    note TEXT,
    model TEXT,
    requests INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    kdb_commit TEXT,                  -- git commit of the kDB repository
    kdb_dirty INTEGER,                -- 1 when the kDB had uncommitted changes
    lake_snapshot INTEGER,            -- DuckLake snapshot id
    saved_iri TEXT,                   -- the analyses row written by --save, if any
    conversation TEXT NOT NULL        -- every message of the run, as Pydantic AI JSON
);
CREATE TABLE IF NOT EXISTS citations (
    ask_id INTEGER NOT NULL REFERENCES asks(id),
    claim INTEGER NOT NULL,           -- the claim's position in the answer, from 0
    row_iri TEXT NOT NULL,
    evidence_index INTEGER NOT NULL,
    paper TEXT,                       -- arXiv id
    page INTEGER,
    quote TEXT,
    value TEXT,
    sha256 TEXT,
    bbox TEXT
);
CREATE INDEX IF NOT EXISTS citations_paper ON citations(paper);
"""


def path_for(toml: Path) -> Path:
    return Path(toml).absolute().parent / "history.sqlite"


def connect(db: Path) -> sqlite3.Connection:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def git_state(repo: Path) -> tuple[str | None, bool]:
    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=20).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "kdb"],
                                    capture_output=True, text=True, timeout=20).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return None, False


def record(db: Path, asked, model: str, commit: str | None, dirty: bool, snapshot: int | None,
           answer_text: str) -> int:
    con = connect(db)
    try:
        a = asked.answer
        cur = con.execute(
            "INSERT INTO asks (at, question, answerable, answer, answer_json, note, model, requests, input_tokens, "
            "output_tokens, kdb_commit, kdb_dirty, lake_snapshot, conversation) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [datetime.now(timezone.utc).isoformat(timespec="seconds"), asked.question, int(a.answerable), answer_text,
             a.model_dump_json(), a.note, model, asked.usage.get("requests"), asked.usage.get("input_tokens"),
             asked.usage.get("output_tokens"), commit, int(dirty), snapshot, asked.messages_json])
        ask_id = cur.lastrowid
        con.executemany(
            "INSERT INTO citations (ask_id, claim, row_iri, evidence_index, paper, page, quote, value, sha256, bbox) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            [[ask_id, c["claim"], c["row"], c["index"], c["paper"], c["page"], c.get("quote"),
              None if c.get("value") is None else str(c["value"]), c.get("sha256"), json.dumps(c.get("bbox"))]
             for c in asked.citations])
        con.commit()
        return ask_id
    finally:
        con.close()


def mark_saved(db: Path, ask_id: int, iri: str) -> None:
    con = connect(db)
    try:
        con.execute("UPDATE asks SET saved_iri = ? WHERE id = ?", [iri, ask_id])
        con.commit()
    finally:
        con.close()


def listing(db: Path, paper: str | None = None, limit: int = 50, ask_id: int | None = None,
            conversation: bool = False) -> str:
    if not db.exists():
        return "no questions have been asked yet"
    con = connect(db)
    try:
        if ask_id is not None:
            asks = con.execute("SELECT * FROM asks WHERE id = ?", [ask_id]).fetchall()
        elif paper:
            asks = con.execute("SELECT * FROM asks WHERE id IN (SELECT ask_id FROM citations WHERE paper = ?) "
                               "ORDER BY id DESC LIMIT ?", [paper, limit]).fetchall()
        else:
            asks = con.execute("SELECT * FROM asks ORDER BY id DESC LIMIT ?", [limit]).fetchall()
        if not asks:
            return f"no earlier answer cites arXiv {paper}" if paper else "no questions have been asked yet"
        out = []
        for a in asks:
            out.append(f"#{a['id']}  {a['at']}  model {a['model']}  tokens {a['input_tokens']} in / {a['output_tokens']} out"
                       f"  kDB {(a['kdb_commit'] or '?')[:10]}{' (uncommitted changes)' if a['kdb_dirty'] else ''}"
                       f"  lake snapshot {a['lake_snapshot']}")
            out.append(f"  Q: {a['question']}")
            if not a["answerable"]:
                out.append(f"  A: (refused) {a['answer']}")
            else:
                claims = json.loads(a["answer_json"]).get("claims", [])
                out.append("  A:")
                cits = con.execute("SELECT * FROM citations WHERE ask_id = ? ORDER BY claim, evidence_index",
                                   [a["id"]]).fetchall()
                for n, c in enumerate(claims):
                    out.append(f"    {n + 1}. {c['text']}")
                    for x in (x for x in cits if x["claim"] == n):
                        what = f'"{x["quote"][:200]}"' if x["quote"] else f'value "{x["value"]}"'
                        out.append(f"       [arXiv {x['paper']}, page {x['page']}] {what}  ({x['row_iri']} evidence[{x['evidence_index']}])")
            if a["saved_iri"]:
                out.append(f"  saved as {a['saved_iri']}")
            if conversation:
                out.append("  conversation:")
                out.append(json.dumps(json.loads(a["conversation"]), indent=1, ensure_ascii=False))
            out.append("")
        return "\n".join(out).rstrip()
    finally:
        con.close()

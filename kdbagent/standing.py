"""Standing queries: saved questions whose answers are brought up to date on every ingest.

Each query in standing.yaml (next to kdb.toml) names filters over results (task, benchmark, suite,
embodiment, perturbation, model) or over trained_on (model, dataset, role). A term filter includes
every narrower term, so a pick-and-place query also finds move-near results. After each ingest,
`refresh` runs every query against the lake and writes its answer as an analyses row:

* question: the saved question; answer: the matching rows grouped by their conditions (benchmark,
  suite, embodiment, trials, perturbation, metric), each with its model, value and paper, so
  numbers measured under different conditions are never set side by side;
* drew_on: the rows it lists; evidence: the first evidence entry of each, a copy of its MediaRef.

The answer is computed by code from the rows, not written by a model, so every number in it is a
value of a row it drew on. The rows are sorted, so an ingest that adds nothing to a query leaves its
row byte for byte as it was, and UpsertObjects writes nothing for it. An ingest that adds a matching
row updates only that query's row, and the action log records the before and after.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml
from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.tools import KdbTools

from .terms import load_terms

ANALYSIS = "https://kdb.aegean.ai/vla/classes/analysis"
RESULT_FILTERS = {"task": "tasks", "benchmark": "benchmarks", "suite": "benchmarks", "embodiment": "embodiments",
                  "perturbation": "perturbations"}
MAX_LISTED = 2000  # far above the library's size; a longer answer says how many it left out


def config_path(toml: Path) -> Path:
    return Path(toml).absolute().parent / "standing.yaml"


def load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [q for q in data.get("queries") or [] if isinstance(q, dict) and q.get("slug") and q.get("question")]


def _rows(con, sql: str, args: list) -> list[dict]:
    cur = con.execute(sql, args)
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def _ev(v) -> list[dict]:
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return []
    return v if isinstance(v, list) else []


def _num(v: float) -> str:
    return f"{v:g}"


def _titles(con) -> dict[str, str]:
    out = {}
    for t in ("models", "datasets", "papers"):
        for iri, title in con.execute(f'SELECT iri, title FROM "{t}"').fetchall():
            out[iri] = title
    return out


def _paper(iri: str) -> str:
    m = re.search(r"/(\d{4}\.\d{4,5})/", iri)
    return m.group(1) if m else "?"


def answer_results(ctx: Context, q: dict) -> tuple[str, list[dict]]:
    """The answer text and the rows it lists, for a query over results."""
    terms = load_terms(Path(ctx.root))
    con = ctx.lake.con
    where, args = [], []
    for col, kind in RESULT_FILTERS.items():
        label = (q.get("filters") or {}).get(col)
        if not label:
            continue
        if col == "perturbation" and str(label).lower() in ("none", "clean"):
            where.append("perturbation IS NULL")
            continue
        iri = terms.resolve(str(label), kind)
        if iri is None:
            raise ValueError(f"standing query {q['slug']}: {label!r} is not a {kind} label")
        iris = sorted(terms.narrower(iri))
        where.append(f"{col} IN ({', '.join('?' * len(iris))})")
        args += iris
    rows = _rows(con, "SELECT iri, model, benchmark, suite, embodiment, perturbation, trials, trials_reported, value, "
                      "metric, evidence FROM results" + (" WHERE " + " AND ".join(where) if where else ""), args)
    titles = _titles(con)
    L = terms.label

    def group(r):
        return (L(r["benchmark"]), L(r["suite"]), L(r["embodiment"]),
                f"{r['trials']} trials" if r["trials_reported"] else "trials not reported",
                f"perturbation: {L(r['perturbation'])}" if r["perturbation"] else "unperturbed", r["metric"] or "")

    rows.sort(key=lambda r: (group(r), -(r["value"] or 0), titles.get(r["model"], ""), r["iri"]))
    total = len(rows)
    rows = rows[:MAX_LISTED]
    if not rows:
        return "The kDB holds no results row for this query yet.", []
    parts, cur = [], None
    for r in rows:
        g = group(r)
        if g != cur:
            parts.append(f"\n{' / '.join(g[:5])} ({g[5]}):")
            cur = g
        parts.append(f" {titles.get(r['model'], r['model'])} {_num(r['value'])} (arXiv {_paper(r['iri'])});")
    shown = f"{total} results rows" + (f" (the first {len(rows)} listed)" if total > len(rows) else "")
    text = (f"{shown}, grouped by benchmark, suite, embodiment, trials and perturbation; "
            "numbers in different groups are not comparable." + "".join(parts))
    return text.strip(), rows


def answer_training(ctx: Context, q: dict) -> tuple[str, list[dict]]:
    terms = load_terms(Path(ctx.root))
    con = ctx.lake.con
    f = q.get("filters") or {}
    titles = _titles(con)
    where, args = [], []
    for col in ("model", "dataset"):
        if f.get(col):
            want = re.sub(r"[^a-z0-9]", "", str(f[col]).lower())
            iris = [i for i, t in titles.items() if re.sub(r"[^a-z0-9]", "", t.lower()) == want]
            where.append(f"{col} IN ({', '.join('?' * len(iris)) or 'NULL'})")
            args += iris
    if f.get("role"):
        iri = terms.resolve(str(f["role"]), "roles")
        if iri is None:
            raise ValueError(f"standing query {q['slug']}: {f['role']!r} is not a role label")
        iris = sorted(terms.narrower(iri))
        where.append(f"role IN ({', '.join('?' * len(iris))})")
        args += iris
    rows = _rows(con, "SELECT iri, model, dataset, role, evidence FROM trained_on"
                 + (" WHERE " + " AND ".join(where) if where else ""), args)
    rows.sort(key=lambda r: (titles.get(r["dataset"], ""), titles.get(r["model"], ""), r["iri"]))
    total = len(rows)
    rows = rows[:MAX_LISTED]
    if not rows:
        return "The kDB holds no trained_on row for this query yet.", []
    by_ds: dict[str, list[str]] = {}
    for r in rows:
        by_ds.setdefault(titles.get(r["dataset"], r["dataset"]), []).append(
            f"{titles.get(r['model'], r['model'])} ({terms.label(r['role'])})")
    text = f"{total} trained_on rows" + (f" (the first {len(rows)} listed)." if total > len(rows) else ".") + "".join(f"\n{d}: {', '.join(ms)}." for d, ms in by_ds.items())
    return text, rows


def refresh(ctx: Context, queries: list[dict], log=lambda m: print(m, file=sys.stderr)) -> list[str]:
    """Bring every standing query's analyses row up to date; returns the rows written as analyses/<iri>."""
    written = []
    for q in queries:
        try:
            text, rows = (answer_training if q.get("over") == "trained_on" else answer_results)(ctx, q)
        except ValueError as e:
            log(f"  standing query {q.get('slug')}: {e}")
            continue
        iri = ctx.iri_base + "analyses/standing/" + q["slug"]
        if not rows:
            continue  # nothing to cite yet: no row, rather than an analysis without evidence
        evidence, seen = [], set()
        for r in rows:
            ev = _ev(r["evidence"])
            if ev:
                e = {k: v for k, v in ev[0].items() if v is not None}
                key = json.dumps(e, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    evidence.append(e)
        row = {"iri": iri, "title": f"Standing query: {q['question']}"[:200], "question": q["question"],
               "answer": text, "drew_on": [r["iri"] for r in rows], "evidence": evidence}
        params = {"class_iri": ANALYSIS, "rows": [row]}
        try:
            plan = UpsertObjects().dry_run(ctx, params)
        except Failed as e:
            log(f"  standing query {q['slug']}: refused: {'; '.join(e.messages[:3])}")
            continue
        if not plan.row_edits:
            continue
        UpsertObjects().submit(ctx, params, plan)
        written.append(f"analyses/{iri}")
        log(f"  standing query {q['slug']}: {'inserted' if plan.row_edits[0].op == 'insert' else 'updated'} ({len(rows)} rows)")
    if written:
        checked = KdbTools(ctx.root, ctx=ctx).check_pages(written)
        for p in checked.errors:
            log(f"  standing query check: {p.rule} {p.path}: {p.message}")
    return written

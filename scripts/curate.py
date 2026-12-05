"""Curate the lake after a build: the same naming rules ingest now applies, run over the rows already written.

Ingest grew stricter while the library was being built (see the git log of kdbagent/ingest.py), so the first
papers wrote some rows the later rules refuse. This script finds them and fixes them with logged actions, the
way any change to the lake is made:

- a model or dataset row whose title is not a proper name ("policies", "6 state-of-the-art methods", small
  capitals the PDF text split apart such as "P ACK N ET"), or that names a benchmark or a metric ("SIMPLER
  model", "MMRV"), or that curation.yaml lists, is deleted with DeleteObjects, with the rows that point at it;
- a benchmark kept as a dataset row although no trained_on row names it is deleted the same way;
- two rows that are one thing (an acronym and its spelled-out name, such as ACT and "Action Chunking with
  Transformers", or the names curation.yaml pairs) become one: the rows pointing at the second row are written
  again pointing at the first (UpsertObjects, then DeleteObjects of the old ones), the second row is deleted,
  and its title becomes an alias of the first.

    uv run python scripts/curate.py            # print the plan
    uv run python scripts/curate.py --apply    # carry it out
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("KDB_ROOT") or REPO)  # KDB_ROOT: a copy of the project, to try the plan on
sys.path.insert(0, str(REPO))

CLASS = {
    "models": "https://kdb.aegean.ai/vla/classes/model",
    "datasets": "https://kdb.aegean.ai/vla/classes/dataset",
    "trained_on": "https://kdb.aegean.ai/vla/classes/trained-on",
    "results": "https://kdb.aegean.ai/vla/classes/result",
    "contested": "https://kdb.aegean.ai/vla/classes/contested",
    "analyses": "https://kdb.aegean.ai/vla/classes/analysis",
}
SYSTEM_COLS = {"type", "team"}


def rows_of(ctx, table: str) -> list[dict]:
    cur = ctx.lake.con.execute(f'SELECT * FROM "{table}"')
    cols = [d[0] for d in cur.description]
    out = []
    for r in cur.fetchall():
        d = dict(zip(cols, r))
        for k, v in d.items():
            if isinstance(v, str) and k in ("evidence", "inputs", "drew_on", "disputed_by") and v[:1] in "[{":
                d[k] = json.loads(v)
        out.append(d)
    return out


def clean_row(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in SYSTEM_COLS and v is not None}


def plan(ctx, cfg: dict, log) -> dict:
    from kdbagent.entities import acronym, clean_name, slug, usable_name
    from kdbagent.ingest import not_a_model
    from kdbagent.terms import load_terms
    from kdb_tools.validate import normalize_name

    terms = load_terms(ROOT / "kdb")
    tables = {t: rows_of(ctx, t) for t in CLASS if t != "analyses"}
    by_iri = {r["iri"]: (t, r) for t, rs in tables.items() for r in rs}
    kind_of = {"models": "model", "datasets": "dataset"}
    drop: dict[str, str] = {}  # entity iri -> reason
    merge: dict[str, str] = {}  # entity iri -> the iri it is merged into

    listed = {normalize_name(k): v for k, v in (cfg.get("not_entities") or {}).items()}
    for table in ("models", "datasets"):
        for r in tables[table]:
            t = r.get("title") or ""
            k = normalize_name(t)
            if k in listed:
                drop[r["iri"]] = listed[k]
            elif table == "models" and not_a_model(t, terms):
                drop[r["iri"]] = f"{t!r} is a benchmark or a metric, not a model"
            elif table == "models" and t.lower().endswith(" model") and not_a_model(t[:-6], terms):
                drop[r["iri"]] = f"{t!r} names a benchmark, not a model"
            elif not usable_name(kind_of[table], t):
                drop[r["iri"]] = f"{t!r} is a phrase that describes a {kind_of[table]}, not its name"

    # renames: a title the PDF text garbled ("$\ ho$ 0" for π0, set in a math font) goes into the row with the
    # right title, made if there is none, and the garbled title is not kept as an alias
    noalias: set[str] = set()
    create: dict[str, dict] = {}  # new entity iri -> its row
    for table in ("models", "datasets"):
        for bad, good in (cfg.get("rename", {}).get(table) or {}).items():
            src = next((r for r in tables[table] if r.get("title") == bad), None)
            if src is None:
                continue
            dst = next((r["iri"] for r in tables[table] if r["iri"] != src["iri"] and normalize_name(good) in
                        {normalize_name(n) for n in [r.get("title") or "", *(r.get("aliases") or [])]}), None)
            if dst is None:
                dst = ctx.iri_base + f"{table}/{slug(good)}"
                row = {k: v for k, v in clean_row(src).items() if k != "aliases"}
                row.update({"iri": dst, "title": good})
                create[dst] = row
                by_iri[dst] = (table, row)
            merge[src["iri"]] = dst
            noalias.add(src["iri"])
            drop.pop(src["iri"], None)

    # merges: acronyms, and pairs curation.yaml names
    for table in ("models", "datasets"):
        live = [r for r in tables[table] if r["iri"] not in drop]
        names = {}
        for r in live:
            for n in [r.get("title") or "", *(r.get("aliases") or [])]:
                names.setdefault(normalize_name(n), r["iri"])
        for r in tables[table]:
            if r["iri"] in merge or normalize_name(r.get("title") or "") in listed:
                continue
            for n in [r.get("title") or "", *(r.get("aliases") or [])]:
                a = normalize_name(acronym(n))
                other = names.get(a) if a else None
                if other and other != r["iri"] and other not in merge:
                    merge[r["iri"]] = other  # the spelled-out row goes into the acronym's row
                    drop.pop(r["iri"], None)  # a phrase that spells out a row's acronym is that row's alias
                    break
        for a, b in (cfg.get("same", {}).get(table) or {}).items():
            ia, ib = names.get(normalize_name(a)), names.get(normalize_name(b))
            if ia and ib and ia != ib and ia not in merge:
                merge[ia] = ib

    # what follows from each drop and merge
    iri_map: dict[str, str] = {}  # old row iri -> new row iri (for rows written again)
    deletes: dict[str, set[str]] = {t: set() for t in CLASS}
    upserts: dict[str, dict[str, dict]] = {t: {} for t in CLASS}
    reasons: dict[str, str] = {}

    def table_of(iri):
        return by_iri[iri][0]

    for iri, why in drop.items():
        deletes[table_of(iri)].add(iri)
        reasons[iri] = why
    for old, new in merge.items():
        deletes[table_of(old)].add(old)
        reasons[old] = f"the same {kind_of[table_of(old)]} as {by_iri[new][1]['title']!r}; merged into that row"
        keep = dict(by_iri[new][1])
        gone = by_iri[old][1]
        patch = {"iri": new}
        aliases = list(keep.get("aliases") or [])
        for n in ([] if old in noalias else [gone.get("title") or "", *(gone.get("aliases") or [])]):
            if n and normalize_name(n) not in {normalize_name(x) for x in [keep.get("title") or "", *aliases]}:
                aliases.append(n)
        if aliases != list(keep.get("aliases") or []):
            patch["aliases"] = aliases
        for col in ("description", "evidence", "model_class", "collection"):
            if col in gone and gone.get(col) and not keep.get(col):
                patch[col] = gone[col]
        upserts[table_of(new)][new] = {**create[new], **patch} if new in create else patch
        iri_map[old] = new

    old_slug = {o: o.rsplit("/", 1)[-1] for o in merge}
    new_slug = {o: merge[o].rsplit("/", 1)[-1] for o in merge}

    wrong = {ctx.iri_base + "trained-on/" + k: v for k, v in (cfg.get("wrong_links") or {}).items()}
    for r in tables["trained_on"]:
        if r["iri"] in wrong:
            deletes["trained_on"].add(r["iri"])
            reasons[r["iri"]] = wrong[r["iri"]]
    for r in tables["trained_on"]:
        m, d = r["model"], r["dataset"]
        if r["iri"] in wrong:
            continue
        if m in drop or d in drop:
            deletes["trained_on"].add(r["iri"])
            reasons[r["iri"]] = f"it links {by_iri.get(m, ('', {}))[1].get('title')!r}, a row deleted: {drop.get(m) or drop.get(d)}"
        elif m in merge or d in merge:
            m2, d2 = merge.get(m, m), merge.get(d, d)
            new = ctx.iri_base + f"trained-on/{m2.rsplit('/', 1)[-1]}/{d2.rsplit('/', 1)[-1]}"
            deletes["trained_on"].add(r["iri"])
            reasons[r["iri"]] = "its model or dataset was merged into another row; written again under that row"
            if new not in by_iri and new not in upserts["trained_on"]:
                upserts["trained_on"][new] = {**clean_row(r), "iri": new, "model": m2, "dataset": d2}
            iri_map[r["iri"]] = new
    for r in tables["results"]:
        m = r["model"]
        if m in drop:
            deletes["results"].add(r["iri"])
            reasons[r["iri"]] = f"its model row was deleted: {drop[m]}"
        elif m in merge:
            new = r["iri"].replace(f"/{old_slug[m]}/", f"/{new_slug[m]}/", 1)
            deletes["results"].add(r["iri"])
            reasons[r["iri"]] = "its model was merged into another row; written again under that row"
            if new != r["iri"] and new not in by_iri:
                upserts["results"][new] = {**clean_row(r), "iri": new, "model": merge[m]}
                iri_map[r["iri"]] = new
    gone_results = {i for i in deletes["results"] if i not in iri_map}
    for r in tables["contested"]:
        text = json.dumps(clean_row(r))
        if any(g in text for g in gone_results):
            deletes["contested"].add(r["iri"])
            reasons[r["iri"]] = "it names a result that was deleted"
            continue
        moved = [o for o in iri_map if o in text]
        if moved:
            for o in sorted(moved, key=len, reverse=True):
                text = text.replace(o, iri_map[o])
            row = json.loads(text)
            deletes["contested"].add(r["iri"])
            reasons[r["iri"]] = "a result it names was written again under a merged model"
            upserts["contested"][row["iri"]] = row
    for t, ups in upserts.items():
        for iri in ups:
            deletes[t].discard(iri)
    return {"drop": drop, "merge": merge, "create": create, "deletes": deletes, "upserts": upserts, "reasons": reasons,
            "titles": {i: by_iri[i][1].get("title") for i in list(drop) + list(merge) + list(merge.values())}}


def show(p: dict) -> None:
    print(f"rows to delete as not a name / not an entity: {len(p['drop'])}")
    for i, why in p["drop"].items():
        print(f"  - {p['titles'][i]!r}: {why}")
    for i, r in p["create"].items():
        print(f"row to make for a rename: {r['title']!r} ({i.rsplit('/', 1)[-1]})")
    print(f"rows to merge: {len(p['merge'])}")
    for a, b in p["merge"].items():
        print(f"  - {p['titles'][a]!r} -> {p['titles'][b]!r}")
    for t in CLASS:
        if p["deletes"][t] or p["upserts"][t]:
            print(f"{t}: {len(p['upserts'][t])} upsert(s), {len(p['deletes'][t])} delete(s)")


def apply(ctx, p: dict) -> list:
    from kdb_tools.actions.objects import DeleteObjects, UpsertObjects

    done = []

    def upsert(table, rows):
        if rows:
            params = {"class_iri": CLASS[table], "rows": rows}
            pl = UpsertObjects().dry_run(ctx, params)
            done.append(UpsertObjects().submit(ctx, params, pl))

    def delete(table, iris, reason_of):
        by_reason: dict[str, list[str]] = {}
        for i in sorted(iris):
            by_reason.setdefault(reason_of[i], []).append(i)
        for why, group in by_reason.items():
            params = {"class_iri": CLASS[table], "iris": group, "reason": f"curation: {why}"}
            pl = DeleteObjects().dry_run(ctx, params)
            done.append(DeleteObjects().submit(ctx, params, pl))

    # a row a rename makes comes first, then the rows pointing at a merged row are written again, so nothing
    # ever points at a missing row
    for t in ("models", "datasets"):
        upsert(t, [p["upserts"][t][i] for i in p["create"] if i in p["upserts"][t]])
    # rows pointing at a merged row are written again first, so nothing ever points at a missing row
    upsert("trained_on", list(p["upserts"]["trained_on"].values()))
    upsert("results", list(p["upserts"]["results"].values()))
    upsert("contested", list(p["upserts"]["contested"].values()))
    for t in ("contested", "results", "trained_on", "models", "datasets"):
        delete(t, p["deletes"][t], p["reasons"])
    # the merged row's names become aliases of the row it went into, once that row's names are free
    for t in ("models", "datasets"):
        upsert(t, [r for i, r in p["upserts"][t].items() if i not in p["create"]])
    return done


def main(argv: list[str]) -> int:
    from kdbagent.lake import open_context

    cfg_path = REPO / "curation.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    ctx = open_context(ROOT / "kdb.toml", ROOT / "kdb")
    try:
        p = plan(ctx, cfg or {}, print)
        show(p)
        if "--apply" in argv:
            done = apply(ctx, p)
            print(f"applied: {len([d for d in done if d])} logged action(s)")
    finally:
        ctx.lake.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

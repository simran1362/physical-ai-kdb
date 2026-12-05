"""Read the results tables of papers already in the lake again, the way ingest reads them.

When the table reader improves (a caption form it did not know, rows grouped under a model heading), a
paper ingested before the change can have its tables read again without reading its text again. This
runs only the table step of ingest: candidate tables, the table agent, results rows with their
conditions and evidence, contested rows against older papers, highlights in the annotated copy (then
registered again) and UpsertObjects with a dry run first. Rows already in the lake are patched, never
duplicated: a result's IRI comes from the paper, table, model, variant and column.

    uv run python scripts/tables_pass.py 2412.14058
    uv run python scripts/tables_pass.py --replace 2411.19650   # also delete the rows the new reading drops
    uv run python scripts/tables_pass.py --replace --only table-1-part-2,table-1-part-3 2502.19645   # some tables
    uv run python scripts/tables_pass.py --replace --only p13-t1 --why "<reason>" 2509.09674  # the reason logged
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("KDB_ROOT") or REPO)  # KDB_ROOT: a copy of the project, to try it on
sys.path.insert(0, str(REPO))


def drop_stale(ctx, arxiv: str, kept: set[str], only: list[str] | None = None, why: str = "") -> list[str]:
    """With --replace: the paper's results rows this reading did not produce, and the contested rows that name
    them, are deleted with DeleteObjects (a reason in the action log)."""
    from kdb_tools.actions.objects import DeleteObjects

    base = ctx.iri_base
    old = [r[0] for r in ctx.lake.con.execute("SELECT iri FROM results WHERE iri LIKE ?",
                                              [f"{base}results/{arxiv}/%"]).fetchall()]
    if only:  # only the rows of the tables read again
        old = [i for i in old if any(i.startswith(f"{base}results/{arxiv}/{t}/") for t in only)]
    stale = sorted(set(old) - kept)
    if not stale:
        return []
    cont = ctx.lake.con.execute("SELECT iri, claim, CAST(disputed_by AS VARCHAR) FROM contested").fetchall()
    stale_set = set(stale)
    bad_c = sorted(i for i, claim, disp in cont
                   if claim.split("#")[0] in stale_set or any(s in (disp or "") for s in stale_set))
    out = []
    why = (f"the tables of arXiv {arxiv} were read again with a corrected table reader; this row was not "
           "produced by the new reading" + (f" ({why})" if why else
                                            " (its conditions came from a row suite the reader gave by mistake)"))
    for cls, iris, reason in (("https://kdb.aegean.ai/vla/classes/contested", bad_c,
                               f"it names a results row of arXiv {arxiv} that was deleted when its tables were read again"),
                              ("https://kdb.aegean.ai/vla/classes/result", stale, why)):
        if iris:
            params = {"class_iri": cls, "iris": iris, "reason": reason}
            DeleteObjects().submit(ctx, params, DeleteObjects().dry_run(ctx, params))
            out += [f"deleted:{i}" for i in iris]
    print(f"{arxiv}: deleted {len(stale)} stale results row(s) and {len(bad_c)} contested row(s)")
    return out


def main(argv: list[str]) -> int:
    replace = "--replace" in argv
    why = ""
    if "--why" in argv:
        k = argv.index("--why")
        why = argv[k + 1]
        argv = argv[:k] + argv[k + 2:]
    only = None
    if "--only" in argv:
        k = argv.index("--only")
        only = argv[k + 1].split(",")
        argv = argv[:k] + argv[k + 2:]
    ids = [a for a in argv if not a.startswith("--")]
    from kdb_tools import config
    from kdb_tools.media import sha256_of

    from kdbagent import ingest as I
    from kdbagent import pdfread
    from kdbagent.entities import Registry
    from kdbagent.evidence import Evidence
    from kdbagent.lake import open_context
    from kdbagent.terms import load_terms

    toml = ROOT / "kdb.toml"
    cfg = config.load(toml)
    model, settings = config.model_from(cfg), config.settings_from(cfg)
    for arxiv in ids:
        ctx = open_context(toml, ROOT / "kdb", model=cfg.model)
        try:
            t0 = time.time()
            pdf = (ROOT / "kdb" / "papers" / f"{arxiv}.pdf").absolute()
            paper = I.Paper(pdf, sha256_of(pdf.read_bytes()))
            entry = I.library_entry(ROOT / "kdb", arxiv)
            terms, reg = load_terms(ROOT / "kdb"), Registry(ctx)
            ev = Evidence(pdf, paper.sha256)
            usage = I.Usage()
            pages = pdfread.read_pages(pdf)
            title = entry.get("title") or arxiv
            own: list[str] = []
            prefix = title.split(":")[0].strip() if ":" in title else ""
            if prefix and reg.find(prefix, "model") is not None:
                own = [reg.find(prefix, "model").title]
            tables = I.candidate_tables(pages)
            if not own:
                own = I.own_from_tables(tables, reg)
            if only:
                tables = [t for t in tables if I.table_slug(t) in only]
            I.log(f"{arxiv}: {len(tables)} candidate results table(s); the paper's model: {', '.join(own) or '?'}")
            agent = I.make_table_agent(model, settings)
            readings = I.read_tables(agent, ev, tables, title, own, reg, terms, cfg.context, usage)
            paper_text = I.normalize_name(" ".join(text for _, text, _ in pages))
            rows = I.build_rows(ctx, paper, ev, terms, reg, [], readings, title, entry.get("version", ""), paper_text)
            rows.by_class["paper"] = {}  # the paper's row is already in the lake
            I.contests(ctx, rows, arxiv)
            dst = ROOT / "kdb" / "annotated" / pdf.name
            if ev.marks:
                ev.write_highlights(dst)
                I.RegisterMedia().submit(ctx, {"path": f"annotated/{pdf.name}", "origin": "highlights by kdb ingest",
                                               "annotates": paper.sha256})
            written = I.submit_rows(ctx, rows)
            if replace:
                written += drop_stale(ctx, arxiv, set(rows.by_class["result"]), only, why)
            checked = I.check(ctx, [w for w in written if not w.startswith("deleted:")])
            print(f"{arxiv}: {len(written)} row edits in {time.time() - t0:.0f}s; {usage.as_dict()}; "
                  f"{len(checked.errors)} check errors")
            for p in checked.errors:
                print(f"  {p.rule} {p.path}: {p.message}")
            ev.close()
        finally:
            ctx.lake.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

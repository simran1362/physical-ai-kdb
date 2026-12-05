"""Read the results tables of papers already in the lake again, the way ingest reads them.

When the table reader improves (a caption form it did not know, rows grouped under a model heading), a
paper ingested before the change can have its tables read again without reading its text again. This
runs only the table step of ingest: candidate tables, the table agent, results rows with their
conditions and evidence, contested rows against older papers, highlights in the annotated copy (then
registered again) and UpsertObjects with a dry run first. Rows already in the lake are patched, never
duplicated: a result's IRI comes from the paper, table, model, variant and column.

    uv run python scripts/tables_pass.py 2412.14058
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(ids: list[str]) -> int:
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
            checked = I.check(ctx, written)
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

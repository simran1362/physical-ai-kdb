"""Add the number of trials to results rows already in the lake, where the paper states it in a form code can read.

Ingest now looks, by code, for a sentence on a LIBERO results table's page that says how many trials stand
behind each number (kdbagent.ingest.trials_by_code: "500 trials for each task suite", "evaluated on four task
suites over 500 trials", or a stated total when the numbers average several seeds). Papers ingested before
that rule have trials_reported=false on those rows. This finds the same sentence for each paper, and patches
each results row it holds for (a LIBERO task suite, not the average over suites, no perturbation, and the
sentence's subject model if it names one) with trials, trials_reported=true and the sentence appended to the
row's evidence. The sentence is highlighted in the annotated copy, which is registered again, and the rows
are written with UpsertObjects, a dry run first. Rows that already report trials are left as they are.

    uv run python scripts/trials_pass.py            # print what would change
    uv run python scripts/trials_pass.py --apply
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("KDB_ROOT") or REPO)  # KDB_ROOT: a copy of the project, to try it on
sys.path.insert(0, str(REPO))
RESULT = "https://kdb.aegean.ai/vla/classes/result"


def main(argv: list[str]) -> int:
    from kdb_tools.actions.objects import UpsertObjects
    from kdb_tools.media import sha256_of

    from kdbagent import ingest as I
    from kdbagent import pdfread
    from kdbagent.evidence import Evidence
    from kdbagent.lake import open_context

    apply = "--apply" in argv
    ctx = open_context(ROOT / "kdb.toml", ROOT / "kdb")
    total = 0
    try:
        con = ctx.lake.con
        for pdf in sorted((ROOT / "kdb" / "papers").glob("*.pdf")):
            arxiv = pdf.stem
            n_rows = con.execute("SELECT count(*) FROM results WHERE iri LIKE ?",
                                 [f"{ctx.iri_base}results/{arxiv}/%"]).fetchone()[0]
            if not n_rows:
                continue
            pdf = pdf.absolute()
            sha = sha256_of(pdf.read_bytes())
            ev = Evidence(pdf, sha)
            patches = []
            for t in I.candidate_tables(pdfread.read_pages(pdf)):
                found = I.trials_by_code(ev, t)
                if found is None:
                    continue
                prefix = f"{ctx.iri_base}results/{arxiv}/{I.table_slug(t)}/"
                cur = con.execute("SELECT r.iri, r.benchmark, r.suite, r.perturbation, r.trials_reported, r.evidence, "
                                  "m.title FROM results r JOIN models m ON m.iri = r.model WHERE r.iri LIKE ?",
                                  [prefix + "%"])
                ref = {"sha256": sha, "page": found[1], "quote": found[2], "bbox": ev.locate(found[1], found[2])}
                for iri, bench, suite, pert, reported, evidence, model_title in cur.fetchall():
                    if reported or iri[len(prefix):].count("/") != 2:  # rows of a longer slug belong to another table
                        continue
                    cond = {"benchmark": bench, "suite": suite, "perturbation": pert}
                    if not I.trials_apply(found, cond, model_title):
                        continue
                    evl = json.loads(evidence) if isinstance(evidence, str) else list(evidence)
                    patches.append({"iri": iri, "trials": found[0], "trials_reported": True, "evidence": evl + [ref]})
                    ev.marks.append(I._mark(ref, f"{I.table_slug(t)} trials"))
                if patches:
                    print(f"{arxiv} {I.table_slug(t)}: trials {found[0]} from p.{found[1]} "
                          f"\"{found[2][:90]}\" -> {sum(p['iri'].startswith(prefix) for p in patches)} row(s)")
            if patches and apply:
                ev.write_highlights(ROOT / "kdb" / "annotated" / pdf.name)
                I.RegisterMedia().submit(ctx, {"path": f"annotated/{pdf.name}", "origin": "highlights by kdb ingest",
                                               "annotates": sha})
                params = {"class_iri": RESULT, "rows": patches}
                UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))
                checked = I.check(ctx, [f"results/{p['iri']}" for p in patches])
                print(f"{arxiv}: {len(patches)} row(s) patched; {len(checked.errors)} check errors")
                for e in checked.errors[:10]:
                    print(f"  {e.rule} {e.path}: {e.message}")
            total += len(patches)
            ev.close()
        print(f"{'applied' if apply else 'would apply'}: {total} results row(s)")
    finally:
        ctx.lake.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

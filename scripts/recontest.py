"""Work out the contested rows again for every paper, from the results rows the lake holds now.

Ingest writes a paper's contested rows against the papers before it. When an older paper's results rows
are read again (scripts/tables_pass.py --replace), the contested rows of the papers after it may name
rows that changed. This runs ingest's own rule (kdbagent.ingest.contests) for each paper in arXiv order
over its stored results, with no model: it writes the contested rows the rule finds (UpsertObjects, a
dry run first) and deletes the paper's contested rows the rule no longer finds (DeleteObjects, with the
reason). A contested row's IRI names the disputing result and the older paper, so a row that is still
right is left as it is.

    uv run python scripts/recontest.py            # print what would change
    uv run python scripts/recontest.py --apply
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("KDB_ROOT") or REPO)  # KDB_ROOT: a copy of the project, to try it on
sys.path.insert(0, str(REPO))
CONTESTED = "https://kdb.aegean.ai/vla/classes/contested"


def main(argv: list[str]) -> int:
    from kdb_tools.actions.objects import DeleteObjects, UpsertObjects

    from kdbagent import ingest as I
    from kdbagent.lake import open_context

    apply = "--apply" in argv
    ctx = open_context(ROOT / "kdb.toml", ROOT / "kdb")
    try:
        con = ctx.lake.con
        cur = con.execute("SELECT iri, model, task, benchmark, suite, embodiment, perturbation, metric, value, "
                          "evidence FROM results")
        cols = [d[0] for d in cur.description]
        results = [dict(zip(cols, r)) for r in cur.fetchall()]
        papers = sorted({I._paper_of_result(r["iri"]) for r in results} - {None})
        stored = {r[0]: r for r in con.execute("SELECT iri, claim, CAST(disputed_by AS VARCHAR) FROM contested").fetchall()}
        total_new, total_gone = 0, 0
        for arxiv in papers:
            rows = I.Rows()
            for r in results:
                if I._paper_of_result(r["iri"]) == arxiv:
                    ev = json.loads(r["evidence"]) if isinstance(r["evidence"], str) else r["evidence"]
                    rows.put("result", {**r, "evidence": ev})
            I.contests(ctx, rows, arxiv)
            want = rows.by_class["contested"]
            prefix = ctx.iri_base + f"contested/{arxiv}/"
            have = {i for i in stored if i.startswith(prefix)}
            new = [row for i, row in want.items() if i not in have]
            gone = sorted(have - set(want))
            if new or gone:
                print(f"{arxiv}: {len(new)} contested row(s) to add, {len(gone)} to delete")
                for row in new:
                    print(f"  + {row['claim'].split('#')[0].rsplit('/results/', 1)[-1]}  vs  "
                          f"{row['disputed_by'][0].split('#')[0].rsplit('/results/', 1)[-1]}")
                for i in gone:
                    print(f"  - {i.rsplit('/contested/', 1)[-1]}")
            total_new += len(new)
            total_gone += len(gone)
            if apply and new:
                params = {"class_iri": CONTESTED, "rows": new}
                UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))
            if apply and gone:
                params = {"class_iri": CONTESTED, "iris": gone,
                          "reason": "the results rows were read again; the two numbers no longer meet the contest rule "
                                    "(same model and conditions, both standard setup, different values)"}
                DeleteObjects().submit(ctx, params, DeleteObjects().dry_run(ctx, params))
        print(f"{'applied' if apply else 'would apply'}: {total_new} added, {total_gone} deleted")
    finally:
        ctx.lake.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

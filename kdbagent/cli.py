"""The kdb command: lake init, ingest, ask, export and history.

kdb finds kdb.toml in the current folder or the nearest folder above it, and the kDB in the kdb
folder next to it, so you can run it from anywhere inside your project.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
from kdb_tools import config, guard
from kdb_tools.actions import Failed
from kdb_tools.export import ExportError

from pydantic_ai.exceptions import AgentRunError

from . import ingest  # ask, history and show are imported by the commands that use them
from . import lake as KL
from .export import export  # kdb_tools.export.export, with the catalog read after the lake is closed (Windows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kdb")
    p.add_argument("--config", type=Path, help="kdb.toml; default: the nearest one in or above this folder")
    p.add_argument("--kdb", type=Path, help="the kDB bundle; default: the kdb folder next to kdb.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    lake = sub.add_parser("lake", help="set up your lake").add_subparsers(dest="lake_cmd", required=True)
    init = lake.add_parser("init", help="make the lake, seed the ontologies and bind the tables")
    init.add_argument("--team", required=True, help="your team or student id, such as team-7; it goes into every IRI")
    i = sub.add_parser("ingest", help="add one paper to the lake")
    i.add_argument("pdf", type=Path)
    i.add_argument("--origin", help="where the PDF came from; default: its arXiv page")
    i.add_argument("--version", help="the arXiv version, such as v2; default: from library.yaml")
    a = sub.add_parser("ask", help="answer a question from the lake")
    a.add_argument("question")
    a.add_argument("--show", action="store_true", help="show each cited region with its highlight")
    a.add_argument("--save", action="store_true", help="file the answer back into the lake as an Analysis row")
    e = sub.add_parser("export", help="write the lake into a folder to submit, such as your shared Drive folder")
    e.add_argument("out", type=Path)
    sub.add_parser("standing", help="bring the answers of the standing queries in standing.yaml up to date")
    h = sub.add_parser("history", help="list earlier questions, answers and citations")
    h.add_argument("--paper", help="only the answers that cite this paper, by arXiv id such as 2406.09246")
    h.add_argument("--id", type=int, help="only this question, by its number")
    h.add_argument("--conversation", action="store_true", help="also print the full conversation with the model")
    h.add_argument("--limit", type=int, default=50, help="at most this many questions, newest first (default 50)")
    args = p.parse_args(argv)
    toml = args.config or KL.find_config()
    root = args.kdb or toml.absolute().parent / "kdb"
    name = "lake init" if args.cmd == "lake" else args.cmd
    try:
        if args.cmd == "history":
            from . import history
            print(history.listing(history.path_for(toml), args.paper, args.limit, args.id, args.conversation))
        elif args.cmd == "lake":
            for line in KL.init(toml, root, args.team):
                print(line)
            print(f"the lake of {args.team} is ready")
        elif args.cmd == "standing":
            return _standing(toml, root)
        elif args.cmd == "export":
            print(f"exported to {export(KL.lake_config(toml), root, args.out)}")
        elif args.cmd == "ingest":
            return _ingest(toml, root, args)
        else:
            return _ask(toml, root, args)
    except NotImplementedError as e:
        print(f"kdb {name}: not written yet: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        if Path(e.filename or "") != toml:
            raise
        print(f"kdb {name}: there is no {toml}; copy kdb.toml.example to kdb.toml", file=sys.stderr)
        return 1
    except AgentRunError as e:  # the model gave up, ran out of retries or hit a usage limit
        print(f"kdb {name}: the model run failed: {e}", file=sys.stderr)
        return 1
    except (KL.LakeError, ExportError, Failed, config.ConfigError, guard.PromptTooLong, duckdb.Error) as e:
        print(f"kdb {name}: {e}", file=sys.stderr)
        return 1
    return 0


def _ingest(toml: Path, root: Path, args) -> int:
    cfg = config.load(toml)
    ctx = KL.open_context(toml, root, model=cfg.model)
    try:
        done = ingest.ingest(ctx, args.pdf, config.model_from(cfg), config.settings_from(cfg), cfg.context,
                             origin=args.origin, version=args.version)
        try:  # the standing queries follow every ingest; a failure there never undoes the ingest
            from . import standing
            standing.refresh(ctx, standing.load(standing.config_path(toml)))
        except Exception as e:  # noqa: BLE001
            print(f"standing queries were not refreshed: {type(e).__name__}: {e}", file=sys.stderr)
    finally:
        ctx.lake.close()
    print(f"{done.paper.arxiv_id}: {len(done.rows)} row edits; {done.usage}")
    for problem in done.checked.errors + done.checked.warnings:
        print(f"{problem.level} {problem.rule} {problem.path}: {problem.message}")
    return 1 if done.checked.errors else 0


def _standing(toml: Path, root: Path) -> int:
    from . import standing

    queries = standing.load(standing.config_path(toml))
    if not queries:
        print(f"there are no standing queries in {standing.config_path(toml)}")
        return 0
    ctx = KL.open_context(toml, root)
    try:
        written = standing.refresh(ctx, queries, log=print)
    finally:
        ctx.lake.close()
    print(f"{len(queries)} standing queries; {len(written)} answers changed")
    return 0


def _ask(toml: Path, root: Path, args) -> int:
    from . import ask, history, show

    cfg = config.load(toml)
    guard.check(args.question, cfg.context)
    ctx = KL.open_context(toml, root, model=cfg.model)
    try:
        snapshot = ctx.lake.snapshot()
        asked = ask.run(ask.make_agent(config.model_from(cfg), config.settings_from(cfg)), ctx, args.question,
                        cfg.context)
        text = ask.answer_text(asked.answer)
        print(ask.render(asked))
        for w in asked.warnings:
            print(f"warning: {w}", file=sys.stderr)
        commit, dirty = history.git_state(toml.absolute().parent)
        db = history.path_for(toml)
        ask_id = history.record(db, asked, cfg.model, commit, dirty, snapshot, text)
        u = asked.usage
        print(f"\n(question #{ask_id} in {db.name}; {u['requests']} requests, {u['input_tokens']} input and "
              f"{u['output_tokens']} output tokens; lake snapshot {snapshot})")
        if args.show:
            shown = show.crops(root, ctx.lake.con, asked.citations, toml.absolute().parent / "out" / "show", f"ask{ask_id}")
            if not shown:
                print("--show: nothing to show; the answer cites no page region")
            for c, path in shown:
                print(f"\n[arXiv {c['paper']}, page {c['page']}] {path}")
                show.inline(path)
        if args.save:
            iri, problems = ask.save(ctx, asked)
            if iri:
                history.mark_saved(db, ask_id, iri)
                print(f"\nsaved as {iri}; it passes okf-validate and okf-ground")
            else:
                print("\nnothing was saved: " + "; ".join(problems), file=sys.stderr)
                return 1
    finally:
        ctx.lake.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

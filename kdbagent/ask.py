"""ask "<question>": answer from the lake alone, citing evidence for every sentence.

The ask agent reads the lake through search tools and cannot write: it has no action tools.

* find: papers, models and datasets by name or alias (pi0, π0 and pi-zero find the same row).
* results: results rows filtered by model and by condition terms. A term label resolves to its IRI and
  every term narrower than it, so "pick-and-place" also finds move-near results and "LIBERO" finds
  every LIBERO suite. Rows come back grouped by benchmark, suite, embodiment, trials and perturbation,
  so numbers measured under different conditions are never presented as comparable.
* training: trained_on rows by model, dataset or role (with narrower roles).
* contested: the contested rows, each with the claim and the numbers that dispute it.
* evidence: one row with its evidence entries (paper, page, quote or value), to choose what to cite.
* sql: a read-only SELECT over the tables, for questions the other tools do not cover.
* terms: the labels of the ontology terms of one kind.
* analyses: earlier answers saved with ask --save.

Every tool result is small: at most a few dozen rows, quotes only from the evidence tool, and a note
that says what was left out. A history processor also estimates each request before it is sent and
blanks the oldest tool results when the conversation would not fit the context window.

The answer is a list of claims, each naming a row and the entries of its evidence that support it.
The validator sends back a claim whose row or evidence entry does not exist, and a claim that states a
number its row does not hold. After the last retry it drops such claims instead of printing them.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.tools import KdbTools, ToolInputError
from kdb_tools.validate import normalize_name
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, PromptedOutput, RunContext, capture_run_messages
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelRequest, ToolReturnPart
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.usage import UsageLimits

from .terms import Terms, load_terms

TABLES = ("papers", "models", "datasets", "trained_on", "results", "contested", "computations", "analyses")
MAX_ROWS = 40
QUOTE_CHARS = 320

INSTRUCTIONS = """\
You answer questions about vision-language-action (VLA) robot models using only a lake of rows compiled from 30 research papers, and the tools that read it. You know nothing else: never answer from memory.

The lake has these tables:
- papers(iri, title, arxiv_id, version)
- models(iri, title, aliases, description, model_class) and datasets(iri, title, aliases, description, collection, embodiments, tasks, modalities)
- trained_on(iri, model, dataset, role): a model was trained on a dataset in a role (pretraining, fine-tuning, co-training, ...)
- results(iri, title, model, benchmark, suite, task, embodiment, perturbation, trials, trials_reported, value, metric): one number from a results table, with its conditions as ontology terms
- contested(iri, claim, disputed_by): two papers report different numbers for the same model under the same conditions
- analyses(iri, title, question, answer, drew_on): earlier answers that were saved
Every row has evidence: a list of entries, each a quote or table value on a page of a paper.

How to work:
1. Find the rows: use find for names, results for scores (filter by model and by benchmark, suite, task, embodiment or perturbation labels), training for what models were trained on, contested for disagreements, sql when nothing else fits. Use terms to see the labels a filter accepts.
2. Call evidence on a row when you need to see what its evidence entries say.
3. Answer with claims. Each claim is one sentence in your own words that names one row by its iri and the indexes of the evidence entries (from 0) that support it. A number in a claim must be the value of that row. Results are only comparable within the same benchmark, suite, embodiment, trials and perturbation; say so when they differ. Mention contested rows when the numbers disagree.
4. If the rows do not contain the answer, set answerable to false, give no claims, and say in note what the lake lacks. Do this rather than guess: a question about something no paper in the lake reports must be refused.
Keep the answer short: at most 8 claims.
"""


class Claim(BaseModel):
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(description="the iri of the row the evidence is on")
    evidence: list[int] = Field(min_length=1, description="indexes into that row's evidence list, counted from 0")


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable, what is missing")


@dataclass
class AskDeps:
    tools: KdbTools
    terms: Terms
    context: int
    seen: set[str] = field(default_factory=set)
    prefetched: bool = False

    @property
    def con(self):
        return self.tools.ctx.lake.con


def _retry(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolInputError as e:  # a call the model should correct: it gets the message
            raise ModelRetry(str(e)) from e
    return wrapped


# ---------------------------------------------------------------------------------------------
# reading the lake
# ---------------------------------------------------------------------------------------------

def _rows(con, sql: str, args: list | None = None) -> list[dict]:
    cur = con.execute(sql, args or [])
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def _ev(row: dict) -> list[dict]:
    e = row.get("evidence")
    if isinstance(e, str):
        try:
            e = json.loads(e)
        except ValueError:
            return []
    return e if isinstance(e, list) else []


def _paper_of(con, sha: str) -> str:
    r = con.execute("SELECT name FROM kdb.media WHERE sha256 = ? LIMIT 1", [sha]).fetchone()
    return Path(r[0]).stem if r and r[0] else sha[:12]


def _arxiv_of_iri(iri: str) -> str:
    m = re.search(r"/(\d{4}\.\d{4,5})(?:/|$)", iri or "")
    return m.group(1) if m else ""


class Names:
    """Titles of the rows of papers, models and datasets, by iri, and their search by name."""

    def __init__(self, con):
        self.title: dict[str, str] = {}
        self.kind: dict[str, str] = {}
        self.names: list[tuple[str, str]] = []  # normalized name, iri
        for table, kind in (("papers", "paper"), ("models", "model"), ("datasets", "dataset")):
            cols = "iri, title, aliases" if table != "papers" else "iri, title, NULL AS aliases, arxiv_id"
            for r in _rows(con, f'SELECT {cols} FROM "{table}"'):
                self.title[r["iri"]] = r["title"]
                self.kind[r["iri"]] = kind
                for n in [r["title"], *(r.get("aliases") or []), r.get("arxiv_id") or ""]:
                    k = normalize_name(n or "")
                    if k:
                        self.names.append((k, r["iri"]))

    def search(self, name: str, kind: str | None = None) -> list[str]:
        """IRIs whose name equals the query; else whose name contains it or is contained in it."""
        q = normalize_name(name or "")
        if not q:
            return []
        exact = [i for k, i in self.names if k == q and (kind is None or self.kind[i] == kind)]
        if exact:
            return list(dict.fromkeys(exact))
        part = [i for k, i in self.names if (q in k or (len(k) >= 4 and k in q)) and (kind is None or self.kind[i] == kind)]
        return list(dict.fromkeys(part))


KINDS = {"task": "tasks", "tasks": "tasks", "benchmark": "benchmarks", "suite": "benchmarks", "benchmarks": "benchmarks",
         "embodiment": "embodiments", "robot": "embodiments", "embodiments": "embodiments",
         "perturbation": "perturbations", "perturbations": "perturbations", "collection": "collection",
         "role": "roles", "roles": "roles", "model_class": "models", "models": "models"}
ROOT = {"tasks": "robotics", "benchmarks": "robotics", "embodiments": "robotics", "perturbations": "robotics",
        "models": "robotics", "collection": "datasets", "roles": "datasets"}


def _term(terms: Terms, label: str, kind: str) -> set[str]:
    """A label as its term IRI and every narrower term; a ToolInputError lists close labels if none matches."""
    iri = terms.resolve(label, kind, ROOT[kind]) or terms.resolve(label, kind)
    if iri is None:
        want = normalize_name(label)
        close = [t.pref for t in terms.of(kind) if want and any(want in normalize_name(x) or normalize_name(x) in want
                                                                for x in t.labels if len(normalize_name(x)) > 2)]
        hint = f" Close labels: {', '.join(sorted(set(close))[:10])}." if close else ""
        raise ToolInputError(f"{label!r} is not a {kind[:-1] if kind.endswith('s') else kind} label.{hint} "
                             f"Call terms('{kind}') for the full list.")
    return terms.narrower(iri)


def _short(s, n: int = 160) -> str:
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _numbers(text: str) -> set[float]:
    out = set()
    for m in re.finditer(r"(?<![\w.])\d+(?:\.\d+)?", text or ""):
        try:
            out.add(round(float(m.group(0)), 6))
        except ValueError:
            pass
    return out


def _row_numbers(row: dict) -> set[float]:
    """Every number a row holds or quotes, so a claim may state it."""
    out = set()
    for k, v in row.items():
        if k == "evidence":
            for e in _ev(row):
                out |= _numbers(str(e.get("quote") or "")) | _numbers(str(e.get("value") or ""))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.add(round(float(v), 6))
            out.add(round(float(v) * 100, 6))
            out.add(round(float(v) / 100, 6))
        elif isinstance(v, str):
            out |= _numbers(v)
        elif isinstance(v, list):
            out |= _numbers(" ".join(map(str, v)))
    return out


def _claim_numbers(text: str) -> set[float]:
    """The numbers a claim states as values: decimals and numbers of two digits or more, ignoring the digits
    of model names (pi0, RT-1, Octo-Base) and years."""
    t = re.sub(r"\b(?:pi|π|rt|gr|rdt|octo|libero|calvin|v)[-_ ]?\d+(?:\.\d+)?\w*", " ", text, flags=re.I)
    t = re.sub(r"\b\w*[a-zA-Z]\d+\w*\b", " ", t)  # tokens such as 7B, 2B, A100, ABC
    nums = set()
    for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])", t):
        s = m.group(1)
        v = float(s)
        if "." in s or v >= 10:
            if 1990 <= v <= 2030 and "." not in s:
                continue
            nums.add(round(v, 6))
    return nums


def _fits(deps: AskDeps, messages: list[ModelMessage]) -> list[ModelMessage]:
    """Blank the oldest tool results while the conversation would not fit the context window."""
    budget = deps.context * guard.SHARE
    def size() -> int:
        return guard.estimate(INSTRUCTIONS) + sum(guard.estimate(str(p.content) if hasattr(p, "content") else "")
                                                  for m in messages for p in m.parts) + 1500

    parts = [p for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)]
    i = 0
    while size() > budget and i < len(parts) - 1:
        parts[i].content = "(this tool result was removed to fit the context window; call the tool again if you need it)"
        i += 1
    return messages


# ---------------------------------------------------------------------------------------------
# the agent
# ---------------------------------------------------------------------------------------------

def make_agent(model, settings: dict | None = None, retries: int = 3) -> Agent[AskDeps, Answer]:
    def processor(ctx: RunContext[AskDeps], messages: list[ModelMessage]) -> list[ModelMessage]:
        return _fits(ctx.deps, messages)

    agent = Agent(model, deps_type=AskDeps, output_type=PromptedOutput(Answer), instructions=INSTRUCTIONS, retries=retries,
                  model_settings=settings or None, capabilities=[ProcessHistory(processor)])

    @agent.tool
    @_retry
    def find(ctx: RunContext[AskDeps], name: str, kind: str = "any") -> list[dict]:
        """Papers, models and datasets whose name or alias matches name. kind: any, paper, model or dataset."""
        con = ctx.deps.con
        names = Names(con)
        k = None if kind in ("", "any") else kind.rstrip("s")
        if k not in (None, "paper", "model", "dataset"):
            raise ToolInputError("kind is any, paper, model or dataset")
        iris = names.search(name, k)[:10]
        out = []
        for iri in iris:
            table = {"paper": "papers", "model": "models", "dataset": "datasets"}[names.kind[iri]]
            r = _rows(con, f'SELECT * FROM "{table}" WHERE iri = ?', [iri])[0]
            item = {"iri": iri, "kind": names.kind[iri], "title": r.get("title")}
            if r.get("aliases"):
                item["aliases"] = list(r["aliases"])
            if r.get("description"):
                item["description"] = _short(r["description"], 220)
            if r.get("model_class"):
                item["model_class"] = ctx.deps.terms.label(r["model_class"])
            if r.get("collection"):
                item["collection"] = [ctx.deps.terms.label(c) for c in r["collection"]]
            if r.get("arxiv_id"):
                item["arxiv_id"] = r["arxiv_id"]
            item["evidence_entries"] = len(_ev(r))
            if names.kind[iri] == "model":
                item["results"] = con.execute("SELECT count(*) FROM results WHERE model = ?", [iri]).fetchone()[0]
            out.append(item)
            ctx.deps.seen.add(iri)
        if not out:
            return [{"note": f"no paper, model or dataset is named {name!r}"}]
        return out

    @agent.tool
    @_retry
    def results(ctx: RunContext[AskDeps], model: str = "", benchmark: str = "", suite: str = "", task: str = "",
                embodiment: str = "", perturbation: str = "", paper: str = "", limit: int = 30) -> dict:
        """Results rows, filtered by any of: model (a name or alias), benchmark, suite, task, embodiment and
        perturbation (term labels; narrower terms are included; perturbation "none" means unperturbed and
        "any" means perturbed), and paper (an arXiv id). Rows are grouped by conditions and sorted by value."""
        deps, con = ctx.deps, ctx.deps.con
        where, args = [], []
        if model.strip():
            iris = Names(con).search(model, "model")
            if not iris:
                raise ToolInputError(f"no model is named {model!r}; use find to look up names")
            where.append(f"model IN ({', '.join('?' * len(iris))})")
            args += iris
        for col, label, kind in (("benchmark", benchmark, "benchmarks"), ("suite", suite, "benchmarks"),
                                 ("task", task, "tasks"), ("embodiment", embodiment, "embodiments")):
            if label.strip():
                iris = _term(deps.terms, label, kind)
                if col == "benchmark":  # a suite given as benchmark still matches
                    where.append(f"(benchmark IN ({', '.join('?' * len(iris))}) OR suite IN ({', '.join('?' * len(iris))}))")
                    args += list(iris) * 2
                else:
                    where.append(f"{col} IN ({', '.join('?' * len(iris))})")
                    args += list(iris)
        p = perturbation.strip().lower()
        if p in ("none", "no", "clean", "unperturbed"):
            where.append("perturbation IS NULL")
        elif p in ("any", "all", "perturbed"):
            where.append("perturbation IS NOT NULL")
        elif p:
            iris = _term(deps.terms, perturbation, "perturbations")
            where.append(f"perturbation IN ({', '.join('?' * len(iris))})")
            args += list(iris)
        if paper.strip():
            where.append("iri LIKE ?")
            args.append(f"%/results/{paper.strip()}/%")
        sql = ("SELECT iri, title, model, benchmark, suite, task, embodiment, perturbation, trials, trials_reported, "
               "value, metric FROM results" + (" WHERE " + " AND ".join(where) if where else ""))
        rows = _rows(con, sql, args)
        names = Names(con)
        t = deps.terms
        rows.sort(key=lambda r: (t.label(r["benchmark"]), t.label(r["suite"]), t.label(r["embodiment"]),
                                 r["perturbation"] or "", r["metric"] or "", -(r["value"] or 0)))
        limit = max(1, min(limit, MAX_ROWS))
        groups: dict[str, list] = {}
        for r in rows[:limit]:
            g = (f"{t.label(r['benchmark'])} / {t.label(r['suite'])} / {t.label(r['embodiment'])} / "
                 f"{'trials ' + str(r['trials']) if r['trials_reported'] else 'trials not reported'} / "
                 f"{'perturbation: ' + t.label(r['perturbation']) if r['perturbation'] else 'unperturbed'} / {r['metric']}")
            groups.setdefault(g, []).append({
                "iri": r["iri"], "model": names.title.get(r["model"], r["model"]), "value": r["value"],
                "task": t.label(r["task"]), "paper": _arxiv_of_iri(r["iri"]), "title": _short(r["title"], 140)})
            deps.seen.add(r["iri"])
        out = {"total": len(rows), "shown": min(len(rows), limit), "groups": groups}
        if len(rows) > limit:
            out["note"] = f"{len(rows) - limit} more rows not shown; narrow the filters or raise limit (at most {MAX_ROWS})"
        if not rows:
            out["note"] = "no results row matches these filters"
        return out

    @agent.tool
    @_retry
    def training(ctx: RunContext[AskDeps], model: str = "", dataset: str = "", role: str = "", limit: int = 30) -> dict:
        """trained_on rows: which models were trained on which datasets, in which role (pretraining,
        fine-tuning, co-training, ...; narrower roles are included). Filter by model, dataset or role."""
        deps, con = ctx.deps, ctx.deps.con
        names = Names(con)
        where, args = [], []
        for col, name, kind in (("model", model, "model"), ("dataset", dataset, "dataset")):
            if name.strip():
                iris = names.search(name, kind)
                if not iris:
                    raise ToolInputError(f"no {kind} is named {name!r}; use find to look up names")
                where.append(f"{col} IN ({', '.join('?' * len(iris))})")
                args += iris
        if role.strip():
            iris = _term(deps.terms, role, "roles")
            where.append(f"role IN ({', '.join('?' * len(iris))})")
            args += list(iris)
        rows = _rows(con, "SELECT iri, model, dataset, role, evidence FROM trained_on"
                     + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY dataset, model", args)
        limit = max(1, min(limit, MAX_ROWS))
        out = []
        for r in rows[:limit]:
            ev = _ev(r)
            out.append({"iri": r["iri"], "model": names.title.get(r["model"], r["model"]),
                        "dataset": names.title.get(r["dataset"], r["dataset"]), "role": deps.terms.label(r["role"]),
                        "paper": _paper_of(con, ev[0]["sha256"]) if ev else ""})
            deps.seen.add(r["iri"])
        res = {"total": len(rows), "rows": out}
        if len(rows) > limit:
            res["note"] = f"{len(rows) - limit} more rows not shown"
        if not rows:
            res["note"] = "no trained_on row matches"
        return res

    @agent.tool
    @_retry
    def contested(ctx: RunContext[AskDeps], model: str = "", limit: int = 20) -> dict:
        """Contested rows: two papers that report different numbers for the same model under the same
        conditions. Each comes with the claimed row and value and the rows and values that dispute it."""
        deps, con = ctx.deps, ctx.deps.con
        names = Names(con)
        rows = _rows(con, "SELECT iri, claim, disputed_by FROM contested ORDER BY iri")
        out = []
        model_iris = set(names.search(model, "model")) if model.strip() else None
        for r in rows:
            claim_iri = r["claim"].split("#")[0]
            c = _rows(con, "SELECT iri, model, value, metric, suite FROM results WHERE iri = ?", [claim_iri])
            if not c:
                continue
            c = c[0]
            if model_iris is not None and c["model"] not in model_iris:
                continue
            disputes = []
            for d in r["disputed_by"] or []:
                dr = _rows(con, "SELECT iri, value FROM results WHERE iri = ?", [d.split("#")[0]])
                if dr:
                    disputes.append({"row": dr[0]["iri"], "value": dr[0]["value"], "paper": _arxiv_of_iri(dr[0]["iri"])})
            out.append({"iri": r["iri"], "model": names.title.get(c["model"]), "suite": deps.terms.label(c["suite"]),
                        "metric": c["metric"], "claim_row": claim_iri, "claim_value": c["value"],
                        "claim_paper": _arxiv_of_iri(claim_iri), "disputed_by": disputes})
            deps.seen.add(r["iri"])
        limit = max(1, min(limit, MAX_ROWS))
        res = {"total": len(out), "rows": out[:limit]}
        if len(out) > limit:
            res["note"] = f"{len(out) - limit} more not shown"
        if not out:
            res["note"] = "no contested row matches"
        return res

    @agent.tool
    @_retry
    def evidence(ctx: RunContext[AskDeps], iri: str) -> dict:
        """One row with its columns and its evidence entries (index, paper, page, quote or table value)."""
        deps, con = ctx.deps, ctx.deps.con
        row = deps.tools.get_object(iri)
        if row is None:
            raise ToolInputError(f"there is no row {iri!r}")
        names = Names(con)
        out = {}
        for k, v in row.items():
            if k in ("evidence", "type"):
                continue
            if isinstance(v, str) and v.startswith("https://kdb.aegean.ai/"):
                v = deps.terms.label(v)
            elif isinstance(v, str) and v in names.title:
                v = f"{names.title[v]} ({v})" if k != "iri" else v
            elif isinstance(v, list):
                v = [deps.terms.label(x) if isinstance(x, str) and x.startswith("https://kdb.aegean.ai/")
                     else names.title.get(x, x) if isinstance(x, str) else x for x in v]
            if v not in (None, "", []):
                out[k] = _short(v, 300) if isinstance(v, str) else v
        out["evidence"] = [{"index": i, "paper": _paper_of(con, e.get("sha256", "")), "page": e.get("page"),
                            **({"quote": _short(e["quote"], QUOTE_CHARS)} if e.get("quote") else {}),
                            **({"value": e["value"]} if e.get("value") is not None else {})}
                           for i, e in enumerate(_ev(row))]
        deps.seen.add(iri)
        return out

    @agent.tool
    @_retry
    def sql(ctx: RunContext[AskDeps], query: str) -> dict:
        """A read-only SELECT (or WITH ... SELECT) over the tables papers, models, datasets, trained_on, results,
        contested, computations and analyses. At most 40 rows come back; evidence columns are left out."""
        q = query.strip().rstrip(";")
        if ";" in q or not re.match(r"(?is)^\s*(select|with)\b", q):
            raise ToolInputError("only one SELECT statement is allowed")
        if re.search(r"(?i)\b(insert|update|delete|drop|create|alter|attach|detach|copy|pragma|install|load|call|"
                     r"set|export|import|checkpoint|vacuum|truncate|replace)\b", q):
            raise ToolInputError("the query may only read: SELECT without statements that change anything")
        if re.search(r"(?i)\b(kdb\.|read_|glob\(|parquet|csv)", q):
            raise ToolInputError("the query may only read the tables listed")
        try:
            cur = ctx.deps.con.execute(f"SELECT * FROM ({q}) AS q LIMIT {MAX_ROWS + 1}")
        except Exception as e:  # a bad query goes back to the model
            raise ToolInputError(f"the query failed: {str(e)[:300]}")
        names = [d[0] for d in cur.description]
        keep = [i for i, n in enumerate(names) if n != "evidence"]
        rows = []
        for r in cur.fetchall():
            rows.append({names[i]: (_short(r[i], 200) if isinstance(r[i], str) else r[i]) for i in keep})
            if "iri" in rows[-1]:
                ctx.deps.seen.add(rows[-1]["iri"])
        out = {"rows": rows[:MAX_ROWS]}
        if len(rows) > MAX_ROWS:
            out["note"] = f"more than {MAX_ROWS} rows; add a WHERE or an aggregate"
        return json.loads(json.dumps(out, default=str))

    @agent.tool
    @_retry
    def terms(ctx: RunContext[AskDeps], kind: str, contains: str = "") -> list[str]:
        """The labels of the ontology terms of one kind: task, benchmark (benchmarks and suites), embodiment,
        perturbation, collection, role or model_class. contains filters the labels."""
        k = KINDS.get(kind.strip().lower())
        if k is None:
            raise ToolInputError(f"kind is one of {', '.join(sorted(set(KINDS)))}")
        want = normalize_name(contains)
        out = []
        for t in sorted(ctx.deps.terms.of(k), key=lambda t: t.pref.lower()):
            if want and not any(want in normalize_name(x) for x in t.labels):
                continue
            alts = [a for a in t.alts][:4]
            out.append(t.pref + (f" (also: {', '.join(alts)})" if alts else ""))
        return out[:80] or [f"no {kind} label contains {contains!r}"]

    @agent.tool
    @_retry
    def analyses(ctx: RunContext[AskDeps], contains: str = "") -> list[dict]:
        """Earlier answers saved with ask --save, whose question or answer contains the words given."""
        rows = _rows(ctx.deps.con, "SELECT iri, question, answer FROM analyses ORDER BY iri")
        words = [w for w in re.findall(r"\w+", contains.lower()) if len(w) > 2]
        out = [{"iri": r["iri"], "question": r["question"], "answer": _short(r["answer"], 400)} for r in rows
               if all(w in (r["question"] + " " + r["answer"]).lower() for w in words)]
        return out[:10] or [{"note": "no saved analysis matches"}]

    @agent.output_validator
    def claims_cite_real_evidence(ctx: RunContext[AskDeps], answer: Answer) -> Answer:
        retrying = ctx.retry < (ctx.max_retries if isinstance(ctx.max_retries, int) else 2)
        problems, keep = [], []
        for c in answer.claims:
            row = ctx.deps.tools.get_object(c.object)
            if row is None:
                problems.append(f"the claim {c.text!r} cites the row {c.object}, which does not exist")
                continue
            entries = _ev(row)
            unknown = [i for i in c.evidence if not 0 <= i < len(entries)]
            if unknown:
                problems.append(f"{c.object} has no evidence entry {unknown}; it has {len(entries)} entries (0 to {len(entries) - 1})")
                continue
            stated = _claim_numbers(c.text)
            held = _row_numbers(row)
            missing = sorted(x for x in stated if x not in held)
            if missing:
                problems.append(f"the claim {c.text!r} states {', '.join(map(str, missing))}, which the row {c.object} "
                                "does not hold; cite the row whose value it is, or leave the number out")
                continue
            keep.append(c)
        if answer.answerable and not answer.claims:
            problems.append("an answerable question needs claims; if the rows do not hold the answer, set answerable to false")
        if not answer.answerable and ctx.deps.prefetched and ctx.retry == 0 and retrying:
            problems.append("the ROWS FOUND block of the question lists rows of the kDB that match its names and terms; "
                            "read them (and call tools if you need more) and answer from them with claims. Refuse only "
                            "if none of them answers the question")
        if problems and retrying:
            raise ModelRetry("Fix these and return the whole answer again:\n- " + "\n- ".join(problems))
        if answer.answerable and not keep:
            return Answer(answerable=False, claims=[], note=answer.note or "no claim of the answer could be checked against the lake")
        return Answer(answerable=answer.answerable, claims=keep, note=answer.note)

    agent.kdb_search = {"find": find, "results": results, "training": training, "contested": contested}
    return agent


# ---------------------------------------------------------------------------------------------
# retrieval before the model: the rows that match the names and terms of the question
# ---------------------------------------------------------------------------------------------

PREFETCH_KINDS = {"benchmarks": "benchmark", "tasks": "task", "embodiments": "embodiment",
                  "perturbations": "perturbation"}
PREFETCH_CHARS = 9000


def _mentions(question: str, candidates: list[tuple[str, str]]) -> list[str]:
    """The values whose normalized label occurs in the normalized question, longest labels first, without
    a label that is only part of a longer one found (LIBERO inside LIBERO-Long)."""
    q = normalize_name(question)
    found, spans = [], []
    for label, value in sorted(candidates, key=lambda x: -len(x[0])):
        if len(label) < 3:
            continue
        i = q.find(label)
        while i >= 0:
            if not any(a <= i and i + len(label) <= b for a, b in spans):
                spans.append((i, i + len(label)))
                if value not in found:
                    found.append(value)
                break
            i = q.find(label, i + 1)
    return found


def prefetch(agent, deps: AskDeps, question: str) -> str:
    """Run the searches the question's names and terms call for, and return their results as a block."""
    from types import SimpleNamespace

    tools = getattr(agent, "kdb_search", None)
    if not tools:
        return ""
    ctx = SimpleNamespace(deps=deps)
    names = Names(deps.con)
    ents = _mentions(question, [(k, iri) for k, iri in names.names])
    terms = []
    for kind in PREFETCH_KINDS:
        cands = [(normalize_name(x), t.iri) for t in deps.terms.of(kind) for x in t.labels]
        terms += [(kind, iri) for iri in _mentions(question, cands)]
    out: dict[str, object] = {}

    def call(key, fn, **kw):
        try:
            got = fn(ctx, **kw)
        except Exception:  # a filter that does not apply: leave it out
            return
        if isinstance(got, dict) and not got.get("total"):
            return
        out[key] = got

    filters = {}
    for kind, iri in terms:
        col = PREFETCH_KINDS[kind]
        label = deps.terms.label(iri)
        if kind == "benchmarks" and deps.terms.by_iri.get(iri) and deps.terms.by_iri[iri].broader:
            filters.setdefault("suite", label)
        elif kind == "benchmarks":
            filters.setdefault("benchmark", label)
        else:
            filters.setdefault(col, label)
    models = [i for i in ents if names.kind.get(i) == "model"]
    datasets = [i for i in ents if names.kind.get(i) == "dataset"]
    for iri in ents[:4]:
        call(f"find {names.title[iri]}", tools["find"], name=names.title[iri], kind=names.kind[iri])
    for iri in models[:3]:
        t = names.title[iri]
        call(f"results model={t} {filters}", tools["results"], model=t, limit=25, **filters)
        if filters and f"results model={t} {filters}" not in out:
            call(f"results model={t}", tools["results"], model=t, limit=25)
        call(f"training model={t}", tools["training"], model=t, limit=15)
        call(f"contested model={t}", tools["contested"], model=t, limit=10)
    for iri in datasets[:2]:
        call(f"training dataset={names.title[iri]}", tools["training"], dataset=names.title[iri], limit=20)
    if not models and filters:
        call(f"results {filters}", tools["results"], limit=30, **filters)
    if not out:
        return ""
    text = json.dumps(out, ensure_ascii=False, default=str)
    if len(text) > PREFETCH_CHARS:
        text = text[:PREFETCH_CHARS] + " …(cut; call the tools for the rest)"
    deps.prefetched = True
    return text


@dataclass
class Asked:
    question: str
    answer: Answer
    citations: list[dict]
    usage: dict
    messages_json: str
    warnings: list[str]


def run(agent: Agent[AskDeps, Answer], ctx: Context, question: str, context: int, request_limit: int = 14) -> Asked:
    terms = load_terms(Path(ctx.root))
    deps = AskDeps(KdbTools(ctx.root, ctx=ctx), terms, context)
    with capture_run_messages() as messages:
        try:
            found = prefetch(agent, deps, question)
            prompt = (f"ROWS FOUND by searching the kDB for the names and terms of the question (call the tools "
                      f"for anything else):\n{found}\n\nQUESTION: {question}") if found else question
            result = agent.run_sync(prompt, deps=deps, usage_limits=UsageLimits(request_limit=request_limit))
        except (UnexpectedModelBehavior, UsageLimitExceeded) as e:
            # The model gave no answer that passes the checks: the program says so rather than guess.
            out = Answer(answerable=False, claims=[], note=f"no answer could be checked against the kDB ({e})")
            inp = sum((getattr(m, "usage", None).input_tokens or 0) for m in messages if getattr(m, "usage", None))
            outp = sum((getattr(m, "usage", None).output_tokens or 0) for m in messages if getattr(m, "usage", None))
            usage = {"requests": sum(1 for m in messages if getattr(m, "usage", None)), "input_tokens": inp,
                     "output_tokens": outp}
            return Asked(question, out, [], usage, ModelMessagesTypeAdapter.dump_json(messages).decode(),
                         [f"the model run failed: {e}"])
    out = result.output
    warnings = []
    for m in result.all_messages():
        u = getattr(m, "usage", None)
        if u is not None and u.input_tokens and u.input_tokens > context:
            warnings.append(f"a request used {u.input_tokens} input tokens, more than the context of {context}")
    u = result.usage() if callable(result.usage) else result.usage
    usage = {"requests": u.requests, "input_tokens": u.input_tokens or 0, "output_tokens": u.output_tokens or 0}
    return Asked(question, out, citations(ctx, out), usage, result.all_messages_json().decode(), warnings)


def citations(ctx: Context, answer: Answer) -> list[dict]:
    """Each cited evidence entry with its paper, page and quote or value."""
    con = ctx.lake.con
    tools = KdbTools(ctx.root, ctx=ctx)
    out = []
    for n, c in enumerate(answer.claims):
        row = tools.get_object(c.object) or {}
        entries = _ev(row)
        for i in c.evidence:
            if not 0 <= i < len(entries):
                continue
            e = entries[i]
            out.append({"claim": n, "row": c.object, "index": i, "paper": _paper_of(con, e.get("sha256", "")),
                        "sha256": e.get("sha256"), "page": e.get("page"), "quote": e.get("quote"),
                        "value": e.get("value"), "bbox": e.get("bbox")})
    return out


def answer_text(answer: Answer) -> str:
    if not answer.answerable:
        return "The kDB does not contain the answer." + (f" {answer.note}" if answer.note else "")
    return " ".join(c.text.strip() for c in answer.claims)


def render(asked: Asked) -> str:
    """The answer as the terminal prints it: each claim, then each citation's paper, page and quote or value."""
    a = asked.answer
    lines = []
    if not a.answerable:
        lines.append("The kDB does not contain the answer to this question.")
        if a.note:
            lines.append(f"  {a.note}")
        return "\n".join(lines)
    for n, c in enumerate(a.claims, 1):
        lines.append(f"{n}. {c.text.strip()}")
        for cit in (x for x in asked.citations if x["claim"] == n - 1):
            what = f'value "{cit["value"]}"' if cit.get("value") is not None and not cit.get("quote") else f'"{_short(cit["quote"], 400)}"'
            lines.append(f"   [arXiv {cit['paper']}, page {cit['page']}] {what}")
            lines.append(f"     row {cit['row']} evidence[{cit['index']}]")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# ask --save
# ---------------------------------------------------------------------------------------------

ANALYSIS = "https://kdb.aegean.ai/vla/classes/analysis"


def _ground_refs(ctx: Context, iri: str, refs: list[dict]) -> list[str]:
    """okf-ground's own check of each MediaRef, before anything is written."""
    import tempfile

    from kdb_tools import ground as G
    from kdb_tools import media as M
    from kdb_tools.report import Report

    report = Report("okf-ground")
    lib = G.Library()
    with tempfile.TemporaryDirectory(prefix="kdb-save-") as tmp:
        media = G.Media(ctx.lake, ctx.store, Path(tmp))
        try:
            for i, raw in enumerate(refs):
                G.check_ref(media, lib, M.MediaRef.model_validate(raw), f"evidence[{i}]", f"analyses/{iri}", report)
        finally:
            lib.close()
    return [f"{f.rule} {f.source_id}: {f.message}" for f in report.findings if f.level == "error"]


def save(ctx: Context, asked: Asked) -> tuple[str | None, list[str]]:
    """File the answer as an analyses row: the question, the answer, the rows it drew on and copies of the
    evidence it cites. The row is written only if okf-ground passes on its evidence and the dry run passes;
    after writing, okf-validate and okf-ground run on it, and a row that fails is reverted. Returns the
    row's IRI, or None with the reasons nothing was saved."""
    import hashlib

    from kdb_tools.actions import Failed
    from kdb_tools.actions.objects import UpsertObjects
    from kdb_tools.actions.types import RevertAction

    from .entities import slug

    a = asked.answer
    if not a.answerable or not a.claims:
        return None, ["the answer is a refusal, so there is nothing to save"]
    tools = KdbTools(ctx.root, ctx=ctx)
    evidence, keys, drew_on = [], set(), []
    for c in a.claims:
        row = tools.get_object(c.object) or {}
        entries = _ev(row)
        drew_on.append(c.object)
        for i in c.evidence:
            e = {k: v for k, v in entries[i].items() if v is not None}
            key = json.dumps(e, sort_keys=True)
            if key not in keys:
                keys.add(key)
                evidence.append(e)
    text = answer_text(a)
    digest = hashlib.sha256((asked.question + "\n" + text).encode()).hexdigest()[:8]
    iri = ctx.iri_base + "analyses/" + slug(asked.question)[:60].strip("-") + "-" + digest
    row = {"iri": iri, "title": _short("Analysis: " + asked.question.strip(), 200), "question": asked.question.strip(),
           "answer": text, "drew_on": list(dict.fromkeys(drew_on)), "evidence": evidence}
    problems = _ground_refs(ctx, iri, evidence)
    if problems:
        return None, problems
    params = {"class_iri": ANALYSIS, "rows": [row]}
    try:
        plan = UpsertObjects().dry_run(ctx, params)
    except Failed as e:
        return None, list(e.messages)
    if not plan.row_edits:
        return iri, []  # the same answer is already saved
    action_id = UpsertObjects().submit(ctx, params, plan)
    checked = tools.check_pages([f"analyses/{iri}"])
    if checked.errors:
        if action_id:
            RevertAction().submit(ctx, {"action_id": action_id})
        return None, [f"{p.rule} {p.path}: {p.message}" for p in checked.errors] + ["the row was reverted"]
    return iri, []

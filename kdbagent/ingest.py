"""ingest <pdf>: read one paper and add what it says to the lake, changing only the rows it affects.

The model reads; the code writes. Two Pydantic AI agents read the paper:

* The fact agent reads the body of the paper two pages at a time and returns the models, datasets
  and training links it states, each with a sentence copied from the page. Its output validator
  looks every quote up with kdb_tools.locate.find_quote (the matcher okf-ground uses), repairs a
  quote copied with small slips to the exact sentence of the page, checks that each collection
  method and role is a label of the ontology, and sends back what is still wrong. After the last
  retry it drops what is still wrong instead of writing it.
* The table agent reads one results table at a time, as cells with their columns and rows, and says
  what each column is (suite, task, robot, perturbation, metric) and which model each row reports.
  The numbers themselves never pass through the model: the code takes each value from its cell, with
  the cell's box, so a value is always the one printed in that table, row and column.

The code then merges the facts into rows: one row per paper, model and dataset, linked to the rows
the lake already has by name and alias; a trained_on row per training link; a results row per cell,
with its conditions as Term IRIs; and a contested row when the new paper reports a different number
for the same model under the same conditions as an older paper. It highlights every quote and value
in the annotated copy, registers the copy, and writes the rows with UpsertObjects, a dry run first.
A row the paper does not affect is not written; an existing row gets a patch with only what changed.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from kdb_tools import guard
from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.agent import Quote
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from kdb_tools.validate import normalize_name
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, NativeOutput, RunContext

from . import pdfread
from .entities import GENERIC, Entity, Registry, clean_name, slug, usable_name
from .evidence import Evidence
from .terms import Terms, load_terms

VLA = "https://kdb.aegean.ai/vla/classes/"
CLASS = {"paper": VLA + "paper", "model": VLA + "model", "dataset": VLA + "dataset", "trained_on": VLA + "trained-on",
         "result": VLA + "result", "contested": VLA + "contested"}
TABLE_OF = {"paper": "papers", "model": "models", "dataset": "datasets", "trained_on": "trained_on",
            "result": "results", "contested": "contested"}
VLA_TERM = "https://kdb.aegean.ai/robotics/models/vision-language-action-model"
ROBOTICS = "https://kdb.aegean.ai/robotics/"
BENCHMARK_WORDS = re.compile(r"LIBERO|SIMPLER|Simpler|CALVIN|Calvin|Google Robot|WidowX|Visual Matching|"
                             r"Variant Aggregation|ABC\s*→|ABCD|Spatial|LIBERO-Plus", re.I)
# a LIBERO-Plus table names its perturbation dimensions as columns and may never print "LIBERO"
PERTURBATION_HEADERS = re.compile(r"\b(Camera|Robot|Language|Light|Background|Noise|Layout)\b")
REFERENCES = re.compile(r"^\s*(?:[IVX]+\.?\s*|\d+\.?\s*)?(References|REFERENCES|Bibliography)\s*$", re.M)
DEFAULT_EMBODIMENT = {"libero": "franka-panda", "calvin": "franka-panda"}
LIBERO_TASK = {"libero-spatial": "tasks/pick-and-place", "libero-object": "tasks/pick-and-place",
               "libero-goal": "tasks/manipulation", "libero-long": "tasks/long-horizon-manipulation",
               "libero-90": "tasks/manipulation", "libero": "tasks/manipulation"}
FACT_PAGES = 3  # pages per fact chunk
MAX_TABLES = 8  # results tables read per paper
MAX_BODY = 9  # pages read for facts: the body, where a paper states its models, data and training
DATA_WORDS = re.compile(r"data|episode|demonstration|trajector|recording|collected|samples|hours of|robot|tasks", re.I)
TRAIN_WORDS = re.compile(r"train|fine-?tun|finetun|co-?fine|pre-?train|learn|distill|adapt|mixture|initiali|"
                         r"leverag|built on|using", re.I)
COLLECTION_WORDS = {
    "teleoperation": r"teleop|tele-op|remote(ly)? control|VR|virtual reality|spacemouse|space mouse|joystick|puppet|leader",
    "human-collected": r"human|operator|demonstrat|collected by|annotat|crowd",
    "scripted-policy": r"script|heuristic|motion plan|planner|hand-?(designed|crafted|coded)",
    "programmatically-generated": r"generat|procedur|automatic|synthes|programmatic",
    "simulated": r"simulat|sim\b|virtual|render|synthetic",
    "simulated-teleoperation": r"simulat|teleop",
    "pooled": r"pool|aggregat|union|merg|consolidat|combin(e|es|ed|ing) [^.]{0,40}(data|datasets|sources)|collection of [^.]{0,30}(datasets|sources)|from [^.]{0,20}(datasets|sources|institutions|labs)",
    "cross-embodiment-pooling": r"(embodiments|robot types|different robots|robot platforms|robots)[^.]{0,80}(pool|aggregat|combin|collect|merg|unif|across|from)|(pool|aggregat|combin|collect|merg|unif)[^.]{0,80}(embodiments|robot types|different robots|robot platforms|robots)",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# what the model returns
# ---------------------------------------------------------------------------------------------

class ModelFact(Quote):
    name: str = Field(description="the model's name as the paper writes it, such as OpenVLA, π0 or Octo-Base")
    aliases: list[str] = Field(default_factory=list, description="other names the pages use for the same model")
    is_vla: bool = Field(default=False, description="true only if the pages call it a vision-language-action (VLA) model")
    presented_here: bool = Field(default=False, description="true if this paper introduces the model")
    description: str = Field(description="one sentence in your own words that the quote supports")


class DatasetFact(Quote):
    name: str = Field(description="the dataset's name as the paper writes it, such as Open X-Embodiment or BridgeData V2")
    aliases: list[str] = Field(default_factory=list, description="other names the pages use for the same dataset")
    collection: list[str] = Field(default_factory=list, description="how its data was collected: labels from COLLECTION")
    collection_quote: str = Field(default="", description="a sentence copied word for word from the same page that says how the data was collected; empty when the quote already says it")
    presented_here: bool = Field(default=False, description="true if this paper introduces the dataset")
    description: str = Field(description="one sentence in your own words that the quote supports")


class TrainingFact(Quote):
    model: str = Field(description="the model that was trained")
    dataset: str = Field(description="the dataset it was trained on")
    role: str = Field(description="the role the dataset played: one label from ROLE")


class ChunkFacts(BaseModel):
    models: list[ModelFact] = Field(default_factory=list)
    datasets: list[DatasetFact] = Field(default_factory=list)
    training: list[TrainingFact] = Field(default_factory=list)


class TrialsFact(Quote):
    trials: int = Field(description="the number of trials behind each number of a column, as the quote states it")


class ColumnRead(BaseModel):
    col: str = Field(description="the column id, such as c1")
    keep: bool = Field(description="true only for a column of benchmark scores of models")
    suite: str = Field(default="", description="the SUITE label this column reports on")
    task: str = Field(default="", description="the TASK label of what the robot does in this column")
    embodiment: str = Field(default="", description="the ROBOT label of the robot evaluated")
    perturbation: str = Field(default="", description="a PERTURBATION label, or empty when the column is unperturbed")
    metric: str = Field(default="success rate (%)", description="what the numbers measure, such as success rate (%) or average length")
    what: str = Field(default="", description="the column header in a few words, such as Pick Coke Can or Average")


class RowRead(BaseModel):
    row: str = Field(description="the row id, such as r1")
    model: str = Field(description="the model whose scores the row reports; empty when the row is not a model")
    variant: str = Field(default="", description="what sets this row apart from the model's standard setup; empty for the standard model")
    suite: str = Field(default="", description="a SUITE label when the row label, not the column, names the suite (a row 'OpenVLA / Spatial'); else empty")


class TableRead(BaseModel):
    results_table: bool = Field(description="true when the table reports scores of models on LIBERO, SIMPLER, CALVIN or LIBERO-Plus")
    columns: list[ColumnRead] = Field(default_factory=list)
    rows: list[RowRead] = Field(default_factory=list)
    trials: TrialsFact | None = Field(default=None, description="the sentence that says how many trials stand behind each number, if the paper says so")


FACT_INSTRUCTIONS = """\
You read pages of a research paper about robot learning and vision-language-action (VLA) models, and you extract facts for a knowledge base whose every claim must be checkable against the paper.

Return three lists:
- models: robot policies and models that the pages describe (the paper's own model first, then models it describes in a sentence). name: as written, without citation brackets. aliases: other names the pages use for the same model (only names written on the pages). is_vla: true only if the pages say it is a vision-language-action model. presented_here: true only if this paper introduces it. description: one sentence in your own words saying what kind of model it is and how it works (not how well it scores). quote and page: one sentence copied word for word from that page that names the model and supports the description.
- datasets: collections of robot data (demonstrations, episodes, trajectories) that the pages describe. A robot, a simulator, a benchmark or a model is not a dataset. name, aliases, description (what the data is), quote and page (a sentence that names the dataset). collection: one or more labels from COLLECTION that say how the data was collected. collection_quote: the sentence of the same page that says how it was collected, if the quote does not say it.
- training: each statement that a model was pretrained, trained, fine-tuned or co-trained on a dataset: model, dataset, role (one label from ROLE), and the quote and page; the quote must name the dataset and say the model was trained on it.

Rules:
- A quote is copied exactly, character for character, from one page, inside one column of text. It is one sentence or a clause of one, at most 35 words; never join text from two places. Do not quote table rows, figure labels or captions of figures.
- Only state what the pages say. Leave a list empty rather than guess. Give at most 4 models, 3 datasets and 5 training links: the most important ones.
- Benchmarks (LIBERO, CALVIN, SIMPLER) are not datasets, unless the pages say a model was trained on their demonstrations; then name the dataset, such as "LIBERO-90" or "CALVIN".
- When a model or dataset is the same as one in KNOWN, write its name exactly as KNOWN lists it.
"""

TABLE_INSTRUCTIONS = """\
You read one table of a robot-learning paper, given as cells with column ids (c1, c2, ...) and row ids (r1, r2, ...), and you say what each column and row means, so that code can file each number as a result with its conditions. You never copy numbers; the code takes them from the cells.

results_table is true only when the table reports scores of models on a simulation benchmark: LIBERO (suites Spatial, Object, Goal, Long = LIBERO-10, LIBERO-90), SIMPLER = SimplerEnv (setups Visual Matching and Variant Aggregation, on the Google Robot or the WidowX), CALVIN (splits ABC→D, ABCD→D, D→D) or LIBERO-Plus. Tables of real-robot experiments, latency, hyperparameters or data are not results tables: return results_table false with no columns and rows.

For every column give keep. keep is false for a column that is not a score of a model (rank, latency, parameters, standard deviation, number of trials) and for a column whose meaning you cannot tell for sure. For each kept column give:
- suite: one SUITE label. A column that averages over all suites of a benchmark has the benchmark itself as its suite (LIBERO, SIMPLER, CALVIN). For SIMPLER give Visual Matching or Variant Aggregation as the header says; WidowX columns are Visual Matching.
- task: one TASK label for what the robot does in that column.
- embodiment: one ROBOT label for the robot evaluated (LIBERO and CALVIN use the Franka Emika Panda).
- perturbation: one PERTURBATION label when the column measures a perturbed condition, else empty.
  LIBERO-Plus tables have a column for each perturbation dimension: Camera, Robot (initial state), Language, Light, Background, Noise (sensor noise) and Layout (object layout). Each is suite LIBERO-Plus with the matching PERTURBATION label. A Total or average column over the dimensions is suite LIBERO-Plus with the general PERTURBATION label (Perturbation). A column of unperturbed scores, headed Original or Clean, is suite LIBERO with no perturbation.
- metric: "success rate (%)" for success rates; for CALVIN columns 1-5 "success rate of completing N tasks in a row" with N; "average length" for Avg. Len.
- what: the column header in a few words.

For every row give model: the model whose scores the row reports, written without citation brackets and without words such as (fine-tuned), (scratch) or (ours). Resolve "Ours", "Our model" or a row of the paper's own method to the paper's own model named in the prompt. Use a name from KNOWN MODELS when the row is that model. Give model "" for a row that is not one model (a heading, an empty label, an average over models). variant: what sets this row apart from the model's standard setup in this paper, such as "zero-shot", "w/o wrist camera" or "third-person image only"; "" for the standard model. When the same model appears in several rows, give each row a different variant taken from its label or its section heading.

Some tables print their rows in groups under a model heading; their labels read "<model> / <row>", such as "OpenVLA / Spatial" or "OpenVLA / Avg". For such a row, model is the model before the slash, and suite is the SUITE label the part after the slash names (Spatial is LIBERO-Spatial, Object LIBERO-Object, Goal LIBERO-Goal, Long LIBERO-Long); for an average row (Avg, Average, Mean) leave suite empty. Leave suite empty for every row of any other table. A row whose label has no model (only "Spatial" or "Avg" in a table of such groups) gets model "".

trials: if a sentence on the page, such as the caption, says how many trials stand behind each number, give that sentence copied exactly with its page and the number; else null.
"""


@dataclass
class ChunkDeps:
    evidence: Evidence
    pages: list[int]
    terms: Terms


@dataclass
class TableDeps:
    evidence: Evidence
    table: pdfread.Table
    terms: Terms


def names_in(quote: str, names: list[str]) -> bool:
    """Whether the quote writes one of the names (compared without case, spaces or punctuation)."""
    q = normalize_name(quote)
    for n in names:
        k = normalize_name(clean_name(n or ""))
        if len(k) >= 2 and k in q:
            return True
    return False


def collection_supported(terms: Terms, label: str, text: str) -> bool:
    """Whether the text says the data was collected the way a COLLECTION label says."""
    iri = terms.resolve(label, "collection", "datasets")
    if iri is None:
        return False
    pat = COLLECTION_WORDS.get(iri.rsplit("/", 1)[-1])
    return True if pat is None else bool(re.search(pat, text, re.I))


ROLE_WORDS = {
    "fine-tuning": r"fine-?tun|finetun|adapt|post-train",
    "lora-fine-tuning": r"lora|low-rank",
    "co-training": r"co-?train|jointly|together with|mixture|mix of|alongside",
    "web-data-co-fine-tuning": r"co-?fine-?tun|web|internet|vision-language data|vqa",
    "pretraining": r"pre-?train|train",
    "cross-embodiment-pretraining": r"pre-?train|train",
}


ANAPHOR = re.compile(r"(?:^|,\s*)(?:this|the)\s+(?:model|variant|policy)\b|^it\b", re.I)
ITEM_HEAD = re.compile(r"(?:^|[•·])\s*([^\s:•·]{2,40})\s*:\s+\S")
NOT_A_HEAD = re.compile(r"(?:table|figure|fig\.?|section|step|note|appendix)\b", re.I)


def referent(ev: Evidence, page: int, quote: str) -> str | None:
    """The model a training quote means when it says "This model ..." instead of naming it: the name that
    heads the list item it is in ("• OpenVLA-OFT_w: A variant of ... This model is trained from ..."), the
    last item heading in the two sentences before the quote. None when the quote names its model itself or
    no item heading comes before it."""
    if not ANAPHOR.search(quote.strip()):
        return None
    sents = ev.sentences(page)
    key = normalize_name(quote)[:60]
    for i, sent in enumerate(sents):
        if key and key in normalize_name(sent):
            at = sent.find(quote.strip()[:25])
            before = " ".join([*sents[max(0, i - 2):i], sent[:max(at, 0)]])
            heads = [h for h in ITEM_HEAD.findall(before) if not NOT_A_HEAD.match(h)]
            return heads[-1].strip() if heads else None
    return None


FROM_BASE = re.compile(r"\b(?:trained|tuned|initiali[sz]ed|starting|continued)\s+(?:on top of|from)\s+"
                       r"(?:the\s+)?(?:official\s+)?[A-Zπ]")


def role_supported(terms: Terms, label: str, quote: str) -> str | None:
    """The ROLE label a training quote supports: the label given when the quote says so; pretraining when the
    quote only says the model was trained (not fine-tuned) on the data; None when nothing fits."""
    iri = terms.resolve(label, "roles", "datasets")
    if iri is None:
        return None
    key = iri.rsplit("/", 1)[-1]
    # "trained from OpenVLA ... on LIBERO": training that starts from another model's weights is fine-tuning
    if key in ("pretraining", "cross-embodiment-pretraining", "fine-tuning") and FROM_BASE.search(quote) \
            and not re.search(r"pre-?train", quote, re.I):
        return "fine-tuning"
    if re.search(ROLE_WORDS.get(key, "."), quote, re.I):
        return label
    if key in ("fine-tuning", "lora-fine-tuning", "co-training", "web-data-co-fine-tuning") and             re.search(r"pre-?train|\btrain(ed|s|ing)?\b", quote, re.I) and not re.search(ROLE_WORDS["fine-tuning"], quote, re.I):
        return "pretraining"
    return None


GENERIC_VARIANT = re.compile(r"\b(fine-?tuned|finetuned|fine tuned|from scratch|scratch|ours|our|reproduced|"
                             r"re-?implemented|reported|official|pretrained|pre-trained|standard|default|base)\b", re.I)


def _retrying(ctx: RunContext) -> bool:
    """Whether the model gets another try; on the last one, bad items are dropped instead."""
    max_r = ctx.max_retries if isinstance(ctx.max_retries, int) else 2
    return ctx.retry < max_r


def check_quote(ev: Evidence, pages: list[int], q: Quote) -> str | None:
    """None when the quote is on its page (repairing small slips in place); else what is wrong."""
    if q.page not in pages:
        return f"page {q.page} is not one of the pages you were given ({pages}): {q.quote!r}"
    if ev.locate(q.page, q.quote):
        return None
    fixed = ev.repair(q.page, q.quote)
    if fixed:
        q.quote = fixed
        return None
    other = [p for p in ev.elsewhere(q.page, q.quote) if p in pages]
    if other:
        q.page = other[0]
        return None
    return f"page {q.page}: {q.quote[:160]!r} is not on that page word for word (or it joins two columns)"


def make_fact_agent(model, settings: dict | None = None, retries: int = 2,
                    instructions: str | None = None) -> Agent[ChunkDeps, ChunkFacts]:
    agent = Agent(model, deps_type=ChunkDeps, output_type=NativeOutput(ChunkFacts),
                  instructions=instructions or FACT_INSTRUCTIONS, retries=retries, model_settings=settings or None)

    @agent.output_validator
    def facts_are_in_the_paper(ctx: RunContext[ChunkDeps], out: ChunkFacts) -> ChunkFacts:
        ev, pages, terms = ctx.deps.evidence, ctx.deps.pages, ctx.deps.terms
        problems, keep_m, keep_d, keep_t = [], [], [], []
        for m in out.models:
            why = check_quote(ev, pages, m) if clean_name(m.name) else "a model needs a name"
            if why is None and not names_in(m.quote, [m.name, *m.aliases]):
                why = f"the quote {m.quote[:100]!r} does not name the model"
            (problems.append(f"model {m.name}: {why}") if why else keep_m.append(m))
        for d in out.datasets:
            why = check_quote(ev, pages, d) if clean_name(d.name) else "a dataset needs a name"
            if why is None and not names_in(d.quote, [d.name, *d.aliases]):
                why = f"the quote {d.quote[:100]!r} does not name the dataset"
            if why is None and not DATA_WORDS.search(d.quote + " " + d.collection_quote + " " + d.description):
                why = "the quote does not say this is a collection of robot data; a robot, simulator or benchmark is not a dataset"
            if why is None:
                bad = [c for c in d.collection if not terms.resolve(c, "collection", "datasets")]
                if bad or not d.collection:
                    why = (f"collection {bad} is not a COLLECTION label" if bad else "give at least one COLLECTION label")
            if why is None and d.collection_quote.strip():
                cq = Quote(quote=d.collection_quote, page=d.page)
                if check_quote(ev, pages, cq) is None:
                    d.collection_quote = cq.quote if cq.page == d.page else ""
                else:
                    d.collection_quote = ""
            if why is None:
                text = d.quote + " " + d.collection_quote
                ok = [c for c in d.collection if collection_supported(terms, c, text)]
                if not ok:
                    why = (f"neither the quote nor the collection_quote says the data was collected by {d.collection}; "
                           "give the sentence of the page that says how it was collected")
                else:
                    d.collection = ok
            (problems.append(f"dataset {d.name}: {why}") if why else keep_d.append(d))
        for t in out.training:
            why = check_quote(ev, pages, t)
            if why is None:
                named = referent(ev, t.page, t.quote)
                if named:
                    t.model = named  # "This model is trained ..." is the model its list item is about
            if why is None and not terms.resolve(t.role, "roles", "datasets"):
                why = f"role {t.role!r} is not a ROLE label"
            if why is None and not names_in(t.quote, [t.dataset]):
                why = f"the quote does not name the dataset {t.dataset!r}"
            if why is None and not TRAIN_WORDS.search(t.quote):
                why = "the quote does not say the model was trained on the dataset"
            if why is None:
                fixed = role_supported(terms, t.role, t.quote)
                if fixed is None:
                    why = f"the quote does not say the dataset was used for {t.role}"
                else:
                    t.role = fixed
            (problems.append(f"training {t.model} on {t.dataset}: {why}") if why else keep_t.append(t))
        if problems and _retrying(ctx):
            raise ModelRetry("Fix or drop these items and return all three lists again:\n- " + "\n- ".join(problems))
        for pr in problems:
            log(f"  dropped after the last retry: {pr[:200]}")
        return ChunkFacts(models=keep_m, datasets=keep_d, training=keep_t)

    return agent


def resolve_column(terms: Terms, c: ColumnRead) -> tuple[dict | None, str | None]:
    """The condition IRIs of a kept column, or why they cannot be found."""
    suite = terms.resolve(c.suite, "benchmarks", "robotics")
    if suite is None:
        return None, f"column {c.col}: suite {c.suite!r} is not a SUITE label"
    top = terms.top(suite)
    top_slug = top.rsplit("/", 1)[-1]
    suite_slug = suite.rsplit("/", 1)[-1]
    task = None
    if top_slug == "libero" and suite_slug in LIBERO_TASK and not c.perturbation:
        task = ROBOTICS + LIBERO_TASK[suite_slug]
    elif top_slug == "calvin":
        task = ROBOTICS + "tasks/long-horizon-manipulation"
    else:
        task = terms.resolve(c.task, "tasks", "robotics")
    if task is None:
        return None, f"column {c.col}: task {c.task!r} is not a TASK label"
    if top_slug in DEFAULT_EMBODIMENT:
        emb = ROBOTICS + "embodiments/" + DEFAULT_EMBODIMENT[top_slug]
    else:
        emb = terms.resolve(c.embodiment, "embodiments", "robotics")
    if emb is None:
        return None, f"column {c.col}: embodiment {c.embodiment!r} is not a ROBOT label"
    pert = None
    if c.perturbation.strip() and c.perturbation.strip().lower() not in ("none", "no", "clean", "original", "n/a"):
        pert = terms.resolve(c.perturbation, "perturbations", "robotics")
        if pert is None:
            return None, f"column {c.col}: perturbation {c.perturbation!r} is not a PERTURBATION label"
    return {"benchmark": top, "suite": suite, "task": task, "embodiment": emb, "perturbation": pert}, None


def make_table_agent(model, settings: dict | None = None, retries: int = 2) -> Agent[TableDeps, TableRead]:
    agent = Agent(model, deps_type=TableDeps, output_type=NativeOutput(TableRead), instructions=TABLE_INSTRUCTIONS,
                  retries=retries, model_settings=settings or None)

    @agent.output_validator
    def table_reading_is_usable(ctx: RunContext[TableDeps], out: TableRead) -> TableRead:
        t, terms, ev = ctx.deps.table, ctx.deps.terms, ctx.deps.evidence
        if not out.results_table:
            return TableRead(results_table=False)
        problems = []
        cols, rows = [], []
        for c in out.columns:
            if c.col not in t.columns:
                problems.append(f"there is no column {c.col}; the columns are {', '.join(t.columns)}")
                continue
            if not c.keep:
                continue
            _, why = resolve_column(terms, c)
            (problems.append(why) if why else cols.append(c))
        ids = {r.rid for r in t.numeric_rows()}
        grouped = {r.rid for r in t.numeric_rows() if r.grouped}
        seen: dict[tuple[str, str], str] = {}
        for r in out.rows:
            if r.row not in ids:
                problems.append(f"there is no row {r.row}")
                continue
            if r.row not in grouped:
                r.suite = ""  # only a row the reader found under a group heading names its own suite
            name = clean_name(r.model)
            if not name:
                continue
            if r.suite.strip() and terms.resolve(r.suite, "benchmarks", "robotics") is None:
                problems.append(f"row {r.row}: suite {r.suite!r} is not a SUITE label")
                continue
            key = (normalize_name(name), normalize_name(r.variant), normalize_name(r.suite))
            if key in seen:
                problems.append(f"rows {seen[key]} and {r.row} both say model {name!r} with variant {r.variant!r}; "
                                "give each a different variant from its label or section heading")
                continue
            seen[key] = r.row
            rows.append(r)
        trials = out.trials
        if trials is not None:
            pages = [p for p in (t.page - 1, t.page, t.page + 1) if 1 <= p <= ev.pages]
            why = check_quote(ev, pages, trials)
            digits = re.sub(r"[,\s]", "", trials.quote)
            if why or str(trials.trials) not in digits or trials.trials <= 0:
                if why and _retrying(ctx):
                    problems.append(f"trials: {why}")
                trials = None
        if problems and _retrying(ctx):
            raise ModelRetry("Fix these and return the whole reading again:\n- " + "\n- ".join(problems))
        return TableRead(results_table=True, columns=cols, rows=rows, trials=trials)

    return agent


# ---------------------------------------------------------------------------------------------
# the paper
# ---------------------------------------------------------------------------------------------

@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem


@dataclass
class Ingested:
    paper: Paper
    facts: list
    rows: list[str]
    checked: Checked = field(default_factory=Checked)
    usage: dict = field(default_factory=dict)


def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def library_entry(root: Path, arxiv_id: str) -> dict:
    for cand in (root.parent / "library.yaml", root / "library.yaml"):
        if cand.is_file():
            data = yaml.safe_load(cand.read_text(encoding="utf-8")) or {}
            return dict((data.get("papers") or {}).get(arxiv_id) or {})
    return {}


def body_pages(pages: list[tuple[int, str, list]]) -> list[int]:
    """The pages before the references, where the paper states its claims."""
    out = []
    for n, text, _ in pages:
        m = REFERENCES.search(text)
        out.append(n)
        if m and n > 2:
            break  # the references start on this page; the text before them still counts
    return out[:MAX_BODY]


class Usage:
    def __init__(self):
        self.requests = self.input = self.output = 0

    def add(self, result) -> None:
        u = result.usage() if callable(result.usage) else result.usage
        self.requests += u.requests
        self.input += u.input_tokens or 0
        self.output += u.output_tokens or 0

    def as_dict(self) -> dict:
        return {"requests": self.requests, "input_tokens": self.input, "output_tokens": self.output}


def _run(agent: Agent, prompt: str, instructions: str, deps, context: int, usage: Usage, what: str):
    """Run an agent on one prompt after checking that the prompt fits the context, and warn when the
    server reports far fewer prompt tokens than were sent, which means it cut the prompt."""
    sent = guard.estimate(prompt) + guard.estimate(instructions) + 600  # the output schema
    guard.check(prompt + instructions, context)
    t0 = time.time()
    try:
        result = agent.run_sync(prompt, deps=deps)
    except Exception as e:  # a model that fails on one chunk must not stop the paper
        log(f"  {what}: the model run failed ({type(e).__name__}: {str(e)[:200]}); skipped")
        return None
    usage.add(result)
    first = next((m for m in result.all_messages() if getattr(m, "usage", None) and m.usage.input_tokens), None)
    if first is not None and first.usage.input_tokens < 0.5 * sent:
        log(f"  WARNING {what}: sent about {sent} tokens but the server read {first.usage.input_tokens}; "
            "the prompt was probably cut")
    u = result.usage() if callable(result.usage) else result.usage
    log(f"  {what}: {time.time() - t0:.0f}s, {u.requests} request(s), {u.input_tokens} in, {u.output_tokens} out")
    return result.output


def known_block(reg: Registry, kind: str, limit: int = 120) -> str:
    names = sorted({e.title for e in reg.entities.values() if e.kind == kind}, key=str.lower)
    return ", ".join(names[:limit]) or "(none yet)"


TRAINING_INSTRUCTIONS = """\
You read sentences taken from a research paper about robot learning, each with its page number, and you extract which models were trained on which robot datasets, for a knowledge base whose every claim must be checkable against the paper.

Return:
- training: each sentence that says a model was pretrained, trained, fine-tuned or co-trained on a dataset: model, dataset, role (one label from ROLE), quote (the sentence, or the clause of it that says so, copied exactly) and page. The quote must name the dataset.
- datasets: each robot dataset those sentences name that is not in KNOWN DATASETS, if a sentence of the list says how its data was collected: name, aliases, description, quote and page (a sentence that names it), collection (labels from COLLECTION) and collection_quote (the sentence that says how it was collected).
- models: leave empty.

Rules:
- Copy quotes exactly from the sentences given; never join two sentences. A quote has at most 35 words.
- A benchmark is a dataset only when a sentence says a model was trained on its demonstrations, such as "LIBERO-90" or "CALVIN".
- When the paper's own model is trained ("we train our model on ..."), use the paper's own model name given in the prompt.
- When a model or dataset is the same as one in KNOWN, write its name exactly as KNOWN lists it.
- Give at most 8 training links, the clearest ones. Leave the lists empty rather than guess.
"""
TRAINING_SENTENCE = re.compile(r"\b(pre-?train\w*|train(ed|ing|s)?|fine-?tun\w*|finetun\w*|co-?train\w*)\b"
                               r"[^.]{0,120}\b(on|with|using|from)\b", re.I)
NAMED = re.compile(r"\b[A-Z][A-Za-z0-9-]*[A-Z0-9][A-Za-z0-9-]*|\bdata(set)?s?\b|demonstrations|episodes|trajectories")
MAX_TRAINING_SENTENCES = 40


def training_sentences(ev: Evidence, pages: list[int]) -> list[tuple[int, str]]:
    """The sentences of the paper that say something was trained on something, with their pages."""
    out, seen = [], set()
    for n in pages:
        for sent in ev.sentences(n):
            if len(sent) > 400 or not TRAINING_SENTENCE.search(sent) or not NAMED.search(sent):
                continue
            k = sent.lower()
            if k not in seen:
                seen.add(k)
                out.append((n, sent))
    return out[:MAX_TRAINING_SENTENCES]


def read_training(agent, ev: Evidence, pages: list[int], title: str, own: list[str], reg: Registry, terms: Terms,
                  context: int, usage: Usage) -> ChunkFacts | None:
    """One pass over the training sentences of the whole paper, the appendix included."""
    sents = training_sentences(ev, pages)
    if not sents:
        return None
    head = (f"PAPER: {title} (arXiv {ev.pdf.stem}). The paper's own model: {', '.join(own) or 'none'}.\n"
            f"KNOWN MODELS: {known_block(reg, 'model')}\n"
            f"KNOWN DATASETS: {known_block(reg, 'dataset')}\n"
            f"COLLECTION labels:\n{terms.menu('collection', 'datasets')}\n"
            f"ROLE labels:\n{terms.menu('roles', 'datasets')}\n\nSENTENCES:\n")
    lines = [f"[page {n}] {t}" for n, t in sents]
    while lines and guard.estimate(head + "\n".join(lines) + TRAINING_INSTRUCTIONS) > context * guard.SHARE * 0.8:
        lines.pop()
    used = sorted({n for n, _ in sents[:len(lines)]})
    return _run(agent, head + "\n".join(lines), TRAINING_INSTRUCTIONS, ChunkDeps(ev, used, terms), context, usage,
                f"training sentences ({len(lines)})")


def read_facts(agent, ev: Evidence, pages: list[tuple[int, str, list]], body: list[int], title: str, reg: Registry,
               terms: Terms, context: int, usage: Usage) -> list[ChunkFacts]:
    texts = {n: text for n, text, _ in pages}
    head = (f"PAPER: {title} (arXiv {ev.pdf.stem})\n"
            f"KNOWN MODELS: {known_block(reg, 'model')}\n"
            f"KNOWN DATASETS: {known_block(reg, 'dataset')}\n"
            f"COLLECTION labels:\n{terms.menu('collection', 'datasets')}\n"
            f"ROLE labels:\n{terms.menu('roles', 'datasets')}\n\n")
    out = []
    for i in range(0, len(body), FACT_PAGES):
        chunk = body[i:i + FACT_PAGES]
        text = "\n".join(f"=== page {n} ===\n{texts[n]}" for n in chunk)
        prompt = head + text
        while guard.estimate(prompt + FACT_INSTRUCTIONS) > context * guard.SHARE * 0.8 and len(text) > 2000:
            text = text[: int(len(text) * 0.85)]
            prompt = head + text
        got = _run(agent, prompt, FACT_INSTRUCTIONS, ChunkDeps(ev, chunk, terms), context, usage,
                   f"facts p{chunk[0]}-{chunk[-1]}")
        if got is not None:
            out.append(got)
    return out


def _prose_label(label: str) -> bool:
    """A row label that is a line of running text or a figure caption, not a model name."""
    words = label.split()
    return len(words) >= 6 and sum(1 for w in words if w[:1].isalpha() and w[:1].islower()) >= 3


def figure_like(t: pdfread.Table) -> bool:
    """An uncaptioned "table" that is a figure or a run of text: most of its number rows have no label (the
    ticks of a chart's axis: 100, 80, 60, ...), or a third of its labels are lines of prose."""
    num = t.numeric_rows()
    labeled = [r.label for r in num if re.search(r"[^\W\d_]", r.label or "")]
    return len(labeled) < 0.6 * len(num) or sum(map(_prose_label, labeled)) > len(labeled) / 3


def candidate_tables(pages: list[tuple[int, str, list]]) -> list[pdfread.Table]:
    out = []
    seen: dict[str, int] = {}
    for _, _, tables in pages:
        for t in tables:
            # a table continued on a later page ("Table 10 (continued)") keeps its label; its rows get their own slug
            s = table_slug(t)
            seen[s] = seen.get(s, 0) + 1
            if seen[s] > 1:
                t.continued = seen[s]
    for _, _, tables in pages:
        for t in tables:
            blob = " ".join([t.caption, *t.header_lines, *t.columns.values(), *(r.label for r in t.rows)])
            heads = " ".join([*t.header_lines, *t.columns.values()])
            if not BENCHMARK_WORDS.search(blob) and len(set(PERTURBATION_HEADERS.findall(heads))) < 3:
                continue
            if len(t.numeric_rows()) < 2 or not any(r.label.strip() for r in t.numeric_rows()):
                continue
            if not t.label and figure_like(t):
                continue
            out.append(t)
    out.sort(key=lambda t: not t.label)  # captioned tables first; figures read as tables have no caption
    return out[:MAX_TABLES]


OURS = re.compile(r"\((?:ours|our method|our model)\)", re.I)
OURS_ROW = re.compile(r"(?:ours|our method|our model)", re.I)
BASELINE = re.compile(r"baseline\s*\(([^)]{2,40})\)", re.I)
PT_TAG = re.compile(r"\((\+\s?[A-Za-z][\w-]{0,12})\)")


def own_from_tables(tables: list[pdfread.Table], reg: Registry) -> list[str]:
    """The paper's own model, read from the rows its tables mark "(ours)": the name before the first
    parenthesis, as a known model or a usable name. Used when the facts gave no model presented here."""
    out: list[str] = []
    for t in tables:
        for r in t.rows:
            if not OURS.search(r.label or ""):
                continue
            name = clean_name(re.split(r"\s*\(", r.label, maxsplit=1)[0])
            e = reg.find(name, "model") or (reg.find(name[:-1], "model") if name.endswith("s") else None)
            if e is not None:  # "RoboVLMs (Ours)" is the row RoboVLM
                out.append(e.title)
            elif usable_name("model", name) and normalize_name(name) not in GENERIC:
                out.append(name)
    return list(dict.fromkeys(out))[:2]


def read_tables(agent, ev: Evidence, tables: list[pdfread.Table], title: str, own: list[str], reg: Registry,
                terms: Terms, context: int, usage: Usage) -> list[tuple[pdfread.Table, TableRead]]:
    menus = (f"SUITE labels:\n{terms.menu('benchmarks', 'robotics')}\n"
             f"TASK labels:\n{terms.menu('tasks', 'robotics')}\n"
             f"ROBOT labels:\n{terms.menu('embodiments', 'robotics')}\n"
             f"PERTURBATION labels:\n{terms.menu('perturbations', 'robotics')}\n")
    out = []
    own_txt = ", ".join(own) or 'none (this paper presents no model of its own; give model "" for a row named Ours)'
    for t in tables:
        prompt = (f"PAPER: {title} (arXiv {ev.pdf.stem}). The paper's own model: {own_txt}.\n"
                  f"KNOWN MODELS: {known_block(reg, 'model')}\n{menus}\n{t.render()}\n")
        if guard.estimate(prompt + TABLE_INSTRUCTIONS) > context * guard.SHARE * 0.7:
            log(f"  table {t.tid}: too large for one prompt; skipped")
            continue
        got = _run(agent, prompt, TABLE_INSTRUCTIONS, TableDeps(ev, t, terms), context, usage,
                   f"table {t.tid} ({t.label or 'no caption'})")
        if got is not None and got.results_table:
            out.append((t, got))
    return out


# ---------------------------------------------------------------------------------------------
# merging facts into rows
# ---------------------------------------------------------------------------------------------

ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman(s: str) -> int | None:
    if not s or any(c not in ROMAN for c in s):
        return None
    total = 0
    for a, b in zip(s, s[1:] + " "):
        v = ROMAN[a]
        total += -v if b in ROMAN and ROMAN[b] > v else v
    return total


def table_slug(t: pdfread.Table) -> str:
    if t.label:
        num = t.label.split()[-1].rstrip(".:")
        r = roman(num)
        cont = getattr(t, "continued", 0)
        pre = "extended-" if t.label.startswith("Extended") else "supplementary-" if t.label.startswith("Supplementary") else ""
        return (f"{pre}table-{r if r else slug(num)}" + (f"-part-{t.part}" if t.part > 1 else "")
                + (f"-continued-{cont}" if cont > 1 else ""))
    return t.tid


@dataclass
class Rows:
    """The rows one ingest writes, by class, keyed by IRI."""

    by_class: dict[str, dict[str, dict]] = field(default_factory=lambda: {k: {} for k in CLASS})

    def put(self, kind: str, row: dict) -> None:
        cur = self.by_class[kind].get(row["iri"])
        if cur is None:
            self.by_class[kind][row["iri"]] = row
        else:
            cur.update({k: v for k, v in row.items() if v is not None})


COLLECTION_ORDER = [  # the most specific first; each needs words that say how the data was gathered
    ("teleoperation", r"tele-?operat|teleop|\bVR\b|virtual reality|spacemouse|space mouse|joystick|puppet|leader arm|"
                      r"remote(ly)? control"),
    ("scripted-policy", r"script(ed)? (policy|policies|controller)|scripted|motion planner|hand-?(designed|crafted|coded) polic"),
    ("simulated", r"(collected|generated|gathered|recorded) (entirely |purely |only )?in simulation|"
                  r"simulated (demonstrations|episodes|trajectories|data)"),
    ("programmatically-generated", r"procedurally generated|programmatically generated|automatically generated"),
    ("human-collected", r"human (demonstrat|operator|teleop|collect)|collected by (human|people|operators)|"
                        r"human-collected|demonstrations (provided|collected) by"),
    ("cross-embodiment-pooling", r"(\d+|multiple|many|different|diverse) (robot )?(embodiments|robot types|robot platforms|robots)"
                                 r"[^.]{0,60}(pool|aggregat|combin|collect|merg|unif|from)|"
                                 r"(pool|aggregat|combin|merg|unif)[^.]{0,60}(embodiments|robot types|robot platforms)"),
]


TRIALS_PER_SUITE = re.compile(r"\b(\d[\d,]*)\s+(?:trials|episodes|rollouts)\s+(?:for each|per)\s+task suite", re.I)
TRIALS_OVER_SUITES = re.compile(r"\bevaluated on (?:the )?(?:four |4 )?task suites over (\d[\d,]*) (?:trials|episodes)", re.I)
TRIALS_TOTAL = re.compile(r"\b(\d[\d,]*) total (?:trials|episodes|rollouts) per statistic", re.I)
TRIALS_SUBJECT = re.compile(r"^(\S+) results from this work\b")


def trials_by_code(ev: Evidence, t: pdfread.Table) -> tuple[int, int, str, str] | None:
    """A sentence on the table's page that says how many trials stand behind each number of a LIBERO task suite:
    (trials, page, sentence, subject). Found by code, so it never guesses. Only these forms count:
    "500 trials for each task suite", "evaluated on four task suites over 500 trials", and, when the numbers
    are averages over seeds, only a sentence that also states the total ("1500 total trials per statistic").
    subject is the model a sentence such as "OpenVLA results from this work ..." limits itself to, else ""."""
    for sent in ev.sentences(t.page):
        m = TRIALS_PER_SUITE.search(sent) or TRIALS_OVER_SUITES.search(sent)
        if m is None or len(sent) > 400:
            continue
        if re.search(r"\bseeds?\b", sent, re.I):
            total = TRIALS_TOTAL.search(sent)
            if total is None:
                continue  # 500 trials per seed, averaged over seeds: the number behind each value is not stated
            k = int(total.group(1).replace(",", ""))
        else:
            k = int(m.group(1).replace(",", ""))
        if k > 0 and ev.locate(t.page, sent):
            subj = TRIALS_SUBJECT.match(sent)
            return k, t.page, sent, subj.group(1) if subj else ""
    return None


def trials_apply(found: tuple[int, int, str, str] | None, cond: dict, model_title: str) -> bool:
    """Whether a sentence trials_by_code found holds for this result: a LIBERO task suite (not the average over
    suites), no perturbation, and the sentence's subject model, if it names one."""
    if found is None or not str(cond.get("benchmark") or "").endswith("/benchmarks/libero"):
        return False
    if cond.get("suite") == cond.get("benchmark") or cond.get("perturbation"):
        return False
    subj = found[3]
    return not subj or normalize_name(model_title).startswith(normalize_name(subj))


COLLECT_VERB = re.compile(r"collect|gather|record|crowdsourc|contain|consist|compris|teleoperat", re.I)


def infer_collection(ev: Evidence, terms: Terms, names: list[str]) -> tuple[str, int, str] | None:
    """A sentence of the paper that names the dataset and says how its data was collected: the COLLECTION
    term, the page and the sentence. Found by code, so it never guesses: no such sentence, no row."""
    for slug_, pat in COLLECTION_ORDER:
        iri = next((t.iri for t in terms.of("collection", "datasets") if t.iri.rsplit("/", 1)[-1] == slug_), None)
        if iri is None:
            continue
        for n in range(1, ev.pages + 1):
            for sent in ev.sentences(n):
                if len(sent) > 350 or not names_in(sent, names) or not re.search(pat, sent, re.I):
                    continue
                if not COLLECT_VERB.search(sent):
                    continue
                if ev.locate(n, sent):
                    return iri, n, sent
    return None


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


METRIC_NAME = re.compile(r"^(mmrv|success rates?|sr|pearson\b.*|ranking violation.*|average|avg\.?|mean)$", re.I)


def not_a_model(name: str, terms: Terms) -> bool:
    """A benchmark (SIMPLER, LIBERO) or a metric (MMRV) the model named as a model: never a model row."""
    n = name.strip()
    return bool(n) and (terms.resolve(n, "benchmarks") is not None or METRIC_NAME.match(n) is not None)


def _alias_ok(alias: str, paper_text: str) -> bool:
    k = normalize_name(alias)
    return len(k) >= 2 and k in paper_text


def build_rows(ctx: Context, paper: Paper, ev: Evidence, terms: Terms, reg: Registry, facts: list[ChunkFacts],
               readings: list[tuple[pdfread.Table, TableRead]], title: str, version: str, paper_text: str) -> Rows:
    rows = Rows()
    arxiv = paper.arxiv_id
    paper_iri = ctx.iri_base + f"papers/{arxiv}"
    rows.put("paper", {"iri": paper_iri, "title": title, "arxiv_id": arxiv, "version": version, "media": paper.sha256})
    if reg.find(title) is None and reg.taken(title) is None:
        reg._add(Entity("paper", paper_iri, title, [], None))

    def entity(kind: str, name: str) -> Entity | None:
        name = clean_name(name)
        if "," in name:
            # "Robotics Diffusion Transformer, RDT": one entity named two ways
            parts = [p.strip() for p in name.split(",") if p.strip()]
            found = [e for e in (reg.find(p, kind) or reg.by_acronym(p, kind) for p in parts) if e is not None]
            if found:
                return found[0]
            name = max(parts, key=len) if parts else name
        if kind == "model" and not_a_model(name, terms):
            return None
        e = reg.find(name, kind)
        if e is not None:
            return e
        e = reg.loose(name, kind)  # "OpenX dataset" is Open X-Embodiment: a known name without "dataset"
        if e is not None:
            return e
        if not usable_name(kind, name):
            return None
        e = reg.by_acronym(name, kind)
        if e is not None:
            if _alias_ok(name, paper_text):
                reg.add_alias(e, name)
            return e
        if reg.taken(name) is not None and reg.taken(name).kind != kind:
            other = reg.find(name + (" model" if kind == "model" else " dataset"), kind)
            if other is not None:
                return other
        return reg.new(kind, name)

    def touch(e: Entity, **cols) -> None:
        """Columns to set on an entity's row: all of them for a new row, only missing ones for a stored row."""
        for k, v in cols.items():
            if v in (None, "", []):
                continue
            if e.stored is None:
                e.patch.setdefault(k, v)
            elif e.stored.get(k) in (None, "", []) and k not in e.patch:
                e.patch[k] = v

    trained_names = {normalize_name(clean_name(t.dataset)) for chunk in facts for t in chunk.training}

    # models and datasets stated in sentences
    for chunk in facts:
        for m in chunk.models:
            e = entity("model", m.name)
            if e is None:
                continue
            ref = ev.quote_ref(m.page, m.quote, f"model {e.title}") if (e.stored is None or not e.stored.get("evidence")) and "evidence" not in e.patch else None
            if ref is not None:
                touch(e, description=m.description.strip(), evidence=[ref])
            if m.is_vla:
                touch(e, model_class=VLA_TERM)
            for a in [m.name, *m.aliases]:
                if normalize_name(clean_name(a)) != normalize_name(e.title) and _alias_ok(clean_name(a), paper_text):
                    reg.add_alias(e, a)
        for d in chunk.datasets:
            if (terms.resolve(clean_name(d.name), "benchmarks") is not None and reg.find(d.name, "dataset") is None
                    and normalize_name(clean_name(d.name)) not in trained_names):
                continue  # a benchmark is a dataset only when the paper trains a model on its demonstrations
            e = entity("dataset", d.name)
            if e is None:
                continue
            coll = [terms.resolve(c, "collection", "datasets") for c in d.collection]
            coll = list(dict.fromkeys(c for c in coll if c))
            if e.stored is None and not coll:
                continue
            ref = ev.quote_ref(d.page, d.quote, f"dataset {e.title}") if (e.stored is None or not e.stored.get("evidence")) and "evidence" not in e.patch else None
            if ref is not None:
                refs = [ref]
                if d.collection_quote.strip() and norm_text(d.collection_quote) != norm_text(d.quote):
                    cref = ev.quote_ref(d.page, d.collection_quote, f"dataset {e.title}: how it was collected")
                    if cref is not None:
                        refs.append(cref)
                touch(e, description=d.description.strip(), evidence=refs)
            touch(e, collection=coll)
            for a in [d.name, *d.aliases]:
                if normalize_name(clean_name(a)) != normalize_name(e.title) and _alias_ok(clean_name(a), paper_text):
                    reg.add_alias(e, a)

    # training links
    for chunk in facts:
        for t in chunk.training:
            m = entity("model", t.model)
            d = reg.find(t.dataset, "dataset")
            if d is None:
                d = entity("dataset", t.dataset)
                if d is not None and d.stored is None and not d.patch.get("collection"):
                    # A dataset named only in a training sentence: its row needs a sentence of the paper
                    # that names it and says how its data was collected.
                    found = infer_collection(ev, terms, [d.title, t.dataset])
                    if found is not None:
                        label_iri, page, quote = found
                        cref = ev.quote_ref(page, quote, f"dataset {d.title}: how it was collected")
                        if cref is not None:
                            d.patch.update({"collection": [label_iri], "evidence": [cref]})
                    if not d.patch.get("collection"):
                        reg.entities.pop(d.iri, None)
                        reg.index = {k: v for k, v in reg.index.items() if v != d.iri}
                        d = None
            role = terms.resolve(t.role, "roles", "datasets")
            if m is None or d is None or role is None:
                why = ("no model" if m is None else "no dataset row (no sentence says how its data was collected)"
                       if d is None else f"role {t.role!r}")
                log(f"  training link {t.model} -> {t.dataset} dropped: {why}")
                continue
            iri = ctx.iri_base + f"trained-on/{m.iri.rsplit('/', 1)[-1]}/{d.iri.rsplit('/', 1)[-1]}"
            if iri in rows.by_class["trained_on"] or _exists(ctx, "trained_on", iri):
                continue
            ref = ev.quote_ref(t.page, t.quote, f"{m.title} trained on {d.title}")
            if ref is None:
                continue
            rows.put("trained_on", {"iri": iri, "model": m.iri, "dataset": d.iri, "role": role, "evidence": [ref]})

    # results from tables
    for t, reading in readings:
        tslug = table_slug(t)
        caption_ref = None
        first = re.split(r"(?<=[.])\s", t.caption, maxsplit=1)[0] if t.caption else ""
        if first and len(first) > 12:
            caption_ref_box = ev.locate(t.page, first)
            if caption_ref_box:
                caption_ref = {"sha256": paper.sha256, "page": t.page, "quote": first, "bbox": caption_ref_box}
        trials_ref = None
        if reading.trials is not None:
            trials_ref = {"sha256": paper.sha256, "page": reading.trials.page, "quote": reading.trials.quote,
                          "bbox": ev.locate(reading.trials.page, reading.trials.quote)}
            if trials_ref["bbox"] is None:
                trials_ref = None
        found = None if trials_ref is not None else trials_by_code(ev, t)
        code_ref = None
        if found is not None:
            code_ref = {"sha256": paper.sha256, "page": found[1], "quote": found[2], "bbox": ev.locate(found[1], found[2])}
        by_row = {r.rid: r for r in t.numeric_rows()}
        col_slugs: dict[str, str] = {}
        for c in reading.columns:
            suite_slug = slug(terms.label(terms.resolve(c.suite, "benchmarks", "robotics")))
            pert = terms.resolve(c.perturbation, "perturbations", "robotics") if c.perturbation.strip() else None
            base = slug(terms.label(pert)) if pert else suite_slug  # a perturbed column is named by its perturbation
            # a perturbed column is named by its perturbation alone, so that the same column has the same name on
            # every page of a table however the header is worded ("Camera", "Camera Perturbation Score")
            s = base if pert else (slug(c.what) if c.what.strip() else base)
            if col_key(s) == s and set(s.split("-")) <= COL_NOISE | {"x"}:
                s = base  # a header such as "SR (%)" says nothing; the perturbation or the suite names the column
            if s in col_slugs.values():
                s = f"{s}-{c.col}"
            col_slugs[c.col] = s
        # a variant that only says the model was fine-tuned or trained from scratch is the paper's standard
        # setup, unless another row of the same model in the table is then the same setup
        # a row labelled "Ours" that the reader left out (it is told to give no model for it when the paper
        # presents none) still goes to the caption-baseline rule below
        seen_rows = {r.row for r in reading.rows}
        for tr in t.numeric_rows():
            if tr.rid not in seen_rows and OURS_ROW.fullmatch((tr.label or "").strip()):
                reading.rows.append(RowRead(row=tr.rid, model=""))
        plain: dict[str, str] = {}
        counts: dict[tuple[str, str], int] = {}
        for r in reading.rows:
            # citation brackets and a column name the model tacked on ("FAST (fine-tuned) [38] - Average") are
            # not part of what sets the row apart
            r.variant = re.sub(r"\s*\[[\d,\s–-]*\]", "", r.variant)
            r.variant = re.sub(r"\s*[-–]\s*(average|avg\.?|mean|spatial|object|goal|long|total)\s*$", "", r.variant,
                               flags=re.I).strip()
            v = GENERIC_VARIANT.sub("", r.variant)
            v = "" if not re.sub(r"[^a-z0-9]", "", v.lower()) else r.variant
            plain[r.row] = v
            k = (normalize_name(clean_name(r.model)), normalize_name(v))
            counts[k] = counts.get(k, 0) + 1
        for r in reading.rows:
            if counts[(normalize_name(clean_name(r.model)), normalize_name(plain[r.row]))] == 1:
                r.variant = plain[r.row]
        for r in reading.rows:
            if r.row in by_row and by_row[r.row].grouped and " / " not in by_row[r.row].label:
                continue  # a group whose heading was printed on another page: its model is not on this page
            rest = re.sub(r"[()]", " ", GENERIC_VARIANT.sub("", r.variant)).strip(" +,;-")
            if rest and len(rest.split()) == 1:
                # "π0" with variant "FAST" is the known model π0-FAST, printed as "π0 + FAST"; "OpenVLA" with
                # variant "OFT_m" is OpenVLA-OFT with variant "m", printed as "OpenVLA-OFT_m"
                head = rest.split("_", 1)[0]
                for word, left in ((rest, ""), (head, rest[len(head):].lstrip("_"))):
                    cands = (f"{r.model}-{word}", f"{r.model} {word}", f"{r.model}+{word}")
                    e2 = next((e for e in (reg.find(c, "model") for c in cands) if e is not None), None)
                    if e2 is not None:
                        r.model, r.variant = e2.title, left
                        break
            m = entity("model", r.model)
            if m is None and r.row in by_row and OURS_ROW.fullmatch(by_row[r.row].label.strip()):
                # the row of the method of a paper that presents no model ("Ours" in a benchmark paper) is a
                # variant of the baseline model its caption names: "improvements over the baseline (OpenVLA-OFT_m)"
                b = BASELINE.search(t.caption or "")
                e3 = reg.find(clean_name(b.group(1)), "model") if b else None
                if e3 is not None:
                    tag = PT_TAG.search(t.caption)
                    r.model = e3.title
                    r.variant = f"{tag.group(1).replace(' ', '')} (this paper's method)" if tag else "this paper's method"
                    m = entity("model", r.model)
            if m is None or r.row not in by_row:
                continue
            row = by_row[r.row]
            row_suite = (terms.resolve(r.suite, "benchmarks", "robotics")
                         if r.suite.strip() and row.grouped else None)
            if row.grouped and " / " in row.label:
                # the part after the slash names the row's suite or its average, not a variant of the model
                part = normalize_name(row.label.split(" / ", 1)[1])
                if normalize_name(r.variant) in {part, "spatial", "object", "goal", "long", "avg", "average", "mean"}:
                    r.variant = ""
            if m.stored is None and "evidence" not in m.patch and names_in(row.label, [m.title, r.model]):
                # a model named only in a table: its evidence is its name as the table prints it
                for text in dict.fromkeys([row.label.strip(), clean_name(row.label)]):
                    lref = ev.quote_ref(t.page, text, f"model {m.title} in {t.label or 'a table'}") if text else None
                    if lref is not None:
                        m.patch["evidence"] = [lref]
                        break
            if t.part > 1 and not r.variant.strip():
                # a later block of a table is another setup, never the model's standard one
                r.variant = f"part {t.part} of {t.label}" + (f", {t.part_heading[:90]}" if t.part_heading else "")
            vslug = slug(r.variant)[:60].strip("-") if r.variant.strip() else "standard"
            for c in reading.columns:
                if row_suite is not None:
                    # the row names the suite (a group of rows under a model heading): it replaces the column's
                    c = c.model_copy(update={"suite": terms.label(row_suite)})
                cond, why = resolve_column(terms, c)
                cell = row.values.get(c.col)
                if cond is None or cell is None:
                    continue
                value = pdfread.cell_value(cell.text)
                if value is None:
                    continue
                cslug = col_slugs[c.col] if row_suite is None else f"{slug(terms.label(row_suite))}-{col_slugs[c.col]}"
                iri = ctx.iri_base + f"results/{arxiv}/{tslug}/{m.iri.rsplit('/', 1)[-1]}/{vslug}/{cslug}"
                if iri in rows.by_class["result"]:
                    continue
                vref = ev.value_ref(t.page, value, cell.box, f"{tslug} {m.title} {c.what}")
                if vref is None:
                    continue
                evidence = [vref]
                is_avg = cond["suite"] == cond["benchmark"]
                use_trials = trials_ref is not None and not is_avg
                n_trials = reading.trials.trials if use_trials else None
                if use_trials:
                    evidence.append(trials_ref)
                    ev.marks.append(_mark(trials_ref, f"{tslug} trials"))
                elif code_ref is not None and trials_apply(found, cond, m.title):
                    use_trials, n_trials = True, found[0]
                    evidence.append(code_ref)
                    ev.marks.append(_mark(code_ref, f"{tslug} trials"))
                if caption_ref is not None:
                    evidence.append(caption_ref)
                    ev.marks.append(_mark(caption_ref, f"{tslug} caption"))
                what = c.what.strip()
                suite_label = terms.label(cond["suite"])
                title_txt = f"{m.title} on {suite_label}"
                if what and normalize_name(what) not in normalize_name(suite_label):
                    title_txt += f", {what}"
                if cond["perturbation"]:
                    title_txt += f", under {terms.label(cond['perturbation']).lower()} perturbation"
                if r.variant.strip():
                    title_txt += f" ({r.variant.strip()})"
                title_txt += f" [{t.label or 'table'} of arXiv {arxiv}]"
                rows.put("result", {
                    "iri": iri, "title": title_txt, "model": m.iri, "task": cond["task"],
                    "benchmark": cond["benchmark"], "suite": cond["suite"], "embodiment": cond["embodiment"],
                    "perturbation": cond["perturbation"],
                    "trials": n_trials,
                    "trials_reported": bool(use_trials), "value": float(value), "metric": c.metric.strip() or "success rate (%)",
                    "evidence": evidence})

    # entities: new rows in full, stored rows as patches
    for e in reg.entities.values():
        if e.kind == "paper":
            continue
        if e.stored is None:
            if e.kind == "dataset" and not e.patch.get("collection"):
                continue  # a dataset needs its collection method; without one it gets no row
            if e.kind == "model" and not _referenced(e, rows) and not e.patch:
                continue
            rows.put(e.kind, {"iri": e.iri, "title": e.title, "aliases": e.aliases or None, **e.patch})
        else:
            patch = dict(e.patch)
            if list(e.aliases) != list(e.stored.get("aliases") or []):
                patch["aliases"] = list(e.aliases)
            if patch:
                rows.put(e.kind, {"iri": e.iri, **patch})
    # drop links to datasets or models that get no row
    have = set(rows.by_class["model"]) | set(rows.by_class["dataset"]) | {e.iri for e in reg.entities.values() if e.stored}
    rows.by_class["trained_on"] = {k: v for k, v in rows.by_class["trained_on"].items()
                                   if v["model"] in have and v["dataset"] in have}
    rows.by_class["result"] = {k: v for k, v in rows.by_class["result"].items() if v["model"] in have}
    for kind in ("model", "dataset"):
        for iri, row in list(rows.by_class[kind].items()):
            if row.get("aliases") is None:
                row.pop("aliases", None)
    return rows


def _mark(ref: dict, comment: str):
    from .evidence import Mark
    return Mark(ref["page"], ref.get("quote") or ref.get("value"), comment, ref["bbox"])


def _referenced(e: Entity, rows: Rows) -> bool:
    return any(r.get("model") == e.iri for kind in ("trained_on", "result") for r in rows.by_class[kind].values())


def _exists(ctx: Context, table: str, iri: str) -> bool:
    return ctx.lake.con.execute(f'SELECT count(*) FROM "{table}" WHERE iri = ?', [iri]).fetchone()[0] > 0


# ---------------------------------------------------------------------------------------------
# contested claims
# ---------------------------------------------------------------------------------------------

def _scale(metric: str, v: float, other: float) -> float:
    return v * 100 if v <= 1.0 and other > 1.0 and "length" not in metric.lower() else v


COL_NOISE = {"sr", "success", "rate", "rates", "libero", "simpler", "simplerenv", "calvin", "vm", "va", "visual",
             "matching", "variant", "aggregation", "google", "robot", "widowx", "bridge", "task", "tasks", "suite",
             "pct", "percent", "avg", "average", "mean", "overall", "total", "the", "of", "on", "in", "and"}


def col_key(column: str) -> str:
    """A column of a results table by its distinctive words, so "Spatial", "LIBERO-Spatial SR (%)" and
    "Spatial SR" are the same column; an average column is "average"."""
    words = [w for w in column.split("-") if w]
    # "Original" and "Clean" columns of a perturbation study are the unperturbed average over the suites
    avg = any(w in ("avg", "average", "mean", "overall", "original", "clean", "unperturbed") for w in words)
    words = [w for w in words if w not in ("original", "clean", "unperturbed")]
    rest = [w for w in words if w not in COL_NOISE and not re.fullmatch(r"c\d+", w)]
    return "-".join(rest) if rest else ("average" if avg else column)


def metric_key(metric: str | None) -> str:
    m = (metric or "").lower()
    if "length" in m or "len" in m.split():
        return "length"
    n = re.search(r"\b([1-5])\b", m)
    if "row" in m and n:
        return f"chain-{n.group(1)}"
    return "success"


def _paper_of_result(iri: str) -> str | None:
    m = re.search(r"/results/([^/]+)/", iri)
    return m.group(1) if m else None


def contests(ctx: Context, rows: Rows, arxiv: str) -> None:
    """A contested row for each new result whose number differs from an older paper's number for the
    same model, under the same conditions and column, both in the model's standard setup. The claim is
    the older statement, disputed by the new one."""
    cur = ctx.lake.con.execute("SELECT iri, model, task, benchmark, suite, embodiment, perturbation, metric, value "
                               "FROM results")
    old = [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]

    def key(r: dict):
        parts = r["iri"].rsplit("/", 6)
        # .../results/<arxiv>/<table>/<model>/<variant>/<column>
        if len(parts) < 7:
            return None
        _, paper, _table, _model, variant, column = parts[-6:]
        if variant != "standard":
            return None
        return (r["model"], r["task"], r["benchmark"], r["suite"], r["embodiment"], r["perturbation"],
                col_key(column), metric_key(r["metric"])), paper

    older: dict[tuple, list[dict]] = {}
    reported: dict[tuple, list[float]] = {}  # every number an older paper reports for a model on a suite
    for r in old:
        paper = _paper_of_result(r["iri"])
        if paper and paper < arxiv:
            reported.setdefault((r["model"], r["suite"], r["perturbation"], metric_key(r["metric"])), []).append(r["value"])
        k = key(r)
        if k and k[1] < arxiv:
            older.setdefault(k[0], []).append({**r, "paper": k[1]})
    for iri, r in list(rows.by_class["result"].items()):
        k = key(r)
        if not k or k[0] not in older:
            continue
        # the earliest paper that states a number for these conditions makes the claim
        first = sorted(older[k[0]], key=lambda x: (x["paper"], x["iri"]))[0]
        a = _scale(r["metric"], first["value"], r["value"])
        b = _scale(r["metric"], r["value"], first["value"])
        if abs(a - b) <= 0.051:
            continue
        same = reported.get((r["model"], r["suite"], r["perturbation"], metric_key(r["metric"])), [])
        if any(abs(_scale(r["metric"], v, r["value"]) - b) <= 0.051 for v in same):
            continue  # an older paper reports this very number for the model on this suite: a copy, not a dispute
        cid = ctx.iri_base + "contested/" + iri[len(ctx.iri_base + "results/"):] + "/vs/" + first["paper"]
        old_ev = json.loads(ctx.lake.con.execute("SELECT evidence FROM results WHERE iri = ?", [first["iri"]]).fetchone()[0])
        rows.put("contested", {
            "iri": cid,
            "claim": f"{first['iri']}#evidence/0",
            "disputed_by": [f"{iri}#evidence/0"],
            "evidence": [old_ev[0], r["evidence"][0]],
        })


# ---------------------------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------------------------

def submit_rows(ctx: Context, rows: Rows) -> list[str]:
    """UpsertObjects for each class in turn, a dry run first. Returns the rows written as <table>/<iri>."""
    written = []
    for kind in ("paper", "model", "dataset", "trained_on", "result", "contested"):
        batch = list(rows.by_class[kind].values())
        if not batch:
            continue
        params = {"class_iri": CLASS[kind], "rows": batch}
        try:
            plan = UpsertObjects().dry_run(ctx, params)
        except Failed as e:
            bad = {m.group(1) for m in (re.match(r"^row (\S+): ", x) for x in e.messages) if m}
            log(f"  {kind}: {len(e.messages)} row(s) refused, dropped: " + "; ".join(e.messages[:5]))
            batch = [r for r in batch if r["iri"] not in bad]
            if not batch:
                continue
            params = {"class_iri": CLASS[kind], "rows": batch}
            plan = UpsertObjects().dry_run(ctx, params)
        if not plan.row_edits:
            continue
        UpsertObjects().submit(ctx, params, plan)
        written += [f"{TABLE_OF[kind]}/{e.iri}" for e in plan.row_edits]
        log(f"  {kind}: {sum(1 for e in plan.row_edits if e.op == 'insert')} inserted, "
            f"{sum(1 for e in plan.row_edits if e.op == 'update')} updated")
    return written


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()


def ingest(ctx: Context, pdf: Path, model, settings: dict | None, context: int, origin: str | None = None,
           version: str | None = None) -> Ingested:
    pdf = Path(pdf).absolute()
    t0 = time.time()
    paper = register(ctx, pdf, origin)
    root = Path(ctx.root)
    entry = library_entry(root, paper.arxiv_id)
    terms = load_terms(root)
    reg = Registry(ctx)
    ev = Evidence(pdf, paper.sha256)
    usage = Usage()
    try:
        log(f"ingest {paper.arxiv_id}: reading {ev.pages} pages")
        pages = pdfread.read_pages(pdf)
        body = body_pages(pages)
        paper_text = normalize_name(" ".join(text for _, text, _ in pages))
        title = entry.get("title") or _title_from_page(pages)
        version = version or entry.get("version") or ""
        fact_agent = make_fact_agent(model, settings, retries=1)
        facts = read_facts(fact_agent, ev, pages, body, title, reg, terms, context, usage)
        own = [clean_name(m.name) for f in facts for m in f.models if m.presented_here]
        if not own and ":" in title:
            prefix = title.split(":")[0].strip()
            data_names = {normalize_name(d.name) for f in facts for d in f.datasets}
            if (terms.resolve(prefix, "benchmarks") is None and reg.find(prefix, "dataset") is None
                    and normalize_name(prefix) not in data_names):
                own = [prefix]
        own = list(dict.fromkeys(o for o in own if o and not not_a_model(o, terms)))[:3]
        try:  # the training pass: every training sentence of the paper, appendix included
            train_agent = make_fact_agent(model, settings, retries=1, instructions=TRAINING_INSTRUCTIONS)
            extra = read_training(train_agent, ev, [n for n, _, _ in pages], title, own, reg, terms, context, usage)
            if extra is not None:
                extra.models = []
                facts.append(extra)
        except Exception as e:  # noqa: BLE001 - the pass adds links; it never stops the paper
            log(f"  training pass skipped: {type(e).__name__}: {e}")
        tables = candidate_tables(pages)
        if not own:
            own = own_from_tables(tables, reg)
        log(f"  {len(tables)} candidate results table(s); the paper's model: {', '.join(own) or '?'}")
        table_agent = make_table_agent(model, settings)
        readings = read_tables(table_agent, ev, tables, title, own, reg, terms, context, usage)
        rows = build_rows(ctx, paper, ev, terms, reg, facts, readings, title, version, paper_text)
        contests(ctx, rows, paper.arxiv_id)
        # highlights first, then the annotated copy, then the rows that cite it
        dst = root / "annotated" / pdf.name
        found = ev.write_highlights(dst)
        if found and not all(found):
            log(f"  {found.count(False)} highlight(s) not found; their rows are dropped")
        if dst.exists():
            RegisterMedia().submit(ctx, {"path": f"annotated/{pdf.name}", "origin": "highlights by kdb ingest",
                                         "annotates": paper.sha256})
        written = submit_rows(ctx, rows)
        checked = check(ctx, written)
        log(f"ingest {paper.arxiv_id}: {len(written)} row edits in {time.time() - t0:.0f}s; "
            f"{usage.requests} requests, {usage.input} input and {usage.output} output tokens")
        return Ingested(paper, facts, written, checked, usage.as_dict())
    finally:
        ev.close()


def _title_from_page(pages) -> str:
    first = pages[0][1].strip().splitlines() if pages else []
    return first[0][:200] if first else "untitled"

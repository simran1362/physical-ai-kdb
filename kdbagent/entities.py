"""The papers, models and datasets already in the lake, so a new paper links to them instead of making new rows.

Each paper, model and dataset has exactly one row, and no two rows of the three tables share a title
or an alias once normalized (project.entity). The registry holds every name of every row, and the
rows this ingest is about to add, so a name resolves to one row whichever table it is in.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field

from kdb_tools.validate import normalize_name

TABLES = {"paper": "papers", "model": "models", "dataset": "datasets"}
GENERIC = {normalize_name(x) for x in (
    "ours", "our model", "our method", "our approach", "ours (full)", "the model", "model", "policy", "baseline",
    "baselines", "method", "this work", "we", "it", "dataset", "data", "the dataset", "our dataset", "vla", "vlas",
    "robot", "robots", "agent", "transformer", "diffusion", "teacher", "student", "base", "large", "small")}


def slug(name: str) -> str:
    """A name as a piece of an IRI: lowercase ASCII letters, digits and hyphens; π becomes pi."""
    t = unicodedata.normalize("NFKC", name).replace("π", "pi").replace("Π", "pi").replace("→", "-to-")
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    t = re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")
    return t or "x"


def clean_name(name: str) -> str:
    """A model or dataset name without citation brackets, footnote marks or a trailing (ours)."""
    t = re.sub(r"\[[^\]]*\]", "", name)
    t = re.sub(r"[*†‡∗§¶]+", "", t)
    t = re.sub(r"\((?:ours|our|ours, full|fine-?tuned|finetuned|scratch|from scratch|reproduced|re-?implemented|"
               r"reported|official)\)", "", t, flags=re.I)
    t = re.sub(r"\s+", " ", t).strip(" ,;:-")
    t = re.sub(r"([πΠ])\s+(\d)", r"\1\2", t)  # "π 0" as PDF text often splits it is π0
    return t


STOP = {"with", "of", "the", "and", "for", "a", "an", "via", "on", "in", "to", "from", "by"}
GENERIC_HEAD = {
    "model": {"policy", "policies", "head", "heads", "method", "methods", "baseline", "baselines", "model", "models",
              "network", "networks", "approach", "approaches", "variant", "variants", "agent", "agents"},
    "dataset": {"data", "demonstrations", "trajectories", "episodes", "datasets", "mixture", "manipulators"},
}


def usable_name(kind: str, name: str) -> bool:
    """Whether a name can title a model or dataset row: a proper name, not a phrase that describes one.

    Refused: names with no capital letter and no digit ("policies", "robot demonstration data"), names that start
    with a count ("6 state-of-the-art methods"), lowercase generic heads ("CNN-based diffusion policy"), more than
    six words, single letters, and small capitals the PDF text split apart ("P ACK N ET")."""
    n = clean_name(name)
    words = n.split()
    if not words or len(words) > 6:
        return False
    if len(re.sub(r"[\W_]", "", n)) < 2:  # a single letter ("V") is a fragment, not a name
        return False
    if not re.search(r"[A-Z0-9πΠ]", n):
        return False
    if re.match(r"\d+\s", n):
        return False
    if re.search(r"(?<![\w-])[A-Z] [A-Z]{2,}\b", n):
        return False
    if kind in GENERIC_HEAD and len(words) >= 2 and words[-1] in GENERIC_HEAD[kind]:
        return False
    return True


def acronym(name: str) -> str:
    """The initials of a name of two or more words, without small words: "Action Chunking with Transformers" is ACT."""
    parts = [w for w in re.split(r"[\s\-]+", clean_name(name)) if w and w.lower() not in STOP]
    if len(parts) < 2 or not all(re.match(r"[A-Za-z]", w) for w in parts):
        return ""
    return "".join(w[0] for w in parts).upper()


@dataclass
class Entity:
    kind: str  # paper, model, dataset
    iri: str
    title: str
    aliases: list[str] = field(default_factory=list)
    stored: dict | None = None  # the row as the lake holds it; None for a row this ingest adds
    patch: dict = field(default_factory=dict)  # columns this ingest sets

    def names(self) -> list[str]:
        return [self.title, *self.aliases]


class Registry:
    def __init__(self, ctx):
        self.ctx = ctx
        self.entities: dict[str, Entity] = {}
        self.index: dict[str, str] = {}  # normalized name -> iri
        for kind, table in TABLES.items():
            cur = ctx.lake.con.execute(f'SELECT * FROM "{table}"')
            cols = [d[0] for d in cur.description]
            for row in cur.fetchall():
                r = dict(zip(cols, row))
                if isinstance(r.get("evidence"), str):
                    r["evidence"] = json.loads(r["evidence"])
                aliases = list(r.get("aliases") or [])
                e = Entity(kind, r["iri"], r.get("title") or "", aliases, r)
                self._add(e)

    def _add(self, e: Entity) -> None:
        self.entities[e.iri] = e
        for n in e.names():
            k = normalize_name(n)
            if k:
                self.index.setdefault(k, e.iri)

    def find(self, name: str, kind: str | None = None) -> Entity | None:
        k = normalize_name(clean_name(name))
        if not k or k in GENERIC:
            return None
        iri = self.index.get(k)
        if iri is None:
            return None
        e = self.entities[iri]
        return e if kind is None or e.kind == kind else None

    def loose(self, name: str, kind: str) -> Entity | None:
        """A row of this kind that the name means, when the name adds or drops a generic word: "OpenX dataset"
        or "the Open X-Embodiment data" for Open X-Embodiment. The name, without "dataset", "data" or
        "the", must be the start of exactly one row's title or alias, with at least five letters."""
        words = [w for w in clean_name(name).split()
                 if w.lower() not in {"the", "dataset", "datasets", "data", "mixture", "model", "policy"}]
        k = normalize_name(" ".join(words))
        if len(k) < 5:
            return None
        e = self.find(" ".join(words), kind)
        if e is not None or kind != "dataset":
            return e  # a model name that starts another's (OpenVLA, OpenVLA-OFT) is often another model
        hits = {iri for n, iri in self.index.items() if n.startswith(k) and self.entities[iri].kind == kind}
        return self.entities[hits.pop()] if len(hits) == 1 else None

    def by_acronym(self, name: str, kind: str) -> Entity | None:
        """The row of this kind that the name abbreviates or spells out: ACT and Action Chunking with Transformers."""
        a = acronym(name)
        if a and len(a) >= 2:
            e = self.find(a, kind)
            if e is not None:
                return e
        k = normalize_name(clean_name(name))
        if 2 <= len(k) <= 6:
            for e in self.entities.values():
                if e.kind == kind and any(normalize_name(acronym(n)) == k for n in e.names() if acronym(n)):
                    return e
        return None

    def taken(self, name: str) -> Entity | None:
        """The entity of any kind that already has this name."""
        k = normalize_name(name)
        return self.entities[self.index[k]] if k in self.index else None

    def new(self, kind: str, title: str) -> Entity | None:
        """A row this ingest adds, with a title no row has yet; None if the title is not usable."""
        title = clean_name(title)
        k = normalize_name(title)
        if not k or k in GENERIC:
            return None
        if k in self.index:
            other = self.entities[self.index[k]]
            # a name that already titles a row of another table ("SIMPLER", a dataset) does not make a second row
            return other if other.kind == kind else None
        base = self.ctx.iri_base + TABLES[kind] + "/" + slug(title)
        iri, n = base, 2
        while iri in self.entities:
            iri, n = f"{base}-{n}", n + 1
        e = Entity(kind, iri, title)
        self._add(e)
        return e

    def add_alias(self, e: Entity, alias: str) -> bool:
        """Add an alias to an entity when no other row has that name. Returns whether it was added."""
        alias = clean_name(alias)
        k = normalize_name(alias)
        if not k or k in GENERIC or len(k) < 2:
            return False
        if k in self.index:
            return self.index[k] == e.iri and False
        e.aliases.append(alias)
        self.index[k] = e.iri
        return True

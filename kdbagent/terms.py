"""The ontology terms of the kDB, read from its Term pages, for linking words in a paper to Term IRIs.

A row stores the IRI of a Term, never a word. A paper writes "LIBERO-10", "pick-place" or "Franka";
resolve() finds the term whose preferred or alternative label that is, within the ontologies a
column may use (robotics and the ontologies that extend it for conditions, datasets and the ones
that extend it for collection methods and roles). narrower() gives a term with every term below it,
so a question about pick-and-place also finds move-near results.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml


def norm_label(text: str) -> str:
    """A label compared without case, spacing or punctuation; arrows read as "to", π as "pi"."""
    t = unicodedata.normalize("NFKC", text).replace("π", "pi").replace("Π", "pi")
    t = t.replace("→", " to ").replace("->", " to ")
    return re.sub(r"[^0-9a-z]", "", t.lower())


@dataclass
class Term:
    iri: str
    pref: str
    alts: list[str]
    broader: list[str]  # IRIs
    domain: str  # the ontology, such as robotics
    kind: str  # tasks, benchmarks, embodiments, perturbations, models, collection, roles
    rel: str

    @property
    def labels(self) -> list[str]:
        return [self.pref, *self.alts]


@dataclass
class Terms:
    by_iri: dict[str, Term] = field(default_factory=dict)
    extends: dict[str, list[str]] = field(default_factory=dict)  # domain -> the domains it extends

    def family(self, root: str) -> set[str]:
        """The domain and every domain that extends it, directly or not."""
        out = {root}
        changed = True
        while changed:
            changed = False
            for d, parents in self.extends.items():
                if d not in out and any(p in out for p in parents):
                    out.add(d)
                    changed = True
        return out

    def of(self, kind: str | None = None, root: str | None = None) -> list[Term]:
        fam = self.family(root) if root else None
        return [t for t in self.by_iri.values() if (kind is None or t.kind == kind) and (fam is None or t.domain in fam)]

    def resolve(self, label: str, kind: str | tuple[str, ...] | None = None, root: str | None = None) -> str | None:
        """The IRI of the one term with this label (preferred or alternative), or None."""
        if not label or not label.strip():
            return None
        if label in self.by_iri:
            t = self.by_iri[label]
            kinds = (kind,) if isinstance(kind, str) else kind
            return label if (kinds is None or t.kind in kinds) and (root is None or t.domain in self.family(root)) else None
        want = norm_label(label)
        kinds = (kind,) if isinstance(kind, str) else kind
        fam = self.family(root) if root else None
        hits = {t.iri for t in self.by_iri.values()
                if (kinds is None or t.kind in kinds) and (fam is None or t.domain in fam)
                and any(norm_label(x) == want for x in t.labels)}
        return hits.pop() if len(hits) == 1 else None

    def label(self, iri: str | None) -> str:
        t = self.by_iri.get(iri or "")
        return t.pref if t else (iri or "")

    def ancestors(self, iri: str) -> list[str]:
        out, todo = [], list(self.by_iri[iri].broader) if iri in self.by_iri else []
        while todo:
            x = todo.pop(0)
            if x not in out:
                out.append(x)
                todo += self.by_iri[x].broader if x in self.by_iri else []
        return out

    def narrower(self, iri: str) -> set[str]:
        """The term and every term whose broader chain reaches it."""
        return {iri} | {t.iri for t in self.by_iri.values() if iri in self.ancestors(t.iri)}

    def top(self, iri: str) -> str:
        """The broadest term above a term, following the first broader link: LIBERO for LIBERO-Plus."""
        cur = iri
        seen = {cur}
        while cur in self.by_iri and self.by_iri[cur].broader:
            nxt = self.by_iri[cur].broader[0]
            if nxt in seen:
                break
            seen.add(nxt)
            cur = nxt
        return cur

    def menu(self, kind: str, root: str) -> str:
        """The labels of the terms of one kind, for a prompt: "pref (also: alt, alt)"."""
        lines = []
        for t in sorted(self.of(kind, root), key=lambda t: t.pref.lower()):
            alts = [a for a in t.alts if a][:5]
            lines.append(f"- {t.pref}" + (f" (also: {', '.join(alts)})" if alts else ""))
        return "\n".join(lines)


def _frontmatter(text: str) -> dict | None:
    if not text.startswith("---"):
        return None
    end = text.find("\n---", 3)
    if end < 0:
        return None
    try:
        fm = yaml.safe_load(text[3:end])
    except yaml.YAMLError:
        return None
    return fm if isinstance(fm, dict) else None


@lru_cache(maxsize=8)
def _load(root: str, stamp: float) -> Terms:
    base = Path(root) / "ontology"
    terms = Terms()
    pages: dict[str, dict] = {}
    for path in sorted(base.rglob("*.md")):
        fm = _frontmatter(path.read_text(encoding="utf-8"))
        if not fm:
            continue
        rel = "/" + path.relative_to(Path(root)).as_posix()
        domain = path.relative_to(base).parts[0]
        if fm.get("type") == "Ontology" or path.name == "ontology.md":
            ext = fm.get("extends") or []
            terms.extends[domain] = [e.strip("/").split("/")[1] if e.startswith("/ontology/") else e
                                     for e in ext if isinstance(e, str)]
        if fm.get("type") == "Term" and isinstance(fm.get("iri"), str):
            pages[rel] = fm
    rel_to_iri = {rel: fm["iri"] for rel, fm in pages.items()}
    for rel, fm in pages.items():
        parts = rel.strip("/").split("/")
        broader = []
        for b in fm.get("broader") or []:
            if isinstance(b, str):
                broader.append(rel_to_iri.get(b, b))
        terms.by_iri[fm["iri"]] = Term(fm["iri"], str(fm.get("pref_label") or fm.get("title") or ""),
                                       [str(a) for a in (fm.get("alt_labels") or []) if a],
                                       broader, parts[1], parts[2] if len(parts) > 3 else "", rel)
    for d in {t.domain for t in terms.by_iri.values()}:
        terms.extends.setdefault(d, [])
    return terms


def load_terms(root: Path) -> Terms:
    root = Path(root)
    stamps = [p.stat().st_mtime for p in (root / "ontology").rglob("*.md")]
    return _load(str(root.resolve()), max(stamps) if stamps else 0.0)

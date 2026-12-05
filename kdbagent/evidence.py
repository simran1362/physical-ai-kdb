"""Evidence in a paper: find a quote or a table value on its page, as okf-ground will, and collect the highlights.

Every MediaRef a row cites is made here. A quote gets the bbox kdb_tools.locate.find_quote returns,
which is what okf-ground checks. A table value gets the bbox of the occurrence inside its cell, so a
number printed several times on a page points at the cell the row means. Each MediaRef is also a
highlight mark; after a paper's rows are built, highlight() writes every mark into the annotated copy
in one pass and the copy is registered again.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote, inside, norm

from .pdfread import column_text, pdf_box

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[“\"])")


@dataclass
class Mark:
    page: int
    text: str
    comment: str
    bbox: list[float]


@dataclass
class Evidence:
    """The evidence of one paper: its pages, the refs made so far and the marks to highlight."""

    pdf: Path
    sha256: str
    marks: list[Mark] = field(default_factory=list)
    _doc: object = None
    _sentences: dict[int, list[str]] = field(default_factory=dict)

    def __post_init__(self):
        self._doc = pdfplumber.open(self.pdf)

    def close(self) -> None:
        if self._doc is not None:
            self._doc.close()
            self._doc = None

    @property
    def pages(self) -> int:
        return len(self._doc.pages)

    def page(self, n: int):
        return self._doc.pages[n - 1]

    # --- quotes ---

    def locate(self, page: int, quote: str) -> list[float] | None:
        """The bbox of the first occurrence of quote on the page, or None."""
        if not 1 <= page <= self.pages or not norm(quote):
            return None
        boxes = find_quote(self.page(page), quote)
        return boxes[0] if boxes else None

    def sentences(self, page: int) -> list[str]:
        if page not in self._sentences:
            text = column_text(self.page(page))
            text = re.sub(r"(\w)-\n(\w)", r"\1\2", text).replace("\n", " ")
            self._sentences[page] = [s.strip() for s in SENTENCE_END.split(text) if len(s.strip()) > 15]
        return self._sentences[page]

    def repair(self, page: int, quote: str, threshold: float = 0.9) -> str | None:
        """The sentence of the page that the model meant, when it copied it with small slips; None when
        no sentence on the page is that close, or the closest one cannot be found as the checks look."""
        if not 1 <= page <= self.pages:
            return None
        want = norm(quote)
        if len(want) < 20:
            return None
        best, score = None, 0.0
        for s in self.sentences(page):
            for cand in _windows(s, quote):
                r = difflib.SequenceMatcher(None, want, norm(cand), autojunk=False).ratio()
                if r > score:
                    best, score = cand, r
        if best is None or score < threshold:
            return None
        return best if self.locate(page, best) else None

    def elsewhere(self, page: int, quote: str) -> list[int]:
        return [n for n in range(1, self.pages + 1) if n != page and self.locate(n, quote)]

    def quote_ref(self, page: int, quote: str, comment: str) -> dict | None:
        box = self.locate(page, quote)
        if box is None:
            return None
        self.marks.append(Mark(page, quote, comment, box))
        return {"sha256": self.sha256, "page": page, "quote": quote, "bbox": box}

    # --- table values ---

    def value_ref(self, page: int, value: str, cell_box: tuple[float, float, float, float], comment: str) -> dict | None:
        """The ref of a value printed in a table cell: the occurrence of value inside the cell's box."""
        if not 1 <= page <= self.pages:
            return None
        p = self.page(page)
        cell = pdf_box(p.height, cell_box)
        for box in find_quote(p, value):
            if inside(box, cell, slack=1.5):
                self.marks.append(Mark(page, value, comment, box))
                return {"sha256": self.sha256, "page": page, "value": value, "bbox": box}
        return None

    # --- the annotated copy ---

    def write_highlights(self, dst: Path) -> list[bool]:
        """Highlight every mark in dst, a copy of the paper; the highlights already there are kept."""
        unique, seen = [], set()
        for m in self.marks:
            key = (m.page, m.text, tuple(m.bbox))
            if key not in seen:
                seen.add(key)
                unique.append(m)
        if not unique:
            return []
        found = highlight(self.pdf, dst, [(m.page, m.text, m.comment, m.bbox) for m in unique])
        return found


def _windows(sentence: str, quote: str) -> list[str]:
    """The sentence, and its runs of words as long as the quote, for a quote that is part of a sentence."""
    words = sentence.split()
    n = len(quote.split())
    out = [sentence]
    if 4 <= n < len(words):
        for k in (n - 1, n, n + 1):
            if 0 < k <= len(words):
                out += [" ".join(words[i:i + k]) for i in range(0, len(words) - k + 1)]
    return out

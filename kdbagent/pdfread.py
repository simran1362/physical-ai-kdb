"""Read a PDF page with positions: its text in reading order, column by column, and its tables as cells.

Two problems from the project page are handled here, in code rather than by the model:

* A two-column page drawn line by line straight across both columns interleaves the columns. The
  text is read column by column instead: each printed line is cut at its wide gaps, and the pieces
  left of the gutter are read before the pieces right of it, band by band between full-width lines.
* Two tables printed side by side share their printed lines. A table whose region (its caption,
  header and rows) has no word crossing the page's gutter is cut at the gutter, so each table keeps
  its own rows. A full-width table, whose caption or header crosses the gutter, is kept whole.

Every word keeps its box, so a table cell knows where it is on the page. Boxes here are in
pdfplumber's space (top-down); `pdf_box` turns one into PDF points from the bottom left.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pdfplumber

NUMBER = re.compile(r"^\(?[-+]?(?:\d+(?:\.\d+)?|\.\d+)\)?(?:%|\*|†|‡|∗)?$")
VALUE = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)")
CAPTION = re.compile(r"^((?:Extended|Supplementary)\s+(?:Data\s+)?)?(?:TABLE|Table)\s*([IVXLC]+|\d+|[A-Z]\.?\d+)\s*[:.|∣]?")
MISSING = {"-", "–", "—", "N/A", "n/a", "NA", "×", "✗", "/"}


@dataclass
class Word:
    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    size: float

    @property
    def center(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass
class Line:
    words: list[Word]

    @property
    def top(self) -> float:
        return min(w.top for w in self.words)

    @property
    def bottom(self) -> float:
        return max(w.bottom for w in self.words)

    @property
    def x0(self) -> float:
        return min(w.x0 for w in self.words)

    @property
    def x1(self) -> float:
        return max(w.x1 for w in self.words)

    @property
    def size(self) -> float:
        sizes = sorted(w.size for w in self.words)
        return sizes[len(sizes) // 2]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class Cell:
    text: str
    box: tuple[float, float, float, float]  # x0, top, x1, bottom (pdfplumber space)

    @property
    def center(self) -> float:
        return (self.box[0] + self.box[2]) / 2


@dataclass
class TableRow:
    rid: str
    label: str
    values: dict[str, Cell] = field(default_factory=dict)  # column id -> cell
    section: bool = False  # a line inside the table with no values, such as a group heading
    grouped: bool = False  # the table prints its rows in groups under headings; the label starts with the heading


@dataclass
class Table:
    tid: str  # p<page>-t<n>
    page: int
    caption: str
    label: str  # "Table I", "Table 3", or "" when no caption was found
    columns: dict[str, str]  # column id -> header text, top line first
    rows: list[TableRow]
    box: tuple[float, float, float, float]
    header_lines: list[str] = field(default_factory=list)
    part: int = 1  # the block of a table printed in several blocks under one caption, from 1
    part_heading: str = ""  # the line printed above a block after the first, such as its policy inputs

    def numeric_rows(self) -> list[TableRow]:
        return [r for r in self.rows if r.values]

    def render(self) -> str:
        out = [f"TABLE {self.tid} on page {self.page}" + (f" ({self.label}" + (f", part {self.part})" if self.part > 1 else ")")
                                                           if self.label else "")]
        if self.part > 1:
            out.append(f"This is part {self.part} of {self.label}: the same columns as part 1, under another setup"
                       + (f" headed: {self.part_heading}" if self.part_heading else "") + ".")
        if self.caption:
            out.append(f"caption: {self.caption}")
        if self.header_lines:
            out.append("header lines, as printed:")
            out += [f"  {h}" for h in self.header_lines]
        out.append("columns:")
        out += [f"  {cid}: {head or '(no header)'}" for cid, head in self.columns.items()]
        out.append("rows:")
        for r in self.rows:
            if r.section:
                out.append(f"  (heading) {r.label}")
            else:
                cells = " | ".join(f"{cid}={c.text}" for cid, c in r.values.items())
                out.append(f"  {r.rid}: \"{r.label}\" | {cells}")
        return "\n".join(out)


def pdf_box(page_height: float, box: tuple[float, float, float, float]) -> list[float]:
    x0, top, x1, bottom = box
    return [round(x0, 2), round(page_height - bottom, 2), round(x1, 2), round(page_height - top, 2)]


# --- words and lines ---

def words_of(page) -> list[Word]:
    raw = page.extract_words(x_tolerance=1.5, y_tolerance=2, keep_blank_chars=False, extra_attrs=["size"])
    out = []
    for w in raw:
        if not w["text"].strip():
            continue
        if w.get("upright") is False:
            continue
        out.append(Word(w["text"], w["x0"], w["x1"], w["top"], w["bottom"], float(w.get("size") or 10)))
    return out


def lines_of(words: list[Word]) -> list[Line]:
    """Words grouped into printed lines: a word joins a line when its middle lies within the line's height."""
    lines: list[Line] = []
    for w in sorted(words, key=lambda w: (w.top, w.x0)):
        mid = (w.top + w.bottom) / 2
        for ln in reversed(lines[-6:]):
            if ln.top - 0.5 <= mid <= ln.bottom + 0.5:
                ln.words.append(w)
                break
        else:
            lines.append(Line([w]))
    for ln in lines:
        ln.words.sort(key=lambda w: w.x0)
    lines.sort(key=lambda ln: ln.top)
    return lines


def split_at_gaps(words: list[Word], factor: float, floor: float) -> list[list[Word]]:
    if not words:
        return []
    parts, cur = [], [words[0]]
    for a, b in zip(words, words[1:]):
        if b.x0 - a.x1 > max(floor, factor * min(a.size, b.size)):
            parts.append(cur)
            cur = []
        cur.append(b)
    parts.append(cur)
    return parts


def gutter(page_width: float, lines: list[Line]) -> float | None:
    """The x of the vertical gap between two text columns, or None for a one-column page.

    The gutter is the widest x interval near the middle of the page that few lines cross."""
    lo, hi = page_width * 0.38, page_width * 0.62
    xs = [lo + i for i in range(int(hi - lo))]
    both = [ln for ln in lines if ln.x0 < lo and ln.x1 > hi]
    if len(both) < 8:
        return None

    def gap_at(ln: Line, x: float) -> bool:
        if any(w.x0 - 2 <= x <= w.x1 + 2 for w in ln.words):
            return False
        return any(w.x1 < x for w in ln.words) and any(w.x0 > x for w in ln.words)

    support = [sum(1 for ln in both if gap_at(ln, x)) for x in xs]
    best = max(support)
    if best < 8 or best < 0.3 * len(both):
        return None
    # The middle of the widest run of x positions that reach the best support.
    runs, start = [], None
    for i, s in enumerate(support + [-1]):
        if s >= best * 0.95:
            start = i if start is None else start
        elif start is not None:
            runs.append((i - start, start, i - 1))
            start = None
    _, a, b = max(runs)
    return (xs[a] + xs[b]) / 2


def column_text(page, skip: list[tuple[float, float, float, float]] | None = None) -> str:
    """The page's text in reading order: column by column on a two-column page.

    Words inside a box of skip (tables, read separately) are left out."""
    skip = skip or []
    words = [w for w in words_of(page) if not any(_inside_box(w, b) for b in skip)]
    lines = lines_of(words)
    g = gutter(page.width, lines)
    if g is None:
        return "\n".join(ln.text for ln in lines)
    out: list[str] = []
    left: list[tuple[float, str]] = []
    right: list[tuple[float, str]] = []

    def flush():
        out.extend(t for _, t in sorted(left))
        out.extend(t for _, t in sorted(right))
        left.clear()
        right.clear()

    for ln in lines:
        if any(w.x0 < g - 1 and w.x1 > g + 1 for w in ln.words):
            flush()
            out.append(ln.text)
            continue
        lw = [w for w in ln.words if w.x1 <= g + 2]
        rw = [w for w in ln.words if w.x0 >= g - 2 and w not in lw]
        if lw:
            left.append((ln.top, " ".join(w.text for w in lw)))
        if rw:
            right.append((ln.top, " ".join(w.text for w in rw)))
    flush()
    return "\n".join(out)


def _inside_box(w: Word, b: tuple[float, float, float, float]) -> bool:
    return w.x0 >= b[0] - 1 and w.x1 <= b[2] + 1 and w.top >= b[1] - 1 and w.bottom <= b[3] + 1


# --- tables ---

def _is_number(text: str) -> bool:
    t = text.strip().replace(",", "")
    return bool(NUMBER.match(t)) or bool(STRICT.match(t))


def _numeric_line(ln: Line) -> bool:
    nums = sum(1 for w in ln.words if _is_number(w.text))
    missing = sum(1 for w in ln.words if w.text.strip() in MISSING)
    return nums >= 1 and nums + missing >= 2 and nums + missing >= 0.3 * len(ln.words)


def _caption_line(ln: Line) -> bool:
    return bool(CAPTION.match(ln.text))


def _text_like(lines: list[Line], width: float) -> bool:
    """Lines that look like a column of running text rather than table labels."""
    if not lines:
        return False
    wide = sum(1 for ln in lines if ln.x1 - ln.x0 >= 0.75 * width and len(ln.words) >= 6)
    return wide >= 0.6 * len(lines)


def tables_of(page, page_no: int) -> list[Table]:
    words = words_of(page)
    lines = lines_of(words)
    g = gutter(page.width, lines)
    caps = _caption_marks(lines, g)
    blocks = _blocks(lines, g, caps)
    tables: list[Table] = []
    for block in blocks:
        region = _with_headers(lines, block, g, caps)
        halves = _split(region, g, page.width) if g is not None else [region]
        for half in halves:
            t = _table(page, page_no, lines, half, len(tables) + 1, g, caps)
            if t is not None:
                tables.append(t)
    return _continuations(tables, lines)


def _shape(t: Table) -> list[str]:
    """A table's columns by their last two header parts, to recognise a block printed under the same columns."""
    return [" / ".join(h.split(" / ")[-2:]).lower() for h in t.columns.values()]


def _col_centers(t: Table) -> list[float]:
    out = []
    for cid in t.columns:
        xs = sorted(r.values[cid].center for r in t.rows if cid in r.values)
        out.append(xs[len(xs) // 2] if xs else -1e9)
    return out


def _same_columns(a: Table, b: Table) -> bool:
    ca, cb = _col_centers(a), _col_centers(b)
    return len(ca) == len(cb) and all(abs(x - y) < 10 for x, y in zip(ca, cb))


def _continuations(tables: list[Table], lines: list[Line]) -> list[Table]:
    """A block printed right below a captioned table, with the same columns and left edge, is a part of that
    table (one caption over several blocks, each a different setup): it takes the table's caption and label,
    and the line printed between the two blocks as its heading."""
    out: list[Table] = []
    for t in tables:
        prev = out[-1] if out else None
        if prev is not None and not prev.label:
            prev = next((p for p in reversed(out) if p.label), None)
        last = max((p for p in out if prev is not None and p.label == prev.label and p.page == t.page),
                   key=lambda p: p.part, default=None)
        if (prev is not None and last is not None and prev.page == t.page and _shape(prev) == _shape(t)
                and _same_columns(prev, t) and 0 <= t.box[1] - last.box[3] + 2 < 40):
            between = [ln for ln in lines if ln.top >= last.box[3] - 1 and ln.bottom <= t.box[1] + 1
                       and not _numeric_line(ln) and ln.x0 >= t.box[0] - 60 and ln.x1 <= t.box[2] + 60]
            if any(_caption_line(ln) for ln in between):
                out.append(t)
                continue
            heading = " ".join(ln.text for ln in between).strip()
            t.label, t.caption, t.part = prev.label, prev.caption, last.part + 1
            t.part_heading = heading[:200]
            if heading and heading not in t.header_lines:
                t.header_lines = [heading, *t.header_lines]
        out.append(t)
    return out


def _halves(ln: Line, g: float | None) -> list[Line]:
    """The line, or its two halves when it has a gap at the gutter."""
    if g is None or any(w.x0 < g - 1 and w.x1 > g + 1 for w in ln.words):
        return [ln]
    return [Line(p) for p in ([w for w in ln.words if w.center < g], [w for w in ln.words if w.center >= g]) if p]


def _numeric_any(ln: Line, g: float | None) -> bool:
    return _numeric_line(ln) or any(_numeric_line(h) for h in _halves(ln, g))


def _prose(ln: Line) -> bool:
    """A line of running text: some piece of it, between wide gaps, is a long run of words."""
    return any(len(piece) >= 12 for piece in split_at_gaps(ln.words, 1.2, 6.0))


def _caption_marks(lines: list[Line], g: float | None) -> set[int]:
    """The indexes of lines that belong to a caption paragraph: the line that starts "Table N" and the
    tightly spaced lines that follow it."""
    out: set[int] = set()
    for i, ln in enumerate(lines):
        if not any(_caption_line(h) for h in _halves(ln, g)):
            continue
        out.add(i)
        prev = ln
        for j in range(i + 1, min(len(lines), i + 14)):
            nxt = lines[j]
            if nxt.top - prev.bottom > 3.5 or abs(nxt.size - prev.size) > 0.4 or _numeric_any(nxt, g):
                break
            out.add(j)
            prev = nxt
    return out


def _blocks(lines: list[Line], g: float | None = None, caps: set[int] | None = None) -> list[list[int]]:
    """Runs of line indexes that hold numeric rows, allowing a few other lines between them."""
    caps = caps or set()
    blocks, cur, misses = [], [], 0
    for i, ln in enumerate(lines):
        if _numeric_any(ln, g) and i not in caps:
            if cur and (ln.top - lines[cur[-1]].bottom > 75 or misses > 6):
                blocks.append(cur)
                cur = []
            cur.append(i)
            misses = 0
        elif cur:
            misses += 1
            # A caption or running text ends a table; short heading lines inside it do not.
            if misses > 6 or i in caps or _prose(ln):
                blocks.append(cur)
                cur, misses = [], 0
    if cur:
        blocks.append(cur)
    out = []
    for b in blocks:
        nums = [i for i in b if _numeric_any(lines[i], g)]
        if len(nums) >= 2:
            out.append(list(range(b[0], b[-1] + 1)))
    return out


def _with_headers(lines: list[Line], block: list[int], g: float | None = None,
                  caps: set[int] | None = None) -> list[Line]:
    """The block's lines with the header lines above its first numeric row, up to a caption or a gap."""
    first = block[0]
    start = first
    for i in range(first - 1, max(-1, first - 7), -1):
        ln, below = lines[i], lines[start]
        if below.top - ln.bottom > 14 or i in (caps or set()) or _numeric_any(ln, g):
            break
        if _prose(ln):
            break  # running text
        start = i
    return lines[start:block[-1] + 1]


def _split(region: list[Line], g: float, width: float) -> list[list[Line]]:
    """Cut a table region at the gutter when its caption and header leave the gutter empty: two tables
    side by side, or a table in one column beside running text."""
    if any(any(w.x0 < g - 1 and w.x1 > g + 1 for w in ln.words) for ln in region):
        return [region]
    left = [Line([w for w in ln.words if w.center < g]) for ln in region]
    right = [Line([w for w in ln.words if w.center >= g]) for ln in region]
    left = [ln for ln in left if ln.words]
    right = [ln for ln in right if ln.words]
    nl = [ln for ln in left if _numeric_line(ln)]
    nr = [ln for ln in right if _numeric_line(ln)]
    half = width / 2
    if len(nl) >= 2 and len(nr) >= 2:
        # a row label has a letter; "↓ 72.1" (a drop printed under a score) is not a label
        labeled = sum(1 for ln in nr if not _is_number(ln.words[0].text) and re.search(r"[^\W\d_]", ln.words[0].text))
        if labeled >= 0.5 * len(nr):
            return [left, right]  # two tables side by side, each with its own row labels
        return [region]
    if len(nl) >= 2 and _text_like(right, half - 40):
        return [left]
    if len(nr) >= 2 and _text_like(left, half - 40):
        return [right]
    return [region]


def _side(ln: Line, g: float | None, left: bool | None) -> Line | None:
    """The words of a line on one side of the gutter (left=None: the whole line)."""
    if g is None or left is None:
        return ln
    keep = [w for w in ln.words if (w.center < g) == left]
    return Line(keep) if keep else None


def _caption(lines: list[Line], region: list[Line], g: float | None,
             caps: set[int]) -> tuple[str, str, list[Line]]:
    """The caption paragraph nearest the region: above it (its last line within 40 pt) or below it
    (its first line within 40 pt), on the region's side of the gutter."""
    x0, x1 = min(ln.x0 for ln in region), max(ln.x1 for ln in region)
    top, bottom = min(ln.top for ln in region), max(ln.bottom for ln in region)
    side = None if g is None or x0 < g < x1 else (x0 < g)
    starts = []
    for i, ln in enumerate(lines):
        sl = _side(ln, g, side)
        if sl is not None and _caption_line(sl):
            starts.append(i)
    best = None
    for i in starts:
        para = [_side(lines[i], g, side)]
        prev = para[0]
        for j in range(i + 1, min(len(lines), i + 14)):
            sl = _side(lines[j], g, side)
            if sl is None or sl.top - prev.bottom > 3.5 or abs(sl.size - prev.size) > 0.4 or _numeric_line(sl):
                break
            if sl.top >= top - 1 and sl.bottom <= bottom + 1:
                break
            para.append(sl)
            prev = sl
        if para[-1].bottom <= top + 1:
            d = top - para[-1].bottom
        elif para[0].top >= bottom - 1:
            d = para[0].top - bottom + 2
        else:
            continue
        if d <= 40 and (best is None or d < best[0]):
            best = (d, para)
    if best is None:
        return "", "", []
    para = best[1]
    text = " ".join(ln.text for ln in para)
    m = CAPTION.match(text)
    return text[:700], ((m.group(1) or "").split()[0] + " " if m and m.group(1) else "") + ("Table " + m.group(2)) if m else "", para


def _table(page, page_no: int, lines: list[Line], region: list[Line], n: int, g: float | None,
           caps: set[int]) -> Table | None:
    rows_cells: list[tuple[Line, list[Cell]]] = []
    for ln in region:
        parts = split_at_gaps(ln.words, 0.55, 3.0)
        cells = [Cell(" ".join(w.text for w in p), (min(w.x0 for w in p), min(w.top for w in p),
                                                    max(w.x1 for w in p), max(w.bottom for w in p))) for p in parts]
        rows_cells.append((ln, cells))
    numeric = [(ln, cells) for ln, cells in rows_cells if _numeric_line(ln)]
    if len(numeric) < 2:
        return None
    # Columns: clusters of the centers of cells that hold a number.
    centers = sorted(c.center for _, cells in numeric for c in cells if _cell_value(c.text) is not None)
    if not centers:
        return None
    clusters: list[list[float]] = [[centers[0]]]
    for x in centers[1:]:
        if x - clusters[-1][-1] > 9:
            clusters.append([])
        clusters[-1].append(x)
    clusters = [cl for cl in clusters if len(cl) >= 2]
    if not clusters:
        return None
    col_x = [sum(cl) / len(cl) for cl in clusters]
    col_ids = [f"c{i + 1}" for i in range(len(col_x))]
    first_col_left = min(min(cl) for cl in clusters) - 12

    def column_of(x: float, slack: float = 14) -> str | None:
        best, dist = None, 1e9
        for cid, cx in zip(col_ids, col_x):
            if abs(x - cx) < dist:
                best, dist = cid, abs(x - cx)
        return best if dist <= slack else None

    first_numeric_top = numeric[0][0].top
    headers: dict[str, list[str]] = {cid: [] for cid in col_ids}
    header_lines: list[str] = []

    def add_header_words(words: list[Word]) -> None:
        """Header words regrouped by baseline, cut into cells at gaps. A cell that spans several columns
        (a group heading) goes to each; any other cell goes to the nearest column."""
        sub: list[list[Word]] = []
        for w in sorted(words, key=lambda w: (w.bottom, w.x0)):
            if sub and abs(w.bottom - sub[-1][0].bottom) <= 1.5:
                sub[-1].append(w)
            else:
                sub.append([w])
        for line_words in sub:
            line_words.sort(key=lambda w: w.x0)
            header_lines.append(" | ".join(" ".join(x.text for x in part)
                                           for part in split_at_gaps(line_words, 0.55, 3.0)))
            parts = [pt for pt in split_at_gaps(line_words, 0.55, 3.0) if pt[-1].x1 >= first_col_left]
            if 2 <= len(parts) <= len(col_ids) / 2:
                # A line of group headings: each column goes under the nearest heading.
                for cid, cx in zip(col_ids, col_x):
                    def dist(pt):
                        return 0 if pt[0].x0 <= cx <= pt[-1].x1 else min(abs(cx - pt[0].x0), abs(cx - pt[-1].x1))
                    headers[cid].append(" ".join(x.text for x in min(parts, key=dist)))
                continue
            for part in parts:
                x0, x1 = part[0].x0, part[-1].x1
                if x1 < first_col_left:
                    continue
                covered = [cid for cid, cx in zip(col_ids, col_x) if x0 - 6 <= cx <= x1 + 6]
                if not covered:
                    near = column_of((x0 + x1) / 2, 30)
                    covered = [near] if near else []
                for cid in covered:
                    headers[cid].append(" ".join(x.text for x in part))

    rows: list[TableRow] = []
    heads_before = -1  # how many header lines there were when the first row with numbers came
    head_counts: dict[str, int] = {}
    marks: list[tuple[int, str]] = []  # (rows so far, text): one-cell lines between rows, perhaps group headings
    for ln, cells in rows_cells:
        if ln.top < first_numeric_top - 0.5:
            add_header_words(ln.words)
            continue
        if heads_before < 0:
            heads_before = len(header_lines)
            head_counts = {cid: len(v) for cid, v in headers.items()}
        label_cells = [c for c in cells if c.box[2] <= first_col_left + 8 or
                       (_cell_value(c.text) is None and column_of(c.center) is None)]
        value_cells = [c for c in cells if c not in label_cells]
        values: dict[str, Cell] = {}
        for c in value_cells:
            cid = column_of(c.center)
            if cid is None or cid in values:
                label_cells.append(c)
                continue
            values[cid] = c
        label = " ".join(c.text for c in sorted(label_cells, key=lambda c: c.box[0]))
        has_value = any(_cell_value(c.text) is not None for c in values.values())
        if not has_value:
            if len(cells) == 1 and any(not r.section for r in rows):
                marks.append((sum(1 for r in rows if not r.section), cells[0].text.strip()))
            if values and not label:
                add_header_words([w for w in ln.words if w.x0 >= first_col_left])
            elif label or values:
                rows.append(TableRow("", " ".join(c.text for c in cells), {}, section=True))
            continue
        rows.append(TableRow(f"r{sum(1 for r in rows if not r.section) + 1}", label, values))
    _group_rows(rows, marks, header_lines, heads_before, headers, head_counts)
    caption, label, cap_lines = _caption(lines, region, g, caps)
    all_lines = region + cap_lines
    box = (min(ln.x0 for ln in all_lines), min(ln.top for ln in all_lines),
           max(ln.x1 for ln in all_lines), max(ln.bottom for ln in all_lines))
    columns = {}
    for cid in col_ids:
        seen: list[str] = []
        for h in headers[cid]:
            if h and h not in seen:
                seen.append(h)
        columns[cid] = " / ".join(seen)
    t = Table(f"p{page_no}-t{n}", page_no, caption, label, columns, rows, box)
    t.header_lines = header_lines
    return t


def _group_rows(rows: list[TableRow], marks: list[tuple[int, str]], header_lines: list[str], heads_before: int,
                headers: dict[str, list[str]], head_counts: dict[str, int]) -> None:
    """Rows printed in groups under a one-line heading, such as a model's name above its rows Spatial, Object,
    Goal, Long and Avg: each row's label becomes "<heading> / <label>". Only when every group has the same
    labels in the same order, so a table of any other shape is left as it was read."""
    body = [r for r in rows if not r.section]
    labels = [r.label.strip() for r in body]
    if not marks or len(set(labels)) == len(labels) or not all(labels):
        return
    heads: list[tuple[int, str | None]] = list(marks)
    if heads[0][0] > 0:
        # the first heading sits above the first row with numbers, so it was read as a header line; on a page
        # that continues a table, the first group's heading was printed on the page before: it stays unnamed
        if heads_before >= 2 and " | " not in header_lines[heads_before - 1]:
            heads.insert(0, (0, header_lines[heads_before - 1].strip()))
        else:
            heads.insert(0, (0, None))
    starts = [i for i, _ in heads]
    if starts[0] != 0 or len(set(starts)) != len(starts):
        return
    bounds = starts + [len(body)]
    groups = [labels[a:b] for a, b in zip(bounds, bounds[1:])]
    if len(groups) < 2 or any(g != groups[0] for g in groups) or len(groups[0]) < 2:
        return
    if sum(1 for _, text in heads if text) < 2:
        return
    for (a, text), b in zip(heads, bounds[1:]):
        for r in body[a:b]:
            r.label = f"{text} / {r.label}" if text else r.label
            r.grouped = True
    # the headings were read as header text: what came after the first row with numbers, and the first heading
    first = heads[0][1] if heads[0][0] == 0 and marks[0][0] > 0 else None
    del header_lines[heads_before:]
    if first and header_lines and header_lines[-1].strip() == first:
        header_lines.pop()
    for cid in headers:
        del headers[cid][head_counts.get(cid, 0):]
        if first:
            headers[cid] = [h for h in headers[cid] if h.strip() != first]


STRICT = re.compile(r"^\(?(?P<num>[-+]?(?:\d+(?:\.\d+)?|\.\d+))\)?\s*[%*†‡∗]*\s*"
                    r"(?:(?:±|\+/-|\+-)\s*\d*\.?\d+\s*%?)?\s*(?:\([-+]?\.?\d[\d.]*\)|\[[-+]?\.?\d[\d.]*\])?\s*[%*†‡∗]*$")


def _cell_value(text: str) -> str | None:
    """The number a table cell reports, as printed, or None. 97.6±0.9 gives 97.6; 85.0% gives 85.0;
    0.880(.032) gives 0.880. A label such as "RT-1 [6]" or "Octo-Base 93M" is not a number."""
    t = text.strip().replace(",", "")
    if not t or t in MISSING:
        return None
    m = STRICT.match(t)
    return m.group("num") if m else None


cell_value = _cell_value


def read_pages(pdf_path, pages: list[int] | None = None) -> list[tuple[int, str, list[Table]]]:
    """Each page's column-ordered text, with its tables cut out of the text, and the tables themselves."""
    out = []
    with pdfplumber.open(pdf_path) as doc:
        prev = None  # (page, tables) of the page before, when it was read
        for n, page in enumerate(doc.pages, 1):
            if pages is not None and n not in pages:
                prev = None
                continue
            tables = tables_of(page, n)
            if prev is not None:
                _carry_heading(prev[0], prev[1], tables)
            text = column_text(page, [t.box for t in tables])
            out.append((n, text, tables))
            prev = (page, tables)
    return out


def _carry_heading(prev_page, prev_tables: list[Table], tables: list[Table]) -> None:
    """A table continued from the page before whose first group of rows has no heading ("Spatial", "Object",
    ... with no model above them) takes the heading printed under the same table at the foot of the page
    before, such as "π 0" just above "Continued on next page"."""
    for t in tables:
        body = t.numeric_rows()
        if not body or not t.label or not body[0].grouped or " / " in body[0].label:
            continue
        pt = next((p for p in prev_tables if p.label == t.label), None)
        if pt is None:
            continue
        x0, _, x1, bottom = pt.box
        below = [w for w in prev_page.extract_words() if bottom < w["top"] < bottom + 30 and x0 - 5 <= w["x0"] <= x1]
        if not below:
            continue
        first = min(w["top"] for w in below)
        line = sorted((w for w in below if w["top"] - first < 6), key=lambda w: w["x0"])
        heading = " ".join(w["text"] for w in line)
        if not (1 <= len(line) <= 3) or re.search(r"continued|^table", heading, re.I):
            continue
        for r in body:
            if not r.grouped or " / " in r.label:
                break
            r.label = f"{heading} / {r.label}"

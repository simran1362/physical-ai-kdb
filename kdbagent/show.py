"""ask --show: each cited region of a page with its highlight, as a PNG, and inline where the terminal can.

The region is cut from the annotated copy of the paper, so the highlight written at ingest is in the
picture; a red box is drawn around the cited bbox as well, so the citation stands out even where
several highlights sit close together. Terminals that speak the iTerm2 or kitty image protocols
(iTerm2, WezTerm, kitty, VS Code with images enabled) show the picture inline; every other terminal
gets the path of the PNG.
"""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

import pdfplumber

MARGIN_X, MARGIN_Y = 170, 70  # wide enough to show a value with its row label and column header


def _pdf_for(root: Path, con, sha: str) -> Path | None:
    row = con.execute("SELECT name FROM kdb.media WHERE sha256 = ? LIMIT 1", [sha]).fetchone()
    if not row or not row[0]:
        return None
    name = Path(row[0]).name
    for cand in (root / "annotated" / name, root / "papers" / name):
        if cand.is_file():
            return cand
    return None


def crops(root: Path, con, citations: list[dict], out_dir: Path, prefix: str) -> list[tuple[dict, Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    done, seen = [], set()
    for c in citations:
        if not c.get("bbox") or not c.get("page") or not c.get("sha256"):
            continue
        key = (c["sha256"], c["page"], tuple(c["bbox"]))
        if key in seen:
            continue
        seen.add(key)
        pdf = _pdf_for(root, con, c["sha256"])
        if pdf is None:
            continue
        with pdfplumber.open(pdf) as doc:
            page = doc.pages[c["page"] - 1]
            x0, y0, x1, y1 = c["bbox"]  # PDF points from the bottom-left
            top, bottom = page.height - y1, page.height - y0
            box = (max(0, x0 - MARGIN_X), max(0, top - MARGIN_Y), min(page.width, x1 + MARGIN_X),
                   min(page.height, bottom + MARGIN_Y))
            img = page.crop(box).to_image(resolution=160)
            img.draw_rect((x0 - 1.5, top - 1.5, x1 + 1.5, bottom + 1.5), fill=None, stroke=(220, 30, 30), stroke_width=2)
            path = out_dir / f"{prefix}-{len(done) + 1}-{c['paper']}-p{c['page']}.png"
            img.save(path, format="PNG")
        done.append((c, path))
    return done


def inline(path: Path) -> bool:
    """Print the image inline if the terminal supports it; True if it did."""
    if not sys.stdout.isatty():
        return False
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode()
    term = os.environ.get("TERM_PROGRAM", "")
    if os.environ.get("KITTY_WINDOW_ID"):
        chunks = [b64[i:i + 4096] for i in range(0, len(b64), 4096)]
        for i, ch in enumerate(chunks):
            m = 1 if i < len(chunks) - 1 else 0
            head = f"a=T,f=100,m={m}" if i == 0 else f"m={m}"
            sys.stdout.write(f"\033_G{head};{ch}\033\\")
        sys.stdout.write("\n")
        return True
    if term in ("iTerm.app", "WezTerm", "vscode") or os.environ.get("LC_TERMINAL") == "iTerm2":
        sys.stdout.write(f"\033]1337;File=inline=1;size={len(data)};preserveAspectRatio=1:{b64}\a\n")
        return True
    return False

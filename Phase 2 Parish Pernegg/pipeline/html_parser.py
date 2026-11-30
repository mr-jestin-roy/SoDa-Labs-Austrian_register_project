"""Chandra HTML -> table rows for one half page.

The rowspan/colspan grid logic is the one from Phase 1 convert_html_to_xlsx.py (cells are placed
in the next free grid slot; a spanned cell keeps its text in the origin slot). Merged headers are
kept simple: each column's header is the de-duplicated join of the header-row texts above it
("Im Jahre 1895 / gestorben"). Non-table layout blocks (page headers, text blocks) are kept as
text so nothing the model wrote is lost.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from bs4 import BeautifulSoup

try:
    import lxml  # noqa: F401
    _PARSER = "lxml"
except ImportError:  # pragma: no cover
    _PARSER = "html.parser"


@dataclass
class ParsedHalf:
    has_table: bool = False
    n_tables: int = 0
    header: list[str] = field(default_factory=list)
    header_rows: int = 0
    rows: list[list[str]] = field(default_factory=list)
    text_blocks: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _cell_text(cell) -> str:
    for br in cell.find_all("br"):
        br.replace_with("\n")
    t = cell.get_text(strip=False)
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    return re.sub(r"\n{2,}", "\n", t).strip()


def _span(cell, name: str) -> int:
    try:
        return max(1, min(int(str(cell.get(name, 1)).strip() or 1), 200))
    except ValueError:
        return 1


def table_grid(table) -> tuple[list[list[str]], list[bool], int]:
    """Return (grid rows of texts, is_header flag per row, ncols)."""
    grid: dict[tuple[int, int], str] = {}
    is_header: list[bool] = []
    trs = table.find_all("tr")
    for r, tr in enumerate(trs):
        cells = tr.find_all(["th", "td"], recursive=False) or tr.find_all(["th", "td"])
        in_thead = tr.find_parent("thead") is not None
        is_header.append(bool(cells) and (in_thead or all(c.name == "th" for c in cells)))
        col = 0
        for cell in cells:
            while (r, col) in grid:
                col += 1
            text = _cell_text(cell)
            rs, cs = _span(cell, "rowspan"), _span(cell, "colspan")
            for dr in range(rs):
                for dc in range(cs):
                    # header spans carry the text into every covered slot (for header flattening);
                    # body spans keep it in the origin slot only, as convert_html_to_xlsx.py did
                    origin = dr == 0 and dc == 0
                    grid[(r + dr, col + dc)] = text if (origin or is_header[-1]) else ""
            col += cs
    nrows = len(trs)
    ncols = max((c + 1 for (_, c) in grid), default=0)
    rows = [[grid.get((r, c), "") for c in range(ncols)] for r in range(nrows)]
    return rows, is_header, ncols


def _flatten_header(rows: list[list[str]], ncols: int) -> list[str]:
    out = []
    for c in range(ncols):
        parts: list[str] = []
        for r in rows:
            t = r[c] if c < len(r) else ""
            t = re.sub(r"-\n", "", t).replace("\n", " ").strip()
            if t and (not parts or parts[-1] != t):
                parts.append(t)
        out.append(" / ".join(parts) if parts else f"col{c + 1}")
    # make header names unique so they can be used as keys
    seen: dict[str, int] = {}
    uniq = []
    for h in out:
        if h in seen:
            seen[h] += 1
            uniq.append(f"{h} ({seen[h]})")
        else:
            seen[h] = 1
            uniq.append(h)
    return uniq


def parse_html(content: str) -> ParsedHalf:
    res = ParsedHalf()
    soup = BeautifulSoup(content or "", _PARSER)
    tables = soup.find_all("table")
    # ignore tables nested inside other tables (their text stays in the outer cell)
    tables = [t for t in tables if t.find_parent("table") is None]
    res.n_tables = len(tables)

    parsed = []
    for t in tables:
        rows, is_header, ncols = table_grid(t)
        parsed.append((rows, is_header, ncols))
    if parsed:
        res.has_table = True
        main_i = max(range(len(parsed)), key=lambda i: sum(len(r) for r in parsed[i][0]))
        rows, is_header, ncols = parsed[main_i]
        n_head = 0
        while n_head < len(rows) and is_header[n_head]:
            n_head += 1
        res.header_rows = n_head
        res.header = _flatten_header(rows[:n_head], ncols) if n_head else [f"col{c + 1}" for c in range(ncols)]
        body = []
        for i, (rws, ish, nc) in enumerate(parsed):   # document order
            if i == main_i:
                body.extend(r for r, h in zip(rows[n_head:], is_header[n_head:]) if not h)
                continue
            extra = [r for r, h in zip(rws, ish) if not h]
            if nc == ncols:
                body.extend(extra)
                res.notes.append("merged_extra_table")
            else:
                res.text_blocks.append({"label": "Table (extra)",
                                        "text": "\n".join(" | ".join(r) for r in rws)})
                res.notes.append("extra_table_kept_as_text")
        res.rows = body
        widths = {sum(1 for c in r if c) for r in body if any(r)}
        if len(widths) > 1 and n_head > 1:
            res.notes.append("merged_header")

    for t in tables:
        t.decompose()
    blocks = soup.find_all(attrs={"data-label": True})
    if blocks:
        for b in blocks:
            if b.find_parent(attrs={"data-label": True}) is not None:
                continue
            txt = _cell_text(b)
            if txt:
                res.text_blocks.append({"label": b.get("data-label", ""), "text": txt})
    else:
        txt = _cell_text(soup)
        if txt:
            res.text_blocks.append({"label": "text", "text": txt})
    return res

"""Bad-output detectors for one Chandra answer (one half page).

Flags (a half can carry several):
  truncated        finish_reason == "length" (hit the 4,096-token cap)
  text_blocks      no <table> at all: Chandra answered in layout text blocks instead of a table
  empty_cell_loop  a long run of empty <td> cells (the model kept emitting blank cells)
  repeated_rows    the same non-empty row repeated back-to-back, or many times on one half
  token_loop       a short unit with letters/digits repeated many times in a row ("J. J. J. ...")
Thresholds are deliberately loose so that a blank bottom-of-page block (a few empty ruled rows)
is not called a loop.
"""
from __future__ import annotations

import html as _html
import re
from collections import Counter

EMPTY_RUN_CELLS = 100        # consecutive empty <td> cells (across rows) -> empty_cell_loop
EMPTY_RUN_ROWS = 15          # consecutive rows whose cells are all empty -> empty_cell_loop
REPEAT_CONSECUTIVE = 3       # identical non-empty rows back-to-back -> repeated_rows
REPEAT_TOTAL = 4             # identical non-empty row this often on one half -> repeated_rows
TOKEN_LOOP_REPEATS = 15      # unit repeated this many times in a row -> token_loop

_TR_RE = re.compile(r"<tr\b[^>]*>(.*?)(?=<tr\b|</tbody>|</table>|$)", re.S | re.I)
_CELL_RE = re.compile(r"<t([dh])\b[^>]*>(.*?)(?=<t[dh]\b|</tr>|<tr\b|</tbody>|</table>|$)", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_LOOP_RE = re.compile(r"(.{2,60}?)\1{%d,}" % (TOKEN_LOOP_REPEATS - 1), re.S)

FLAG_ORDER = ["text_blocks", "truncated", "empty_cell_loop", "repeated_rows", "token_loop"]


def _text(fragment: str) -> str:
    t = _TAG_RE.sub(" ", fragment)
    return re.sub(r"\s+", " ", _html.unescape(t)).strip()


def has_table(content: str) -> bool:
    return bool(re.search(r"<table\b", content or "", re.I))


def _rows(content: str) -> list[list[str]]:
    """Body rows as lists of cell texts (regex based so it also works on truncated HTML)."""
    rows = []
    for m in _TR_RE.finditer(content):
        cells = [(kind, _text(body)) for kind, body in _CELL_RE.findall(m.group(1))]
        if cells and all(k.lower() == "d" for k, _ in cells):
            rows.append([t for _, t in cells])
    return rows


def max_empty_cell_run(rows: list[list[str]]) -> tuple[int, int]:
    """(longest run of empty cells, longest run of all-empty rows)."""
    best_c = cur_c = best_r = cur_r = 0
    for r in rows:
        for c in r:
            cur_c = cur_c + 1 if not c else 0
            best_c = max(best_c, cur_c)
        cur_r = cur_r + 1 if not any(r) else 0
        best_r = max(best_r, cur_r)
    return best_c, best_r


def repeated_rows(rows: list[list[str]]) -> tuple[int, int]:
    """(longest run of identical non-empty rows, highest count of one non-empty row)."""
    keys = ["|".join(r) if sum(len(c) for c in r) >= 3 else None for r in rows]
    best = cur = 0
    prev = None
    for k in keys:
        cur = cur + 1 if (k is not None and k == prev) else (1 if k is not None else 0)
        best = max(best, cur)
        prev = k
    cnt = Counter(k for k in keys if k is not None)
    return best, max(cnt.values(), default=0)


def token_loop(content: str) -> str | None:
    """Return the looping unit if some unit with letters/digits repeats TOKEN_LOOP_REPEATS+ times."""
    text = _text(content)
    for m in _LOOP_RE.finditer(text):
        unit = m.group(1)
        if any(ch.isalnum() for ch in unit):
            return unit
    return None


def detect(content: str, finish_reason: str | None) -> tuple[list[str], dict]:
    """Return (flags, details) for one Chandra answer."""
    content = content or ""
    flags: set[str] = set()
    details: dict = {}
    if finish_reason == "length":
        flags.add("truncated")
    if not has_table(content):
        flags.add("text_blocks")
    rows = _rows(content)
    details["body_rows"] = len(rows)
    run_c, run_r = max_empty_cell_run(rows)
    details["max_empty_cell_run"], details["max_empty_row_run"] = run_c, run_r
    if run_c >= EMPTY_RUN_CELLS or run_r >= EMPTY_RUN_ROWS:
        flags.add("empty_cell_loop")
    consec, total = repeated_rows(rows)
    details["max_repeat_consecutive"], details["max_repeat_total"] = consec, total
    if consec >= REPEAT_CONSECUTIVE or total >= REPEAT_TOTAL:
        flags.add("repeated_rows")
    unit = token_loop(content)
    if unit:
        flags.add("token_loop")
        details["loop_unit"] = unit[:60]
    return [f for f in FLAG_ORDER if f in flags], details


def is_bad(flags: list[str]) -> bool:
    return bool(flags)


def clean_content(content: str) -> str:
    """Strip markdown code fences the model sometimes adds (as fast_chandra_ocr.py did)."""
    c = (content or "").strip()
    c = re.sub(r"^```(?:html)?\s*", "", c)
    c = re.sub(r"\s*```$", "", c)
    return c

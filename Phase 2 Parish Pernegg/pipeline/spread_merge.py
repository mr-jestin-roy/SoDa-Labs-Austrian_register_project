"""Recombine per-half Excel files (<label>_L.xlsx + <label>_R.xlsx) into one workbook per spread,
with a fixed column template per register type, text-only surname suggestions and a Year column.

Layout (by the book's register type):
  baptism / marriage  one entry runs across both pages: L entries + R entries side by side
  death               each page is a complete register page: entries stacked, "side" column L/R
  index               alphabetical lists: one row per name entry (Register, Name, Seite)
  other               combined / unknown books: rows stacked, source columns kept in "unmapped"
  _F pages            single pages (cover, end page): rows kept in "unmapped", same columns

Entry segmentation (per half): a row starts a new entry ("anchor") or continues the previous one.
  L: anchor = a number in the Post-Nr. column (a repeated identical number = Chandra split one row);
     fallback when a half has no numbers: >=3 substantive cells. Year rows and numbered document
     lists (marriage books) are not anchors; page column sums become "page_total" rows.
  R: several rules are tried (>=2 substantive cells; first column and >=2; >=3; first column);
     the first whose entry count equals the L entry count wins -> "aligned". Otherwise R entries are
     placed by estimated vertical overlap -> "needs_review". Truncated / looping halves are never
     "aligned".
Column mapping onto the template: spread_template.py. Cells are moved, never edited; what cannot be
placed goes to the "unmapped" column. Verbatim half tables are kept as Left_Page / Right_Page.

Per parish, under <root>/<Display name>/ (default root: "Google Drive Excel outputs for Paul"):
  reads  xlsx/<sig>/, surnames_v2/, run_summary_per_book.csv
  writes xlsx_spreads/<sig>/<label>.xlsx, <sig>/_book_<sig>_all_spreads.xlsx,
         <parish>_parish_all_books.xlsx, QA_spread_report.csv, QA_book_summary.csv,
         QA_verification_<parish>.csv, mapping_coverage.csv, build_log.json
Pipeline state (state.sqlite, raw manifests) stays in the pipeline folders.

Usage:
  python spread_merge.py                          # Pernegg
  python spread_merge.py --parish frohnleiten [--sync]
  options: --root DIR  --workers 16  --books SIG...  --verify-only
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.cell import WriteOnlyCell
from openpyxl.utils import get_column_letter

import spread_template as T

EXTRA = ["p_filler", "review", "rtb_suggestion", "rtb_prob", "rtb_abstain"]
BOOKS = {
    "8708": ("Taufbuch 7 (1882–1900)", "baptism"),
    "12276": ("Taufbuch 8 (1901–1924)", "baptism"),
    "6346-TB-09": ("Taufbuch 9 (1925–1938)", "baptism"),
    "11197": ("Trauungsbuch 6 (1886–1921)", "marriage"),
    "12287": ("Trauungsbuch 7 (1921–1938)", "marriage"),
    "8758": ("Sterbebuch 6 (1894–1938)", "death"),
    "8762": ("Taufindex (1892–1938)", "index"),
    "8766": ("Trauungsindex (1892–1938)", "index"),
    "8769": ("Sterbeindex (1892–1938)", "index"),
}
# Missing at source (Matricula), known from the run summary.
KNOWN_MISSING = {"12276": ["Seite 264 (K)"]}

NUM_RE = re.compile(r"^\s*(\d{1,3})\s*\.?\s*$")  # 4 digits = year rows, not entry numbers
# Marriage entries list their supporting documents ("Ehedocumente: 1. Taufschein ... 2. ...") on the
# left page; those numbers are not entry numbers.
DOCLIST_RE = re.compile(r"[dD]o[ck]u?m|Beilage|Vorl[aä]ufer")
MONTH_RE = re.compile(r"J[aäe]n|Feb|M[aä]r|Apr|Mai|Jun|Jul|Aug|Sep|Okt|Oct|Nov|Dez|Dec")
# a real entry's date cell starts with the day, "Am", the year or the month (document items start with
# the document's name, even when they quote a date)
DATE_START_RE = re.compile(r"^\s*(Am\b|\d|J[aäe]n|Feb|M[aä]r|Apr|Mai|Jun|Jul|Aug|Sep|Okt|Oct|Nov|Dez|Dec)")
DEMOTE = ("truncated", "empty_cell_loop", "token_loop", "repeated_rows")
TRIVIAL = set("/.-—–|\"„“”',;:_ ")

HEADER_FILL = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
HEADER_FONT = Font(bold=True, color="FFFFFF")
META_FONT = Font(bold=True)
REVIEW_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
BLOCK_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")


# ----------------------------------------------------------------------------------- reading
def s(v) -> str:
    return "" if v is None else str(v)


def substantive(v) -> bool:
    t = s(v).strip()
    return bool(t) and not all(ch in TRIVIAL for ch in t)


def read_half(path: Path) -> dict:
    wb = load_workbook(path, read_only=True)
    ws = wb["Table"]
    raw = [list(r) for r in ws.iter_rows(values_only=True)]
    blocks = []
    if "Text blocks" in wb.sheetnames:
        blocks = [list(r) for r in wb["Text blocks"].iter_rows(values_only=True)][1:]
    wb.close()
    meta = [s(x) for x in raw[0] if x is not None]
    hdr = raw[1] if len(raw) > 1 else []
    n = next((i for i, h in enumerate(hdr) if h == "p_filler"), len(hdr))
    header = [s(h) for h in hdr[:n]]
    rows = []
    for i, r in enumerate(raw[2:], start=3):  # Excel row number in the half file
        r = list(r) + [None] * (len(hdr) - len(r))
        cells = r[:n]
        ex = dict(zip(EXTRA, r[n:n + len(EXTRA)]))
        rows.append({"xrow": i, "cells": cells, "extra": ex,
                     "empty": not any(s(c).strip() for c in cells)})
    m = {"book": "", "page": "", "side": "", "type": "", "issues": ""}
    for t in meta:
        k, _, v = t.partition(": ")
        if k == "page type":
            m["type"] = v
        elif k in m:
            m[k] = v
    return {"path": path, "meta": m, "meta_raw": raw[0], "header_raw": hdr, "header": header,
            "text_blocks_only": header[:2] == ["block", "text"], "rows": rows, "raw": raw,
            "blocks": blocks}


# ------------------------------------------------------------------------------ segmentation
def nsub(row) -> int:
    return sum(substantive(c) for c in row["cells"])


def post_col(header) -> int:
    for j, h in enumerate(header[:3]):
        hl = h.lower()
        if "post" in hl or "nr" in hl.split("/")[0] or "bef" in hl:
            return j
    return 0


def entry_no(row, pc):
    m = NUM_RE.match(s(row["cells"][pc])) if pc < len(row["cells"]) else None
    return int(m.group(1)) if m else None


def group(rows, is_anchor, key=None):
    """Split non-empty rows into entries. Returns (groups, pre_rows_flag)."""
    groups, cur, pre = [], None, False
    prev_key = object()
    for r in rows:
        if r["empty"]:
            continue
        if is_anchor(r):
            k = key(r) if key else None
            if cur is not None and key and k == prev_key and cur["rows"]:
                cur["rows"].append(r)  # same number repeated -> Chandra split one entry
                continue
            if cur is not None and not cur["anchored"]:
                cur["rows"].append(r)  # leading rows become part of the first entry
                cur["anchored"], cur["no"] = True, k
            else:
                cur = {"rows": [r], "anchored": True, "no": k}
                groups.append(cur)
            prev_key = k
        else:
            if cur is None:
                cur = {"rows": [], "anchored": False, "no": None}
                groups.append(cur)
                pre = True
            cur["rows"].append(r)
    return groups, pre


def numbered_rows(half, pc):
    """{excel row: entry number} for rows that really start an entry (document-list items excluded)."""
    out, expect = {}, None  # expect = next item number while inside a document list
    for r in half["rows"]:
        if r["empty"]:
            continue
        head = " ".join(s(c) for c in r["cells"][:2])
        n = entry_no(r, pc)
        if DOCLIST_RE.search(head):
            expect = 1
            continue
        if expect is not None and n is not None:
            date = s(r["cells"][pc + 1]) if len(r["cells"]) > pc + 1 else ""
            dated = DATE_START_RE.match(date) and MONTH_RE.search(date)
            if n <= expect + 1 and not dated:
                expect = n + 1
                continue
            expect = None
        if n is not None:
            out[r["xrow"]] = n
    return out


def is_page_total(row, pc):
    """Bottom-of-page tally row (column sums): several cells, all bare numbers, no entry number."""
    vals = [s(c).strip().rstrip(".") for j, c in enumerate(row["cells"]) if substantive(c)]
    return (len(vals) >= 3 and entry_no(row, pc) is None and all(v.isdigit() for v in vals)
            and any(len(v) >= 2 for v in vals))


YEAR_RE = re.compile(r"^\s*1[89]\d\d\.?\s*$")


def pull_back_date_heads(groups, pc):
    """The entry number is often printed below the year / month lines: move trailing year or month
    rows (no number) from the end of an entry to the entry that follows."""
    def heads_next(r):
        c0 = s(r["cells"][pc]).strip()
        date = s(r["cells"][pc + 1]).strip() if len(r["cells"]) > pc + 1 else ""
        if YEAR_RE.match(c0):
            return True
        return not c0 and bool(YEAR_RE.match(date) or
                               (MONTH_RE.match(date) and len(date) <= 20))

    for prev, nxt in zip(groups, groups[1:]):
        while len(prev["rows"]) > 1 and heads_next(prev["rows"][-1]):
            nxt["rows"].insert(0, prev["rows"].pop())


def seg_left(half, numbered: bool = True):
    pc = post_col(half["header"])
    totals = [r for r in half["rows"] if not r["empty"] and is_page_total(r, pc)]
    skip = {r["xrow"] for r in totals}
    rows = [r for r in half["rows"] if r["xrow"] not in skip]
    nums = numbered_rows(half, pc) if numbered else {}
    if not numbered:  # no entry-number column: a row with four or more filled cells starts an entry
        g, pre = group(rows, lambda r: nsub(r) >= 4)
        pull_back_date_heads(g, 0)
        return g, pre, "L:cells>=4 (form has no entry numbers)", totals
    if nums:
        g, pre = group(rows, lambda r: r["xrow"] in nums, lambda r: nums[r["xrow"]])
        pull_back_date_heads(g, pc)
        return g, pre, "L:post_nr", totals
    g, pre = group(rows, lambda r: nsub(r) >= 3)
    return g, pre, "L:cells>=3", totals


R_RULES = [
    ("R:cells>=2", lambda r: nsub(r) >= 2),
    ("R:col1&cells>=2", lambda r: substantive(r["cells"][0]) and nsub(r) >= 2),
    ("R:cells>=3", lambda r: nsub(r) >= 3),
    ("R:col1", lambda r: substantive(r["cells"][0])),
]


def extent(groups):
    """Estimated vertical [start, end) of each group as a fraction of the half's text height."""
    hs = [[max([s(c).count("\n") + 1 for c in r["cells"] if s(c).strip()] or [1]) for r in g["rows"]]
          for g in groups]
    tot = sum(sum(h) for h in hs) or 1
    out, y = [], 0
    for h in hs:
        out.append((y / tot, (y + sum(h)) / tot))
        y += sum(h)
    return out


def assign_by_overlap(lg, rg):
    le, re_ = extent(lg), extent(rg)
    res, last = [], 0
    for (a, b) in re_:
        best, bi = -1, last
        for i in range(last, len(le)):
            ov = min(b, le[i][1]) - max(a, le[i][0])
            if ov > best:
                best, bi = ov, i
        res.append(bi)
        last = bi
    return res


# --------------------------------------------------------------------------------- pairing
def build_continuation(L, R, numbered: bool = True):
    """Returns entries list, header, status dict."""
    nl, nr = len(L["header"]), len(R["header"]) if R else 0
    lg, lpre, lrule, totals = seg_left(L, numbered)
    reasons, rule = [], lrule
    if R is None or R["text_blocks_only"]:
        rg, rrule, assign = [], "R:none", []
        unplaced = [r for r in (R["rows"] if R else []) if not r["empty"]]
        reasons.append("R half has no table (text blocks only)" if R else "R half missing")
        status = "needs_review"
    else:
        unplaced = []
        cands = []
        for name, fn in R_RULES:
            g, pre = group(R["rows"], fn)
            cands.append((name, g, pre))
        match = next((c for c in cands if len(c[1]) == len(lg)), None)
        if match:
            rrule, rg, rpre = match
            assign = list(range(len(rg)))
            status = "aligned"
        else:
            rrule, rg, rpre = cands[0]
            assign = assign_by_overlap(lg, rg) if lg else []
            status = "needs_review"
            reasons.append(f"entry count L={len(lg)} R={len(rg)} (best R rule {rrule}); "
                           "R assigned by vertical overlap")
            if not lg:
                unplaced = [r for g in rg for r in g["rows"]]
                rg, assign = [], []
        if rpre:
            reasons.append("R rows before first R entry attached to entry 1")
        rule = f"{lrule}+{rrule}"
    if lpre:
        reasons.append("L rows before first numbered row attached to entry 1")
    if lrule != "L:post_nr":
        reasons.append("no entry numbers on L; boundaries guessed from filled cells")

    # L numbering sanity
    nos = [g["no"] for g in lg if g["no"] is not None]
    if nos and status == "aligned":
        gaps = sum(1 for a, b in zip(nos, nos[1:]) if b != a + 1)
        if gaps:
            reasons.append(f"L entry numbers not consecutive ({gaps} jumps)")

    r_for_l = defaultdict(list)
    for gi, li in enumerate(assign):
        r_for_l[li].extend(rg[gi]["rows"])
    entries = [{"label": i + 1, "no": g["no"], "L": g["rows"], "R": r_for_l.get(i, [])}
               for i, g in enumerate(lg)]
    entries += [{"label": "unaligned", "no": None, "L": [], "R": [r]} for r in unplaced]
    entries += [{"label": "page_total", "no": None, "L": [r], "R": []} for r in totals]
    many = sum(1 for n in Counter(assign).values() if n > 1)
    empty_r = sum(1 for e in entries if isinstance(e["label"], int) and not e["R"])
    if status == "needs_review" and assign:
        reasons.append(f"{many} L entries got >1 R entry, {empty_r} got none")
    conf = "high" if status == "aligned" and rrule == "R:cells>=2" and lrule == "L:post_nr" \
        and not reasons else ("medium" if status == "aligned" else "low")
    return entries, {"status": status, "confidence": conf, "rule": rule, "reasons": reasons,
                     "n_entries": len(lg), "n_R_entries": len(rg)}


def build_stacked(halves, group_rows: bool, numbered: bool = True):
    entries, reasons, k = [], [], 0
    for h in halves:
        side = h["meta"]["side"]
        totals = []
        if group_rows and not numbered and not h["text_blocks_only"]:
            g, pre = group(h["rows"], lambda r: nsub(r) >= 3)
        elif group_rows and not h["text_blocks_only"]:
            g, pre, _, totals = seg_left(h)
            if pre:
                reasons.append(f"{side} rows before first numbered row attached to entry 1")
        else:
            g = [{"rows": [r], "no": None} for r in h["rows"] if not r["empty"]]
        for e in g:
            k += 1
            entries.append({"label": k, "no": e["no"], "side": side, side: e["rows"]})
        entries += [{"label": "page_total", "no": None, "side": side, side: [r]} for r in totals]
        if h["text_blocks_only"]:
            reasons.append(f"{side} half has no table (text blocks kept in unmapped)")
    status = "aligned" if not any("no table" in x for x in reasons) else "needs_review"
    conf = "n/a"
    if group_rows:
        nos = [e["no"] for e in entries if e["no"] is not None]
        gaps = sum(1 for a, b in zip(nos, nos[1:]) if b != a + 1)
        if gaps:
            reasons.append(f"entry numbers not consecutive across pages ({gaps} jumps)")
        if not numbered:
            reasons.append("form has no entry numbers; entry boundaries guessed from filled cells")
        conf = "medium" if reasons else "high"
    return entries, {"status": status, "confidence": conf,
                     "rule": "stacked" + ("+grouped" if group_rows else ""), "reasons": reasons,
                     "n_entries": k, "n_R_entries": 0}


def join_extra(rows, k):
    vals = [f"r{r['xrow']}: {s(r['extra'].get(k))}" for r in rows if s(r["extra"].get(k)).strip()]
    return "\n".join(vals) if vals else None


def pmax(rows):
    v = [r["extra"].get("p_filler") for r in rows if isinstance(r["extra"].get("p_filler"), (int, float))]
    return round(max(v), 4) if v else None


# --------------------------------------------------------------------------------- columns
SN_SUFFIX = ("suggested surname", "confidence", "outcome", "alternatives / reason")
YEAR_HEAD_RE = re.compile(r"^\s*(?:Jahr\s*)?(1[89]\d\d)\s*\.?\s*$")
YEAR_ANY_RE = re.compile(r"(?<!\d)(1[89]\d\d)(?!\d)")


def layout_of(rtype):
    return "side_by_side" if rtype in ("baptism", "marriage", "marriage_old") else "index" if rtype == "index" else "stacked"


def with_surname_cols(cols, surname_cols):
    out = []
    for c in cols:
        out.append(c)
        if c in surname_cols:
            out += [f"{c} – {x}" for x in SN_SUFFIX]
    return out


def fixed_header(rtype):
    sn = T.SURNAME_COLUMNS.get(rtype, [])
    lay = layout_of(rtype)
    lead = ["entry", "entry_no (parsed)", "Year", "Year basis"]
    if lay == "side_by_side":
        cols = lead[:]
        for side in "LR":
            um = f"{side} {T.UNMAPPED}"
            cols += with_surname_cols(T.TEMPLATES[rtype][side] + [um], sn + [um])
            cols.append(f"{side} other surname notes")
        return cols + ["L_rows", "R_rows", "L_review", "R_review", "L_p_filler_max", "R_p_filler_max"]
    tpl = T.TEMPLATES["index" if lay == "index" else rtype if rtype in T.TEMPLATES else "other"]["L"]
    cols = lead + ["side"] + with_surname_cols(tpl + [T.UNMAPPED], sn + [T.UNMAPPED])
    return cols + ["other surname notes", "src_rows", "review", "p_filler_max"]


# --------------------------------------------------------------------------------- surnames
def load_surnames(surn_dir: Path, sig: str):
    """{half file stem: {(excel row, source col index): [items]}}, total items."""
    files = sorted((surn_dir / "books").glob(f"*_{sig}_surnames.csv")) if surn_dir.is_dir() else []
    out, n = defaultdict(lambda: defaultdict(list)), 0
    for f in files[:1]:
        with open(f, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                _, half, row, col = r["Item ID"].split("|")
                out[half][(int(row) + 3, int(col))].append(r)  # parsed row 0 = Excel row 3
                n += 1
    return {k: dict(v) for k, v in out.items()}, n, bool(files)


def surname_values(items):
    """(suggested, confidence, outcome, note) for the items that landed in one output cell."""
    one = len(items) == 1
    sug, conf, outc, note = [], [], [], []
    for it in items:
        name, oc = it["OCR surname"], it["Outcome"]
        outc.append(oc if one else f"{name}: {oc}")
        if oc != "possible_misread":
            continue
        sug.append(it["Suggested surname"] if one else f"{name} → {it['Suggested surname']}")
        c = it["Decision confidence"]
        conf.append(float(c) if one and c else f"{name}: {c}")
        alt = it["Alternative suggestions"]
        note.append(("" if one else f"{name}: ") + (f"alternatives: {alt}; " if alt else "") + it["Reason"])

    def j(v):
        return None if not v else v[0] if len(v) == 1 else "\n".join(str(x) for x in v)
    return j(sug), j(conf), j(outc), (j(note) or None) and str(j(note))[:32000]


def put_surnames(vals: dict, col: str, items: list, other_key: str):
    if not items:
        return
    if f"{col} – outcome" in vals["_allowed"]:
        vals["_sn"][col].extend(items)
    else:
        vals["_other"][other_key].extend((col, it) for it in items)


def finish_surnames(vals: dict):
    for col, items in vals.pop("_sn").items():
        for suffix, v in zip(SN_SUFFIX, surname_values(items)):
            vals[f"{col} – {suffix}"] = v
    for key, pairs in vals.pop("_other").items():
        vals[key] = "\n".join(
            f"{c}: {it['OCR surname']} [{it['Outcome']}]"
            + (f" → {it['Suggested surname']} ({it['Decision confidence']})"
               if it["Outcome"] == "possible_misread" else "") for c, it in pairs)
    vals.pop("_allowed")


def new_vals(header):
    return {"_allowed": set(header), "_sn": defaultdict(list), "_other": defaultdict(list)}


def add(vals, col, v):
    if v is None or not str(v).strip():
        return
    vals[col] = v if col not in vals else f"{vals[col]}\n{v}"


# --------------------------------------------------------------------------------- mapping
def half_maps(halves, rtype):
    """Per half: template column (or None) for every source column, and notes."""
    maps = {}
    for side, h in halves.items():
        rows = [r["cells"] for r in h["rows"] if not r["empty"]]
        if side == "F" or h["text_blocks_only"] or rtype in ("other", "index"):
            m, notes = [None] * len(h["header"]), (["no table (text blocks)"] if h["text_blocks_only"] else [])
        else:
            m, notes = T.map_half(rtype, side, h["header"], rows)
        maps[side] = (m, notes)
    return maps


def place_rows(vals, rows, h, m, prefix, items):
    """Move the cells of these source rows into template columns; returns surname items placed."""
    placed = []
    um = f"{prefix}{T.UNMAPPED}"
    other = f"{prefix}other surname notes"
    for r in rows:
        for j, v in enumerate(r["cells"]):
            its = items.get((r["xrow"], j), [])
            placed += its
            target = m[j] if j < len(m) else None
            if target is None:
                if v is not None and str(v).strip():
                    label = h["header"][j]
                    add(vals, um, v if h["text_blocks_only"] else f"{label}: {v}")
                put_surnames(vals, um, its, other)
            else:
                add(vals, target, v)
                put_surnames(vals, target, its, other)
    return placed


# --------------------------------------------------------------------------------- years
def year_marks(h):
    """(year printed in the half's column header or None, [(excel row, year heading)])."""
    hy = None
    for x in h["header"]:
        m = YEAR_ANY_RE.search(x)
        if m:
            hy = int(m.group(1))
            break
    marks = []
    for r in h["rows"]:
        for c in r["cells"][:3]:
            m = YEAR_HEAD_RE.match(s(c))
            if m:
                marks.append((r["xrow"], int(m.group(1))))
                break
    return hy, marks


def year_for(rows, h, m, rtype, span, facing=None):
    lo, hi = span

    def ok(y):
        return lo is None or lo - 1 <= y <= hi + 1
    date_cols = [j for j, t in enumerate(m) if t in T.DATE_COLUMNS.get(rtype, [])]
    for r in rows[:3]:
        if DOCLIST_RE.search(" ".join(s(c) for c in r["cells"][:3])):
            break
        for j in date_cols:
            found = YEAR_ANY_RE.search(s(r["cells"][j]))
            if found and ok(int(found.group(1))):
                head_only = YEAR_HEAD_RE.match(s(r["cells"][j]))
                return int(found.group(1)), "derived: year heading" if head_only else "date cell"
    hy, marks = year_marks(h)
    last = max((r["xrow"] for r in rows), default=0)
    prior = [y for x, y in marks if x <= last and ok(y)]
    if prior:
        return prior[-1], "derived: year heading"
    if hy is not None and ok(hy):
        return hy, "derived: year in column header"
    if facing is not None:
        fy, fmarks = year_marks(facing)
        for y in [y for _, y in fmarks] + [fy]:
            if y is not None and ok(y):
                return y, "derived: year on facing page"
    if lo is not None:
        return (f"{lo}–{hi}" if lo != hi else lo), "derived: book range"
    return None, None


# --------------------------------------------------------------------------------- rendering
def render_entries(entries, halves, maps, rtype, header, items_by_side, span):
    """Entry dicts -> row dicts keyed by column name."""
    lay = layout_of(rtype)
    out, placed = [], []
    for e in entries:
        vals = new_vals(header)
        vals["entry"], vals["entry_no (parsed)"] = e["label"], e["no"]
        if lay == "side_by_side":
            for side in "LR":
                rows = e.get(side) or []
                if e.get("side") == "F":  # single page in a side-by-side book
                    rows = e.get("F") or [] if side == "L" else []
                    src = "F"
                else:
                    src = side
                if not rows:
                    continue
                placed += place_rows(vals, rows, halves[src], maps[src][0], f"{side} ", items_by_side.get(src, {}))
                vals[f"{side}_rows"] = ",".join(str(r["xrow"]) for r in rows)
                vals[f"{side}_review"] = join_extra(rows, "review")
                vals[f"{side}_p_filler_max"] = pmax(rows)
            ysrc = "F" if e.get("side") == "F" else "L"
        else:
            ysrc = e["side"]
            rows = e.get(ysrc) or []
            vals["side"] = ysrc
            placed += place_rows(vals, rows, halves[ysrc], maps[ysrc][0], "", items_by_side.get(ysrc, {}))
            vals["src_rows"] = ",".join(str(r["xrow"]) for r in rows)
            vals["review"] = join_extra(rows, "review")
            vals["p_filler_max"] = pmax(rows)
        yrows = e.get(ysrc) or []
        if isinstance(e["label"], int) and yrows and ysrc != "F":
            vals["Year"], vals["Year basis"] = year_for(yrows, halves[ysrc], maps[ysrc][0], rtype, span,
                                                        halves.get("R" if ysrc == "L" else "L"))
        finish_surnames(vals)
        out.append(vals)
    return out, placed


def render_index(halves, header, items_by_side, span):
    """One output row per name entry; year headings in a name column apply to the names below."""
    out, placed, mapcols, k = [], [], {}, 0
    lo, hi = span
    for side, h in halves.items():
        rows = [r for r in h["rows"] if not r["empty"]]
        items = items_by_side.get(side, {})
        if h["text_blocks_only"] or side == "F":
            pairs, unused = [], list(range(len(h["header"])))
        else:
            pairs, unused = T.index_pairs(h["header"], [r["cells"] for r in rows])
        m = [None] * len(h["header"])
        for nj, dj, pj, _ in pairs:
            m[nj] = "Name"
            if dj is not None:
                m[dj] = "Datum"
            if pj is not None:
                m[pj] = "Seite"
        mapcols[side] = (m, ["no table (text blocks)"] if h["text_blocks_only"] else [])
        hy, _ = year_marks(h)
        blocks = [([c for c in (nj, dj, pj) if c is not None], reg) for nj, dj, pj, reg in pairs]
        if unused:
            blocks.append((unused, None))
        for cols, reg in blocks:
            current = hy
            for r in rows:
                has = [j for j in cols if s(r["cells"][j]).strip() or (r["xrow"], j) in items]
                if not has:
                    continue
                vals = new_vals(header)
                sub = {"xrow": r["xrow"], "cells": [r["cells"][j] if j in cols else None
                                                      for j in range(len(r["cells"]))], "extra": r["extra"]}
                sub_items = {key: v for key, v in items.items() if key[0] == r["xrow"] and key[1] in cols}
                placed += place_rows(vals, [sub], h, m, "", sub_items)
                head = YEAR_HEAD_RE.match(s(r["cells"][cols[0]]))
                if head:
                    current = int(head.group(1))
                    vals["entry"] = "year_heading"
                    vals["Year"], vals["Year basis"] = current, "year heading"
                elif not vals.get("Name"):  # text block / unplaced column: kept, not counted
                    vals["entry"] = "unmapped_row"
                else:
                    k += 1
                    vals["entry"] = k
                    if current is not None:
                        vals["Year"], vals["Year basis"] = current, "derived: year heading"
                    elif lo is not None:
                        vals["Year"], vals["Year basis"] = f"{lo}–{hi}", "derived: book range"
                if reg and vals.get("Name"):
                    vals["Register"] = reg
                vals["side"], vals["src_rows"] = side, str(r["xrow"])
                vals["review"], vals["p_filler_max"] = join_extra([sub], "review"), pmax([sub])
                finish_surnames(vals)
                out.append(vals)
    return out, placed, mapcols, k


# --------------------------------------------------------------------------------- building
def safe(v):
    if isinstance(v, str):
        return "".join(ch for ch in v if ch in "\n\t" or ord(ch) >= 32)
    return v


def flags_of(h):
    iss = h["meta"]["issues"]
    return [f"{h['meta']['side']}:{x.strip()}" for x in iss.split(",")] if iss and iss != "none" else []


def copy_sheet(wb, title, half):
    ws = wb.create_sheet(title)
    for r in half["raw"]:
        ws.append([safe(c) for c in r])
    for c in ws[1]:
        c.font = META_FONT
    if ws.max_row >= 2:
        for c in ws[2]:
            c.fill, c.font = HEADER_FILL, HEADER_FONT
            c.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "A3"
    for i in range(1, (ws.max_column or 1) + 1):
        ws.column_dimensions[get_column_letter(i)].width = 16


def save(wb, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    wb.save(tmp)
    os.replace(tmp, path)


def build_spread(job):
    sig, label, files, out_dir, info, items = job
    t0 = time.time()
    halves = {side: read_half(Path(files[side])) for side in "LRF" if side in files}
    L, R, F = halves.get("L"), halves.get("R"), halves.get("F")
    book, rtype, span = info["title"], info["type"], info["span"]
    lay = layout_of(rtype)
    header = fixed_header(rtype)
    items_by_side = {side: items.get(f"{label}_{side}", {}) for side in halves}

    if lay == "index":
        rows, placed, maps, n = render_index(halves, header, items_by_side, span)
        reasons = [f"{sd} half has no table (text blocks kept in unmapped)"
                   for sd, h in halves.items() if h["text_blocks_only"]]
        st = {"status": "needs_review" if reasons else "aligned", "confidence": "n/a", "rule": "one row per name",
              "reasons": reasons, "n_entries": n, "n_R_entries": 0}
        mode = "single" if F else "index"
    else:
        maps = half_maps(halves, rtype)
        if F:
            mode = "single"
            entries, st = build_stacked([F], group_rows=False)
        elif lay == "stacked":
            mode = "two_pages"
            entries, st = build_stacked([h for h in (L, R) if h], group_rows=rtype.startswith("death"),
                                        numbered=rtype not in ("death_old", "death_mid"))
        elif L:
            mode = "continuation"
            entries, st = build_continuation(L, R, numbered=rtype != "marriage_old")
        else:
            mode = "continuation"
            entries = [{"label": "unaligned", "no": None, "R": [r]} for r in R["rows"] if not r["empty"]]
            st = {"status": "needs_review", "confidence": "low", "rule": "none", "reasons": ["L half missing"],
                  "n_entries": 0, "n_R_entries": len(entries)}
        rows, placed = render_entries(entries, halves, maps, rtype, header, items_by_side, span)

    flags = sum((flags_of(h) for h in halves.values()), [])
    types = {sd: h["meta"]["type"] for sd, h in halves.items()}
    bad = [f for f in flags if f.split(":", 1)[1] in DEMOTE]
    if bad and mode != "single":
        st["status"], st["confidence"] = "needs_review", "low"
        st["reasons"].append("OCR output defect: " + ", ".join(bad))
    st.update({"mode": mode, "flags": flags})

    wb = Workbook()
    ws = wb.active
    ws.title = "Entries"
    ws.append([f"book: {sig} {book}", f"register type: {rtype}", f"spread: {label}", f"mode: {mode}",
               "sources: " + ", ".join(Path(files[sd]).name for sd in halves),
               f"alignment: {st['status']} ({st['confidence']}; {st['rule']})",
               "reasons: " + ("; ".join(st["reasons"]) or "none"),
               "flags: " + (", ".join(flags) or "none"),
               "page types: " + "; ".join(f"{k} {v}" for k, v in types.items())])
    for c in ws[1]:
        c.font = META_FONT
    ws.append(header)
    for c in ws[2]:
        c.fill, c.font = HEADER_FILL, HEADER_FONT
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    table = [[safe(r.get(c)) for c in header] for r in rows]
    for r, row in zip(rows, table):
        ws.append(row)
        if any(r.get(k) for k in ("review", "L_review", "R_review")):
            ws.cell(row=ws.max_row, column=1).fill = REVIEW_FILL
    for row in ws.iter_rows(min_row=3):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for i in range(1, len(header) + 1):
        ws.column_dimensions[get_column_letter(i)].width = 8 if i <= 4 else 18
    ws.freeze_panes = "E3"
    for title, h in (("Left_Page", L), ("Right_Page", R), ("Page", F)):
        if h is not None:
            copy_sheet(wb, title, h)
    cm = wb.create_sheet("Column_map")
    cm.append(["side", "source column", "source header", "template column", "note"])
    mapped = unmapped = 0
    colmap = []
    for sd, h in halves.items():
        m, notes = maps[sd]
        for j, src in enumerate(h["header"]):
            cm.append([sd, j + 1, safe(src), m[j] or T.UNMAPPED, "; ".join(notes) if j == 0 else None])
            n = sum(1 for r in h["rows"] if s(r["cells"][j]).strip())
            colmap.append((sd, j, m[j]))
            if not h["text_blocks_only"]:
                mapped += n if m[j] else 0
                unmapped += 0 if m[j] else n
    for c in cm[1]:
        c.font = META_FONT
    for col, w in zip("ABCDE", (6, 14, 50, 36, 60)):
        cm.column_dimensions[col].width = w
    blocks = [(sd, b) for sd, h in halves.items() for b in h["blocks"]]
    if blocks:
        wb2 = wb.create_sheet("Text blocks")
        wb2.append(["side", "block", "text"])
        for sd, b in blocks:
            wb2.append([sd] + [safe(x) for x in b])
    out = Path(out_dir) / sig / f"{label}.xlsx"
    save(wb, out)
    n_items = sum(len(v) for d in items_by_side.values() for v in d.values())
    return {"sig": sig, "label": label, "table": table, "header": header, "mapped_cells": mapped,
            "unmapped_cells": unmapped, "textblock_half": sum(h["text_blocks_only"] for h in halves.values()),
            "items": n_items, "placed_ids": [it["Item ID"] for it in placed],
            "secs": round(time.time() - t0, 3), **st}


# --------------------------------------------------------------------------------- jobs/audit
def natkey(label):
    m = re.search(r"(\d+)", label)
    return (0 if m else 1, int(m.group(1)) if m else 0, label)


def discover(xlsx_dir: Path, books):
    jobs, audit = [], {}
    for sig in books:
        by = defaultdict(dict)
        for p in sorted((xlsx_dir / sig).glob("*.xlsx")):
            m = re.match(r"^(.*)_(L|R|F)\.xlsx$", p.name)
            if m:
                by[m.group(1)][m.group(2)] = str(p)
        spreads = {k: v for k, v in by.items() if "F" not in v}
        audit[sig] = {"labels": len(by), "spreads": len(spreads), "single_pages": len(by) - len(spreads),
                      "incomplete_pairs": sorted(k for k, v in spreads.items() if not ("L" in v and "R" in v))}
        jobs += [(sig, label, files) for label, files in by.items()]
    return jobs, audit


# --------------------------------------------------------------------------- combined output
def wo_sheet(wb, title, header, rows, widths=18):
    ws = wb.create_sheet(title[:31])
    for i in range(1, len(header) + 1):
        ws.column_dimensions[get_column_letter(i)].width = widths
    ws.freeze_panes = "A2"
    cells = []
    for h in header:
        c = WriteOnlyCell(ws, value=h)
        c.font, c.fill = HEADER_FONT, HEADER_FILL
        cells.append(c)
    ws.append(cells)
    for r in rows:
        ws.append(r)


def book_rows(recs):
    header = ["spread", "alignment", "flags"] + recs[0]["header"]
    rows = ([r["label"], r["status"], ", ".join(r["flags"]) or None] + row
            for r in sorted(recs, key=lambda r: natkey(r["label"])) for row in r["table"])
    return header, rows


def write_book_workbook(sig, recs, out_dir: Path):
    wb = Workbook(write_only=True)
    wo_sheet(wb, "All entries", *book_rows(recs))
    save(wb, out_dir / sig / f"_book_{sig}_all_spreads.xlsx")


def csv_rows(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        return header, [[safe(c) for c in row] for row in r]


def write_parish_workbook(parish, books, by_book, out_dir: Path, surn_dir: Path):
    wb = Workbook(write_only=True)
    for sig in books:
        if sig in by_book:
            wo_sheet(wb, f"{sig} {books[sig]['type']}", *book_rows(by_book[sig]))
    dic = sorted(surn_dir.glob("surname_dictionary_*.csv")) if surn_dir.is_dir() else []
    if dic:
        wo_sheet(wb, "Surname dictionary", *csv_rows(dic[0]))
    for title, name in (("QA books", "QA_book_summary.csv"), ("Mapping coverage", "mapping_coverage.csv"),
                        ("QA spreads", "QA_spread_report.csv"),
                        ("QA verification", f"QA_verification_{parish}.csv")):
        if (out_dir / name).exists():
            wo_sheet(wb, title, *csv_rows(out_dir / name))
    path = out_dir / f"{parish}_parish_all_books.xlsx"
    save(wb, path)
    return path


# ------------------------------------------------------------------------------------ verify
CONTENT_SKIP = {"entry", "entry_no (parsed)", "Year", "Year basis", "side", "Register", "L_rows", "R_rows",
                "src_rows", "review", "L_review", "R_review", "p_filler_max", "L_p_filler_max",
                "R_p_filler_max"}


def verify_one(job):
    """Re-read the written spread file and the half files; check nothing was lost."""
    sig, label, files, out_dir, info, items = job
    out = Path(out_dir) / sig / f"{label}.xlsx"
    res = {"sig": sig, "label": label, "file": str(out)}
    problems = []
    try:
        wb = load_workbook(out, read_only=True)
        sheets = {n: [list(r) for r in wb[n].iter_rows(values_only=True)] for n in wb.sheetnames}
        wb.close()
        data = sheets["Entries"]
    except Exception as e:  # noqa: BLE001
        return {**res, "ok": False, "problems": f"unreadable: {e}", "mode": "?", "status": "?"}
    md = {t.partition(": ")[0]: t.partition(": ")[2] for t in (s(x) for x in data[0] if x is not None)}
    header = [s(h) for h in data[1]]
    body = [dict(zip(header, r + [None] * (len(header) - len(r)))) for r in data[2:]]
    mode, rtype = md.get("mode", ""), info["type"]
    lay = layout_of(rtype)
    halves = {side: read_half(Path(files[side])) for side in "LRF" if side in files}
    header_ok = header == fixed_header(rtype)
    if not header_ok:
        problems.append("header differs from the book template")
    if not body and any(not r["empty"] for h in halves.values() for r in h["rows"]):
        problems.append("no entry rows although halves have rows")

    # verbatim copies
    for side, h in halves.items():
        name = {"L": "Left_Page", "R": "Right_Page", "F": "Page"}[side]
        got = sheets.get(name)
        trim = lambda rows: [[s(safe(c)) for c in r if c not in (None, "")] for r in rows]  # noqa: E731
        if got is None or trim(got) != trim(h["raw"]):
            problems.append(f"{name} is not a verbatim copy")

    colmap = {(r[0], r[1] - 1): r[3] for r in sheets.get("Column_map", [])[1:]}
    claims = defaultdict(list)  # (side, xrow) -> output rows
    for bi, r in enumerate(body):
        if lay == "side_by_side":
            for pre in "LR":
                src = "F" if mode == "single" else pre
                for x in s(r.get(f"{pre}_rows")).split(","):
                    if x.strip():
                        claims[(src, int(x))].append(bi)
        elif s(r.get("src_rows")):
            for x in s(r["src_rows"]).split(","):
                claims[(r["side"], int(x))].append(bi)
    used = defaultdict(str)  # (output row, column) -> remaining text
    lost = mism = cells = 0
    for side, h in halves.items():
        for row in h["rows"]:
            if row["empty"]:
                continue
            c = claims.get((side, row["xrow"]), [])
            if not c:
                lost += 1
                continue
            if lay != "index" and len(c) > 1:
                problems.append(f"{side} row {row['xrow']} claimed twice")
            for j, v in enumerate(row["cells"]):
                if not s(v).strip():
                    continue
                cells += 1
                target = colmap.get((side, j), T.UNMAPPED)
                if target == T.UNMAPPED and lay == "side_by_side":
                    target = f"{'L' if side == 'F' else side} {T.UNMAPPED}"
                needle = s(safe(v))
                for bi in c:
                    key = (bi, target)
                    if key not in used:
                        used[key] = s(body[bi].get(target))
                    if needle in used[key]:
                        used[key] = used[key].replace(needle, "\x00", 1)  # each cell used once
                        break
                else:
                    mism += 1
    if lost:
        problems.append(f"{lost} source rows not in output")
    if mism:
        problems.append(f"{mism} cells not found in their mapped column")
    squash = lambda x: re.sub(r"[\s\-=⸗]", "", s(x)).lower()  # noqa: E731
    n_items = matched = 0
    for side, h in halves.items():
        byrow = {r["xrow"]: r["cells"] for r in h["rows"]}
        for (xrow, col), its in items.get(f"{label}_{side}", {}).items():
            for it in its:
                n_items += 1
                cell = byrow.get(xrow, [])
                matched += col < len(cell) and squash(it["OCR surname"]) in squash(cell[col])
    if matched != n_items:
        problems.append(f"{n_items - matched} surname items do not match their OCR cell")
    both = "Left_Page" in sheets and "Right_Page" in sheets and {"L", "R"} <= set(halves)
    n_ent = sum(1 for r in body if isinstance(r.get("entry"), int))
    al = md.get("alignment", "")
    nL = sum(not r["empty"] for r in halves["L"]["rows"]) if "L" in halves else 0
    nR = sum(not r["empty"] for r in halves["R"]["rows"]) if "R" in halves else 0
    if mode == "continuation" and n_ent > max(nL, 1):
        problems.append(f"more entries ({n_ent}) than L rows ({nL})")
    return {**res, "both_halves": both, "header_ok": header_ok, "lost_cells": lost + mism,
            "surname_items": n_items, "surname_matched": matched, "ok": not problems, "mode": mode, "status": al.split(" ")[0], "alignment": al,
            "reasons": md.get("reasons", ""), "flags": md.get("flags", ""), "entries": n_ent,
            "unaligned_rows": sum(r.get("entry") in ("unaligned", "page_total") for r in body),
            "L_rows": nL, "R_rows": nR, "cells_checked": cells, "problems": "; ".join(problems)}


# ------------------------------------------------------------------------------------ parish
HERE = Path(__file__).resolve().parent
PHASE2 = HERE.parent
REPO = PHASE2.parent
DEFAULT_ROOT = REPO / "Google Drive Excel outputs for Paul"
SNAPSHOT = REPO / "Graz-Seckau OCR" / "vm_snapshot"
DISPLAY_NAMES = {"pernegg": "Pernegg", "roethelstein": "Roethelstein",
                 "st-dionysen-oberaich": "St. Dionysen-Oberaich", "breitenau": "Breitenau",
                 "frohnleiten": "Frohnleiten", "bruck-an-der-mur": "Bruck an der Mur"}
VM_HOST = "RTB_Backed_VLM_Machine1"


def display_name(parish: str) -> str:
    """Folder name in the deliverables root (same names as sync_outputs_to_mac.sh)."""
    if parish in DISPLAY_NAMES:
        return DISPLAY_NAMES[parish]
    import config as C
    path = C.books_csv()
    with open(path, encoding="utf-8-sig", newline="") as f:
        name = next((r["parish_name"] for r in csv.DictReader(f)
                     if r.get("parish_slug") == parish and r.get("parish_name")), None)
    return name or parish


def deliverables(parish: str, root: str | None) -> Path:
    return Path(root or DEFAULT_ROOT) / display_name(parish)


def work_dir(parish: str) -> Path:
    """Pipeline state (state.sqlite), kept outside the deliverables."""
    return PHASE2 / "run_2026-11-30" / "work" if parish == "pernegg" else SNAPSHOT / parish / "work"


def manifest_root(parish: str) -> Path:
    return work_dir(parish) / "manifests" if parish == "pernegg" else SNAPSHOT / "raw" / parish


def sync_parish(parish: str, base: Path):
    """Read-only pull of this parish's outputs, state db and raw manifests. Never copies images."""
    ssh = ["-e", "ssh -o BatchMode=yes -o ConnectTimeout=20"]
    skip = ["--exclude", "*.jpg", "--exclude", "*.jpeg", "--exclude", "*.png", "--exclude", "*.part",
            "--exclude", "*.tmp", "--exclude", "*.log", "--exclude", "halves/", "--exclude", "crop_check/",
            "--exclude", "xlsx_spreads/"]
    remote = "/mnt/pernegg" if parish == "pernegg" else f"/mnt/matricula/graz-seckau/{parish}"
    work, manifests = work_dir(parish), manifest_root(parish)
    for d in (base, work, manifests):
        d.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--prune-empty-dirs", *ssh, *skip, f"{VM_HOST}:{remote}/out/", f"{base}/"],
                   check=True)
    subprocess.run(["rsync", "-a", *ssh, f"{VM_HOST}:{remote}/work/state.sqlite*", f"{work}/"], check=True)
    raw = "/mnt/pernegg/raw/" if parish == "pernegg" else f"/mnt/matricula/graz-seckau/raw/{parish}/"
    subprocess.run(["rsync", "-a", "--prune-empty-dirs", *ssh, "--include", "*/", "--include", "manifest.csv",
                    "--exclude", "*", f"{VM_HOST}:{raw}", f"{manifests}/"], check=True)


def expected_images(parish: str, sig: str):
    """(manifest rows, {label: set of sides listed in the pipeline state db}), either may be None."""
    root = manifest_root(parish)
    man_path = root / (f"oesterreich_graz-seckau_Pernegg_{sig}" if parish == "pernegg" else sig) / "manifest.csv"
    man = None
    if man_path.exists():
        with open(man_path, encoding="utf-8-sig", newline="") as f:
            man = list(csv.DictReader(f))
    halves = None
    db = work_dir(parish) / "state.sqlite"
    if db.exists():
        con = sqlite3.connect(db)
        halves = defaultdict(set)
        for label, side in con.execute("select label, side from halves where sig=?", (sig,)):
            halves[label].add(side)
        con.close()
    return man, halves


FORM_WIDTHS = {"baptism": ((18,), (5, 6)), "marriage": ((11,), (9,)), "marriage_old": ((9,), (9,)),
               "death": ((13,), (13,)), "death_old": ((10,), (10,)), "death_mid": ((12,), (12,))}


def form_check(rtype, sig, found):
    """The commonest Chandra table width per side must be one the chosen printed form has."""
    if rtype not in FORM_WIDTHS:
        return "not checked"
    bad = []
    for i, side in enumerate("LR"):
        widths = Counter()
        for s_, _, files in found:
            if s_ == sig and side in files:
                h = read_half(Path(files[side]))
                if not h["text_blocks_only"]:
                    widths[len(h["header"])] += 1
        if widths and widths.most_common(1)[0][0] not in FORM_WIDTHS[rtype][i]:
            bad.append(f"{side} tables usually have {widths.most_common(1)[0][0]} columns, form "
                       f"'{rtype}' expects {'/'.join(map(str, FORM_WIDTHS[rtype][i]))}")
    return "; ".join(bad) or "ok"


def book_verdict(parish, out_dir, sig, info, found, qa):
    """One verification row per book."""
    man, listed = expected_images(parish, sig)
    on_disk = {label: set(files) for s_, label, files in found if s_ == sig}
    q = {r["label"]: r for r in qa if r["sig"] == sig}
    row = {"parish": parish, "sig": sig, "book": info["title"], "type": info["type"]}
    problems = []
    if man is None:
        problems.append("raw manifest not available")
    if listed is None:
        problems.append("state db not available")
    # "exists" = already on disk from an earlier download session; it was downloaded, not missing
    ok_labels = [m["label"] for m in man or [] if m.get("status") in ("ok", "exists")]
    source_missing = [m["label"] for m in man or [] if m.get("status") not in ("ok", "exists")]
    if parish == "pernegg":
        source_missing += [x for x in KNOWN_MISSING.get(sig, [])
                           if not any(x in y or y in x for y in source_missing)]
    sides = {lb: (listed or {}).get(lb) or on_disk.get(lb, set()) for lb in ok_labels or on_disk}
    spreads = [lb for lb, sd in sides.items() if "F" not in sd and sd]
    singles = [lb for lb, sd in sides.items() if "F" in sd]
    no_half = [lb for lb, sd in sides.items() if not sd]
    present = [lb for lb in spreads if (out_dir / sig / f"{lb}.xlsx").is_file() and lb in q]
    both = [lb for lb in present if q[lb].get("both_halves")]
    absent = sorted(set(spreads) - set(present), key=natkey)
    one_sided = sorted(set(present) - set(both), key=natkey)
    singles_present = [lb for lb in singles if (out_dir / sig / f"{lb}.xlsx").is_file()]
    header_bad = [lb for lb, r in q.items() if not r.get("header_ok")]
    failed = [lb for lb, r in q.items() if not r["ok"]]
    stale = sorted(p.stem for p in (out_dir / sig).glob("*.xlsx")
                   if not p.name.startswith("_") and p.stem not in on_disk)
    for name, items in (("images with no half listed", no_half), ("spreads missing", absent),
                        ("spreads lacking a half", one_sided),
                        ("single pages missing", sorted(set(singles) - set(singles_present))),
                        ("files with a different header", header_bad), ("files failing checks", failed),
                        ("stale files", stale)):
        if items:
            problems.append(f"{len(items)} {name}: {', '.join(items[:5])}")
    aligned = sum(q[lb]["status"] == "aligned" for lb in present)
    row.update({"images_in_manifest": len(man) if man is not None else None, "images_downloaded": len(ok_labels),
                "missing_at_source": len(source_missing), "missing_at_source_labels": "; ".join(source_missing),
                "spreads_expected": len(spreads), "spread_files_present": len(present),
                "spreads_with_both_halves": len(both), "single_pages_expected": len(singles),
                "single_pages_present": len(singles_present),
                "files_with_canonical_header": sum(bool(r.get("header_ok")) for r in q.values()), "files": len(q),
                "half_table_cells_checked": sum(r.get("cells_checked", 0) for r in q.values()),
                "files_with_lost_cells": sum(bool(r.get("lost_cells")) for r in q.values()),
                "surname_items": sum(r.get("surname_items", 0) for r in q.values()),
                "surname_items_matching_ocr_cell": sum(r.get("surname_matched", 0) for r in q.values()),
                "aligned": aligned, "needs_review": len(present) - aligned,
                "form_check": form_check(info["type"], sig, found),
                "problems": " | ".join(problems)})
    if row["surname_items"] != row["surname_items_matching_ocr_cell"]:
        problems.append("surname IDs do not match the OCR cells")
        row["problems"] = " | ".join(problems)
    src = f"; {len(source_missing)} page(s) missing at source" if source_missing else ""
    if problems:
        row["verdict"] = f"FAIL: {' | '.join(problems)}{src}"
    else:
        row["verdict"] = (f"PASS: all {len(spreads)} spreads recombined from both halves, canonical header, "
                          f"no cell lost; {aligned} aligned, {row['needs_review']} needs_review{src}")
    if row["form_check"] not in ("ok", "not checked"):
        row["verdict"] += f" | CHECK COLUMNS: {row['form_check']}"
    return row


def catalog_title(parish: str, sig: str) -> str:
    import config as C
    b = C.load_parish_books(C.books_csv(), parish).get(sig)
    return b.title if b else sig


def is_index_book(parish: str, sig: str) -> bool:
    import config as C
    b = C.load_parish_books(C.books_csv(), parish).get(sig)
    return bool(b and b.is_index)


def parish_setup(parish: str, root: str | None, sync: bool):
    """(half xlsx dir, output dir, surname dir, {sig: info}, run-summary csv)."""
    base = deliverables(parish, root)
    if sync:
        sync_parish(parish, base)
    xlsx_dir = base / "xlsx"
    if not xlsx_dir.is_dir():
        raise SystemExit(f"no per-half Excel yet: {xlsx_dir}")
    books = {}
    if parish == "pernegg":
        for sig, (title, rtype) in BOOKS.items():
            y = [int(v) for v in YEAR_ANY_RE.findall(title)]
            books[sig] = {"title": title, "type": rtype, "span": (y[0], y[-1])}
    else:
        import config as C
        cat = C.load_parish_books(C.books_csv(), parish)
        for d in sorted(p for p in xlsx_dir.iterdir() if p.is_dir()):
            b = cat.get(d.name)
            if b is not None and b.is_index:
                continue  # outside Pernegg only non-index books are in scope
            if b is None:
                print(f"warning: book {d.name} not in books_1900_1938.csv; treated as 'other'")
                books[d.name] = {"title": d.name, "type": "other", "span": (None, None)}
                continue
            rtype = b.expected_type
            span = (int(b.start), int(b.end)) if b.start and b.end else (None, None)
            books[d.name] = {"title": b.title, "type": rtype, "span": span}
    return xlsx_dir, base / "xlsx_spreads", base / "surnames_v2", books, base / "run_summary_per_book.csv"


# -------------------------------------------------------------------------------------- main
def write_csv(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parish", default="pernegg")
    ap.add_argument("--root", default=str(DEFAULT_ROOT),
                    help="deliverables root holding <Display name>/ folders (default: %(default)s)")
    ap.add_argument("--sync", action="store_true", help="rsync the parish outputs from the VM first")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--books", nargs="*")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    xlsx_dir, out_dir, surn_dir, books, summary = parish_setup(a.parish, a.root, a.sync)
    if a.books:
        books = {k: v for k, v in books.items() if k in a.books}
    pending = sorted(p.name for p in manifest_root(a.parish).glob("*")
                     if a.parish != "pernegg" and p.is_dir() and p.name not in books and not a.books
                     and not is_index_book(a.parish, p.name))
    if pending:
        print(f"warning: books with a raw manifest but no per-half Excel yet: {', '.join(pending)}")
    found, audit = discover(xlsx_dir, books)
    if summary.exists():
        for r in csv.DictReader(open(summary, encoding="utf-8")):
            if r["signature"] in audit:
                audit[r["signature"]]["images"] = int(r["images"])
    for sig, info in books.items():
        if info["type"] == "death":
            heads = [read_half(Path(p))["header"] for s_, _, files in found if s_ == sig
                     for p in files.values()][:60]
            if sum(map(T.is_death_mid, heads)) > 0.5 * len(heads):
                info["type"] = "death_mid"
            elif sum(map(T.is_death_old, heads)) > 0.5 * len(heads):
                info["type"] = "death_old"
        elif info["type"] == "marriage":
            seen = [T.is_marriage_old(read_half(Path(files["L"]))["header"])
                    for s_, _, files in found if s_ == sig and "L" in files]
            seen = [x for x in seen if x is not None]
            if seen and sum(seen) > 0.5 * len(seen):
                info["type"] = "marriage_old"
    out_dir.mkdir(parents=True, exist_ok=True)
    timings, surn = {}, {}
    for sig in books:
        surn[sig] = load_surnames(surn_dir, sig)
        if not surn[sig][2]:
            print(f"warning: no surname CSV for book {sig}; surname columns stay empty")
    jobs = [(sig, label, files, str(out_dir), books[sig],
             {f"{label}_{sd}": surn[sig][0].get(f"{label}_{sd}", {}) for sd in files})
            for sig, label, files in found]
    recs, by = [], defaultdict(list)
    with ProcessPoolExecutor(a.workers) as ex:
        if not a.verify_only:
            t0 = time.time()
            recs = list(ex.map(build_spread, jobs, chunksize=4))
            timings["build_s"] = round(time.time() - t0, 1)
            for r in recs:
                by[r["sig"]].append(r)
            t0 = time.time()
            list(ex.map(write_book_workbook, list(by), list(by.values()), [out_dir] * len(by)))
            timings["book_workbooks_s"] = round(time.time() - t0, 1)
        t0 = time.time()
        qa = list(ex.map(verify_one, jobs, chunksize=4))
        timings["verify_s"] = round(time.time() - t0, 1)
    qa.sort(key=lambda r: (r["sig"], natkey(r["label"])))
    write_csv(out_dir / "QA_spread_report.csv",
              ["sig", "label", "mode", "status", "ok", "entries", "unaligned_rows", "L_rows", "R_rows",
               "cells_checked", "alignment", "reasons", "flags", "problems", "file"], qa)

    summary_rows, coverage = [], []
    for sig in books:
        q = [r for r in qa if r["sig"] == sig]
        sp = [r for r in q if r.get("mode") != "single"]
        au = audit[sig]
        missing = (KNOWN_MISSING.get(sig, []) if a.parish == "pernegg" else []) + au["incomplete_pairs"]
        row = {"sig": sig, "book": books[sig]["title"], "type": books[sig]["type"], "images": au.get("images"),
               "spread_files": len(sp), "single_pages": au["single_pages"],
               "aligned": sum(r.get("status") == "aligned" for r in sp),
               "needs_review": sum(r.get("status") == "needs_review" for r in sp),
               "missing": len(missing), "missing_labels": "; ".join(missing),
               "entries": sum(r.get("entries", 0) for r in sp),
               "verify_failed": sum(not r["ok"] for r in q)}
        if recs:
            br = by[sig]
            ids = [i for r in br for i in r["placed_ids"]]
            total = surn[sig][1]
            row.update({"surname_items": total, "surname_items_placed": len(set(ids))})
            if len(ids) != len(set(ids)) or len(set(ids)) != total:
                print(f"warning: {sig}: surname items {total}, placed {len(set(ids))}, placements {len(ids)}")
            m, u = sum(r["mapped_cells"] for r in br), sum(r["unmapped_cells"] for r in br)
            coverage.append({"sig": sig, "type": books[sig]["type"], "table_cells": m + u, "mapped": m,
                             "unmapped": u, "mapped_pct": round(100 * m / max(1, m + u), 2),
                             "files_with_unmapped": sum(r["unmapped_cells"] > 0 for r in br),
                             "files": len(br), "halves_without_table": sum(r["textblock_half"] for r in br)})
        summary_rows.append(row)
    if recs:
        write_csv(out_dir / "QA_book_summary.csv", list(summary_rows[0]), summary_rows)
        write_csv(out_dir / "mapping_coverage.csv", list(coverage[0]), coverage)
        json.dump({"audit": audit, "timings": timings, "books": summary_rows, "coverage": coverage},
                  open(out_dir / "build_log.json", "w"), ensure_ascii=False, indent=1)
    for b in summary_rows:
        print(b)
    for c in coverage:
        print(c)
    verdicts = [book_verdict(a.parish, out_dir, sig, books[sig], found, qa) for sig in books]
    for sig in pending:
        man, _ = expected_images(a.parish, sig)
        verdicts.append({"parish": a.parish, "sig": sig, "book": catalog_title(a.parish, sig),
                         "images_in_manifest": len(man or []),
                         "verdict": "NOT RUN: no per-half Excel for this book (not OCR'd yet)"})
    write_csv(out_dir / f"QA_verification_{a.parish}.csv", list(verdicts[0]), verdicts)
    for v in verdicts:
        print(f"{v['sig']}: {v['verdict']}")
    if recs:
        t0 = time.time()
        path = write_parish_workbook(a.parish, books, by, out_dir, surn_dir)
        timings["parish_workbook_s"] = round(time.time() - t0, 1)
        print("parish workbook:", path)
    print("verify failures:", sum(not r["ok"] for r in qa), "of", len(qa), "| cells checked:",
          sum(r.get("cells_checked", 0) for r in qa))
    print(timings)


if __name__ == "__main__":
    sys.exit(main())

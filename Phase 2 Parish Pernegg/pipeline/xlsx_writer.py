"""Excel output: one workbook per half, the consolidated review workbook, and the run summary.

Per half (/mnt/pernegg/out/xlsx/<sig>/<label>_<side>.xlsx), sheet "Table":
  row 1   metadata: book | page | side | page type (model, confidence) | issues
  row 2   header (flattened Chandra header) + p_filler, review, rtb_suggestion, rtb_prob, rtb_abstain
  row 3+  table rows as read
If Chandra gave no table, the text blocks are written as rows instead (nothing is dropped); any
non-table text (page headers etc.) also goes to a second sheet "Text blocks".
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from postprocess import EXTRA_COLUMNS, rtb_columns

HEADER_FILL = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
HEADER_FONT = Font(bold=True, color="FFFFFF")
META_FONT = Font(bold=True)
REVIEW_FILL = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")


def _save(wb: Workbook, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    wb.save(tmp)
    os.replace(tmp, path)


def _safe(v):
    """openpyxl rejects control characters; keep text otherwise unchanged."""
    if isinstance(v, str):
        return "".join(ch for ch in v if ch in "\n\t" or ord(ch) >= 32)
    return v


def write_half(path: Path, meta: dict, prep: dict, decided: dict):
    wb = Workbook()
    ws = wb.active
    ws.title = "Table"
    pt = decided["page_type"]
    ptxt = f"{pt['choice']} ({pt['prob']:.2f})" if pt.get("prob") is not None else "n/a (no decision)"
    issues = meta.get("issues") or []
    ws.append([f"book: {meta['book']}", f"page: {meta['label']}", f"side: {meta['side']}",
               f"page type: {ptxt}", "issues: " + (", ".join(issues) if issues else "none")])
    for c in ws[1]:
        c.font = META_FONT

    if prep["has_table"]:
        header = list(prep["header"])
        ws.append(header + EXTRA_COLUMNS)
        for r in decided["rows"]:
            sug, prob, ab = rtb_columns(r["rtb"])
            ws.append([_safe(c) for c in r["cells"]] + [r["p_filler"], r["review"], sug, prob, ab])
            if r["review"]:
                ws.cell(row=ws.max_row, column=len(header) + 2).fill = REVIEW_FILL
        ncols = len(header) + len(EXTRA_COLUMNS)
    else:
        ws.append(["block", "text"] + EXTRA_COLUMNS)
        for b in prep["text_blocks"]:
            ws.append([_safe(b["label"]), _safe(b["text"]), None, "text block (no table)", "", None, ""])
        ncols = 2 + len(EXTRA_COLUMNS)
    for c in ws[2]:
        c.fill, c.font = HEADER_FILL, HEADER_FONT
        c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    for row in ws.iter_rows(min_row=3):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for i in range(1, ncols + 1):
        ws.column_dimensions[get_column_letter(i)].width = 16
    ws.freeze_panes = "A3"

    if prep["has_table"] and prep["text_blocks"]:
        ws2 = wb.create_sheet("Text blocks")
        ws2.append(["block", "text"])
        for b in prep["text_blocks"]:
            ws2.append([_safe(b["label"]), _safe(b["text"])])
    _save(wb, path)


def _sheet(wb: Workbook, title: str, header: list[str], rows: list[list]):
    ws = wb.create_sheet(title)
    ws.append(header)
    for c in ws[1]:
        c.fill, c.font = HEADER_FILL, HEADER_FONT
    for r in rows:
        ws.append([_safe(v) for v in r])
    for i in range(1, len(header) + 1):
        ws.column_dimensions[get_column_letter(i)].width = 18
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def write_review(path: Path, tabs: dict[str, tuple[list[str], list[list]]]):
    wb = Workbook()
    wb.remove(wb.active)
    for title, (header, rows) in tabs.items():
        _sheet(wb, title[:31], header, rows)
    _save(wb, path)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)

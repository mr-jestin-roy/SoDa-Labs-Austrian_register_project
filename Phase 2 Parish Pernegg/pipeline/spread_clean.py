#!/usr/bin/env python3
"""Clean copies of the spread Excel files: register columns only, no added columns.

For every <parish>/xlsx_spreads/<book>/<label>.xlsx this writes
<parish>/xlsx_spreads_clean/<book>/<label>.xlsx with:
  - Entries      the rejoined register entries, header in row 1, only the register's own columns
                 (plus "L unmapped" / "R unmapped" when they hold OCR text, so no transcribed cell is lost)
  - Left_Page / Right_Page / Page   the halves as OCR'd, without the pipeline's p_filler / review / rtb_* columns
Dropped: entry numbering, Year / Year basis, every "– suggested surname / confidence / outcome /
alternatives / reason" column, "other surname notes", L_/R_ row counts, review and filler scores,
and the provenance line above the header. The annotated files in xlsx_spreads/ are not changed.

  python3 spread_clean.py                        # all parish folders in the Paul folder
  python3 spread_clean.py --parish Frohnleiten   # one folder
"""
import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "Google Drive Excel outputs for Paul"

ENTRY_DROP_EXACT = {"entry", "entry_no (parsed)", "Year", "Year basis", "L_rows", "R_rows", "L_review", "R_review",
                    "L_p_filler_max", "R_p_filler_max", "L other surname notes", "R other surname notes",
                    # single pages and text-only halves use the same QA columns without the L_/R_ prefix
                    "src_rows", "review", "p_filler_max", "other surname notes"}
ENTRY_DROP_SUFFIX = re.compile(r" – (suggested surname|confidence|outcome|alternatives / reason)$")
HALF_DROP = {"p_filler", "review", "rtb_suggestion", "rtb_prob", "rtb_abstain"}
UNMAPPED = {"L unmapped", "R unmapped", "unmapped"}
HALF_SHEETS = ("Left_Page", "Right_Page", "Page")
HEAD_FONT = Font(bold=True)
HEAD_FILL = PatternFill("solid", fgColor="EDEDED")
WRAP = Alignment(wrap_text=True, vertical="top")


def header_row(rows):
    """Index of the header row: the provenance line ("book: ...") sits above it."""
    if rows and rows[0] and isinstance(rows[0][0], str) and rows[0][0].startswith("book:"):
        return 1
    return 0


def keep_cols(header, data, drop):
    keep = []
    for i, h in enumerate(header):
        if h is None:
            continue
        name = str(h)
        if drop(name):
            continue
        if name in UNMAPPED and not any(i < len(r) and r[i] not in (None, "") for r in data):
            continue  # empty unmapped column: nothing transcribed in it
        keep.append(i)
    return keep


def write_sheet(wb, title, header, data, cols):
    ws = wb.create_sheet(title)
    ws.append([header[i] for i in cols])
    for r in data:
        if all((r[i] if i < len(r) else None) in (None, "") for i in cols):
            continue
        ws.append([r[i] if i < len(r) else None for i in cols])
    for c in ws[1]:
        c.font, c.fill = HEAD_FONT, HEAD_FILL
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = WRAP
    for j in range(1, len(cols) + 1):
        ws.column_dimensions[ws.cell(1, j).column_letter].width = 22
    ws.freeze_panes = "A2"


def clean_file(args):
    src, dst = args
    wb = load_workbook(src, read_only=True)
    out = Workbook()
    out.remove(out.active)
    stats = {"entries_in": 0, "entries_out": 0, "cells_in": 0, "cells_out": 0}
    for ws in wb.worksheets:
        if ws.title not in ("Entries",) + HALF_SHEETS:
            continue
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
        h = header_row(rows)
        if len(rows) <= h:
            continue
        header, data = rows[h], rows[h + 1:]
        if ws.title == "Entries":
            drop = lambda n: n in ENTRY_DROP_EXACT or bool(ENTRY_DROP_SUFFIX.search(n))
        else:
            drop = lambda n: n in HALF_DROP
        cols = keep_cols(header, data, drop)
        write_sheet(out, ws.title, header, data, cols)
        if ws.title == "Entries":
            stats["entries_in"] = len(data)
            stats["entries_out"] = out["Entries"].max_row - 1
            stats["cells_in"] = sum(1 for r in data for i in cols if i < len(r) and r[i] not in (None, ""))
            stats["cells_out"] = sum(1 for r in out["Entries"].iter_rows(min_row=2, values_only=True)
                                     for v in r if v not in (None, ""))
    wb.close()
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst)
    return str(src), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parish", help="parish folder name in the Paul folder (default: all)")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    root = Path(a.root)
    parishes = [root / a.parish] if a.parish else sorted(p for p in root.iterdir() if (p / "xlsx_spreads").is_dir())
    for p in parishes:
        src_root, dst_root = p / "xlsx_spreads", p / "xlsx_spreads_clean"
        jobs = [(f, dst_root / f.relative_to(src_root)) for f in sorted(src_root.glob("*/*.xlsx"))
                if not f.name.startswith("_")]
        bad = 0
        with ProcessPoolExecutor(a.workers) as ex:
            for src, st in ex.map(clean_file, jobs, chunksize=16):
                if st["entries_out"] > st["entries_in"] or st["cells_out"] != st["cells_in"]:
                    bad += 1
                    print(f"  CHECK {src}: {st}", file=sys.stderr)
        print(f"{p.name}: {len(jobs)} clean spread files -> {dst_root.relative_to(root)} | cell-count mismatches: {bad}")


if __name__ == "__main__":
    main()

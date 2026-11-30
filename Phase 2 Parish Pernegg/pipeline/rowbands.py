"""Row bands from ruled lines, and OCR-row -> band alignment, for cropping one register entry.

1. detect_lines(): grayscale -> adaptive threshold -> morphological opening with a long horizontal kernel
   (keeps only ruled/printed horizontal lines) -> per-row projection -> lines where the ruled pixels span
   a large part of the table width -> near-duplicate lines merged. Restricted to the Chandra Table bbox.
2. Bands = gaps between consecutive lines that are tall enough to hold writing.
3. OCR rows are grouped into entries: a row whose first column parses as an integer (Post-Nr./Zahl) starts
   an entry; following non-empty rows without a number (notes, continuation lines that Chandra split off)
   join it; empty rows are ignored (Chandra emits runs of blank rows that have no physical line).
4. align(): monotone DP of entries onto bands. Free skips of bands before the first entry (header) and after
   the last (unused ruled boxes); in between: 1:1 match (cost by height agreement), one entry spanning two
   bands (merged ruling), two entries in one band (split), or a skipped band - each with a penalty.
   'confident' only if the result is pure 1:1 with no skipped band in the middle and every numbered entry
   got its own band; anything else is 'uncertain'.
"""
from __future__ import annotations

import math
import re

import numpy as np

MIN_BAND_FRAC = 0.012      # band height >= 1.2% of the image height
LINE_SPAN_FRAC = 0.35      # a ruled line covers >= 35% of the table width
MERGE_FRAC = 0.006         # lines closer than 0.6% of the height are one line
_NUM_RE = re.compile(r"^\s*(\d{1,3})\s*[.,:]?\s*$")     # entry numbers, not years


def detect_lines(gray: np.ndarray, box: tuple[int, int, int, int]) -> list[int]:
    import cv2
    x0, y0, x1, y1 = box
    sub = gray[y0:y1, x0:x1]
    if sub.size == 0:
        return []
    th = cv2.adaptiveThreshold(sub, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    k = max(25, (x1 - x0) // 12)
    horiz = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    horiz = cv2.dilate(horiz, cv2.getStructuringElement(cv2.MORPH_RECT, (k // 2, 7)))  # bridge gaps, slight tilt
    prof = (horiz > 0).sum(axis=1)
    ys = np.where(prof >= LINE_SPAN_FRAC * (x1 - x0))[0]
    H = gray.shape[0]
    lines, grp = [], []
    for y in ys:
        if grp and y - grp[-1] > MERGE_FRAC * H:
            lines.append(int(np.mean(grp)) + y0)
            grp = []
        grp.append(y)
    if grp:
        lines.append(int(np.mean(grp)) + y0)
    return lines


def bands_from_lines(lines: list[int], top: int, bottom: int, H: int) -> list[tuple[int, int]]:
    edges = sorted(set([top] + [l for l in lines if top < l < bottom] + [bottom]))
    return [(a, b) for a, b in zip(edges, edges[1:]) if b - a >= MIN_BAND_FRAC * H]


def entry_groups(rows: list[list[str]]) -> list[dict]:
    """[{rows: [ocr row idx...], number: int|None, lines: int}] in order."""
    groups: list[dict] = []
    has_numbers = any(_NUM_RE.match(((r[0] if r else "") or "").split("\n")[0] or "x") for r in rows)
    for i, r in enumerate(rows):
        if not any((c or "").strip() for c in r):
            continue
        first = (r[0] if r else "") or ""
        m = _NUM_RE.match(first.split("\n")[0]) if first else None
        lines = max((len((c or "").split("\n")) for c in r), default=1)
        if m or not groups or not has_numbers:      # no number column (e.g. right halves): one row = one entry
            groups.append({"rows": [i], "number": int(m.group(1)) if m else None, "lines": lines})
        else:
            groups[-1]["rows"].append(i)
            groups[-1]["lines"] += lines
    return groups


def align(groups: list[dict], bands: list[tuple[int, int]], header_bands: int = 0
          ) -> tuple[dict[int, tuple[int, int]], str, str]:
    """Return ({ocr_row: (y_top, y_bottom)}, 'confident'|'uncertain', note).
    header_bands: bands at the top that hold the printed column header (1 when the OCR table has a header)."""
    bands = bands[header_bands:]
    G, B = len(groups), len(bands)
    if G == 0 or B == 0:
        return {}, "uncertain", f"{G} entries, {B} bands"
    hs = [b - a for a, b in bands]
    med_h = float(np.median(hs))
    ls = [max(1, g["lines"]) for g in groups]
    med_l = float(np.median(ls))

    def fit(gi, h):
        return abs(math.log((h / med_h) / (ls[gi] / med_l))) * 0.5

    INF = float("inf")
    # dp[g][b]: cost having placed g entries using bands < b ; moves recorded for backtrace
    dp = [[INF] * (B + 1) for _ in range(G + 1)]
    bk: list[list] = [[None] * (B + 1) for _ in range(G + 1)]
    for b in range(B + 1):
        dp[0][b] = 0.5 * b                  # extra bands skipped above the first entry (penalised)
    for g in range(G + 1):
        for b in range(B + 1):
            c = dp[g][b]
            if c == INF:
                continue
            if g < G and b < B:             # 1:1
                v = c + fit(g, hs[b])
                if v < dp[g + 1][b + 1]:
                    dp[g + 1][b + 1], bk[g + 1][b + 1] = v, (g, b, "1:1")
            if g < G and b + 1 < B:         # one entry over two bands
                v = c + 0.8 + fit(g, hs[b] + hs[b + 1])
                if v < dp[g + 1][b + 2]:
                    dp[g + 1][b + 2], bk[g + 1][b + 2] = v, (g, b, "1:2")
            if g + 1 < G and b < B:         # two entries in one band
                v = c + 0.9 + fit(g, hs[b] / 2) + fit(g + 1, hs[b] / 2)
                if v < dp[g + 2][b + 1]:
                    dp[g + 2][b + 1], bk[g + 2][b + 1] = v, (g, b, "2:1")
            if 0 < g < G and b < B:         # skip a band between entries
                v = c + 1.2
                if v < dp[g][b + 1]:
                    dp[g][b + 1], bk[g][b + 1] = v, (g, b, "skip")
    best_b = min(range(B + 1), key=lambda b: dp[G][b] + 0.2 * (B - b))     # unused boxes below the last entry
    if dp[G][best_b] == INF:
        return {}, "uncertain", "no alignment"
    lead_skip = None
    moves = []
    g, b = G, best_b
    while g > 0:
        pg, pb, mv = bk[g][b]
        moves.append((pg, pb, mv))
        g, b = pg, pb
    moves.reverse()
    lead_skip = b
    out: dict[int, tuple[int, int]] = {}
    kinds = []
    for pg, pb, mv in moves:
        kinds.append(mv)
        if mv == "1:1":
            span = [(pg, bands[pb])]
        elif mv == "1:2":
            span = [(pg, (bands[pb][0], bands[pb + 1][1]))]
        elif mv == "2:1":
            span = [(pg, bands[pb]), (pg + 1, bands[pb])]
        else:
            continue
        for gi, yb in span:
            for r in groups[gi]["rows"]:
                out[r] = yb
    numbered = [g["number"] for g in groups if g["number"] is not None]
    nums_ok = all(b - a == 1 for a, b in zip(numbered, numbered[1:])) if len(numbered) > 1 else bool(numbered)
    pure = all(k == "1:1" for k in kinds)
    used = sum(2 if k == "1:2" else 1 for k in kinds if k != "skip")
    count_ok = B - G in (0, 1)          # every band below the header holds an entry (+1 unused box)
    agree = (nums_ok and len(numbered) == G) or count_ok if numbered else count_ok
    status = "confident" if pure and agree and lead_skip == 0 else "uncertain"
    note = (f"{G} entries / {B} bands below {header_bands} header band(s); lead skip {lead_skip}; moves " + ",".join(f"{k}x{kinds.count(k)}" for k in sorted(set(kinds)))
            + f"; entry numbers {'consecutive' if nums_ok else 'not consecutive/absent'}")
    return out, status, note

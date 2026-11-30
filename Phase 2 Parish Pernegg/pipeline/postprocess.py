"""Per-half CPU work after OCR (runs in the parse worker pool) and the merge of decider answers.

prepare_half(): HTML -> rows, empty-row rule, per-book date-range check, surname columns and RTB
                candidates for each surname reading. Pure function of the HTML + lexicon.
build_items():  the decider questions for one half (page type, filler per row, RTB pick per name).
assemble():     merge decisions into output rows (p_filler, review, rtb_* columns).
"""
from __future__ import annotations

import datetime as _dt
import re

from config import FILLER_THRESHOLD, BookInfo
from html_parser import parse_html
from rtb import RTBLexicon, is_surname_header

PAGE_TYPES = ["baptism", "marriage", "death", "index", "other"]
FILLER_OPTIONS = ["real register entry", "filler or garbled"]
NONE_OPTION = "none of these"
EXTRA_COLUMNS = ["p_filler", "review", "rtb_suggestion", "rtb_prob", "rtb_abstain"]

_YEAR_RE = re.compile(r"(?<![\d/.])(1[5-9]\d\d|20\d\d)(?![\d])")
BEFORE_START_SLACK = 110      # birth years of the old (death/marriage books) can be ~100 years earlier
AFTER_END_SLACK = 1


def _has_content(cell: str) -> bool:
    return any(ch.isalnum() for ch in cell or "")


def date_violations(text: str, book: BookInfo) -> list[dict]:
    out = []
    this_year = _dt.date.today().year
    for m in _YEAR_RE.finditer(text or ""):
        y = int(m.group(1))
        if y > this_year or y >= 2000:
            kind = "implausible"
        elif y > book.end + AFTER_END_SLACK:
            kind = "after_book_end"
        elif y < book.start - BEFORE_START_SLACK:
            kind = "before_book_start"
        else:
            continue
        out.append({"year": y, "kind": kind})
    return out


def _index_name_column(rows: list[list[str]]) -> list[int]:
    """Index pages without a usable header: the first column whose filled cells mostly start with a
    capitalised word is taken as the name column."""
    ncols = max((len(r) for r in rows), default=0)
    for c in range(ncols):
        vals = [r[c] for r in rows if c < len(r) and r[c].strip()]
        if len(vals) >= 3 and sum(bool(re.match(r"\s*[A-ZÄÖÜ][a-zäöüß]{2,}", v)) for v in vals) / len(vals) > 0.5:
            return [c]
    return []


def row_text(header: list[str], row: list[str], limit: int = 1500) -> str:
    parts = [f"{h}: {c.replace(chr(10), ' ')}" for h, c in zip(header, row) if c]
    return " | ".join(parts)[:limit]


def prepare_half(html: str, book: BookInfo, lex: RTBLexicon | None) -> dict:
    p = parse_html(html)
    header = p.header
    surname_cols = [i for i, h in enumerate(header) if is_surname_header(h)] if lex else []
    if lex and not surname_cols and book.is_index:
        surname_cols = _index_name_column(p.rows)
    rows = []
    for i, r in enumerate(p.rows):
        r = list(r) + [""] * (len(header) - len(r))
        rec = {"cells": r, "empty": not any(_has_content(c) for c in r), "dates": [], "rtb": []}
        for ci, c in enumerate(r):
            for v in date_violations(c, book):
                rec["dates"].append({**v, "col": ci, "header": header[ci] if ci < len(header) else ""})
        for ci in surname_cols:
            reading = lex.extract_surname(r[ci], surname_first=book.is_index) if ci < len(r) else None
            if not reading:
                continue
            cands = lex.candidates(reading)
            if not cands:
                continue
            rec["rtb"].append({
                "col": ci, "header": header[ci], "reading": reading,
                "reading_count": lex.count(reading), "reading_region": lex.region.get(reading, 0),
                "candidates": [c.__dict__ for c in cands],
            })
        rows.append(rec)
    text_dates = []
    for b in p.text_blocks:
        for v in date_violations(b["text"], book):
            text_dates.append({**v, "label": b["label"], "text": b["text"][:200]})
    return {
        "has_table": p.has_table, "n_tables": p.n_tables, "header": header, "header_rows": p.header_rows,
        "rows": rows, "text_blocks": p.text_blocks, "notes": p.notes, "surname_cols": surname_cols,
        "text_dates": text_dates,
    }


# ── decider questions ─────────────────────────────────────────────────────────
def _page_context(prep: dict, book: BookInfo) -> str:
    lines = []
    if prep["header"]:
        lines.append("Table header: " + " | ".join(h.replace("\n", " ") for h in prep["header"]))
    for b in prep["text_blocks"][:6]:
        lines.append(f"{b['label']}: {b['text'][:300]}")
    shown = 0
    for r in prep["rows"]:
        if r["empty"]:
            continue
        lines.append("Row: " + " | ".join(c.replace("\n", " ") for c in r["cells"] if c))
        shown += 1
        if shown >= 5:
            break
    return ("OCR transcription (HTML table parsed to text) of one half page of a handwritten Catholic "
            f"parish register from {book.parish}, Styria, Austria.\n" + "\n".join(lines))[:3500]


def build_items(prep: dict, book: BookInfo) -> list[dict]:
    """Return decider items, each tagged with what it answers ("kind", "row", "rtb_i")."""
    items = [{
        "kind": "page_type",
        "question": "Which kind of register page is this: a baptism register (Taufbuch), a marriage "
                    "register (Trauungsbuch), a death register (Sterbebuch), an alphabetical name index, "
                    "or something else (cover, blank, notes)?",
        "options": list(PAGE_TYPES),
        "context": _page_context(prep, book),
    }]
    header = prep["header"]
    reg = f"{book.name or book.kind} {book.start}–{book.end}, parish {book.parish} (Styria)"
    for i, r in enumerate(prep["rows"]):
        if r["empty"]:
            continue
        items.append({
            "kind": "filler", "row": i,
            "question": "Is this table row a real register entry (a person's record with names, dates or "
                        "places), or is it filler (blank, dotted or ruled line, repeated header) or garbled / "
                        "invented OCR text?",
            "options": list(FILLER_OPTIONS),
            "context": f"Register: {reg}.\nColumns and cells of one OCR table row:\n{row_text(header, r['cells'])}",
        })
        for j, x in enumerate(r["rtb"]):
            opts = [x["reading"]] + [c["name"] for c in x["candidates"] if c["name"] != x["reading"]] + [NONE_OPTION]
            seen, uniq = set(), []
            for o in opts:
                if o not in seen:
                    seen.add(o)
                    uniq.append(o)
            freq = "; ".join(
                [f"{x['reading']} (the OCR reading, RTB count {x['reading_count']}"
                 + (f", Styria {x['reading_region']}" if x["reading_region"] else "") + ")"]
                + [_describe_candidate(c) for c in x["candidates"]])
            items.append({
                "kind": "rtb", "row": i, "rtb_i": j,
                "question": (f"An OCR system read the surname in the column \"{x['header']}\" as "
                             f"\"{x['reading']}\". Which spelling is most likely the surname actually written? "
                             "Keep the OCR reading if it is a plausible surname as written; choose "
                             f"\"{NONE_OPTION}\" if the reading is not a surname or no option fits."),
                "options": uniq,
                "context": (f"Register: {reg}, years {book.start}–{book.end}.\n"
                            f"Row: {row_text(header, r['cells'])}\n"
                            f"Frequencies in the 1942 Reichstelefonbuch (Austria/Germany): {freq}"),
            })
    return items


def _describe_candidate(c: dict) -> str:
    bits = [f"RTB count {c['count']}"]
    if c.get("region_count"):
        bits.append(f"Styria {c['region_count']}")
    if c.get("pernegg"):
        bits.append("listed in the parish town")
    return f"{c['name']} ({', '.join(bits)})"


# ── merge ─────────────────────────────────────────────────────────────────────
def assemble(prep: dict, items: list[dict], results: list[dict]) -> dict:
    """Combine prepared half + decider results into the decided record (JSON-serialisable)."""
    page_type = {"choice": "", "prob": None, "probs": {}, "abstain": None}
    filler: dict[int, float] = {}
    rtb: dict[tuple[int, int], dict] = {}
    for it, res in zip(items, results):
        if res is None:
            continue
        probs = res["probs"]
        if it["kind"] == "page_type":
            page_type = {"choice": it["options"][res["choice"]], "prob": round(probs[res["choice"]], 4),
                         "probs": {o: round(p, 4) for o, p in zip(it["options"], probs)},
                         "abstain": bool(res["abstain"])}
        elif it["kind"] == "filler":
            filler[it["row"]] = round(probs[1], 4)
        elif it["kind"] == "rtb":
            rtb[(it["row"], it["rtb_i"])] = {"options": it["options"], "choice": it["options"][res["choice"]],
                                             "prob": round(probs[res["choice"]], 4),
                                             "abstain": bool(res["abstain"])}
    out_rows = []
    for i, r in enumerate(prep["rows"]):
        reasons = []
        if r["empty"]:
            p_fill, p_src = 1.0, "rule:empty"
        else:
            p_fill, p_src = filler.get(i), "decider"
        if p_fill is not None and p_fill > FILLER_THRESHOLD:
            reasons.append("filler")
        if r["dates"]:
            reasons.append("date " + ",".join(str(d["year"]) for d in r["dates"]))
        picks = []
        for j, x in enumerate(r["rtb"]):
            d = rtb.get((i, j))
            if d is None:
                continue
            pick = {**x, **d, "changed": d["choice"] != x["reading"]}
            picks.append(pick)
        if any(p["changed"] or p["abstain"] for p in picks):
            reasons.append("rtb")
        out_rows.append({"cells": r["cells"], "p_filler": p_fill, "p_filler_source": p_src,
                         "review": "; ".join(reasons), "dates": r["dates"], "rtb": picks})
    return {"page_type": page_type, "rows": out_rows}


def rtb_columns(picks: list[dict]) -> tuple:
    """(rtb_suggestion, rtb_prob, rtb_abstain) cell values for one row."""
    if not picks:
        return "", None, ""
    if len(picks) == 1:
        p = picks[0]
        return p["choice"], p["prob"], "yes" if p["abstain"] else "no"
    sug = "; ".join(f"{p['header'].split(' / ')[-1]}: {p['choice']}" for p in picks)
    prob = "; ".join(f"{p['prob']:.2f}" for p in picks)
    ab = "; ".join("yes" if p["abstain"] else "no" for p in picks)
    return sug, prob, ab

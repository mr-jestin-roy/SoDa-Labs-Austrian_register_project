#!/usr/bin/env python3
"""Text-only surname suggestion layer + self-reinforcing parish surname lexicon (no images, no GPU).

Input : items.jsonl from `surnames_v2.py prepare` (one record per surname occurrence in a surname cell, after
        the stoplist; stoplisted tokens in stoplisted.jsonl) for one parish.
Output (default /mnt/pernegg/out/surnames_v2/):
  parish_lexicon_<parish>_v<N>.csv     form, count (entries), books, first_seen refs
  surname_dictionary_<parish>.csv      one row per distinct OCR surname form, outcome, top-5 suggestions
  books/<parish>_<book>_surnames.csv   every occurrence, looked up in the dictionary (OCR cells unchanged)
  <parish>_surnames_consolidated.xlsx  all books + dictionary + lexicon + QA tabs
  qa_report.json / qa_report.csv, summary.json, manifest.json (sha256)

Model (noisy channel), per distinct OCR form o and candidate true name c:
    score(c | o) ∝ L(o | c) · prior(c)
    L(o | c)  = exp(-LAMBDA · cost(c -> o))     cost = weighted Kurrent/OCR confusion edit distance
                                                (rtb_corpus.confusions.align); identity cost 0 -> L = 1
    prior(c)  = w_p · P_parish(c) + (1 - w_p) · (W_STY · P_styria(c) + (1 - W_STY) · P_rtb(c))
                each P_x(c) = (n_x(c) + α_x) / (N_x + α_x · V_x)    (additive smoothing: unattested names keep
                a small nonzero prior); w_p = W_PARISH_MAX · N_parish / (N_parish + K_PARISH) grows with parish data.
    confidence(c) = score normalised over {o} ∪ candidates (RTB candidates + parish-lexicon forms within the
                confusion budget).
Outcomes: attested         the OCR form is the top choice and is attested (parish count >= 2 or RTB)
          possible_misread a different, explainable candidate wins by >= MARGIN (a suggestion, never a replacement)
          new_or_rare      the OCR form is unattested and no candidate clearly explains it
                           ("possible new surname, insufficient evidence")

    python surname_dictionary.py --parish pernegg
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for cand in (HERE.parent.parent, HERE.parent, Path.home() / "pernegg"):
    if (cand / "rtb_corpus" / "__init__.py").exists():
        sys.path.insert(0, str(cand))
        break

import config as C  # noqa: E402

VERSION = 2
LAMBDA = 3.0          # cost 0.35 (one known confusion, e.g. long s/f) -> L 0.35; cost 1 (one unexplained edit) -> 0.05
ALPHA_RTB = 0.1       # additive smoothing for RTB counts (unattested names: prior 0.1 entries)
ALPHA_PARISH = 0.1
W_STY = 0.3           # share of the RTB prior coming from Styrian RTB counts
W_PARISH_MAX = 0.5
K_PARISH = 20000      # parish entries at which the parish prior reaches half of its maximum weight
MARGIN = 0.20         # winning candidate must beat the OCR form's confidence by this much
TOP_K = 5
MIN_PARISH_ATTEST = 2
INITIAL_MISMATCH_FACTOR = 0.01   # OCR form whose initial contradicts the index page letter


def norm_form(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip())
    return s[:1].upper() + s[1:] if s else s


_FOLD_INIT = str.maketrans({"Ä": "A", "Ö": "O", "Ü": "U"})


def page_initial(label: str) -> str:
    """'Index S (3)' -> 'S', 'Index SCH (2)' -> 'SCH', 'Index A-B' -> 'A-B', other labels -> ''."""
    m = re.match(r"\s*Index\s+([A-Za-zÄÖÜ]{1,3}(?:\s*-\s*[A-Za-zÄÖÜ]{1,3})?)\b", label or "")
    return m.group(1).upper().replace(" ", "") if m else ""


def initial_ok(name: str, spec: str) -> bool:
    n = (name or "").upper().translate(_FOLD_INIT)
    if not spec:
        return True
    if "-" in spec:
        lo, hi = spec.split("-", 1)
        return bool(n) and lo[:1] <= n[:1] <= hi[:1]
    return n.startswith(spec)


def build_lexicon(items: list[dict], index_sigs=frozenset(C.INDEX_BOOKS)) -> tuple[Counter, dict, dict, list[dict]]:
    """Parish surname counts: once per entry (book, half, row); within one column of one half, identical
    consecutive readings (index-book copy-down) count once. Returns (count, books, first_seen, copydown pages)."""
    by_col = defaultdict(list)
    for it in items:
        by_col[(it["sig"], it["key"], it["col"])].append(it)
    keep_ids, copydown = set(), []
    for (sig, key, col), its in by_col.items():
        its.sort(key=lambda x: x["row"])
        prev, run = None, 0
        for it in its:
            f = norm_form(it["reading"])
            if f == prev:
                run += 1
                if run == 1:
                    copydown.append({"book": sig, "half": key, "column": its[0]["header"], "form": f})
                continue
            prev, run = f, 0
            keep_ids.add(it["id"])
    count, books, first = Counter(), defaultdict(set), {}
    seen_entry = set()
    for it in items:
        if it["id"] not in keep_ids:
            continue
        f = norm_form(it["reading"])
        # index pages: a form counts at most once per half page (non-consecutive copy-down repeats too)
        e = (it["sig"], it["key"], f) if it["sig"] in index_sigs else (it["sig"], it["key"], it["row"], f)
        if e in seen_entry:
            continue
        seen_entry.add(e)
        count[f] += 1
        books[f].add(it["sig"])
        first.setdefault(f, f"{it['sig']} {it['label']} {it['side']} row {it['row'] + 1}")
    # copy-down summary per page
    pages = Counter((c["book"], c["half"], c["form"]) for c in copydown)
    return count, books, first, [{"book": b, "half": h, "form": f, "repeat_runs": n} for (b, h, f), n in pages.items()]


class Scorer:
    def __init__(self, rtb, parish_count: Counter):
        self.rtb = rtb
        self.pc = parish_count
        self.N_p = sum(parish_count.values())
        self.V_p = len(parish_count) + 1
        db = sqlite3.connect(f"file:{rtb.path}?mode=ro", uri=True)
        self.N_r, self.V_r = db.execute("SELECT SUM(count), COUNT(*) FROM surnames WHERE is_canonical=1").fetchone()
        self.N_s, self.V_s = db.execute("SELECT SUM(styria_count), COUNT(*) FROM surnames WHERE is_canonical=1 "
                                        "AND styria_count>0").fetchone()
        db.close()
        self.w_p = W_PARISH_MAX * self.N_p / (self.N_p + K_PARISH)
        from rapidfuzz import process  # noqa: F401
        self.parish_forms = sorted(parish_count)
        self.parish_lower = [f.lower() for f in self.parish_forms]

    def rtb_counts(self, name: str) -> tuple[int, int]:
        info = self.rtb.lookup(name)
        return (info["count"], info["styria_count"]) if info else (0, 0)

    def prior(self, name: str) -> float:
        r, s = self.rtb_counts(name)
        p_r = (r + ALPHA_RTB) / (self.N_r + ALPHA_RTB * self.V_r)
        p_s = (s + ALPHA_RTB) / (self.N_s + ALPHA_RTB * self.V_s)
        p_p = (self.pc.get(name, 0) + ALPHA_PARISH) / (self.N_p + ALPHA_PARISH * self.V_p)
        return self.w_p * p_p + (1 - self.w_p) * (W_STY * p_s + (1 - W_STY) * p_r)

    def candidates(self, form: str, constraint: str = "") -> list[tuple[str, float, list[str], bool]]:
        """(name, cost, confusions, explainable): RTB candidates + parish-lexicon forms within the budget.
        constraint: index-page initial the true name must start with (the OCR form violates it)."""
        from rapidfuzz import fuzz, process
        from rtb_corpus import align, explainable
        queries = [form]
        if constraint:      # also search with the initial replaced by the required one
            init = constraint.split("-")[0]
            queries.append(init[:1] + init[1:].lower() + form[1:])
            queries.append(init[:1] + form[1:])
        out = {}
        for q in queries:
            for c in self.rtb.candidates(q, k=15):
                if c.name in out or c.name == form:
                    continue
                al = align(c.name, form)
                out[c.name] = (c.name, al.cost, al.labels, explainable(al, len(form)))
            for _, _, i in process.extract(q.lower(), self.parish_lower, scorer=fuzz.ratio, processor=None,
                                           score_cutoff=70, limit=30):
                name = self.parish_forms[i]
                if name == form or name in out:
                    continue
                al = align(name, form)
                out[name] = (name, al.cost, al.labels, explainable(al, len(form)))
        cands = [v for v in out.values() if v[3]]
        if constraint:
            cands = [v for v in cands if initial_ok(v[0], constraint)]
            # the initial-corrected spelling itself (may be unattested): e.g. Laleiko -> Saleiko
            init = constraint.split("-")[0]
            fixed = init[:1] + form[1:]
            if fixed not in {v[0] for v in cands} and initial_ok(fixed, constraint):
                al = align(fixed, form)
                if al.cost <= 0.5:
                    cands.append((fixed, al.cost, al.labels + ["initial corrected to the index page letter"], True))
        return cands

    def score(self, form: str, constraint: str = "") -> dict:
        cands = self.candidates(form, constraint)
        opts = [(form, 0.0, [], True)] + cands
        raw = [math.exp(-LAMBDA * cost) * self.prior(name) for name, cost, _, _ in opts]
        if constraint:      # the OCR form breaks the index-page initial: almost certainly misread
            raw[0] *= INITIAL_MISMATCH_FACTOR
        z = sum(raw) or 1.0
        conf = [x / z for x in raw]
        ranked = sorted(zip(opts, conf), key=lambda t: -t[1])
        ocr_conf = conf[0]
        r, s = self.rtb_counts(form)
        p = self.pc.get(form, 0)
        attested = p >= MIN_PARISH_ATTEST or r >= 1
        top = ranked[0][0][0]
        best_alt = next(((o, c) for o, c in ranked if o[0] != form), None)
        if top == form:
            outcome = "attested" if attested else "new_or_rare"
        elif best_alt and best_alt[1] - ocr_conf >= MARGIN:
            outcome = "possible_misread"
        else:
            outcome = "attested" if attested else "new_or_rare"
        sugg = [(o, c) for o, c in ranked if o[0] != form][:TOP_K]
        if constraint and outcome != "possible_misread":
            outcome = "new_or_rare"     # wrong initial and nothing with the right initial explains it
        return {"form": form, "constraint": constraint, "ocr_conf": ocr_conf, "rtb_count": r, "rtb_styria": s,
                "parish_count": p, "outcome": outcome, "suggestions": sugg}


_W = {}


def _init_worker(parish_count: dict):
    from rtb_corpus import RTBCorpus
    rtb = RTBCorpus()
    _W["rtb"], _W["sc"] = rtb, Scorer(rtb, Counter(parish_count))


def _cite(name: str) -> str:
    from rtb_corpus import RTBCorpus
    recs = _W["rtb"].provenance(name, 1)
    return RTBCorpus.cite(recs[0]) if recs else "not in RTB 1942"


def _score_forms(keys: list[tuple[str, str]]) -> list[dict]:
    out = []
    for f, cons in keys:
        d = _W["sc"].score(f, cons)
        d["cites"] = {o[0]: _cite(o[0]) for o, _ in d["suggestions"]}
        d["self_cite"] = _cite(f) if d["rtb_count"] else "not in RTB 1942"
        d["suggestions"] = [[list(o), c] for o, c in d["suggestions"]]
        out.append(d)
    return out


def _write_book_csv(args) -> tuple[str, int]:
    path, cols, rows = args
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return path, len(rows)


def reason_for(d: dict) -> str:
    form = d["form"]
    pre = ""
    if d.get("constraint"):
        cons = d["constraint"]
        pre = (f"index page {cons}: initial must be {cons}"
               + (f" (capital {cons[:1]} misread as {form[:1].upper()})" if form else "") + "; ")
    att = (f"OCR form '{form}': parish count {d['parish_count']}, RTB 1942 {d['rtb_count']}"
           + (f" (Styria {d['rtb_styria']})" if d["rtb_styria"] else ""))
    if d["outcome"] == "possible_misread":
        (name, cost, conf_labels, _), c = d["suggestions"][0]
        return pre + (f"possible misread: '{name}' explains the OCR spelling by {', '.join(conf_labels) or 'identity'} "
                f"(confusion cost {cost:.2f}) and is better attested; {att}")
    if d["outcome"] == "new_or_rare":
        return pre + f"possible new surname, insufficient evidence: {att}; no candidate clearly explains it"
    return pre + f"attested: {att}"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


S_PAGE = [("8766", "Index S (3)_R", None, "Leidinger", "Seidinger"),
          ("8766", "Index S (3)_R", None, "Riedl", "Seidl"),
          ("8766", "Index S (3)_R", None, "Gobel", "Sobel"),
          ("8766", "Index S (3)_R", None, "Laleiko", "Saleiko"),
          ("8766", "Index S (3)_R", None, "Follgruber", "Sollgruber")]
KNOWN = [("8708", "Seite 125_R", 4, "Follgruber", "Sollgruber"),
         ("12287", "Seite 146_R", 2, "Soungleiter", "Sonnleitner"),
         ("12276", "Seite 208_R", 2, "Pivarka", "Piwerka"),
         ("12287", "Seite 149_R", 4, "Girnbauer", "Grubauer"),
         ("8708", "Seite 11_R", 1, "Harter", "Harter"),
         ("8758", "Seite 95-96_R", 2, "Fichtl", "Fichtl")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parish", default="pernegg")
    ap.add_argument("--work", help="default <root>/work/surnames_v2")
    ap.add_argument("--out", help="default <root>/out/surnames_v2")
    ap.add_argument("--root", help="parish root: /mnt/pernegg for Pernegg, else /mnt/matricula/graz-seckau/<slug>")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    paths = C.Paths(Path("/mnt/pernegg")) if a.parish == "pernegg" else C.Paths.for_parish(a.parish)
    if a.root:
        paths.root = Path(a.root)
    a.root = str(paths.root)
    a.work = a.work or str(paths.root / "work" / "surnames_v2")
    a.out = a.out or str(paths.root / "out" / "surnames_v2")
    timings = {}
    T = time.time()
    from rtb_corpus import RTBCorpus
    t0 = time.time()
    work, out = Path(a.work), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "books").mkdir(exist_ok=True)
    items = [json.loads(l) for l in open(work / "items.jsonl", encoding="utf-8")]
    stoplisted = [json.loads(l) for l in open(work / "stoplisted.jsonl", encoding="utf-8")] \
        if (work / "stoplisted.jsonl").exists() else []
    parish_name = "Pernegg" if a.parish == "pernegg" else a.parish.replace("-", " ").title()
    try:
        cat = C.load_parish_books(C.books_csv(), a.parish)
    except FileNotFoundError:
        cat = {}
    if cat and a.parish != "pernegg":
        parish_name = next(iter(cat.values())).parish
    sigs = [s for s in cat if s in {it["sig"] for it in items}] + sorted({it["sig"] for it in items} - set(cat))
    if a.parish == "pernegg":
        sigs = [s for s in C.ALL_BOOKS if s in set(sigs)] or sigs
    def binfo(s):
        return cat.get(s) or C.BOOK_FALLBACK.get(s) or C.BookInfo(s, "", "", 0, 0)
    titles = {s: binfo(s).title for s in sigs}

    timings["load_items_s"] = round(time.time() - T, 2)
    # 1. parish lexicon
    t = time.time()
    index_sigs = {s for s in sigs if binfo(s).is_index}
    count, books, first, _ = build_lexicon([it for it in items if it["sig"] not in index_sigs], index_sigs)
    _, _, _, copydown = build_lexicon([it for it in items if it["sig"] in index_sigs], index_sigs)

    def key_of(it):
        f = norm_form(it["reading"])
        spec = page_initial(it["label"]) if it["sig"] in index_sigs else ""
        return (f, spec if spec and not initial_ok(f, spec) else "")
    lex_p = out / f"parish_lexicon_{a.parish}_v{VERSION}.csv"
    with open(lex_p, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["form", "count", "books", "first_seen"])
        for f, c in count.most_common():
            w.writerow([f, c, " ".join(sorted(books[f])), first[f]])
    timings["lexicon_build_s"] = round(time.time() - t, 2)
    print(f"lexicon: {sum(count.values())} entries, {len(count)} forms in {timings['lexicon_build_s']}s", flush=True)

    # 2. dictionary over distinct OCR forms
    t = time.time()
    rtb = RTBCorpus()
    sc = Scorer(rtb, count)
    occ = Counter(key_of(it) for it in items)
    occ_books = defaultdict(set)
    for it in items:
        occ_books[key_of(it)].add(it["sig"])
    dic = {}
    cite_cache = {}

    def cite(name):
        if name not in cite_cache:
            recs = rtb.provenance(name, 1)
            cite_cache[name] = RTBCorpus.cite(recs[0]) if recs else "not in RTB 1942"
        return cite_cache[name]

    forms = list(occ)
    chunks = [forms[i:i + 40] for i in range(0, len(forms), 40)]
    with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(dict(count),)) as ex:
        for res in ex.map(_score_forms, chunks):
            for d in res:
                d["suggestions"] = [(tuple(o), c) for o, c in d["suggestions"]]
                dic[(d["form"], d["constraint"])] = d
                cite_cache.update(d["cites"])
                cite_cache[d["form"]] = d["self_cite"]
    timings["candidate_scoring_s"] = round(time.time() - t, 2)
    timings["forms_per_s"] = round(len(forms) / max(timings["candidate_scoring_s"], 1e-9), 1)
    print(f"scored {len(forms)} distinct forms with {a.workers} workers in {timings['candidate_scoring_s']}s "
          f"({timings['forms_per_s']} forms/s)", flush=True)
    t = time.time()
    stamp = time.strftime("%Y-%m-%d")
    dic_p = out / f"surname_dictionary_{a.parish}.csv"
    dic_cols = ["OCR form", "index initial constraint", "occurrences in parish", "parish lexicon count", "books", "attested in RTB (count)",
                "RTB Styria count", "OCR form confidence", "outcome", "reason"]
    for k in range(1, TOP_K + 1):
        dic_cols += [f"suggestion {k}", f"confidence {k}", f"confusions {k}", f"RTB cite {k}", f"parish count {k}"]
    dic_cols += ["version", "date"]
    dic_rows = []
    for key, n in occ.most_common():
        f = key[0]
        d = dic[key]
        row = {"OCR form": f, "index initial constraint": key[1], "occurrences in parish": n, "parish lexicon count": d["parish_count"],
               "books": " ".join(sorted(occ_books[key])), "attested in RTB (count)": d["rtb_count"],
               "RTB Styria count": d["rtb_styria"], "OCR form confidence": round(d["ocr_conf"], 4),
               "outcome": d["outcome"], "reason": reason_for(d), "version": f"v{VERSION}", "date": stamp}
        for k, ((name, cost, labels, _), c) in enumerate(d["suggestions"], 1):
            row.update({f"suggestion {k}": name, f"confidence {k}": round(c, 4),
                        f"confusions {k}": f"{', '.join(labels)} (cost {cost:.2f})", f"RTB cite {k}": cite(name),
                        f"parish count {k}": count.get(name, 0)})
        dic_rows.append(row)
    with open(dic_p, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=dic_cols)
        w.writeheader()
        w.writerows(dic_rows)

    # 3. per-book occurrence CSVs
    cols = ["Parish", "Book ID", "Year", "Page", "Half", "Row", "Entry no.", "Original OCR name", "OCR surname",
            "Suggested surname", "Alternative suggestions", "RTB reference", "Reason", "Visual evidence",
            "Decision confidence", "Review status", "Outcome", "Column", "Item ID"]
    all_rows = []
    book_jobs = []
    for sig in sigs:
        rows = []
        for it in (x for x in items if x["sig"] == sig):
            key = key_of(it)
            f = key[0]
            d = dic[key]
            sugg = d["suggestions"]
            top = sugg[0] if (d["outcome"] == "possible_misread" and sugg) else None
            alts = sugg[1:] if top else sugg
            rows.append({
                "Parish": parish_name, "Book ID": sig, "Year": it.get("year", ""), "Page": it["label"], "Half": it["side"],
                "Row": it["row"] + 1, "Entry no.": it.get("entry_no") if it.get("entry_no") is not None else "",
                "Original OCR name": it["cell"], "OCR surname": it["reading"],
                "Suggested surname": top[0][0] if top else "",
                "Alternative suggestions": "; ".join(f"{o[0]} ({c:.2f}; {', '.join(o[2])})" for o, c in alts[:4]),
                "RTB reference": cite(top[0][0]) if top else (cite(f) if d["rtb_count"] else "not in RTB 1942"),
                "Reason": reason_for(d), "Visual evidence": "not used (text-only)",
                "Decision confidence": round(top[1] if top else d["ocr_conf"], 4),
                "Review status": "Pending", "Outcome": d["outcome"], "Column": it["header"], "Item ID": it["id"]})
        book_jobs.append((str(out / "books" / f"{a.parish}_{sig}_surnames.csv"), cols, rows))
        all_rows.extend(rows)
    timings["dictionary_csv_and_row_lookup_s"] = round(time.time() - t, 2)
    t = time.time()
    with ProcessPoolExecutor(min(a.workers, len(book_jobs) or 1)) as ex:
        written = list(ex.map(_write_book_csv, book_jobs))
    timings["per_book_csvs_s"] = round(time.time() - t, 2)
    print(f"per-book CSVs: {[(Path(p).name, n) for p, n in written]} in {timings['per_book_csvs_s']}s", flush=True)
    t = time.time()
    _write_book_csv((str(out / f"{a.parish}_all_books_surnames.csv"), cols, all_rows))

    # 4. QA
    qa = qa_books(paths, sigs, titles, items, all_rows, copydown, stoplisted)
    (out / "qa_report.json").write_text(json.dumps(qa, ensure_ascii=False, indent=1))
    qa_cols = ["book", "title", "raw_images_in_manifest", "raw_missing_at_source", "halves_expected", "halves_in_state",
               "xlsx_present", "xlsx_missing", "xlsx_unreadable", "xlsx_header_only_or_empty",
               "flagged_halves_after_retry", "surname_occurrences", "stoplist_removals", "copydown_pages",
               "outcomes"]
    with open(out / "qa_report.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=qa_cols, extrasaction="ignore")
        w.writeheader()
        for q in qa["books"]:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in q.items()})

    # 5. workbook
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    wb = Workbook()
    wb.remove(wb.active)
    hf, hfont = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid"), Font(bold=True, color="FFFFFF")

    def sheet(title, header, rows):
        ws = wb.create_sheet(title[:31])
        ws.append(header)
        for c_ in ws[1]:
            c_.fill, c_.font = hf, hfont
        for r in rows:
            ws.append([("" if r.get(h) is None else r.get(h)) if isinstance(r, dict) else r[i] for i, h in enumerate(header)])
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
    sheet("all occurrences", cols, all_rows)
    sheet("possible_misread", cols, [r for r in all_rows if r["Outcome"] == "possible_misread"])
    sheet("surname dictionary", dic_cols, dic_rows)
    sheet("parish lexicon", ["form", "count", "books", "first_seen"],
          [[f, c, " ".join(sorted(books[f])), first[f]] for f, c in count.most_common()])
    sheet("QA per book", qa_cols, [{k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                                    for k, v in q.items()} for q in qa["books"]])
    sheet("index copy-down", ["book", "half", "form", "repeat_runs"], copydown)
    sheet("stoplist removals", ["sig", "key", "row", "col", "header", "reading"], stoplisted)
    wb.save(out / f"{a.parish}_surnames_consolidated.xlsx")
    timings["parish_csv_workbook_qa_s"] = round(time.time() - t, 2)

    # 6. summary + known cases + manifest
    oc_forms = Counter(d["outcome"] for d in dic.values())
    oc_occ = Counter(r["Outcome"] for r in all_rows)
    top_mis = sorted((k for k in dic if dic[k]["outcome"] == "possible_misread"), key=lambda k: -occ[k])[:20]
    known = []
    for sig, key, row1, reading, truth in (KNOWN + S_PAGE if a.parish == "pernegg" else []):
        hit = next((it for it in items if it["sig"] == sig and it["key"] == key and it["reading"] == reading
                    and (row1 is None or it["row"] == row1 - 1)), None)
        f = key_of(hit) if hit else (norm_form(reading), "")
        if f not in dic:
            known.append({"case": f"{sig} {key} row {row1}", "ocr": reading, "note": "not among the surname readings"})
            continue
        d = dic[f]
        sug = [(o[0], round(c, 3), ", ".join(o[2])) for o, c in d["suggestions"]]
        known.append({"case": f"{sig} {key} row {hit['row'] + 1 if hit else row1}", "ocr": reading, "truth": truth,
                      "constraint": d.get("constraint", ""), "outcome": d["outcome"],
                      "ocr_conf": round(d["ocr_conf"], 3), "parish_count": d["parish_count"], "rtb_count": d["rtb_count"],
                      "truth_rank": next((i + 1 for i, (n, _, _) in enumerate(sug) if n == truth), 0 if truth == reading else None),
                      "suggestions": sug})
    summary = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "parish": a.parish, "version": VERSION,
               "occurrences": len(all_rows), "distinct_forms": len(dic), "parish_lexicon_entries": sum(count.values()),
               "parish_lexicon_forms": len(count), "outcomes_by_form": dict(oc_forms), "outcomes_by_occurrence": dict(oc_occ),
               "top20_possible_misread": [{"form": k[0], "constraint": k[1], "occurrences": occ[k],
                                           "suggestion": dic[k]["suggestions"][0][0][0],
                                           "confidence": round(dic[k]["suggestions"][0][1], 3),
                                           "confusions": ", ".join(dic[k]["suggestions"][0][0][2]),
                                           "ocr_conf": round(dic[k]["ocr_conf"], 3)} for k in top_mis],
               "books": {s: titles[s] for s in sigs},
               "index_initial_mismatch_rows": {s: sum(1 for it in items if it["sig"] == s and key_of(it)[1])
                                               for s in sorted(index_sigs)},
               "parish_lexicon_source": "non-index books only",
               "known_cases": known, "stoplist_removals": len(stoplisted),
               "model": {"lambda": LAMBDA, "alpha_rtb": ALPHA_RTB, "alpha_parish": ALPHA_PARISH, "w_styria": W_STY,
                         "w_parish": round(sc.w_p, 4), "margin": MARGIN, "rtb_corpus": rtb.meta.get("version")},
               "runtime_s": round(time.time() - t0, 1), "timings": {**timings, "total_s": round(time.time() - T, 2),
                                                                    "workers": a.workers},
               "qa_totals": qa["totals"],
               "deliverables": {"non_index_book_csvs": [f"books/{a.parish}_{s}_surnames.csv" for s in sigs
                                                        if not binfo(s).is_index],
                                "index_book_csvs_extra": [f"books/{a.parish}_{s}_surnames.csv" for s in sigs
                                                          if binfo(s).is_index],
                                "parish_combined_csv": f"{a.parish}_all_books_surnames.csv",
                                "dictionary_csv": dic_p.name, "workbook": f"{a.parish}_surnames_consolidated.xlsx"}}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    files = [p for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"
             and "crop" not in p.parts[-2] and p.suffix.lower() not in (".jpg", ".png")]
    (out / "manifest.json").write_text(json.dumps(
        {"generated": summary["generated"], "files": [{"path": str(p.relative_to(out)), "bytes": p.stat().st_size,
                                                        "sha256": sha256(p)} for p in files]}, indent=1))
    print(json.dumps({k: summary[k] for k in ("occurrences", "distinct_forms", "outcomes_by_form",
                                              "outcomes_by_occurrence", "model", "timings")}, ensure_ascii=False, indent=1))
    print(json.dumps(known, ensure_ascii=False, indent=1))
    print(json.dumps(summary["top20_possible_misread"], ensure_ascii=False, indent=1))


def qa_books(paths, sigs, titles, items, all_rows, copydown, stoplisted) -> dict:
    import openpyxl
    root = paths.root
    st = defaultdict(list)
    dbp = root / "work" / "state.sqlite"
    if dbp.exists():
        db = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        for r in db.execute("SELECT * FROM halves"):
            st[r["sig"]].append(r)
    per = []
    for sig in sigs:
        hdir = root / "halves" / sig
        split = list(csv.DictReader(open(hdir / "split_manifest.csv", encoding="utf-8"))) if (hdir / "split_manifest.csv").exists() else []
        raw_dir = paths.raw_book(sig)
        man = list(csv.DictReader(open(raw_dir / "manifest.csv", encoding="utf-8"))) if (raw_dir / "manifest.csv").exists() else []
        raw_missing = [f"{r['label']} ({r.get('status')})" for r in man
                       if r.get("status") not in ("ok", "exists") or not (raw_dir / f"{r['label']}.jpg").exists()]
        expected = {f"{r['label']}_{r['side']}" for r in split}
        present, unreadable, empty = set(), [], 0
        for p in sorted((root / "out" / "xlsx" / sig).glob("*.xlsx")):
            present.add(p.stem)
            try:
                wb = openpyxl.load_workbook(p, read_only=True)
                if (wb.worksheets[0].max_row or 0) <= 2:
                    empty += 1
                wb.close()
            except Exception as e:
                unreadable.append(f"{p.stem}: {e}")
        rows = st.get(sig, [])
        flagged = [f"{r['label']}_{r['side']}: {', '.join(json.loads(r['flags_final']))}" for r in rows
                   if r["flags_final"] and json.loads(r["flags_final"])]
        br = [r for r in all_rows if r["Book ID"] == sig]
        per.append({"book": sig, "title": titles.get(sig, sig), "raw_images_in_manifest": len(man),
                    "raw_missing_at_source": raw_missing, "halves_expected": len(expected), "halves_in_state": len(rows),
                    "state_status": dict(Counter(r["status"] for r in rows)), "xlsx_present": len(present),
                    "xlsx_missing": sorted(expected - present), "xlsx_unreadable": unreadable,
                    "xlsx_header_only_or_empty": empty, "flagged_halves_after_retry": len(flagged), "flagged_list": flagged,
                    "surname_occurrences": len(br), "stoplist_removals": sum(1 for s in stoplisted if s["sig"] == sig),
                    "copydown_pages": len({c["half"] for c in copydown if c["book"] == sig}),
                    "outcomes": dict(Counter(r["Outcome"] for r in br))})
    tot = {k: sum(p[k] for p in per) for k in ("raw_images_in_manifest", "halves_expected", "halves_in_state",
                                               "xlsx_present", "xlsx_header_only_or_empty", "flagged_halves_after_retry",
                                               "surname_occurrences", "stoplist_removals", "copydown_pages")}
    tot["raw_missing_at_source"] = [f"{p['book']}: {m}" for p in per for m in p["raw_missing_at_source"]]
    return {"totals": tot, "books": per, "copydown": copydown}


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pernegg surname decisions v2: RTB-corpus candidates + image-conditioned decider scoring.

Reuses the finished OCR (never re-OCRs, never edits OCR cells):
  /mnt/pernegg/work/parsed/<sig>/<label>_<side>.json   parsed rows (header, cells)
  /mnt/pernegg/out/html/<sig>/<label>_<side>.html      Chandra HTML (data-bbox of the Table block)
  /mnt/pernegg/halves/<sig>/<label>_<side>.jpg         the half-page image Chandra read
Stages (each resumable, files under /mnt/pernegg/work/surnames_v2/):
  prepare  (CPU)  surname readings per surname cell -> RTB candidates (rtb_corpus, handwriting-aware)
                  -> decider items                                          -> items.jsonl
  decide   (GPU)  each item scored by the decider with the whole half-page image, plus text-only
                                                                             -> decisions.jsonl
  report          outcome rule, per-book CSVs, consolidated workbook, QA report, manifest
                                                                             -> /mnt/pernegg/out/surnames_v2/

    python surnames_v2.py prepare [--limit N]
    python surnames_v2.py pilot --port 8020
    python surnames_v2.py decide --ports 8020 8021 8022 8023 [--scale full|0.8mp|0.4mp] [--limit N]
    python surnames_v2.py report
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import hashlib
import io
import json
import logging
import math
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for cand in (HERE.parent.parent, HERE.parent, Path.home() / "pernegg"):   # repo root or VM copy of rtb_corpus
    if (cand / "rtb_corpus" / "__init__.py").exists():
        sys.path.insert(0, str(cand))
        break

import config as C  # noqa: E402

log = logging.getLogger("surnames_v2")
ROOT = Path("/mnt/pernegg")
WORK = ROOT / "work" / "surnames_v2"
OUT = ROOT / "out" / "surnames_v2"
PARISH = "Pernegg"
PARISH_SLUG = "pernegg"
BOOK_SIGS: list[str] = list(C.ALL_BOOKS)
CATALOG: dict = {}


def configure(parish: str = "pernegg"):
    """Point the module at one parish. Pernegg keeps its /mnt/pernegg layout; any other Graz-Seckau parish uses
    /mnt/matricula/graz-seckau/<slug>/ with books/types/years from books_1900_1938.csv. Call before forking workers."""
    global ROOT, WORK, OUT, PARISH, PARISH_SLUG, BOOK_SIGS, CATALOG
    PARISH_SLUG = parish
    try:
        CATALOG = C.load_parish_books(C.books_csv(), parish)
    except FileNotFoundError:
        CATALOG = {}
    if parish == "pernegg":
        ROOT = Path("/mnt/pernegg")
        BOOK_SIGS = list(C.ALL_BOOKS)
        PARISH = "Pernegg"
    else:
        ROOT = C.Paths.for_parish(parish).root
        PARISH = next(iter(CATALOG.values())).parish if CATALOG else parish.replace("-", " ").title()
        on_disk = {p.name for p in (ROOT / "work" / "parsed").glob("*") if p.is_dir()}
        BOOK_SIGS = [sig for sig in CATALOG if sig in on_disk] + sorted(on_disk - set(CATALOG))
    WORK = ROOT / "work" / "surnames_v2"
    OUT = ROOT / "out" / "surnames_v2"
NONE = "none of these"
K_CAND = 4
MARGIN = 0.25             # candidate must beat the OCR reading by this much (image-conditioned prob)
MIN_P = 0.5               # ... and reach this probability
CROP_MAX_W, CROP_MAX_H = 1280, 800
CSV_COLUMNS = ["Parish", "Book ID", "Year", "Page", "Original OCR name", "OCR surname", "Suggested surname",
               "Alternative suggestions", "RTB reference", "Reason", "Visual evidence", "Decision confidence",
               "Review status",
               # references kept for traceability (not in the requested list, appended at the end)
               "Outcome", "Entry no.", "Half", "Row", "Column", "Item ID"]

INDEX_HEADER_RE = re.compile(r"baptiz|sepul|copul|getauft|getraut|gestorb|verstorb|name", re.I)
_YEAR_RE = re.compile(r"(?<!\d)(1[6-9]\d\d)(?!\d)")


def books() -> dict[str, C.BookInfo]:
    try:
        cat = C.load_parish_books(C.books_csv(), "pernegg")
    except FileNotFoundError:
        cat = {}
    cat = CATALOG or cat
    return {sig: cat.get(sig) or C.BOOK_FALLBACK.get(sig) or C.BookInfo(sig, "", "", 1800, 1938, parish=PARISH)
            for sig in BOOK_SIGS}


# ── prepare ───────────────────────────────────────────────────────────────────
_LEX = None
_RTB = None


_GIVEN: set = set()
_NONSURNAME: set = set()
_FREQ_SURNAME: set = set()
REGISTER_WORDS = {
    "Ort", "Orte", "Bruck", "Ledig", "Ledige", "Lodige", "Bräutigam", "Bräutigams", "Braut", "Hochzeit", "Spital",
    "Pfarrer", "Pfarr", "Pfarre", "Pfarramt", "Kaplan", "Provisor", "Cooperator", "Witwe", "Witwer", "Geb", "Geboren",
    "Gebor", "Vlg", "Vulgo", "Gemeinde", "Pfannen", "Rom", "Taufe", "Trauung", "Trauzeuge", "Trauzeugen", "Zeuge",
    "Zeugen", "Pathe", "Pathin", "Patin", "Pate", "Hebamme", "Gattin", "Gatte", "Sohn", "Tochter", "Kind", "Knabe",
    "Mädchen", "Eltern", "Vater", "Mutter", "Name", "Namen", "Stand", "Religion", "Katholisch", "Kath", "Ehel",
    "Ehelich", "Unehelich", "Wohnort", "Haus", "Hausbesitzer", "Besitzer", "Besitzerin", "Bauer", "Bäuerin",
    "Inwohner", "Inwohnerin", "Keuschler", "Keuschlerin", "Taglöhner", "Taglöhnerin", "Magd", "Knecht", "Dienstmagd",
    "Dienstknecht", "Arbeiter", "Arbeiterin", "Hilfsarbeiter", "Jungfrau", "Jungfr", "Steiermark", "Graz", "Leoben",
    "Frohnleiten", "Breitenau", "Mixnitz", "Kirchdorf", "Pernegg", "Gabraun", "Traföss", "Zlatten", "Mauthstadt",
    "Rassgraben", "Raasgraben", "Künstlerin", "Wirtin", "Gastwirtin", "Gastwirt", "Bürgermeister", "Lehrer",
    "Lehrerin", "Oberlehrer", "Schulleiter", "Gendarm", "Verstorben", "Gestorben", "Begraben", "Getauft", "Getraut",
}


def _init():
    global _LEX, _RTB, _GIVEN
    from rtb import RTBLexicon, _load_json
    from rtb_corpus import RTBCorpus
    _LEX = RTBLexicon(C.lexicon_dir(), PARISH)
    _RTB = RTBCorpus()
    # given names (RTB count >= 3) that are not also common surnames
    lex = _load_json(C.lexicon_dir() / "lexicon.json")
    _GIVEN = {g for g, c in lex.get("given_names", {}).items() if c >= 3 and c > 3 * lex["surnames"].get(g, 0)}
    global _NONSURNAME, _FREQ_SURNAME
    occ = {o for o, c in lex.get("occupations", {}).items() if c >= 5}
    places = set()
    pcsv = HERE / "data" / "parishes.csv"
    if pcsv.exists():
        for r in csv.DictReader(open(pcsv, encoding="utf-8")):
            if r.get("collection_slug") == "graz-seckau":
                places.update(w for w in re.split(r"[\s\-./()]+", r["parish_name"]) if len(w) >= 3)
    db = sqlite3.connect(f"file:{_RTB.path}?mode=ro", uri=True)
    places.update(t for (t,) in db.execute("SELECT DISTINCT town FROM regions WHERE styria=1") if t)
    db.close()
    for sig in BOOK_SIGS:      # place names written in the registers' own Ort/Wohnort columns
        for pj in (ROOT / "work" / "parsed" / sig).glob("*.json"):
            try:
                d = json.loads(pj.read_text(encoding="utf-8"))
            except Exception:
                continue
            oc = [i for i, h in enumerate(d["header"]) if re.search(r"\bort\b|wohnort|geburtsort", h, re.I)]
            for r in d["rows"]:
                for i in oc:
                    if i < len(r["cells"]):
                        places.update(re.findall(r"[A-ZÄÖÜ][a-zäöüß]{2,}", re.sub(r"-\n", "", r["cells"][i])))
    _NONSURNAME = REGISTER_WORDS | occ | places
    _FREQ_SURNAME = {n for n, c in lex["surnames"].items() if c >= 10}


def index_name_columns(rows: list[list[str]], header: list[str]) -> list[int]:
    ncols = max((len(r) for r in rows), default=0)
    out = []
    for c in range(ncols):
        vals = [_strip_years(r[c]) for r in rows if c < len(r) and _strip_years(r[c])]
        if len(vals) >= 2 and sum(bool(re.match(r"[A-ZÄÖÜ][a-zäöüß]{2,}", v)) for v in vals) / len(vals) > 0.5:
            out.append(c)
        elif c < len(header) and INDEX_HEADER_RE.search(header[c]) and vals:
            out.append(c)
    return out


LATIN_GIVEN = {
    "Josephus", "Joseph", "Joannes", "Johannes", "Antonius", "Antonia", "Franciscus", "Francisca", "Franziska",
    "Aloisius", "Aloisia", "Alois", "Mathias", "Matthias", "Jacobus", "Petrus", "Paulus", "Laurentius", "Georgius",
    "Michael", "Ignatius", "Leopoldus", "Carolus", "Ferdinandus", "Martinus", "Andreas", "Simon", "Thomas",
    "Theresia", "Maria", "Anna", "Catharina", "Katharina", "Barbara", "Magdalena", "Margaretha", "Elisabetha",
    "Elisabeth", "Juliana", "Rosalia", "Ursula", "Agnes", "Cäcilia", "Caecilia", "Josepha", "Johanna", "Aloysia",
    "Walburga", "Notburga", "Kunigunde", "Gertrud", "Helena", "Apollonia", "Creszenz", "Crescentia", "Leopoldina",
    "Valentin", "Valentinus", "Rupertus", "Rupert", "Benedictus", "Bartholomäus", "Sebastianus", "Florian",
    "Florianus", "Vincentius", "Wolfgangus", "Stephanus", "Blasius", "Ulrich", "Udalricus", "Augustinus",
}


def not_a_surname(w: str, text: str) -> bool:
    """Register words, occupations, place names: not surnames - unless the token is a frequent RTB surname
    that sits right next to a given name in the cell (e.g. 'Johann Bauer')."""
    if w not in _NONSURNAME and w.rstrip("s") not in _NONSURNAME:
        return False
    if w in _FREQ_SURNAME:
        toks = re.findall(r"[A-Za-zÄÖÜäöüß]+", text)
        for i, t in enumerate(toks):
            prev = toks[i - 1] if i > 0 else ""
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            if t == w and (prev in _GIVEN or prev in LATIN_GIVEN or nxt in _GIVEN or nxt in LATIN_GIVEN
                           or prev.lower() in ("geb", "geborne", "geborene")):
                return False
    return True


def is_given_name(w: str) -> bool:
    return w in LATIN_GIVEN or w in _GIVEN


def _strip_years(cell: str) -> str:
    lines = [l for l in (cell or "").split("\n") if l.strip() and not re.fullmatch(r"\s*1[6-9]\d\d\.?\s*", l)]
    return "\n".join(lines).strip()


def row_year(cells: list[str], header: list[str], book: C.BookInfo) -> str:
    for txt in list(cells) + list(header):
        for m in _YEAR_RE.finditer(txt or ""):
            y = int(m.group(1))
            if book.start <= y <= book.end:
                return str(y)
    return ""


def table_bbox(html: str) -> tuple[float, float, float, float] | None:
    """Table block bbox (normalised 0-1000) from Chandra's layout HTML; None if the answer had no layout divs."""
    best = None
    for m in re.finditer(r'<div[^>]*data-bbox="([\d.\s-]+)"[^>]*data-label="Table"', html):
        try:
            x0, y0, x1, y1 = [float(v) for v in m.group(1).split()]
        except ValueError:
            continue
        area = (x1 - x0) * (y1 - y0)
        if best is None or area > best[0]:
            best = (area, (x0, y0, x1, y1))
    return best[1] if best else None


def header_weight(html: str) -> float:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "lxml")
    t = max(soup.find_all("table"), key=lambda t: len(t.find_all(["td", "th"])), default=None)
    if t is None:
        return 2.0
    w = 0.0
    for tr in t.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if not cells or not (tr.find_parent("thead") or all(c.name == "th" for c in cells)):
            break
        lines = max((len(c.find_all("br")) + 1 for c in cells), default=1)
        w += min(lines, 4)
    return max(w, 1.0)


def blocks_bbox(html: str) -> tuple[float, float, float, float] | None:
    """Union of the layout blocks (except page header/footer): table region when the answer had no Table block."""
    bs = []
    for m in re.finditer(r'<div[^>]*data-bbox="([\d.\s-]+)"[^>]*data-label="([^"]+)"', html):
        if m.group(2) in ("Page-Header", "Page-Footer"):
            continue
        try:
            bs.append([float(v) for v in m.group(1).split()])
        except ValueError:
            pass
    if not bs:
        return None
    return (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))


def prepare_half(job: tuple) -> tuple[list[dict], dict | None]:
    sig, key, book_d = job
    book = C.BookInfo(**book_d)
    pj = ROOT / "work" / "parsed" / sig / f"{key}.json"
    prep = json.loads(pj.read_text(encoding="utf-8"))
    header, rows = prep["header"], [r["cells"] for r in prep["rows"]]
    if not rows:
        return [], []
    from rtb import is_surname_header
    cols = ([i for i, h in enumerate(header) if is_surname_header(h)] if not book.is_index else
            index_name_columns(rows, header))
    if not cols:
        return [], []
    items = []
    stoplisted: list[dict] = []
    child_cols = {i for i in cols if i < len(header) and re.search(r"kind|t[äa]ufling", header[i], re.I)}
    for ri, cells in enumerate(rows):
        for ci in cols:
            if ci >= len(cells):
                continue
            cell = cells[ci]
            text = _strip_years(cell) if book.is_index else cell
            reading = _LEX.extract_surname(text, surname_first=book.is_index)
            if not reading or is_given_name(reading):
                continue
            if not_a_surname(reading, text):
                stoplisted.append({"sig": sig, "key": key, "row": ri, "col": ci, "reading": reading,
                                   "header": header[ci] if ci < len(header) else ""})
                continue
            # child-name column: usually only the child's given name; only use it when written "Surname, Given"
            if ci in child_cols and "," not in text.split("\n")[0]:
                continue
            info = _RTB.lookup(reading)
            cands = _RTB.candidates(reading, k=8)
            expl = [c for c in cands if c.explainable][:K_CAND]
            label, side = key.rsplit("_", 1)
            entry_no = next((int(m.group(1)) for r2 in reversed(rows[:ri + 1])
                             for m in [re.match(r"\s*(\d{1,3})\s*[.,]?\s*$", (r2[0] if r2 else "").split("\n")[0])] if m), None)
            nxt = next((r2 for r2 in rows[ri + 1:] if any(x.strip() for x in r2)), None)
            items.append({
                "entry_no": entry_no, "row_of_table": ri + 1,
                "next_row_start": " ".join(" ".join(x.split()) for x in nxt if x.strip())[:60] if nxt else "",
                "id": f"{sig}|{key}|{ri}|{ci}", "sig": sig, "label": label, "side": side, "key": key,
                "row": ri, "col": ci, "header": header[ci] if ci < len(header) else "", "cell": cell,
                "reading": reading, "year": row_year(cells, header, book),
                "reading_count": (info or {}).get("count", 0), "reading_styria": (info or {}).get("styria_count", 0),
                "candidates": [c.to_dict() for c in expl],
                "row_text": " | ".join(f"{h}: {c}".replace("\n", " ") for h, c in zip(header, cells) if c)[:900],
            })
    return items, stoplisted


def cmd_prepare(a):
    _init()   # fail fast in the parent if the corpus/lexicon is missing
    bk = books()
    jobs = []
    for sig in BOOK_SIGS:
        for pj in sorted((ROOT / "work" / "parsed" / sig).glob("*.json")):
            jobs.append((sig, pj.stem, bk[sig].__dict__))
    if a.limit_halves:
        jobs = jobs[:a.limit_halves]
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    items, geoms = [], []
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        for its, stop in ex.map(prepare_half, jobs, chunksize=4):
            items.extend(its)
            geoms.extend(stop or [])
    with open(WORK / "stoplisted.jsonl", "w", encoding="utf-8") as fh:
        for x in geoms:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    tmp = WORK / "items.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    tmp.replace(WORK / "items.jsonl")
    log.info("prepared %d surname readings from %d halves in %.0fs", len(items), len(jobs), time.time() - t0)


# ── decide ────────────────────────────────────────────────────────────────────
QUESTION_IMG = ("The image is one half page of a handwritten Austrian Catholic parish register ({where}), "
                "Kurrent script. Look at {entry}, column \"{header}\". An OCR system read the surname there as "
                "\"{reading}\". Which option is the surname actually written in that entry? Choose \"" + NONE +
                "\" if none of the options matches what is written.")
QUESTION_TXT = ("An OCR system read a surname in one entry of a handwritten Austrian Catholic parish register "
                "({where}), column \"{header}\", as \"{reading}\". Which option is most likely the surname that is "
                "written? Choose \"" + NONE + "\" if none fits.")
SCALES = {"full": None, "0.8mp": 0.8e6, "0.4mp": 0.4e6}     # server caps every image at 1.6 MP anyway


def image_path(it: dict, scale: str = "full", blank: bool = False) -> str:
    """Path on the VM (the decider server reads it directly): the half page, optionally pre-scaled, or blank."""
    from PIL import Image
    src = ROOT / "halves" / it["sig"] / f"{it['key']}.jpg"
    if scale == "full" and not blank:
        return str(src)
    d = WORK / "images" / (("blank_" if blank else "") + scale) / it["sig"]
    out = d / f"{it['key']}.jpg"
    if not out.exists():
        d.mkdir(parents=True, exist_ok=True)
        with Image.open(src) as im:
            W, H = im.size
            px = SCALES[scale] or min(W * H, 1.6e6)
            f = min(1.0, (px / (W * H)) ** 0.5)
            size = (max(1, int(W * f)), max(1, int(H * f)))
            img = Image.new("RGB", size, "white") if blank else im.convert("RGB").resize(size, Image.LANCZOS)
            tmp = out.with_suffix(".part")
            img.save(tmp, "JPEG", quality=92)
            tmp.replace(out)
    return str(out)


def options_for(it: dict) -> list[str]:
    opts = [it["reading"]] + [c["name"] for c in it["candidates"]] + list(it.get("extra_options", []))
    seen, out = set(), []
    for o in opts:
        if o not in seen:
            seen.add(o)
            out.append(o)
    return out + [NONE]


def decider_items(it: dict, mode: str = "image", scale: str = "full") -> dict:
    """mode: image (the half page), blank (white image of the same size), text (no image)."""
    where = f"Pernegg, book {it['sig']}, {it['label']}, {'left' if it['side'] == 'L' else 'right' if it['side'] == 'R' else 'single'} half"
    entry = (f"entry no. {it['entry_no']}" if it.get("entry_no") is not None else
             f"table row {it.get('row_of_table', it['row'] + 1)} (counting OCR rows from the top)")
    q = (QUESTION_IMG if mode != "text" else QUESTION_TXT).format(
        where=where, entry=entry, header=it["header"], reading=it["reading"])
    ctx = (f"OCR text of that entry: {it['row_text']}"
           + (f"\nThe next entry starts: {it['next_row_start']}" if it.get("next_row_start") else ""))
    d = {"question": q, "options": options_for(it), "context": ctx}
    if mode in ("image", "blank"):
        d["images"] = [image_path(it, scale, blank=mode == "blank")]
    return d


async def score(client, items: list[dict], mode: str, scale: str = "full") -> tuple[list, float]:
    t = time.time()
    res = await client.decide([decider_items(it, mode, scale) for it in items])
    return res, time.time() - t


async def _decide(a):
    from decider_client import DeciderClient
    items = [json.loads(l) for l in open(WORK / "items.jsonl", encoding="utf-8")]
    todo = [it for it in items if it["candidates"]]
    out_p = WORK / "decisions.jsonl"
    done = set()
    if out_p.exists():
        for l in open(out_p, encoding="utf-8"):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass
    todo = [it for it in todo if it["id"] not in done]
    todo.sort(key=lambda it: (it["sig"], it["key"]))       # same page together (server-side image cache)
    if a.limit:
        todo = todo[:a.limit]
    log.info("decide: %d items to score (%d done), ports %s, scale %s, text-only too: %s", len(todo), len(done),
             a.ports, a.scale, not a.no_text)
    if a.scale != "full":     # pre-scale on CPU before using the GPU
        with ProcessPoolExecutor(16) as ex:
            list(ex.map(_prescale, [(it, a.scale) for it in {it["key"] + it["sig"]: it for it in todo}.values()]))
    clients = [DeciderClient(f"http://127.0.0.1:{p}", concurrency=a.per_replica) for p in a.ports]
    for c in clients:
        c.max_items = a.batch
    q: asyncio.Queue = asyncio.Queue()
    for i in range(0, len(todo), a.batch):
        q.put_nowait(todo[i:i + a.batch])
    fh = open(out_p, "a", encoding="utf-8")
    stats = {"items": 0}
    t0 = time.time()

    async def worker(client):
        while True:
            try:
                chunk = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            r_img, _ = await score(client, chunk, "image", a.scale)
            r_txt = (await score(client, chunk, "text"))[0] if not a.no_text else [None] * len(chunk)
            for it, ri, rt in zip(chunk, r_img, r_txt):
                fh.write(json.dumps({"id": it["id"], "options": options_for(it), "img": ri, "txt": rt,
                                     "scale": a.scale}, ensure_ascii=False) + "\n")
            fh.flush()
            stats["items"] += len(chunk)

    async def ticker():
        while True:
            await asyncio.sleep(60)
            el = time.time() - t0
            r = stats["items"] / el
            log.info("decide: %d/%d items, %.2f items/s, ETA %.0f min", stats["items"], len(todo), r,
                     (len(todo) - stats["items"]) / max(r, 1e-9) / 60)

    tk = asyncio.create_task(ticker())
    await asyncio.gather(*(worker(c) for c in clients for _ in range(a.per_replica)))
    tk.cancel()
    fh.close()
    for c in clients:
        await c.aclose()
    el = time.time() - t0
    bench = {"items": stats["items"], "wall_s": round(el, 1), "items_per_s": round(stats["items"] / max(el, 1e-9), 3),
             "replicas": len(a.ports), "batch": a.batch, "per_replica": a.per_replica, "scale": a.scale}
    log.info("decide done: %s", bench)
    (WORK / f"decide_bench_{int(t0)}.json").write_text(json.dumps(bench, indent=1))


def _prescale(args):
    it, scale = args
    return image_path(it, scale)


# ── pilot ─────────────────────────────────────────────────────────────────────
KNOWN = [  # (sig, key, 1-based OCR row, OCR reading, true reading per visual check)
    ("8708", "Seite 125_R", 4, "Follgruber", "Sollgruber"),
    ("12287", "Seite 146_R", 2, "Soungleiter", "Sonnleitner"),
    ("12276", "Seite 208_R", 2, "Pivarka", "Piwerka"),
    ("12287", "Seite 149_R", 4, "Girnbauer", "Grubauer"),
    ("8708", "Seite 11_R", 1, "Harter", "Harter"),
    ("8758", "Seite 95-96_R", 2, "Fichtl", "Fichtl"),
]


def _gpu_mem_sampler(stop, out):
    import subprocess
    while not stop.is_set():
        try:
            v = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
            out.append(int(v.decode().split()[0]))
        except Exception:
            pass
        stop.wait(1.0)


async def _pilot(a):
    import random
    import threading
    from decider_client import DeciderClient
    items = [json.loads(l) for l in open(WORK / "items.jsonl", encoding="utf-8")]
    by_id = {it["id"]: it for it in items}
    rnd = random.Random(a.seed)
    pool = [it for it in items if it["candidates"] and it["sig"] in C.NON_INDEX_BOOKS]
    sample = rnd.sample(pool, a.n)
    known = []
    for sig, key, row1, reading, truth in KNOWN:
        hits = [it for it in items if it["sig"] == sig and it["key"] == key and it["row"] == row1 - 1 and it["reading"] == reading]
        if not hits:
            log.warning("known case %s %s row %d %s not among the items", sig, key, row1, reading)
            continue
        it = dict(hits[0])
        it["truth"] = truth
        it["truth_generated"] = truth == reading or truth in [c["name"] for c in it["candidates"]]
        if not it["truth_generated"]:
            it["extra_options"] = [truth]
        known.append(it)
    client = DeciderClient(f"http://127.0.0.1:{a.port}", concurrency=1)
    client.max_items = a.batch
    mem, stop = [], threading.Event()
    th = threading.Thread(target=_gpu_mem_sampler, args=(stop, mem), daemon=True)
    th.start()
    res, timing = {}, {}
    for mode, scale in [("text", "full"), ("image", "full"), ("blank", "full"), ("image", "0.8mp"), ("image", "0.4mp")]:
        for it in sample + known:
            image_path(it, scale) if mode == "image" else None
        mem.clear()
        r, dt = await score(client, sample + known, mode, scale)
        res[(mode, scale)] = r
        timing[f"{mode}@{scale}"] = {"s_per_item": round(dt / len(r), 3), "peak_gpu_mib": max(mem) if mem else None}
    stop.set()
    # input tokens per request: one extra single-item call per setting
    tokens = {}
    for mode, scale in [("text", "full"), ("image", "full"), ("image", "0.8mp"), ("image", "0.4mp")]:
        d = decider_items(sample[0], mode, scale)
        rr = await client.client.post(f"{client.base}/decide", json={"items": [d]})
        tokens[f"{mode}@{scale}"] = rr.json()["results"][0].get("input_tokens")
    await client.aclose()

    def top(r):
        return max(range(len(r["probs"])), key=lambda i: r["probs"][i]) if r else None
    n = len(sample)
    cmp = {}
    for other in [("blank", "full"), ("text", "full"), ("image", "0.8mp"), ("image", "0.4mp")]:
        d = [abs(x["probs"][0] - y["probs"][0]) for x, y in zip(res[("image", "full")][:n], res[other][:n]) if x and y]
        ch = sum(top(x) != top(y) for x, y in zip(res[("image", "full")][:n], res[other][:n]) if x and y)
        cmp[f"image@full vs {other[0]}@{other[1]}"] = {"mean_abs_dp_ocr_option": round(sum(d) / max(1, len(d)), 4),
                                                       "top_choice_changed": ch, "n": len(d)}
    known_out = []
    for k, it in enumerate(known):
        opts = options_for(it)
        row = {"case": f"{it['sig']} {it['key']} row {it['row'] + 1}", "ocr": it["reading"], "truth": it["truth"],
               "truth_from_generator": it["truth_generated"], "options": opts}
        for (mode, scale), r in res.items():
            x = r[n + k]
            if x:
                row[f"{mode}@{scale}"] = {"p_truth": round(x["probs"][opts.index(it["truth"])], 3),
                                          "p_ocr": round(x["probs"][0], 3), "top": opts[top(x)]}
        known_out.append(row)
    rep_ = {"sample_n": n, "timing": timing, "input_tokens_single_item": tokens, "image_use": cmp, "known_cases": known_out}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pilot_report.json").write_text(json.dumps(rep_, ensure_ascii=False, indent=1))
    print(json.dumps(rep_, ensure_ascii=False, indent=1))


def cmd_pilot(a):
    asyncio.run(_pilot(a))


def cmd_decide(a):
    asyncio.run(_decide(a))


# ── outcome rule + report ─────────────────────────────────────────────────────
def outcome(it: dict, dec: dict | None) -> dict:
    """status in suggested / kept / no_suggestion, with reason, visual evidence and confidence."""
    rc, rs = it["reading_count"], it["reading_styria"]
    attest = f"OCR reading '{it['reading']}' has {rc} RTB 1942 entries" + (f" ({rs} in Styria)" if rs else "")
    if not it["candidates"]:
        if rc >= 2:
            return {"status": "kept", "suggestion": "", "reason": f"{attest}; no explainable RTB alternative",
                    "visual": "not scored (no candidates)", "confidence": None, "alts": ""}
        return {"status": "no_suggestion", "suggestion": "",
                "reason": (f"'{it['reading']}' is {'rare in' if rc else 'not in'} the RTB 1942 corpus and no RTB "
                           "surname is explainable by known Kurrent/OCR confusions: possibly a rare or new surname; "
                           "insufficient evidence to suggest a correction"),
                "visual": "not scored (no candidates)", "confidence": None, "alts": ""}
    if dec is None or (dec.get("img") is None and dec.get("txt") is None):
        return {"status": "no_suggestion", "suggestion": "", "reason": "decider gave no answer (error)",
                "visual": "", "confidence": None, "alts": "", "failed": True}
    opts = dec["options"]
    src = dec["img"] or dec["txt"]
    p = src["probs"]
    pt = (dec.get("txt") or src)["probs"]
    cand_idx = list(range(1, len(opts) - 1))
    best = max(cand_idx, key=lambda i: p[i])
    cand = it["candidates"][best - 1]
    p_read, p_best, p_none = p[0], p[best], p[-1]
    top = max(range(len(opts)), key=lambda i: p[i])
    top_t = max(range(len(opts)), key=lambda i: pt[i])
    moved = ("image changed the top choice vs text-only" if top != top_t else "same top choice as text-only") if dec.get("txt") and dec.get("img") else ""
    vis = (f"with half-page image: P(OCR '{opts[0]}')={p_read:.2f}, P('{cand['name']}')={p_best:.2f}, P(none)={p_none:.2f}"
           + (f"; text-only: {pt[0]:.2f} / {pt[best]:.2f} / {pt[-1]:.2f} (delta OCR {p_read - pt[0]:+.2f}); {moved}"
              if dec.get("txt") and dec.get("img") else "")) if dec.get("img") else \
        f"image not scored; text-only: P(OCR)={p_read:.2f}, P('{cand['name']}')={p_best:.2f}, P(none)={p_none:.2f}"
    alts = "; ".join(f"{c['name']} (p={p[i + 1]:.2f}; {', '.join(c['confusions'])}; RTB {c['count']}"
                     f"{', Styria ' + str(c['styria_count']) if c['styria_count'] else ''})"
                     for i, c in enumerate(it["candidates"]) if i + 1 != best)
    cand_reason = (f"{', '.join(cand['confusions'])} (confusion cost {cand['cost']:.2f}); "
                   f"RTB 1942: {cand['count']} entries" + (f", {cand['styria_count']} in Styria" if cand['styria_count'] else "")
                   + (", same Kölner Phonetik code" if cand["koeln_match"] else "") + f"; {attest}")
    freq_ok = cand["count"] >= rc        # never "correct" towards a rarer RTB name than the reading itself
    if p_best - p_read >= MARGIN and p_best >= MIN_P and freq_ok:
        return {"status": "suggested", "suggestion": cand["name"], "reason": cand_reason, "visual": vis,
                "confidence": round(p_best, 3), "alts": alts, "cand": cand}
    if top == 0:
        return {"status": "kept", "suggestion": "", "visual": vis, "confidence": round(p_read, 3), "alts": alts,
                "reason": f"decider prefers the OCR reading as written; {attest}; best alternative "
                          f"{cand['name']} ({', '.join(cand['confusions'])})"}
    why = ("'none of these' scored highest" if top == len(opts) - 1 else
           f"{cand['name']} does not beat the OCR reading by {MARGIN:.2f}" if p_best - p_read < MARGIN else
           f"{cand['name']} below p={MIN_P}" if p_best < MIN_P else
           f"{cand['name']} is not more frequent in RTB than the OCR reading")
    return {"status": "no_suggestion", "suggestion": "", "visual": vis, "confidence": round(max(p), 3), "alts":
            f"{cand['name']} (p={p_best:.2f}; {', '.join(cand['confusions'])}; RTB {cand['count']}); " + alts,
            "reason": f"insufficient evidence to suggest a correction: {why}; {attest}"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


decs_g: dict = {}


def qa_report(bk: dict, items: list[dict], outs: dict) -> tuple[list[dict], dict]:
    import openpyxl
    db = sqlite3.connect(f"file:{ROOT / 'work' / 'state.sqlite'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    st = defaultdict(list)
    for r in db.execute("SELECT * FROM halves"):
        st[r["sig"]].append(r)
    per = []
    for sig, info in bk.items():
        hdir = ROOT / "halves" / sig
        split = list(csv.DictReader(open(hdir / "split_manifest.csv", encoding="utf-8"))) if (hdir / "split_manifest.csv").exists() else []
        raw_dir = C.Paths(ROOT).raw_book(sig)
        man = list(csv.DictReader(open(raw_dir / "manifest.csv", encoding="utf-8"))) if (raw_dir / "manifest.csv").exists() else []
        raw_missing = [r["label"] for r in man if r.get("status") not in ("ok", "exists") or not (raw_dir / f"{r['label']}.jpg").exists()]
        expected = {f"{r['label']}_{r['side']}" for r in split}
        xdir = ROOT / "out" / "xlsx" / sig
        present, unreadable, empty = set(), [], []
        for p in sorted(xdir.glob("*.xlsx")):
            present.add(p.stem)
            try:
                wb = openpyxl.load_workbook(p, read_only=True)
                ws = wb.worksheets[0]
                if (ws.max_row or 0) <= 2:
                    empty.append(p.stem)
                wb.close()
            except Exception as e:
                unreadable.append(f"{p.stem}: {e}")
        rows = st.get(sig, [])
        status = Counter(r["status"] for r in rows)
        flagged = [f"{r['label']}_{r['side']}: {r['flags_final']}" for r in rows if r["flags_final"] and json.loads(r["flags_final"])]
        bi = [it for it in items if it["sig"] == sig]
        o = Counter(outs[it["id"]]["status"] for it in bi)
        dup_ids = [k for k, v in Counter(it["id"] for it in bi).items() if v > 1]
        per.append({
            "book": sig, "title": info.title, "raw_images_in_manifest": len(man), "raw_missing_at_source": raw_missing,
            "halves_expected": len(expected), "halves_in_state": len(rows), "state_status": dict(status),
            "xlsx_present": len(present), "xlsx_missing": sorted(expected - present), "xlsx_extra": sorted(present - expected),
            "xlsx_unreadable": unreadable, "xlsx_header_only_or_empty": len(empty),
            "flagged_halves_after_retry": len(flagged), "flagged_list": flagged,
            "surname_readings": len(bi), "outcomes": dict(o),
            "failed_records": sum(1 for it in bi if outs[it["id"]].get("failed")),
            "ambiguous_records": sum(1 for it in bi if outs[it["id"]]["status"] == "no_suggestion" and it["candidates"]),
            "duplicate_record_ids": dup_ids,
            "scored_with_image": sum(1 for it in bi if (decs_g.get(it["id"]) or {}).get("img")),
        })
    tot = {k: sum(p[k] for p in per if isinstance(p[k], int)) for k in
           ("raw_images_in_manifest", "halves_expected", "halves_in_state", "xlsx_present", "xlsx_header_only_or_empty",
            "flagged_halves_after_retry", "surname_readings", "failed_records", "ambiguous_records",
            "scored_with_image")}
    return per, tot


def cmd_report(a):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from rtb_corpus import RTBCorpus
    rtb = RTBCorpus()
    bk = books()
    items = [json.loads(l) for l in open(WORK / "items.jsonl", encoding="utf-8")]
    decs = {}
    if (WORK / "decisions.jsonl").exists():
        for l in open(WORK / "decisions.jsonl", encoding="utf-8"):
            d = json.loads(l)
            decs[d["id"]] = d
    outs = {it["id"]: outcome(it, decs.get(it["id"])) for it in items}
    decs_g.update(decs)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "books").mkdir(exist_ok=True)
    prov_cache = {}

    def ref(name):
        if name not in prov_cache:
            recs = rtb.provenance(name, 2)
            prov_cache[name] = " || ".join(rtb.cite(r) for r in recs)
        return prov_cache[name]

    all_rows = []
    for sig in C.ALL_BOOKS:
        rows = []
        for it in (x for x in items if x["sig"] == sig):
            o = outs[it["id"]]
            ref_name = o["suggestion"] or (it["reading"] if it["reading_count"] else "")
            rows.append({
                "Parish": PARISH, "Book ID": sig, "Year": it["year"], "Page": f"{it['label']} {it['side']}",
                "Original OCR name": it["cell"], "OCR surname": it["reading"], "Suggested surname": o["suggestion"],
                "Alternative suggestions": o["alts"], "RTB reference": ref(ref_name) if ref_name else "",
                "Reason": o["reason"], "Visual evidence": o["visual"],
                "Decision confidence": "" if o["confidence"] is None else o["confidence"],
                "Review status": "Pending", "Outcome": o["status"],
                "Entry no.": it.get("entry_no") if it.get("entry_no") is not None else "",
                "Half": it["key"], "Row": it["row"] + 1,
                "Column": it["header"], "Item ID": it["id"]})
        p = OUT / "books" / f"pernegg_{sig}_surnames.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        all_rows.extend(rows)

    counts = Counter(r["Outcome"] for r in all_rows)
    per_book_counts = {sig: dict(Counter(r["Outcome"] for r in all_rows if r["Book ID"] == sig)) for sig in C.ALL_BOOKS}
    qa, qa_tot = qa_report(bk, items, outs)

    wb = Workbook()
    wb.remove(wb.active)
    hf, hfont = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid"), Font(bold=True, color="FFFFFF")

    def sheet(title, header, rows):
        ws = wb.create_sheet(title[:31])
        ws.append(header)
        for c in ws[1]:
            c.fill, c.font = hf, hfont
        for r in rows:
            ws.append([r.get(h, "") if isinstance(r, dict) else r[i] for i, h in enumerate(header)])
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for col in "ABCDEFGHIJKLMNOPQR":
            ws.column_dimensions[col].width = 18
    sheet("all readings", CSV_COLUMNS, all_rows)
    for st in ("suggested", "no_suggestion", "kept"):
        sheet(st, CSV_COLUMNS, [r for r in all_rows if r["Outcome"] == st])
    sheet("outcome summary", ["book", "title", "readings", "suggested", "no_suggestion", "kept"],
          [[sig, bk[sig].title, sum(per_book_counts[sig].values()), per_book_counts[sig].get("suggested", 0),
            per_book_counts[sig].get("no_suggestion", 0), per_book_counts[sig].get("kept", 0)] for sig in C.ALL_BOOKS]
          + [["ALL", "", len(all_rows), counts["suggested"], counts["no_suggestion"], counts["kept"]]])
    qa_cols = ["book", "title", "raw_images_in_manifest", "halves_expected", "halves_in_state", "xlsx_present",
               "xlsx_header_only_or_empty", "flagged_halves_after_retry", "surname_readings", "failed_records",
               "ambiguous_records", "scored_with_image"]
    sheet("QA completeness", qa_cols + ["raw_missing_at_source", "xlsx_missing", "xlsx_unreadable", "duplicate_record_ids"],
          [{**q, "raw_missing_at_source": ", ".join(q["raw_missing_at_source"]), "xlsx_missing": ", ".join(q["xlsx_missing"]),
            "xlsx_unreadable": "; ".join(q["xlsx_unreadable"]), "duplicate_record_ids": ", ".join(q["duplicate_record_ids"])}
           for q in qa])
    wb.save(OUT / "pernegg_surnames_v2_consolidated.xlsx")

    no_sugg_reasons = Counter()
    for r in all_rows:
        if r["Outcome"] == "no_suggestion":
            no_sugg_reasons[re.sub(r"'[^']*'|\d+(\.\d+)?|\b[A-ZÄÖÜ][a-zäöüß]+\b", "_", r["Reason"].split(";")[0])[:90]] += 1
    vis_moved = sum(1 for r in all_rows if "image changed the decision" in r["Visual evidence"])
    vis_scored = sum(1 for r in all_rows if r["Visual evidence"].startswith("with image"))
    summary = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "readings": len(all_rows), "outcomes": dict(counts),
               "outcome_share": {k: round(v / max(1, len(all_rows)), 4) for k, v in counts.items()},
               "per_book": per_book_counts, "scored_with_image": vis_scored, "image_changed_decision": vis_moved,
               "no_suggestion_reasons": dict(no_sugg_reasons.most_common(12)),
               "rule": {"margin": MARGIN, "min_p": MIN_P, "k_candidates": K_CAND,
                        "freq_rule": "candidate RTB count >= max(3, OCR reading count)"},
               "rtb_corpus": {k: rtb.meta.get(k) for k in ("version", "built")}, "qa_totals": qa_tot}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    (OUT / "qa_report.json").write_text(json.dumps({"totals": qa_tot, "books": qa}, ensure_ascii=False, indent=1))
    with open(OUT / "qa_report.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=qa_cols + ["raw_missing_at_source", "xlsx_missing", "flagged_list"], extrasaction="ignore")
        w.writeheader()
        for q in qa:
            w.writerow({**q, "raw_missing_at_source": "; ".join(q["raw_missing_at_source"]),
                        "xlsx_missing": "; ".join(q["xlsx_missing"]), "flagged_list": "; ".join(q["flagged_list"])})
    for b in sorted(WORK.glob("decide_bench_*.json")):
        (OUT / b.name).write_text(b.read_text())
    files = [p for p in sorted(OUT.rglob("*")) if p.is_file() and p.name != "manifest.json"]
    manifest = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                "files": [{"path": str(p.relative_to(OUT)), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in files]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log.info("report: %d readings, outcomes %s -> %s", len(all_rows), dict(counts), OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ap.add_argument("--parish", default="pernegg", help="parish slug (pernegg or a Graz-Seckau slug)")
    p = sub.add_parser("prepare")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--limit-halves", type=int)
    d = sub.add_parser("decide")
    d.add_argument("--ports", type=int, nargs="+", default=[8020])
    d.add_argument("--per-replica", type=int, default=2)
    d.add_argument("--batch", type=int, default=8)
    d.add_argument("--limit", type=int)
    d.add_argument("--scale", default="full", choices=list(SCALES))
    d.add_argument("--no-text", action="store_true", help="skip the text-only comparison score")
    sub.add_parser("report")
    pl = sub.add_parser("pilot")
    pl.add_argument("--n", type=int, default=50)
    pl.add_argument("--seed", type=int, default=11)
    pl.add_argument("--port", type=int, default=8020)
    pl.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    configure(a.parish)
    WORK.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(WORK / "surnames_v2.log")])
    logging.getLogger("httpx").setLevel(logging.WARNING)
    {"prepare": cmd_prepare, "decide": cmd_decide, "report": cmd_report, "pilot": cmd_pilot}[a.cmd](a)


if __name__ == "__main__":
    main()

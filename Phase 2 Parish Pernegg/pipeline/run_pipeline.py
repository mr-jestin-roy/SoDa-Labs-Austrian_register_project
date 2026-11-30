#!/usr/bin/env python3
"""Pernegg OCR + decision pipeline orchestrator (Chandra OCR 2 + Decider Flash, one GPU VM).

Per half page:  split (on disk) -> OCR (Chandra, --concurrency in flight, one retry for bad output)
                -> parse (CPU pool) -> decide (page type, filler per row, RTB surname pick)
                -> write xlsx.   Each step sets a status marker in work/state.sqlite, so a restart
                resumes at the first unfinished step of every half. Parse/decide/write run as soon as
                each half's OCR finishes (streamed).

    python run_pipeline.py --only-index --limit 10          # pilot
    python run_pipeline.py --only-index                     # index books
    python run_pipeline.py --dry-run                        # inventory + checks, no requests
    python run_pipeline.py --report-only                    # rebuild review workbook + summary
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C  # noqa: E402
from detectors import detect  # noqa: E402
from state import State  # noqa: E402

log = logging.getLogger("pipeline")
SIDE_ORDER = {"L": 0, "R": 1, "F": 2}


# ── CPU-pool functions (module level so they pickle) ──────────────────────────
_LEX = None


def _init_worker(lexicon_dir: str | None, parish: str = "Pernegg"):
    global _LEX
    if lexicon_dir:
        from rtb import get_lexicon
        _LEX = get_lexicon(Path(lexicon_dir), parish)


def cpu_prepare(html_path: str, book: dict, out_json: str) -> dict:
    from postprocess import prepare_half
    from xlsx_writer import write_json
    html = Path(html_path).read_text(encoding="utf-8")
    prep = prepare_half(html, C.BookInfo(**book), _LEX)
    write_json(Path(out_json), prep)
    return prep


def cpu_write(xlsx_path: str, meta: dict, prep: dict, decided: dict) -> None:
    from xlsx_writer import write_half
    write_half(Path(xlsx_path), meta, prep, decided)


# ── discovery ─────────────────────────────────────────────────────────────────
def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def book_info(paths: C.Paths, sig: str, catalog: dict | None = None) -> tuple[C.BookInfo, list[dict]]:
    """Book metadata: from books_1900_1938.csv (parish mode), else the Matricula URL in the raw
    manifest, else the built-in Pernegg table."""
    man = read_csv(paths.raw_book(sig) / "manifest.csv")
    if catalog and sig in catalog:
        return catalog[sig], man
    info = None
    for r in man:
        info = C.book_info_from_url(sig, r.get("url", ""))
        if info:
            break
    return info or C.BOOK_FALLBACK[sig], man


def split_rows_exist(hdir: Path) -> bool:
    return (hdir / "split_manifest.csv").exists() or any(hdir.glob("*_?.jpg"))


def discover(paths: C.Paths, books: list[str], state: State, skip_single: bool,
             catalog: dict | None = None, split: bool = False, split_workers: int = 8) -> dict:
    """Register every expected half; returns {sig: BookInfo}. Missing images/halves are logged.
    With split=True, books whose raw images are on disk but not (fully) split are split first."""
    infos = {}
    for bi, sig in enumerate(books):
        info, man = book_info(paths, sig, catalog)
        infos[sig] = info
        hdir = paths.halves / sig
        if split:
            from split_book import needs_split, split_book
            if needs_split(paths.raw_book(sig), hdir):
                t = time.time()
                r = split_book(paths.raw_book(sig), hdir, split_workers)
                log.info("[%s] split %d images -> %d spreads + %d single pages in %.0fs%s", sig, r["images"],
                         r["spreads"], r["single"], time.time() - t,
                         f"; unreadable: {r['errors']}" if r["errors"] else "")
        elif catalog is not None:
            from split_book import needs_split
            if needs_split(paths.raw_book(sig), hdir):
                log.info("[%s] raw images on disk but not split yet (a real run splits them first)", sig)
        split = read_csv(hdir / "split_manifest.csv")
        by_label: dict[str, list[dict]] = {}
        for r in split:
            by_label.setdefault(r["label"], []).append(r)
        labels = [(int(r.get("index") or i), r["label"], r.get("status", "ok")) for i, r in enumerate(man, 1)]
        if not labels:   # no raw manifest: fall back to the split manifest / files on disk
            seen = sorted({r["label"] for r in split} | {p.stem.rsplit("_", 1)[0] for p in hdir.glob("*_?.jpg")})
            labels = [(i, lab, "ok") for i, lab in enumerate(seen, 1)]
        n_missing = 0
        unsplit = not split_rows_exist(hdir)
        for idx, label, st in labels:
            sides = by_label.get(label)
            if not sides:
                found = [p for p in (hdir / f"{label}_{s}.jpg" for s in "LRF") if p.exists()]
                sides = [{"side": p.stem.rsplit("_", 1)[1], "file": p.name} for p in found]
            if not sides:
                state.register(sig, label, "-", bi * 100000 + idx * 3, "", "missing")
                n_missing += 1
                if not unsplit:
                    log.warning("[%s] %s: no half on disk (raw status %s) - skipped", sig, label, st)
                continue
            for s in sides:
                side = s["side"]
                img = hdir / (s.get("file") or f"{label}_{side}.jpg")
                status = "split" if img.exists() else "missing"
                if side == "F" and skip_single:
                    status = "skipped"
                if status == "missing":
                    n_missing += 1
                    log.warning("[%s] %s_%s: file missing - skipped", sig, label, side)
                state.register(sig, label, side, bi * 100000 + idx * 3 + SIDE_ORDER.get(side, 2), str(img), status)
        log.info("[%s] %s: %d images in manifest, %d halves listed, %d missing", sig, info.title,
                 len(labels), sum(len(v) for v in by_label.values()), n_missing)
    return infos


# ── the run ───────────────────────────────────────────────────────────────────
class Runner:
    def __init__(self, args, paths: C.Paths, state: State, infos: dict):
        self.a, self.paths, self.state, self.infos = args, paths, state, infos
        self.events: deque = deque()            # (t, halves, tokens) for the per-minute log
        self.done_ocr = self.done_post = 0
        self.post_pending = 0
        self.tokens_total = 0
        self.t0 = time.time()

    def key(self, row) -> str:
        return f"{row['label']}_{row['side']}"

    def p(self, kind: str, row, ext: str) -> Path:
        base = {"html": self.paths.html, "xlsx": self.paths.xlsx}.get(kind) or self.paths.stage_dir(kind)
        return base / row["sig"] / f"{self.key(row)}{ext}"

    async def run(self, todo: list):
        from chandra_client import ChandraClient
        from decider_client import DeciderClient
        prompt, src = C.chandra_prompt(self.a.prompt)
        log.info("Chandra prompt: %s (%d chars); concurrency %d; decider %s", src, len(prompt),
                 self.a.concurrency, self.a.decider_url)
        log.info("mode %s | max_tokens %d | first-pass repetition_penalty %s | retry repetition_penalty %s",
                 "OCR+parse only (phase 1)" if self.a.ocr_only else ("decide+write only" if self.a.decide_only else "full"),
                 self.a.max_tokens, self.a.first_pass_repetition_penalty, self.a.retry_repetition_penalty)
        self.chandra = ChandraClient(self.a.chandra_url, self.a.model, prompt, concurrency=self.a.concurrency,
                                     max_tokens=self.a.max_tokens, first_penalty=self.a.first_pass_repetition_penalty,
                                     retry_penalty=self.a.retry_repetition_penalty)
        self.decider = DeciderClient(self.a.decider_url, concurrency=self.a.decider_concurrency)
        await self.wait_servers()
        lexdir = str(C.lexicon_dir(self.a.lexicon_dir)) if not self.a.no_rtb else None
        parish = next(iter(self.infos.values())).parish if self.infos else "Pernegg"
        self.pool = ProcessPoolExecutor(self.a.cpu_workers, initializer=_init_worker, initargs=(lexdir, parish))
        self.loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        post_tasks = []
        for row in todo:
            if row["status"] in ("split", "ocr_error"):
                q.put_nowait(row)
            else:
                post_tasks.append(asyncio.create_task(self.post(row)))
        ticker = asyncio.create_task(self.ticker())
        workers = [asyncio.create_task(self.ocr_worker(q, post_tasks)) for _ in range(self.a.concurrency)]
        await asyncio.gather(*workers)
        while post_tasks:
            batch, post_tasks[:] = list(post_tasks), []
            await asyncio.gather(*batch)
        ticker.cancel()
        self.tick(final=True)
        self.pool.shutdown()
        await self.chandra.aclose()
        await self.decider.aclose()

    async def wait_servers(self):
        deadline = time.time() + self.a.wait_servers
        while True:
            try:
                if not self.a.decide_only:
                    await self.chandra.health()
                if not self.a.ocr_only:
                    await self.decider.health()
                return
            except Exception as e:
                if time.time() >= deadline:
                    raise SystemExit(f"servers not answering ({e}); use --wait-servers N to wait")
                log.info("waiting for servers: %s", e)
                await asyncio.sleep(15)

    # OCR ---------------------------------------------------------------------
    async def ocr_worker(self, q: asyncio.Queue, post_tasks: list):
        while True:
            try:
                row = q.get_nowait()
            except asyncio.QueueEmpty:
                return
            ok = await self.ocr_one(row)
            if ok:
                post_tasks.append(asyncio.create_task(self.post(self.state.get(row["sig"], row["label"], row["side"]))))

    async def ocr_one(self, row) -> bool:
        sig, label, side = row["sig"], row["label"], row["side"]
        img = Path(row["image"])
        if not img.exists():
            log.warning("%s/%s: image vanished - skipped", sig, img.name)
            self.state.update(sig, label, side, status="missing")
            return False
        t0 = time.time()
        try:
            r1 = await self.chandra.ocr(img)
            f1, d1 = detect(r1["content"], r1["finish_reason"])
            final, ff, dfin, retried, mode = r1, f1, d1, 0, None
            tokens = r1["completion_tokens"]
            if f1:
                r2 = await self.chandra.ocr(img, retry=True)
                tokens += r2["completion_tokens"]
                f2, d2 = detect(r2["content"], r2["finish_reason"])
                retried, mode = 1, r2["mode"]
                if (len(f2), -d2["body_rows"]) <= (len(f1), -d1["body_rows"]):
                    final, ff, dfin = r2, f2, d2
                hp = self.p("html", row, ".pass1.html")
                hp.parent.mkdir(parents=True, exist_ok=True)
                hp.write_text(r1["content"], encoding="utf-8")
        except Exception as e:
            log.error("%s %s_%s: OCR failed: %s", sig, label, side, e)
            self.state.update(sig, label, side, status="ocr_error", error=str(e)[:500])
            return False
        hp = self.p("html", row, ".html")
        hp.parent.mkdir(parents=True, exist_ok=True)
        tmp = hp.with_name(hp.name + ".tmp")       # atomic: a kill mid-write never leaves a partial .html
        tmp.write_text(final["content"], encoding="utf-8")
        tmp.replace(hp)
        from xlsx_writer import write_json
        write_json(self.p("ocr", row, ".json"), {
            "flags_first": f1, "details_first": d1, "flags_final": ff, "details_final": dfin,
            "retried": retried, "retry_mode": mode, "chosen": final["mode"],
            "finish_reason": final["finish_reason"], "completion_tokens": tokens,
            "prompt_tokens": final["prompt_tokens"], "seconds": round(time.time() - t0, 2)})
        self.state.update(sig, label, side, status="ocr_done", flags_first=f1, flags_final=ff, retried=retried,
                          retry_mode=mode, finish_reason=final["finish_reason"], completion_tokens=tokens,
                          ocr_s=round(time.time() - t0, 2), ocr_start=t0, ocr_end=time.time(), error=None)
        self.done_ocr += 1
        self.tokens_total += tokens
        self.events.append((time.time(), 1, tokens))
        if ff:
            log.info("%s %s_%s: flags %s -> %s%s", sig, label, side, f1, ff, " (retried)" if retried else "")
        return True

    # parse -> decide -> write -------------------------------------------------
    async def post(self, row):
        sig, label, side = row["sig"], row["label"], row["side"]
        info = self.infos[sig]
        self.post_pending += 1
        try:
            prep_path = self.p("parsed", row, ".json")
            if row["status"] in ("ocr_done",) or not prep_path.exists():
                prep = await self.loop.run_in_executor(self.pool, cpu_prepare, str(self.p("html", row, ".html")),
                                                       asdict(info), str(prep_path))
                self.state.update(sig, label, side, status="parsed", n_rows=len(prep["rows"]))
            else:
                prep = json.loads(prep_path.read_text(encoding="utf-8"))
            if self.a.ocr_only:          # phase 1 stops at 'parsed'; phase 2 picks it up from here
                self.done_post += 1
                return
            dec_path = self.p("decided", row, ".json")
            cur = self.state.get(sig, label, side)["status"]
            if cur in ("parsed", "decide_error") or not dec_path.exists():
                from postprocess import assemble, build_items
                items = build_items(prep, info)
                if self.a.no_rtb:
                    items = [it for it in items if it["kind"] != "rtb"]
                try:
                    results = await self.decider.decide(items)
                except Exception as e:
                    log.error("%s %s_%s: decider failed: %s", sig, label, side, e)
                    self.state.update(sig, label, side, status="decide_error", error=str(e)[:500])
                    return
                decided = assemble(prep, items, results)
                decided["n_items"] = len(items)
                decided["n_unanswered"] = sum(r is None for r in results)
                from xlsx_writer import write_json
                write_json(dec_path, decided)
                pt = decided["page_type"]
                self.state.update(sig, label, side, status="decided", page_type=pt["choice"],
                                  page_type_p=pt["prob"], n_review=sum(bool(r["review"]) for r in decided["rows"]))
            else:
                decided = json.loads(dec_path.read_text(encoding="utf-8"))
            st = self.state.get(sig, label, side)
            meta = {"book": info.title, "label": label, "side": side, "issues": half_issues(st, info)}
            await self.loop.run_in_executor(self.pool, cpu_write, str(self.p("xlsx", row, ".xlsx")), meta, prep, decided)
            self.state.update(sig, label, side, status="written")
            self.done_post += 1
        except Exception as e:
            log.exception("%s %s_%s: post-processing failed: %s", sig, label, side, e)
            self.state.update(sig, label, side, error=f"post: {e}"[:500])
        finally:
            self.post_pending -= 1

    # throughput log -------------------------------------------------------------
    async def ticker(self):
        while True:
            await asyncio.sleep(60)
            self.tick()

    def tick(self, final: bool = False):
        now = time.time()
        while self.events and self.events[0][0] < now - 60:
            self.events.popleft()
        h = sum(e[1] for e in self.events)
        tok = sum(e[2] for e in self.events)
        el = max(1e-9, now - self.t0)
        log.info("%s %d halves/min (%.0f pages/h), %.0f tok/s | OCR in flight %d, decider in flight %d, "
                 "post queue %d | total OCR %d, written %d, avg %.1f halves/min, %.0f tok/s",
                 "FINAL" if final else "throughput:", h, h * 60 / 2, tok / 60, self.chandra.in_flight,
                 self.decider.in_flight, self.post_pending, self.done_ocr, self.done_post,
                 self.done_ocr / el * 60, self.tokens_total / el)


def _flags(v) -> list:
    return json.loads(v) if v else []


def half_issues(st, info: C.BookInfo) -> list[str]:
    out = list(_flags(st["flags_final"]))
    if st["retried"]:
        out.append("retried")
    if st["page_type"] and st["page_type"] != info.expected_type:
        out.append(f"type {st['page_type']} (book: {info.expected_type})")
    return out


# ── review workbook + summary ─────────────────────────────────────────────────
def report(paths: C.Paths, state: State, books: list[str], infos: dict, wall_s: float | None = None):
    from xlsx_writer import write_json, write_review
    rows = state.rows(books)
    issues, filler, rtb, dates, missing = [], [], [], [], []
    per_book = {}
    for st in rows:
        sig, info = st["sig"], infos[st["sig"]]
        b = per_book.setdefault(sig, {"book": info.title, "images": set(), "halves": 0, "halves_done": 0,
                                      "rows": 0, "flagged_first_pass": 0, "flagged_after_retry": 0,
                                      "rows_to_review": 0, "missing": 0, "t0": None, "t1": None, "tokens": 0})
        if st["status"] in ("missing", "skipped"):
            b["missing"] += st["status"] == "missing"
            missing.append([sig, st["label"], st["side"], st["status"], st["image"]])
            continue
        b["images"].add(st["label"])
        b["halves"] += 1
        key = f"{st['label']}_{st['side']}"
        if st["status"] == "written":
            b["halves_done"] += 1
        if st["ocr_start"]:
            b["t0"] = min(filter(None, [b["t0"], st["ocr_start"]]))
            b["t1"] = max(filter(None, [b["t1"], st["ocr_end"]]))
            b["tokens"] += st["completion_tokens"] or 0
        f1, ff = _flags(st["flags_first"]), _flags(st["flags_final"])
        b["flagged_first_pass"] += bool(f1)
        b["flagged_after_retry"] += bool(ff)
        hi = half_issues(st, info)
        if hi or st["status"] in ("ocr_error", "decide_error"):
            issues.append([sig, st["label"], st["side"], ", ".join(f1), ", ".join(ff), st["retried"] or 0,
                           st["page_type"], st["page_type_p"], info.expected_type, st["status"], st["error"] or "",
                           str(paths.html / sig / f"{key}.html")])
        dp = paths.stage_dir("decided") / sig / f"{key}.json"
        if not dp.exists():
            continue
        dec = json.loads(dp.read_text(encoding="utf-8"))
        prep_p = paths.stage_dir("parsed") / sig / f"{key}.json"
        header = json.loads(prep_p.read_text(encoding="utf-8"))["header"] if prep_p.exists() else []
        b["rows"] += len(dec["rows"])
        for i, r in enumerate(dec["rows"], 1):
            b["rows_to_review"] += bool(r["review"])
            text = " | ".join(c.replace("\n", " ") for c in r["cells"] if c)
            if r["p_filler"] is not None and r["p_filler"] > C.FILLER_THRESHOLD:
                filler.append([sig, st["label"], st["side"], i, r["p_filler"], r.get("p_filler_source", ""), text[:2000]])
            for d in r["dates"]:
                dates.append([sig, st["label"], st["side"], i, d["year"], d["kind"], f"{info.start}-{info.end}",
                              d.get("header", ""), r["cells"][d["col"]] if d["col"] < len(r["cells"]) else ""])
            for x in r["rtb"]:
                if x["changed"] or x["abstain"]:
                    rtb.append([sig, st["label"], st["side"], i, x["header"], x["reading"], x["choice"], x["prob"],
                                "yes" if x["abstain"] else "no", " / ".join(x["options"]),
                                r["cells"][x["col"]] if x["col"] < len(r["cells"]) else ""])
    summary_rows = []
    for sig in books:
        if sig not in per_book:
            continue
        b = per_book[sig]
        wall = (b["t1"] - b["t0"]) if b["t0"] and b["t1"] else 0
        b["images"] = len(b["images"])
        b["ocr_wall_h"] = round(wall / 3600, 3)
        b["pages_per_h"] = round(b["halves_done"] / 2 / (wall / 3600), 1) if wall else None
        for k in ("t0", "t1"):
            b.pop(k)
        summary_rows.append({"signature": sig, **b})
    hdr = ["signature", "book", "images", "halves", "halves_done", "rows", "flagged_first_pass",
           "flagged_after_retry", "rows_to_review", "missing", "ocr_wall_h", "pages_per_h", "tokens"]
    tabs = {
        "half-page issues": (["book", "label", "side", "flags first pass", "flags final", "retried", "page type",
                              "p", "expected type", "status", "error", "html"], issues),
        "filler rows p>0.5": (["book", "label", "side", "row", "p_filler", "source", "row text"], filler),
        "RTB name suggestions": (["book", "label", "side", "row", "column", "OCR reading", "decider pick", "prob",
                                  "abstain", "options offered", "cell"], rtb),
        "date-range violations": (["book", "label", "side", "row", "year", "kind", "book range", "column", "cell"], dates),
        "missing or skipped": (["book", "label", "side", "status", "image"], missing),
        "per-book summary": (hdr, [[r.get(h) for h in hdr] for r in summary_rows]),
    }
    write_review(paths.review / "review_list_consolidated.xlsx", tabs)
    tot = {k: sum((r.get(k) or 0) for r in summary_rows) for k in hdr[2:11] if k != "ocr_wall_h"}
    summary = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "books": summary_rows, "totals": tot,
               "review_counts": {k: len(v[1]) for k, v in tabs.items()}}
    if wall_s is not None:
        summary["run_wall_s"] = round(wall_s, 1)
    write_json(paths.out / "run_summary.json", summary)
    with open(paths.out / "run_summary_per_book.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=hdr, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary_rows)
    log.info("review workbook: %s | summary: %s", paths.review / "review_list_consolidated.xlsx",
             paths.out / "run_summary.json")
    for r in summary_rows:
        log.info("  %-34s halves %4d done %4d rows %5d flagged %3d -> %3d review rows %4d pages/h %s",
                 r["book"], r["halves"], r["halves_done"], r["rows"], r["flagged_first_pass"],
                 r["flagged_after_retry"], r["rows_to_review"], r["pages_per_h"])
    return summary


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help=f"default {C.DEFAULT_ROOT} (Pernegg) or "
                                   f"{C.MATRICULA_ROOT}/{C.DIOCESE}/<slug> with --parish")
    ap.add_argument("--parish", help="Graz-Seckau parish slug (books from books_1900_1938.csv, raw images from "
                                     f"{C.MATRICULA_ROOT}/{C.DIOCESE}/raw/<slug>/<archival_id>/)")
    ap.add_argument("--books-csv", help="path to books_1900_1938.csv")
    ap.add_argument("--no-split", action="store_true", help="parish mode: do not split unsplit books")
    ap.add_argument("--split-workers", type=int, default=16)
    ap.add_argument("--books", nargs="+", help="signatures, run in the given order")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--only-index", action="store_true")
    g.add_argument("--skip-index", action="store_true")
    ap.add_argument("--limit", type=int, help="process at most N unfinished halves (pilot)")
    ap.add_argument("--labels", nargs="+", help="only halves whose page label is one of these (testing)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--concurrency", type=int, default=C.OCR_CONCURRENCY, help="Chandra requests in flight")
    ap.add_argument("--cpu-workers", type=int, default=C.CPU_WORKERS)
    ap.add_argument("--decider-concurrency", type=int, default=C.DECIDER_CONCURRENCY)
    ap.add_argument("--chandra-url", default=C.CHANDRA_URL)
    ap.add_argument("--model", default=C.CHANDRA_MODEL)
    ap.add_argument("--decider-url", default=C.DECIDER_URL)
    ap.add_argument("--prompt", default="ocr_layout", help="ocr_layout | ocr | phase1 | path to a prompt file")
    ap.add_argument("--lexicon-dir")
    ap.add_argument("--no-rtb", action="store_true", help="skip the RTB surname step")
    ap.add_argument("--skip-single", action="store_true", help="do not OCR single pages (_F, covers)")
    ap.add_argument("--wait-servers", type=int, default=0, help="seconds to wait for the servers needed")
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--ocr-only", action="store_true",
                   help="phase 1: OCR (+retry) + parse only, no decider; halves stop at status 'parsed'")
    m.add_argument("--decide-only", action="store_true",
                   help="phase 2: only halves already OCR'd (ocr_done/parsed/decided/decide_error); no Chandra calls")
    ap.add_argument("--max-tokens", type=int, default=C.OCR_MAX_TOKENS)
    ap.add_argument("--first-pass-repetition-penalty", type=float, default=None,
                    help="repetition_penalty on the first OCR pass (default 1.05 with --ocr-only, else none)")
    ap.add_argument("--retry-repetition-penalty", type=float, default=None,
                    help="repetition_penalty on the retry (default 1.08 if a first-pass penalty is set, else 1.05)")
    a = ap.parse_args()

    if a.first_pass_repetition_penalty is None and a.ocr_only:
        a.first_pass_repetition_penalty = 1.05
    if a.retry_repetition_penalty is None:
        a.retry_repetition_penalty = 1.08 if a.first_pass_repetition_penalty else C.RETRY_REPETITION_PENALTY
    if a.concurrency < 1 or a.concurrency > 64:
        ap.error("--concurrency must be 1..64")
    if a.parish:
        paths = C.Paths.for_parish(a.parish, Path(a.root) if a.root else None)
        catalog = C.load_parish_books(C.books_csv(a.books_csv), a.parish)
        if not catalog:
            ap.error(f"parish {a.parish!r} has no books in {C.books_csv(a.books_csv)}")
        pool = [s for s, b in catalog.items()
                if not (a.only_index and not b.is_index) and not (a.skip_index and b.is_index)]
        books = a.books or pool
    else:
        paths = C.Paths(Path(a.root or C.DEFAULT_ROOT))
        catalog = dict(C.BOOK_FALLBACK)
        books = a.books or (C.INDEX_BOOKS if a.only_index else C.NON_INDEX_BOOKS if a.skip_index else C.ALL_BOOKS)
    unknown = [b for b in books if b not in catalog]
    if unknown:
        ap.error(f"unknown book(s): {unknown}")

    handlers = [logging.StreamHandler(sys.stdout)]
    if not a.dry_run:
        paths.work.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(paths.work / "pipeline.log"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S", handlers=handlers)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    state = State(Path(":memory:") if a.dry_run else paths.db)
    if a.dry_run and paths.db.exists():   # dry run: work on an in-memory copy of the real markers
        import sqlite3
        src = sqlite3.connect(f"file:{paths.db}?mode=ro", uri=True)
        src.backup(state.db)
        src.close()
    infos = discover(paths, books, state, a.skip_single, catalog if a.parish else None,
                     split=bool(a.parish) and not a.no_split and not a.dry_run, split_workers=a.split_workers)
    if a.report_only:
        report(paths, state, books, infos)
        return
    all_rows = state.rows(books)
    todo = [r for r in all_rows if r["status"] not in ("written", "missing", "skipped")]
    if a.ocr_only:      # nothing to do for halves already parsed or further
        todo = [r for r in todo if r["status"] in ("split", "ocr_error", "ocr_done")]
    if a.decide_only:   # never OCR here
        todo = [r for r in todo if r["status"] in ("ocr_done", "parsed", "decided", "decide_error")]
    if a.labels:
        todo = [r for r in todo if r["label"] in a.labels]
    if a.limit:
        todo = todo[:a.limit]
    counts: dict[str, int] = {}
    for r in all_rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    log.info("books %s | halves by status %s | to process now: %d", books, counts, len(todo))

    if a.dry_run:
        prompt, src = C.chandra_prompt(a.prompt)
        log.info("dry run: prompt %s (%d chars), concurrency %d, max_tokens %d, temperature %s",
                 src, len(prompt), a.concurrency, C.OCR_MAX_TOKENS, C.OCR_TEMPERATURE)
        try:
            from rtb import RTBLexicon
            parish = next(iter(infos.values())).parish if infos else "Pernegg"
            lex = RTBLexicon(C.lexicon_dir(a.lexicon_dir), parish)
            log.info("dry run: lexicon %d surnames, %d Styrian, %d listed in %s", len(lex.surnames),
                     len(lex.region), len(lex.pernegg), parish)
        except Exception as e:
            log.error("dry run: lexicon not loadable: %s", e)
        for r in todo[:5]:
            log.info("dry run: next %s %s_%s (%s) %s", r["sig"], r["label"], r["side"], r["status"], r["image"])
        return

    run_id = state.start_run(vars(a))
    t0 = time.time()
    runner = Runner(a, paths, state, infos)
    try:
        asyncio.run(runner.run(todo))
    finally:
        state.end_run(run_id)
        report(paths, state, books, infos, wall_s=time.time() - t0)


if __name__ == "__main__":
    main()

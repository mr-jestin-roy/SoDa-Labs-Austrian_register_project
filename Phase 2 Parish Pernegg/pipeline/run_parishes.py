#!/usr/bin/env python3
"""OCR driver for several Graz-Seckau parishes: OCR follows the downloads.

Loop:
  1. read books_1900_1938.csv (the parishes' books) and download_status.csv (status=done -> on disk)
  2. pick the first parish in the given order that has downloaded books not yet OCR'd
     (a later parish is only worked on while every earlier one is waiting for downloads, so the GPU
     never idles while there is downloaded work)
  3. run  run_pipeline.py --parish <slug> --books <ready ids> --ocr-only ...  as a subprocess
     (it splits unsplit books first, then OCR + retry + parse; status markers make it resumable)
  4. nothing ready -> sleep --poll seconds and look again
Exits when every listed book is OCR'd, or can never be (download failed / not scheduled for download).

    python run_parishes.py --non-index-only roethelstein st-dionysen-oberaich breitenau frohnleiten bruck-an-der-mur
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402

log = logging.getLogger("driver")
TERMINAL_FAIL = {"failed", "error", "skipped", "missing"}


def book_progress(slug: str, sig: str) -> tuple[str, dict]:
    """('done' | 'todo' | 'unsplit', status counts) for one book from the parish state db."""
    paths = C.Paths.for_parish(slug)
    man = paths.halves / sig / "split_manifest.csv"
    if not man.exists() or not paths.db.exists():
        return "unsplit" if not man.exists() else "todo", {}
    db = sqlite3.connect(f"file:{paths.db}?mode=ro", uri=True, timeout=30)
    try:
        counts = dict(db.execute("SELECT status, count(*) FROM halves WHERE sig=? GROUP BY status", (sig,)).fetchall())
    except sqlite3.OperationalError:
        counts = {}
    finally:
        db.close()
    if not counts:
        return "todo", counts
    pending = counts.get("split", 0) + counts.get("ocr_done", 0)
    return ("todo" if pending else "done"), counts


def plan(parishes: list[str], non_index_only: bool, books_csv: Path, status_csv: Path | None,
         ocr_error_attempts: dict) -> tuple[list[tuple[str, list[str]]], dict]:
    """Return ([(slug, ready-not-done ids)] in parish order, summary)."""
    dl = C.read_download_status(status_csv)
    ready, summary = [], {"done": 0, "ready": 0, "waiting": 0, "unavailable": 0, "total": 0}
    for slug in parishes:
        books = C.load_parish_books(books_csv, slug)
        todo = []
        for sig, b in books.items():
            if non_index_only and b.is_index:
                continue
            summary["total"] += 1
            st = (dl.get((slug, sig)) or {}).get("status", "")
            if st != "done":
                if st in TERMINAL_FAIL or not st:
                    summary["unavailable"] += 1   # failed, or not in the download plan at all
                else:
                    summary["waiting"] += 1       # queued / downloading
                continue
            prog, counts = book_progress(slug, sig)
            if prog == "done":
                # ocr_error halves are retried by run_pipeline; give up on them after 2 extra attempts
                if counts.get("ocr_error") and ocr_error_attempts.get((slug, sig), 0) < 2:
                    todo.append(sig)
                    summary["ready"] += 1
                else:
                    summary["done"] += 1
            else:
                todo.append(sig)
                summary["ready"] += 1
        if todo:
            ready.append((slug, todo))
    return ready, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parishes", nargs="+", help="parish slugs, in priority order")
    ap.add_argument("--non-index-only", action="store_true")
    ap.add_argument("--concurrency", type=int, default=28)
    ap.add_argument("--first-pass-repetition-penalty", type=float, default=1.05)
    ap.add_argument("--retry-repetition-penalty", type=float, default=1.08)
    ap.add_argument("--poll", type=int, default=120, help="seconds between checks when nothing is ready")
    ap.add_argument("--books-csv")
    ap.add_argument("--status-csv", help="default /mnt/matricula/graz-seckau/download_status.csv")
    ap.add_argument("--log", default=str(C.MATRICULA_ROOT / C.DIOCESE / "ocr_driver.log"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--wait-servers", type=int, default=1800)
    ap.add_argument("--dry-run", action="store_true", help="show the plan (and a run_pipeline dry run per parish)")
    a = ap.parse_args()

    handlers = [logging.StreamHandler(sys.stdout)]
    if not a.dry_run:
        Path(a.log).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(a.log))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s driver: %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", handlers=handlers)
    books_csv = C.books_csv(a.books_csv)
    status_csv = Path(a.status_csv) if a.status_csv else None
    attempts: dict = {}
    log.info("parishes %s | non-index-only %s | concurrency %d | penalties %.2f / %.2f", a.parishes,
             a.non_index_only, a.concurrency, a.first_pass_repetition_penalty, a.retry_repetition_penalty)
    idle_since = None
    while True:
        ready, summ = plan(a.parishes, a.non_index_only, books_csv, status_csv, attempts)
        log.info("books: %(total)d total, %(done)d OCR'd, %(ready)d downloaded and to do, "
                 "%(waiting)d still downloading/queued, %(unavailable)d failed or not scheduled", summ)
        if a.dry_run:
            for slug, sigs in ready:
                log.info("would run %s: %s", slug, sigs)
                subprocess.run([a.python, str(HERE / "run_pipeline.py"), "--parish", slug, "--books", *sigs,
                                "--ocr-only", "--dry-run"], check=False)
            return
        if not ready:
            if summ["waiting"] == 0:
                log.info("ALL DONE: every listed book is OCR'd or unavailable")
                return
            if idle_since is None:
                idle_since = time.time()
            log.info("nothing downloaded to OCR yet; waiting %ds (idle %.0f min)", a.poll,
                     (time.time() - idle_since) / 60)
            time.sleep(a.poll)
            continue
        idle_since = None
        slug, sigs = ready[0]
        for sig in sigs:
            if book_progress(slug, sig)[1].get("ocr_error"):
                attempts[(slug, sig)] = attempts.get((slug, sig), 0) + 1
        cmd = [a.python, str(HERE / "run_pipeline.py"), "--parish", slug, "--books", *sigs, "--ocr-only",
               "--concurrency", str(a.concurrency),
               "--first-pass-repetition-penalty", str(a.first_pass_repetition_penalty),
               "--retry-repetition-penalty", str(a.retry_repetition_penalty),
               "--wait-servers", str(a.wait_servers)]
        log.info("run %s books %s", slug, sigs)
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=str(HERE)).returncode
        log.info("finished %s books %s in %.1f min (exit %d)", slug, sigs, (time.time() - t0) / 60, rc)
        if rc != 0:
            log.warning("run_pipeline exited %d; retrying after %ds", rc, a.poll)
            time.sleep(a.poll)


if __name__ == "__main__":
    main()

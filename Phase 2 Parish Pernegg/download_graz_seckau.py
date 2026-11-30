#!/usr/bin/env python3
"""Download 1900-1938 register images for the Diocese of Graz-Seckau, parish by parish.

Wraps download_matricula.py (same fetch + page-list logic: original JPEGs via the
decoded hosted-images URL, written via .part and renamed, failures logged).

    python3 download_graz_seckau.py --csv books_1900_1938.csv --out /mnt/matricula/graz-seckau

Layout:  <out>/raw/<parish_slug>/<archival_id>/<label>.jpg  + manifest.csv per book
Status:  <out>/download_status.csv  (one row per book, rewritten atomically after each book;
         the dashboard reads it). failures.csv lists every failed image or book page.
Order:   parishes with the fewest 1900-1938 books first; inside a parish non-index then index.
Resume:  re-running skips images already on disk and books already 'done'.
Guard:   pauses (sleeps and re-checks) while free space on the output disk is below --min-free-gb.
Cap:     sliding window on image storage. Before each book, if raw images plus the OCR's derived
         half-page images (<out>/<parish>/halves) exceed --cap-gb, images are deleted ONLY for books
         whose OCR is complete (every half in <out>/<parish>/work/state.sqlite at parsed/decided/written
         and every downloaded page split), oldest-OCR'd first: halves first, then raw JPEGs. manifest.csv,
         OCR output and state are kept; the book's status becomes 'ocr_done_purged' (purged_at set) so it can
         be re-downloaded later. Every deleted file is logged to <out>/purge.log. If nothing is
         purgeable the download pauses (re-checking every 10 min) and nothing else is deleted.
         --purge-dry-run lists what is purgeable now and exits.
Workers: several workers may share download_status.csv. Every status change is a read-modify-rename
         under an fcntl lock on download_status.lock, and a worker claims a book (status 'downloading',
         worker '<name>:<pid>') before fetching it; others skip books claimed by a live worker.
         Only the main worker builds/reorders the status file and purges; an --aux worker (e.g.
         --aux --only-index --parishes ...) just takes its books and pauses while over the cap.
"""
import argparse
import csv
import fcntl
import os
import shutil
import sqlite3
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_matricula import fetch, page_list  # noqa: E402

STATUS_FIELDS = ["parish_slug", "parish_name", "archival_id", "book_name", "register_type", "index_flag",
                 "date_label", "book_url", "images_expected", "images_on_disk", "failed", "status",
                 "started_at", "finished_at", "bytes", "images_in_book", "page_range", "purged_at", "purged_bytes", "worker"]
DONE = ("done", "ocr_done_purged")
OCR_OK = {"parsed", "decided", "written"}


def year_slice(pages, date_start, date_end, y_from, y_to, margin_frac, margin_min):
    """Pages of a chronological register that should hold y_from..y_to.

    Registers are written in date order, so the share of the book's years that lie in the
    target range maps to the same share of its pages. A margin (margin_frac of the pages,
    at least margin_min pages) is added on each side because entries per year vary.
    Returns (lo, hi) as 0-based slice bounds into pages.
    """
    n = len(pages)
    a, b = int(date_start[:4]), int(date_end[:4])
    if a >= y_from and b <= y_to or n == 0 or b < a:
        return 0, n
    span = b - a + 1
    lo_f = (max(a, y_from) - a) / span
    hi_f = (min(b, y_to) - a + 1) / span
    m = max(margin_min, int(round(margin_frac * n)))
    lo = max(0, int(lo_f * n) - m)
    hi = min(n, int(-(-hi_f * n // 1)) + m)
    return lo, hi


def now():
    return datetime.now().isoformat(timespec="seconds")


def safe(s):
    return "".join(c if c not in '\\/:*?"<>|' else "_" for c in s).strip() or "_"


def load_books(csv_path, collection, skip, rings=()):
    """Order: for each priority ring, its non-index books then its index books; then everything else.
    Inside each group: parishes with the fewest books first, then by date."""
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8"))
            if collection in r["collection_slug"] and r["parish_slug"] not in skip]
    per_parish = Counter(r["parish_slug"] for r in rows)
    ring_of = {p: i for i, ring in enumerate(rings) for p in ring}

    def group(r):
        i = ring_of.get(r["parish_slug"])
        if i is None:
            return 2 * len(rings)
        return 2 * i + (r["index_flag"] != "non-index")

    rows.sort(key=lambda r: (group(r), per_parish[r["parish_slug"]], r["parish_slug"],
                             r["index_flag"] != "non-index", r["date_start"], r["archival_id"]))
    return rows


class StatusStore:
    """download_status.csv shared by several worker processes.
    Writers hold an exclusive fcntl lock for the whole read-modify-write; the file itself is
    replaced atomically, so lock-free readers (dashboard, OCR driver) always see a whole file."""

    def __init__(self, path):
        self.path = path
        self.lock_path = path.with_suffix(".lock")

    @contextmanager
    def lock(self):
        with open(self.lock_path, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    def read(self):
        status = {}
        if self.path.exists():
            for r in csv.DictReader(open(self.path, encoding="utf-8")):
                status[(r["parish_slug"], r["archival_id"])] = {f: r.get(f) or "" for f in STATUS_FIELDS}
        return status

    def write(self, status):
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=STATUS_FIELDS)
            w.writeheader()
            w.writerows(status.values())
        os.replace(tmp, self.path)

    def update(self, key, **fields):
        with self.lock():
            status = self.read()
            if key in status:
                status[key].update(fields)
                self.write(status)
            return status.get(key)


def alive(worker):
    """worker = '<name>:<pid>' of a process on this machine."""
    try:
        os.kill(int(worker.rsplit(":", 1)[1]), 0)
        return True
    except PermissionError:
        return True
    except (ValueError, IndexError, ProcessLookupError, OSError):
        return False


def claimable(st, me):
    if st is None or st["status"] in DONE + ("out_of_scope",):
        return False
    return not (st["status"] == "downloading" and st["worker"] != me and alive(st["worker"]))


def reset_dead_claims(status):
    for st in status.values():
        if st["status"] in ("downloading", "") and not alive(st["worker"]):
            st["status"] = "queued"  # interrupted last time; resume


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def tree_bytes(d):
    tot = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                tot += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return tot


def image_bytes(out):
    """Raw downloads plus the OCR's derived half-page images (never anything else)."""
    tot = tree_bytes(out / "raw")
    for h in out.glob("*/halves"):
        tot += tree_bytes(h)
    return tot


def ocr_done_at(out, parish, sig):
    """Unix time the book's OCR finished, or None if it is not complete.
    Complete = the book has rows in its parish state.sqlite, all at parsed/decided/written,
    covering every page that is on disk according to its manifest."""
    db = out / parish / "work" / "state.sqlite"
    man = out / "raw" / safe(parish) / safe(sig) / "manifest.csv"
    if not db.exists() or not man.exists():
        return None
    n_pages = sum(1 for r in csv.DictReader(open(man, encoding="utf-8")) if r["status"] in ("ok", "exists"))
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
        rows = con.execute("select status, count(*) from halves where sig=? group by status", (sig,)).fetchall()
        n_labels, last = con.execute("select count(distinct label), max(updated) from halves where sig=?",
                                     (sig,)).fetchone()
        con.close()
    except sqlite3.Error:
        return None
    if not rows or any(s not in OCR_OK for s, _ in rows) or n_labels < n_pages or n_pages == 0:
        return None
    return last or 0.0


def purgeable(out, status):
    """[(ocr_done_time, key, raw_dir, halves_dir, bytes)] oldest-OCR'd first."""
    res = []
    for key, st in status.items():
        if st["status"] != "done":
            continue
        parish, sig = key
        raw = out / "raw" / safe(parish) / safe(sig)
        halves = out / parish / "halves" / sig
        if not any(raw.glob("*.jpg")) and not halves.exists():
            continue
        t = ocr_done_at(out, parish, sig)
        if t is None:
            continue
        size = sum(f.stat().st_size for f in raw.glob("*.jpg*")) + (tree_bytes(halves) if halves.exists() else 0)
        res.append((t, key, raw, halves, size))
    return sorted(res)


def purge_book(raw, halves, log):
    """Delete the book's halves (derived) then its raw JPEGs; keep manifest.csv. Returns bytes freed."""
    freed = 0
    files = sorted(p for p in halves.rglob("*") if p.is_file()) if halves.exists() else []
    files += sorted(raw.glob("*.jpg")) + sorted(raw.glob("*.jpg.part"))
    for f in files:
        n = f.stat().st_size
        f.unlink()
        freed += n
        log.write(f"{now()}\tDELETE\t{f}\t{n}\n")
    if halves.exists():
        for d in sorted((p for p in halves.rglob("*") if p.is_dir()), reverse=True):
            d.rmdir()
        halves.rmdir()
    log.flush()
    return freed


def enforce_cap(out, store, cap_bytes):
    """Purge oldest-OCR'd books until image storage is under the cap. Returns bytes still in use."""
    used = image_bytes(out)
    if used <= cap_bytes:
        return used
    status = store.read()
    cands = purgeable(out, status)
    with open(out / "purge.log", "a", encoding="utf-8") as log:
        for t, key, raw, halves, size in cands:
            if used <= cap_bytes:
                break
            st = status[key]
            log.write(f"{now()}\tBOOK\t{key[0]}/{key[1]}\t{st['book_name']}\tocr_done "
                      f"{datetime.fromtimestamp(t).isoformat(timespec='seconds')}\tused {used / 1e9:.2f} GB "
                      f"> cap {cap_bytes / 1e9:.0f} GB\n")
            freed = purge_book(raw, halves, log)
            st.update(status="ocr_done_purged", purged_at=now(), purged_bytes=str(freed))
            store.update(key, status="ocr_done_purged", purged_at=st["purged_at"], purged_bytes=str(freed))
            used -= freed
            log.write(f"{now()}\tBOOK_DONE\t{key[0]}/{key[1]}\tfreed {freed}\tused now {used / 1e9:.2f} GB\n")
            print(f"{now()} PURGED {key[0]}/{key[1]} {st['book_name']}: {freed / 1e9:.2f} GB freed "
                  f"(OCR complete); images now {used / 1e9:.2f} GB", flush=True)
    return used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--collection", default="graz-seckau")
    ap.add_argument("--skip-parish", nargs="*", default=["pernegg"])
    ap.add_argument("--parishes", nargs="*", help="only these parish slugs (default: all)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pause", type=float, default=1.0)
    ap.add_argument("--min-free-gb", type=float, default=300)
    ap.add_argument("--from", dest="y_from", type=int, default=1900)
    ap.add_argument("--to", dest="y_to", type=int, default=1938)
    ap.add_argument("--margin-frac", type=float, default=0.05,
                    help="extra pages on each side of the estimated year slice, as a share of the book")
    ap.add_argument("--margin-min", type=int, default=3, help="at least this many extra pages on each side")
    ap.add_argument("--full-books", action="store_true",
                    help="with --allow-partial: download whole books instead of the year slice")
    ap.add_argument("--ring", action="append",
                    help="comma-separated parish slugs downloaded first (non-index, then index); repeat for ring 2, ...")
    ap.add_argument("--allow-partial", action="store_true",
                    help="also take books that only partly overlap the period (default: skip them)")
    ap.add_argument("--cap-gb", type=float, default=100,
                    help="max GB (1e9) of raw + halves images; purge OCR-complete books above it, else pause")
    ap.add_argument("--only-index", action="store_true", help="only index books")
    ap.add_argument("--non-index-only", action="store_true",
                    help="index books are out of scope: never downloaded; the main worker marks their rows "
                         "'out_of_scope' (files already on disk are left as they are)")
    ap.add_argument("--aux", action="store_true",
                    help="secondary worker: never rebuilds the status file or purges; pauses while over the cap")
    ap.add_argument("--worker-name", default=None, help="label in the status 'worker' column (default main/aux)")
    ap.add_argument("--purge-dry-run", action="store_true", help="list purgeable books and current size, then exit")
    a = ap.parse_args()
    a.threads = min(a.threads, 4)  # be polite to Matricula

    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    rings = [r.split(",") for r in (a.ring or [])]
    books = load_books(a.csv, a.collection, set(a.skip_parish), rings)
    if not a.allow_partial:
        # Only books whose whole date range lies inside the target period
        # (e.g. skip "Taufbuch 9 1877-1903"); no pages outside 1900-1938 are fetched.
        n0 = len(books)
        books = [b for b in books
                 if int(b["date_start"][:4]) >= a.y_from and int(b["date_end"][:4]) <= a.y_to]
        print(f"{now()} kept {len(books)} of {n0} books fully inside {a.y_from}-{a.y_to}", flush=True)
    if a.parishes:
        books = [b for b in books if b["parish_slug"] in set(a.parishes)]
    if a.only_index:
        books = [b for b in books if b["index_flag"] != "non-index"]
    out_of_scope = []
    if a.non_index_only:
        out_of_scope = [b for b in books if b["index_flag"] != "non-index"]
        books = [b for b in books if b["index_flag"] == "non-index"]
    me = f"{a.worker_name or ('aux' if a.aux else 'main')}:{os.getpid()}"

    store = StatusStore(out / "download_status.csv")
    if a.purge_dry_run:
        status = store.read()
        used = image_bytes(out)
        cands = purgeable(out, status)
        print(f"images (raw + halves): {used / 1e9:.2f} GB; cap {a.cap_gb:.0f} GB")
        print(f"purgeable now (OCR complete), oldest-OCR'd first: {len(cands)} books, "
              f"{sum(c[4] for c in cands) / 1e9:.2f} GB")
        for t, key, raw, halves, size in cands:
            print(f"  {datetime.fromtimestamp(t).isoformat(timespec='seconds')}  {key[0]}/{key[1]}  "
                  f"{status[key]['book_name']}  {size / 1e9:.2f} GB")
        return
    with store.lock():
        status = store.read()
        reset_dead_claims(status)
        if not a.aux:  # only the main worker adds, drops and orders rows
            for b in books:
                key = (b["parish_slug"], b["archival_id"])
                if key not in status:
                    status[key] = {f: "" for f in STATUS_FIELDS}
                    status[key].update({k: b[k] for k in ("parish_slug", "parish_name", "archival_id", "book_name",
                                                           "register_type", "index_flag", "date_label", "book_url")})
                    status[key]["status"] = "queued"
            for b in out_of_scope:  # keep a row for every index book, marked out_of_scope
                key = (b["parish_slug"], b["archival_id"])
                if key not in status:
                    status[key] = {f: "" for f in STATUS_FIELDS}
                    status[key].update({k: b[k] for k in ("parish_slug", "parish_name", "archival_id", "book_name",
                                                           "register_type", "index_flag", "date_label", "book_url")})
            if a.non_index_only:
                for key, st in status.items():
                    if st["index_flag"] != "non-index" and st["status"] != "out_of_scope":
                        folder = out / "raw" / safe(key[0]) / safe(key[1])
                        if not st["images_on_disk"] and folder.exists():  # partial download left as is
                            st["images_on_disk"] = str(sum(1 for _ in folder.glob("*.jpg")))
                        st.update(status="out_of_scope", worker="")
            wanted = {(b["parish_slug"], b["archival_id"]) for b in books}
            for key in [k for k, s in status.items() if k not in wanted and s["status"] in ("queued", "")]:
                del status[key]  # no longer targeted (e.g. outside the period); never started
            order = [(b["parish_slug"], b["archival_id"]) for b in books]
            status = {**{k: status[k] for k in order}, **{k: v for k, v in status.items() if k not in wanted}}
        else:
            missing = [b for b in books if (b["parish_slug"], b["archival_id"]) not in status]
            if missing:
                print(f"{now()} {len(missing)} books not in the status file (main worker adds them); skipped",
                      flush=True)
                books = [b for b in books if (b["parish_slug"], b["archival_id"]) in status]
        store.write(status)

    fail_path = out / "failures.csv"
    new_fail = not fail_path.exists()
    fail_fh = open(fail_path, "a", newline="", encoding="utf-8")
    fail_w = csv.writer(fail_fh)
    if new_fail:
        fail_w.writerow(["time", "parish_slug", "archival_id", "index", "label", "url", "error"])
    lock = threading.Lock()

    n_parishes = len({b["parish_slug"] for b in books})
    print(f"{now()} worker {me}: {len(books)} books in {n_parishes} parishes queued "
          f"({sum(b['index_flag'] == 'non-index' for b in books)} non-index); free {free_gb(out):.0f} GB", flush=True)

    t0 = time.time()
    tot_imgs = tot_bytes = 0
    done_parishes = set()
    for i, b in enumerate(books, 1):
        key = (b["parish_slug"], b["archival_id"])
        if not claimable(store.read().get(key), me):
            continue  # done, purged, or being downloaded by another worker
        cap = a.cap_gb * 1e9
        while (used := (image_bytes(out) if a.aux else enforce_cap(out, store, cap))) > cap:
            print(f"{now()} PAUSED (CAP): images {used / 1e9:.1f} GB > cap {a.cap_gb:.0f} GB"
                  f"{' (main worker purges)' if a.aux else ' and no book with complete OCR left to purge'}; "
                  f"re-checking in 10 min", flush=True)
            time.sleep(600)
        while free_gb(out) < a.min_free_gb:
            print(f"{now()} PAUSED: only {free_gb(out):.0f} GB free on {out} (< {a.min_free_gb:.0f} GB); "
                  f"re-checking in 10 min", flush=True)
            time.sleep(600)

        with store.lock():  # claim the book; re-check under the lock
            status = store.read()
            st = status.get(key)
            if not claimable(st, me):
                continue
            st.update(status="downloading", worker=me, started_at=now(), finished_at="", failed="0")
            store.write(status)
        try:
            pages = page_list(b["book_url"])
        except Exception as e:
            st.update(status="failed", finished_at=now(), images_expected="", failed="page list")
            store.update(key, **{k: st[k] for k in ("status", "finished_at", "images_expected", "failed")})
            fail_w.writerow([now(), b["parish_slug"], b["archival_id"], "", "", b["book_url"], f"page list: {e!r}"])
            fail_fh.flush()
            print(f"{now()} [{b['parish_slug']}/{b['archival_id']}] page list failed: {e!r}", flush=True)
            continue

        n_book = len(pages)
        if not a.full_books and b["index_flag"] == "non-index":
            lo, hi = year_slice(pages, b["date_start"], b["date_end"], a.y_from, a.y_to,
                                a.margin_frac, a.margin_min)
        else:
            lo, hi = 0, n_book  # index books are alphabetical, not chronological: keep whole
        pages = pages[lo:hi]
        st.update(images_in_book=str(n_book), page_range=f"{lo + 1}-{hi}" if pages else "")

        folder = out / "raw" / safe(b["parish_slug"]) / safe(b["archival_id"])
        folder.mkdir(parents=True, exist_ok=True)
        counts = {"new": 0, "bytes": 0}

        def get(p):
            idx, label, url = p
            dest = folder / f"{label}.jpg"
            if dest.exists() and dest.stat().st_size > 0:
                return idx, label, url, dest.stat().st_size, "exists"
            try:
                data = fetch(url)
                if not data.startswith(b"\xff\xd8"):
                    raise RuntimeError(f"not a JPEG ({len(data)} bytes)")
                tmp = dest.with_suffix(".jpg.part")
                tmp.write_bytes(data)
                tmp.rename(dest)
                with lock:
                    counts["new"] += 1
                    counts["bytes"] += len(data)
                res = (idx, label, url, len(data), "ok")
            except Exception as e:
                with lock:
                    fail_w.writerow([now(), b["parish_slug"], b["archival_id"], idx, label, url, repr(e)])
                    fail_fh.flush()
                res = (idx, label, url, 0, f"failed: {e!r}")
            time.sleep(a.pause)
            return res

        tb = time.time()
        with ThreadPoolExecutor(a.threads) as ex:
            results = sorted(ex.map(get, pages))
        with open(folder / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "label", "url", "bytes", "status"])
            w.writerows(results)
        bad = sum(1 for r in results if r[4].startswith("failed"))
        on_disk = len(pages) - bad
        size = sum(r[3] for r in results)
        st.update(images_expected=str(len(pages)), images_on_disk=str(on_disk), failed=str(bad),
                  status="done" if bad == 0 else "failed", finished_at=now(), bytes=str(size))
        store.update(key, **{k: st[k] for k in ("images_in_book", "page_range", "images_expected", "images_on_disk",
                                                "failed", "status", "finished_at", "bytes")})

        tot_imgs += counts["new"]
        tot_bytes += counts["bytes"]
        el = time.time() - t0
        rate = tot_imgs / el * 60 if el else 0
        print(f"{now()} [{i}/{len(books)}] {b['parish_slug']}/{b['archival_id']} {b['book_name']} "
              f"({b['index_flag']}, {b['date_label']}): {on_disk}/{len(pages)} images "
              f"(pages {st['page_range']} of {n_book}), {bad} failed, {size / 1e6:.0f} MB, "
              f"{time.time() - tb:.0f}s | session {tot_imgs} new images, {tot_bytes / 1e9:.2f} GB, "
              f"{rate:.1f} img/min, {tot_bytes / 1e9 / el * 3600 if el else 0:.2f} GB/h, free {free_gb(out):.0f} GB",
              flush=True)

        parish_rows = [s for (p, _), s in store.read().items() if p == b["parish_slug"]]
        if b["parish_slug"] not in done_parishes and all(s["status"] in DONE + ("failed", "out_of_scope") for s in parish_rows):
            done_parishes.add(b["parish_slug"])
            n_ok = sum(s["status"] in DONE for s in parish_rows)
            print(f"{now()} PARISH COMPLETE {b['parish_slug']}: {n_ok}/{len(parish_rows)} books done", flush=True)

    fail_fh.close()
    print(f"{now()} FINISHED: {tot_imgs} new images, {tot_bytes / 1e9:.2f} GB in {(time.time() - t0) / 3600:.2f} h",
          flush=True)


if __name__ == "__main__":
    main()

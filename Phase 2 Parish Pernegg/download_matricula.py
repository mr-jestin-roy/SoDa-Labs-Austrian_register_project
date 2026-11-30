#!/usr/bin/env python3
"""Download original page images for Pernegg registers from Matricula.

Reads the register list (matricula_parish_pernegg.csv), keeps the books whose
date range overlaps --from/--to (default 1900-1938), and saves each page's
original JPEG as <out>/oesterreich_graz-seckau_Pernegg_<signature>/<label>.jpg,
the same layout as the earlier Phase 1 download.

How Matricula serves images: each book page builds its viewer with a "files"
list of /image/<base64>/ paths and a matching "labels" list. The base64 part
decodes to the original JPEG on hosted-images.matricula-online.eu, which is
downloaded directly (the img.data proxy refuses requests without a viewer
referrer). Files are written via .part and renamed, so re-running resumes and
skips pages already on disk. Failures are logged, never guessed.

Standard library only, so it runs on a fresh VM:
    python3 download_matricula.py --out /mnt/pernegg/raw
"""
import argparse
import base64
import csv
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

UA = "Mozilla/5.0 (research download; parish register digitisation)"
HERE = Path(__file__).resolve().parent


def fetch(url, timeout=120, retries=4):
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                raise
            last = e
        except Exception as e:  # network hiccup, timeout
            last = e
        time.sleep(5 * (attempt + 1))
    raise last


def year(s):
    m = re.search(r"(\d{4})", s or "")
    return int(m.group(1)) if m else None


def select_books(csv_path, y_from, y_to, signatures):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    out = []
    for r in rows:
        sig = r["accession_number"].strip()
        if signatures:
            if sig in signatures:
                out.append(r)
            continue
        a, b = year(r["date_range_start"]), year(r["date_range_end"])
        if a is None or b is None:
            continue
        if a <= y_to and b >= y_from:
            out.append(r)
    return out


def page_list(book_url):
    html = fetch(book_url).decode("utf-8", "replace")
    files = re.search(r'"files"\s*:\s*(\[.*?\])', html, re.S)
    labels = re.search(r'"labels"\s*:\s*(\[.*?\])', html, re.S)
    if not files:
        raise RuntimeError("no image list on book page (locked or changed layout?)")
    files = json.loads(files.group(1))
    labels = json.loads(labels.group(1)) if labels else []
    pages = []
    seen = {}
    for i, f in enumerate(files):
        b64 = f.split("/image/", 1)[-1].strip("/")
        b64 += "=" * (-len(b64) % 4)
        try:
            orig = base64.b64decode(b64, validate=True).decode("utf-8")
        except Exception:
            orig = base64.urlsafe_b64decode(b64).decode("utf-8")
        if not orig.startswith("http"):
            raise RuntimeError(f"unexpected image path {f!r}")
        label = labels[i] if i < len(labels) and labels[i] else f"page_{i + 1:04d}"
        label = re.sub(r'[\\/:*?"<>|]', "_", label).strip()
        if label in seen:  # keep duplicate labels apart
            seen[label] += 1
            label = f"{label} ({seen[label]})"
        else:
            seen[label] = 1
        pages.append((i + 1, label, orig))
    return pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(HERE / "matricula_parish_pernegg.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="y_from", type=int, default=1900)
    ap.add_argument("--to", dest="y_to", type=int, default=1938)
    ap.add_argument("--books", nargs="*", help="signatures to download instead of the year filter")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--pause", type=float, default=1.0, help="seconds each thread waits between images")
    ap.add_argument("--list", action="store_true", help="only list the books and page counts")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    books = select_books(args.csv, args.y_from, args.y_to, set(args.books or []))
    print(f"{len(books)} books selected", flush=True)

    lock = threading.Lock()
    fail_log = out / "failures.csv"
    new_fail_log = not fail_log.exists()
    fail_fh = open(fail_log, "a", newline="", encoding="utf-8")
    fail_w = csv.writer(fail_fh)
    if new_fail_log:
        fail_w.writerow(["time", "signature", "index", "label", "url", "error"])
    totals = {"ok": 0, "skipped": 0, "failed": 0, "bytes": 0}

    def get(sig, folder, idx, label, url):
        dest = folder / f"{label}.jpg"
        if dest.exists() and dest.stat().st_size > 0:
            with lock:
                totals["skipped"] += 1
            return idx, label, url, dest.stat().st_size, "exists"
        try:
            data = fetch(url)
            if not data.startswith(b"\xff\xd8"):
                raise RuntimeError(f"not a JPEG ({len(data)} bytes)")
            tmp = dest.with_suffix(".jpg.part")
            tmp.write_bytes(data)
            tmp.rename(dest)
            with lock:
                totals["ok"] += 1
                totals["bytes"] += len(data)
            status = "ok"
            size = len(data)
        except Exception as e:
            with lock:
                totals["failed"] += 1
                fail_w.writerow([datetime.now().isoformat(timespec="seconds"), sig, idx, label, url, repr(e)])
                fail_fh.flush()
            status, size = f"failed: {e!r}", 0
        time.sleep(args.pause)
        return idx, label, url, size, status

    t0 = time.time()
    for r in books:
        sig = r["accession_number"].strip()
        name = r["name"].strip()
        try:
            pages = page_list(r["url"])
        except Exception as e:
            print(f"[{sig}] {name}: could not read page list: {e!r}", flush=True)
            fail_w.writerow([datetime.now().isoformat(timespec="seconds"), sig, "", "", r["url"], repr(e)])
            fail_fh.flush()
            continue
        print(f"[{sig}] {name} ({r['date']}): {len(pages)} images", flush=True)
        if args.list:
            continue
        folder = out / f"oesterreich_graz-seckau_Pernegg_{sig}"
        folder.mkdir(exist_ok=True)
        with ThreadPoolExecutor(args.threads) as ex:
            results = list(ex.map(lambda p: get(sig, folder, *p), pages))
        with open(folder / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "label", "url", "bytes", "status"])
            w.writerows(sorted(results))
        bad = sum(1 for x in results if x[4].startswith("failed"))
        print(f"[{sig}] done: {len(pages) - bad} on disk, {bad} failed "
              f"| total new {totals['ok']}, skipped {totals['skipped']}, failed {totals['failed']}, "
              f"{totals['bytes'] / 1e9:.2f} GB, {(time.time() - t0) / 60:.1f} min", flush=True)

    fail_fh.close()
    print(f"FINISHED: new {totals['ok']}, already there {totals['skipped']}, failed {totals['failed']}, "
          f"{totals['bytes'] / 1e9:.2f} GB in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 1 if totals["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())

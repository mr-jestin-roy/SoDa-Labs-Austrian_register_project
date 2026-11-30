#!/usr/bin/env python3
"""Crawl Matricula Austria: collections (dioceses/archives) -> parishes -> 1900-1938 books.

Rule for 1900-1938: a book is in scope iff its date range overlaps 1900..1938
inclusive (start year <= 1938 and end year >= 1900), using the book's
"Beginn/Ende Datumsbereich" and falling back to the years in its date label.

How it is fetched: each parish's list is requested with
?by_type=Alle&year_from=1900&year_to=1938 (all result pages). Matricula returns
the parish's UNFILTERED list when nothing matches, so every returned row is
re-checked locally with the rule above; such parishes end with 0 books and are
flagged `server_filter_fallback`. Verified on a 24-parish sample: where at least
one book matches, the server's filtered set equals the local overlap of the
full list.

Output: work/census.jsonl (one line per parish, resumable), work/collections.json.
All HTML is cached in cache/ so reruns are offline.

    python3 crawl_census.py [--workers 3] [--only graz-seckau]
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matricula as M

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
Y0, Y1 = 1900, 1938


def in_scope(b):
    a, e = M.year_of(b["date_start"]), M.year_of(b["date_end"])
    la, le = M.label_years(b["date_label"])
    a = a if a is not None else la
    e = e if e is not None else le
    if a is None or e is None:
        return None  # undated: cannot decide
    return a <= Y1 and e >= Y0


def crawl_parish(region, parish):
    url = parish["url"]
    q = dict(by_type="Alle", year_from=Y0, year_to=Y1)
    first = M.with_query(url, **q)
    html = M.fetch(first)
    n = M.page_links(html, first)
    path = url.replace(M.BASE, "")
    rows = M.parse_books(html, path)
    for k in range(2, n + 1):
        rows += M.parse_books(M.fetch(M.with_query(url, page=k, **q)), path)
    kept, undated, out_of_range = [], [], 0
    for b in rows:
        s = in_scope(b)
        if s is True:
            kept.append(b)
        elif s is None:
            undated.append(b)
        else:
            out_of_range += 1
    return {
        "region_slug": region["slug"], "parish_slug": parish["slug"], "parish_name": parish["name"],
        "parish_url": url, "server_rows": len(rows), "server_pages": n,
        "server_filter_fallback": bool(rows) and not kept and out_of_range == len(rows),
        "out_of_range_rows": out_of_range, "books": kept, "undated_books": undated,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    WORK.mkdir(exist_ok=True)

    regions = M.parse_country(M.fetch(M.BASE + M.COUNTRY))
    for r in regions:
        r["parishes"] = M.parse_region(M.fetch(r["url"]), r["slug"])
    (WORK / "collections.json").write_text(json.dumps(regions, ensure_ascii=False, indent=1), encoding="utf-8")

    out = WORK / "census.jsonl"
    done = set()
    if out.exists():
        for line in out.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["parish_url"])
            except Exception:
                pass
    todo = [(r, p) for r in regions if not a.only or r["slug"] in a.only
            for p in r["parishes"] if p["url"] not in done]
    total = sum(len(r["parishes"]) for r in regions)
    print(f"{len(regions)} collections, {total} parishes, {len(done)} done, {len(todo)} to crawl", flush=True)

    lock = threading.Lock()
    fails = WORK / "failures.jsonl"
    t0, n_ok, n_fail, n_books = time.time(), 0, 0, 0
    with out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(crawl_parish, r, p): (r, p) for r, p in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r, p = futs[f]
            try:
                rec = f.result()
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                n_ok += 1
                n_books += len(rec["books"])
            except Exception as e:
                n_fail += 1
                with fails.open("a", encoding="utf-8") as ff:
                    ff.write(json.dumps({"region_slug": r["slug"], "parish_url": p["url"], "error": repr(e)}) + "\n")
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{i}/{len(todo)} parishes | ok {n_ok} fail {n_fail} | books in scope {n_books} | "
                      f"{el / 60:.1f} min, eta {el / i * (len(todo) - i) / 60:.1f} min", flush=True)
    print("DONE", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

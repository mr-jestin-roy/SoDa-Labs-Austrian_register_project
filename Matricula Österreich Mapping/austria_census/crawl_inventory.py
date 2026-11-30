#!/usr/bin/env python3
"""Full book inventory (all years) of every Matricula Austria parish.

Fetches each parish's UNFILTERED register list (all result pages, 50 rows each),
including books listed without images (catalogue-only rows; has_images=False).
Output: work/inventory.jsonl, one line per parish (resumable). Pages are cached in cache/.

    python3 crawl_inventory.py [--workers 2] [--only graz-seckau]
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


def crawl_parish(region, parish):
    url = parish["url"]
    path = url.replace(M.BASE, "")
    html = M.fetch(url)
    n = M.page_links(html, url)
    rows = M.parse_books(html, path, include_no_images=True)
    for k in range(2, n + 1):
        rows += M.parse_books(M.fetch(M.with_query(url, page=k)), path, include_no_images=True)
    return {"region_slug": region["slug"], "parish_slug": parish["slug"], "parish_name": parish["name"],
            "parish_url": url, "pages": n, "books": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    regions = json.loads((WORK / "collections.json").read_text(encoding="utf-8"))
    out = WORK / "inventory.jsonl"
    done = set()
    if out.exists():
        for line in out.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["parish_url"])
            except Exception:
                pass
    todo = [(r, p) for r in regions if not a.only or r["slug"] in a.only
            for p in r["parishes"] if p["url"] not in done]
    print(f"{len(done)} parishes done, {len(todo)} to crawl", flush=True)
    lock, fails = threading.Lock(), WORK / "inventory_failures.jsonl"
    t0, ok, bad, nb = time.time(), 0, 0, 0
    with out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(crawl_parish, r, p): (r, p) for r, p in todo}
        for i, f in enumerate(as_completed(futs), 1):
            r, p = futs[f]
            try:
                rec = f.result()
                with lock:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                ok += 1
                nb += len(rec["books"])
            except Exception as e:
                bad += 1
                with fails.open("a", encoding="utf-8") as ff:
                    ff.write(json.dumps({"region_slug": r["slug"], "parish_url": p["url"], "error": repr(e)}) + "\n")
            if i % 25 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{i}/{len(todo)} | ok {ok} fail {bad} | books {nb} | {el/60:.1f} min, "
                      f"eta {el/i*(len(todo)-i)/60:.1f} min", flush=True)
    print("DONE", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Full Matricula Austria book inventory (all years) -> tables and per-parish summary.

Input:  work/inventory.jsonl(.gz) from crawl_inventory.py, work/collections.json
Output: output/books_all.csv            every catalogued book, all years. book_id is the Matricula path
                                        (URL = https://data.matricula-online.eu + book_id); books without
                                        images get <parish path>#<detail id>
        output/inventory_summary.json   per-parish / per-collection catalogue counts (read by build_hierarchy.py)

Era buckets (non-overlapping, they sum to the total):
  before_1900   range ends before 1900        (end < 1900)
  covers_1900_1938  range overlaps 1900-1938  (start <= 1938 and end >= 1900)
  after_1938    range starts after 1938       (start > 1938)
  undated       no usable years
Books without images on Matricula ("catalogue only") are listed with has_images = 0;
they can't be downloaded, so they are never processing targets.
"""
import csv
import gzip
import json
from pathlib import Path
from urllib.parse import unquote

from build_census import category, is_index, kind_of

HERE = Path(__file__).resolve().parent
WORK, OUT = HERE / "work", HERE / "output"
Y0, Y1 = 1900, 1938


def year(d):
    return int(d[:4]) if d and d[:4].isdigit() else None


def label_years(label):
    import re
    ys = [int(y) for y in re.findall(r"\b(\d{4})\b", label or "")]
    return (min(ys), max(ys)) if ys else (None, None)


def norm(p):
    p = unquote(unquote(p.strip()))
    return p if p.endswith("/") else p + "/"


def read_inventory():
    gz, plain = WORK / "inventory.jsonl.gz", WORK / "inventory.jsonl"
    src = plain if plain.exists() else gz
    op = gzip.open if src.suffix == ".gz" else open
    recs = {}
    with op(src, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            recs[r["parish_url"]] = r          # last line wins on re-crawls
    return recs


def main():
    OUT.mkdir(exist_ok=True)
    cols = json.loads((WORK / "collections.json").read_text(encoding="utf-8"))
    inv = read_inventory()
    rows, parishes, colls = [], {}, {}
    zero = lambda: {"books_all": 0, "books_with_images": 0, "catalogue_only": 0, "index_books_all": 0,
                    "non_index_books_all": 0, "before_1900": 0, "covers_1900_1938": 0, "after_1938": 0,
                    "undated": 0, "covers_1900_1938_with_images": 0}
    missing = []
    for c in cols:
        cc = colls.setdefault(c["slug"], {"slug": c["slug"], "name": c["name"], "type": kind_of(c["name"]),
                                          "url": c["url"], "parishes": len(c["parishes"]),
                                          "parishes_with_records": 0, "parishes_inventoried": 0,
                                          "year_min": None, "year_max": None, **zero()})
        for p in c["parishes"]:
            r = inv.get(p["url"])
            pid = norm(p["url"].replace("https://data.matricula-online.eu", ""))
            pc = {"collection": c["slug"], "name": p["name"], "url": p["url"], "inventoried": r is not None,
                  "pages": r["pages"] if r else None, "year_min": None, "year_max": None, **zero()}
            parishes[pid] = pc
            if r is None:
                missing.append(p["url"])
                continue
            cc["parishes_inventoried"] += 1
            for b in r["books"]:
                a, e = year(b["date_start"]), year(b["date_end"])
                la, le = label_years(b["date_label"])
                a = a if a is not None else la
                e = e if e is not None else le
                era = ("undated" if a is None or e is None else "before_1900" if e < Y0
                       else "after_1938" if a > Y1 else "covers_1900_1938")
                idx = is_index(b["register_type"])
                pc["books_all"] += 1
                pc["books_with_images"] += b["has_images"]
                pc["catalogue_only"] += not b["has_images"]
                pc["index_books_all" if idx else "non_index_books_all"] += 1
                pc[era] += 1
                pc["covers_1900_1938_with_images"] += era == "covers_1900_1938" and b["has_images"]
                if a is not None:
                    pc["year_min"] = a if pc["year_min"] is None else min(pc["year_min"], a)
                if e is not None:
                    pc["year_max"] = e if pc["year_max"] is None else max(pc["year_max"], e)
                bp = norm(b["book_path"]) if b["book_path"] else f"{pid}#{b['detail_id']}"
                rows.append({"collection": c["slug"], "parish_slug": pid.strip("/").split("/")[-1],
                             "parish": p["name"], "book_id": bp, "archival_id": b["signature"], "name": b["name"],
                             "register_type": b["register_type"], "category": category(b["register_type"]),
                             "index_flag": "index" if idx else "non-index", "has_images": int(b["has_images"]),
                             "date_label": b["date_label"], "date_start": b["date_start"], "date_end": b["date_end"],
                             "year_from": a if a is not None else "", "year_to": e if e is not None else "",
                             "era": era})
            if pc["books_all"]:
                cc["parishes_with_records"] += 1
            for k in zero():
                cc[k] += pc[k]
            for k, f in (("year_min", min), ("year_max", max)):
                if pc[k] is not None:
                    cc[k] = pc[k] if cc[k] is None else f(cc[k], pc[k])
    with (OUT / "books_all.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"rules": __doc__.split("Era buckets")[1].strip(), "parishes_not_inventoried": missing,
               "collections": colls, "parishes": parishes}
    (OUT / "inventory_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    t = {k: sum(c[k] for c in colls.values()) for k in zero()}
    print(f"{len(rows)} books in {sum(c['parishes_inventoried'] for c in colls.values())} parishes "
          f"({len(missing)} not inventoried): {t}")


if __name__ == "__main__":
    main()

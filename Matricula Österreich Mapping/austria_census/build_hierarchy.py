#!/usr/bin/env python3
"""Austria -> diocese/collection -> parish hierarchy with book counts and
completion status, plus the non-index-books dashboard.

Inputs:  output/knowledge_graph.json (from build_census.py) and
         <repo>/Parish Graph Dashboard/completed_books.csv (edit it to mark more books
         completed; key = book_path; falls back to ./completed_books.csv).
Outputs: output/austria_hierarchy.json, output/austria_non_index_dashboard.html

Counts at every level: books_1900_1938, index_books, non_index_books,
non_index_completed, non_index_remaining. Parishes list their non-index books
(the dashboard's book nodes) with status "completed" or "todo". Index books are
counted only. A parish/diocese is "completed" when all its non-index books are.
"""
import csv
import json
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"


def norm(p):
    p = unquote(unquote(p.strip()))
    return p if p.endswith("/") else p + "/"


PACKAGE = HERE.parent.parent / "Parish Graph Dashboard"
PACKAGED = ["austria_non_index_dashboard.html", "austria_hierarchy.json", "knowledge_graph.json",
            "austria_1900_1938_graph.html", "dioceses.csv", "parishes.csv", "books_1900_1938.csv",
            "register_types_1900_1938.csv", "summary.json", "parish_same_name_across_collections.csv",
            "failed_parishes.csv"]


def package():
    """Copy the deliverables into <repo>/Parish Graph Dashboard/."""
    import shutil
    PACKAGE.mkdir(exist_ok=True)
    for name in PACKAGED:
        if (OUT / name).exists():
            shutil.copy2(OUT / name, PACKAGE / name)
    if not (PACKAGE / "completed_books.csv").exists():  # the package copy is the one people edit
        shutil.copy2(HERE / "completed_books.csv", PACKAGE / "completed_books.csv")


def main():
    kg = json.loads((OUT / "knowledge_graph.json").read_text(encoding="utf-8"))
    done = {}
    src = PACKAGE / "completed_books.csv" if (PACKAGE / "completed_books.csv").exists() else HERE / "completed_books.csv"
    with src.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["status"].strip().lower() == "completed":
                done[norm(r["book_path"])] = r.get("note", "")
    nodes = {n["id"]: n for n in kg["nodes"]}
    kids = {}
    for e in kg["edges"]:
        kids.setdefault(e["source"], []).append(e["target"])

    unmatched = set(done)

    def zero():
        return {"books_1900_1938": 0, "index_books": 0, "non_index_books": 0,
                "non_index_completed": 0, "non_index_remaining": 0}

    def add(a, b):
        for k in a:
            a[k] += b[k]

    def status(c):
        if c["non_index_books"] == 0:
            return "none"
        if c["non_index_remaining"] == 0:
            return "completed"
        return "partial" if c["non_index_completed"] else "todo"

    root = {"id": "at", "name": nodes["at"]["label"], "kind": "country", "counts": zero(), "children": []}
    for cid in kids.get("at", []):
        cn = nodes[cid]
        col = {"id": cid, "name": cn["label"], "kind": "diocese", "collection_type": cn["collection_type"],
               "url": cn["url"], "counts": zero(), "parishes": 0, "children": []}
        for pid in kids.get(cid, []):
            pn = nodes[pid]
            c = zero()
            books = []
            for bid in kids.get(pid, []):
                b = nodes[bid]
                c["books_1900_1938"] += 1
                if b["is_index"]:
                    c["index_books"] += 1
                    continue
                c["non_index_books"] += 1
                st = "completed" if bid in done else "todo"
                unmatched.discard(bid)
                c["non_index_completed" if st == "completed" else "non_index_remaining"] += 1
                books.append({"id": bid, "archival_id": b["archival_id"], "name": b["label"],
                              "register_type": b["register_type"], "category": b.get("category", ""),
                              "date_start": b["date_start"], "date_end": b["date_end"],
                              "url": b["url"], "status": st})
            par = {"id": pid, "name": pn["label"], "kind": "parish", "url": pn["url"], "counts": c,
                   "status": status(c), "books": books}
            col["children"].append(par)
            col["parishes"] += 1
            add(col["counts"], c)
        col["status"] = status(col["counts"])
        root["children"].append(col)
        add(root["counts"], col["counts"])
    root["status"] = status(root["counts"])
    root["dioceses"] = len(root["children"])
    root["parishes"] = sum(c["parishes"] for c in root["children"])
    root["rules"] = ("Books overlap 1900-1938 (start<=1938, end>=1900). Index = register type contains 'Index'. "
                     "Completed = listed in completed_books.csv. Each node has exactly one parent; ids are Matricula URL paths.")
    if unmatched:
        root["completed_entries_not_found"] = sorted(unmatched)
    (OUT / "austria_hierarchy.json").write_text(json.dumps(root, ensure_ascii=False, indent=1), encoding="utf-8")

    tpl = (HERE / "dashboard_template.html").read_text(encoding="utf-8")
    d3js = (HERE / "vendor" / "d3.v7.8.5.min.js").read_text(encoding="utf-8")
    tpl = tpl.replace("<!--D3-->", "<script>" + d3js.replace("</script", "<\\/script") + "</script>")
    slim = {"n": root["name"], "k": root["counts"], "c": [
        {"n": c["name"], "t": c["collection_type"], "u": c["url"], "k": c["counts"], "c": [
            {"n": p["name"], "u": p["url"], "k": p["counts"],
             "b": [[b["archival_id"], b["register_type"], (b["date_start"][:4] + "–" + b["date_end"][:4]),
                    1 if b["status"] == "completed" else 0, b["url"]] for b in p["books"]]}
            for p in c["children"]]} for c in root["children"]]}
    tpl = tpl.replace("/*DATA*/null", json.dumps(slim, ensure_ascii=False, separators=(",", ":")))
    (OUT / "austria_non_index_dashboard.html").write_text(tpl, encoding="utf-8")
    package()
    k = root["counts"]
    print(f"{root['dioceses']} dioceses, {root['parishes']} parishes, {k['books_1900_1938']} books 1900-1938 "
          f"({k['non_index_books']} non-index, {k['index_books']} index); non-index completed "
          f"{k['non_index_completed']}, remaining {k['non_index_remaining']}"
          + (f"; {len(unmatched)} completed entries not found" if unmatched else ""))


if __name__ == "__main__":
    main()

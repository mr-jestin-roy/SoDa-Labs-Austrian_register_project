#!/usr/bin/env python3
"""Build census tables, a non-overlapping knowledge graph and an HTML tree view
from the crawl output (work/collections.json, work/census.jsonl).

Graph: Austria -> collection (diocese / church / archive) -> parish -> book.
Every node has exactly one parent; ids are URL paths, so they are unique.

Dedup rules (applied in this order, every case counted in the summary):
  1. Collection identity = its Matricula slug.
  2. Parish identity = its URL path (/de/oesterreich/<collection>/<parish>/).
     A parish listed twice, or crawled twice after a resume, becomes one node
     (the last crawl record wins). Parishes with the same NAME under different
     collections are different archives' holdings and stay separate nodes; they
     are listed as same-name pairs, not merged.
  3. Book identity = its URL path (percent-decoded). A book reached from two
     parish lists becomes one node attached to the parish whose path is a prefix
     of the book path (its canonical parent); otherwise the first parish seen.
     Signatures (archival IDs) are not globally unique, so they are attributes,
     not ids; signatures repeated inside one parish are reported.

Open-ended ranges: Matricula's server-side year filter misses some books whose range has no end
date (e.g. "1938 -"). When the full inventory (work/inventory.jsonl[.gz], crawl_inventory.py) is
present, every book with images that passes the same local overlap rule (crawl_census.in_scope, with
the date-label fallback) but is missing from the filtered crawl is added to its parish and listed in
added_open_ended_books.csv.
"""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
WORK, OUT = HERE / "work", HERE / "output"
BASE = "https://data.matricula-online.eu"


def kind_of(name):
    n = name.lower()
    if "griech" in n or "orth" in n:
        return "Orthodox church"
    if "ev." in n or "evang" in n:
        return "Protestant church"
    if "rk." in n or "diözesanarchiv" in n:
        return "Catholic diocese / archdiocese"
    return "State / provincial archive"


def is_index(register_type):
    return "index" in (register_type or "").lower()


def category(register_type):
    t = (register_type or "").lower()
    if "index" in t:
        return "index"
    hits = [c for c, keys in (("baptism", ("tauf", "geburt")), ("marriage", ("trau",)),
                              ("death", ("sterb", "tod", "begräb", "begrab", "toten")))
            if any(k in t for k in keys)]
    if len(hits) > 1:
        return "combined"
    return hits[0] if hits else "other"


def norm(path):
    p = unquote(unquote(path))
    return p if p.endswith("/") else p + "/"


def read_inventory():
    import gzip
    for f, op in ((WORK / "inventory.jsonl", open), (WORK / "inventory.jsonl.gz", gzip.open)):
        if f.exists():
            with op(f, "rt", encoding="utf-8") as fh:
                return {norm(json.loads(l)["parish_url"].replace(BASE, "")): json.loads(l) for l in fh}
    return {}


def add_from_inventory(recs):
    """Add in-range books (with images) that the server-filtered crawl missed. Returns [(pid, book)]."""
    from crawl_census import in_scope
    added = []
    for pid, inv in read_inventory().items():
        r = recs.get(pid)
        if r is None:
            continue
        have = {norm(b["book_path"]) for b in r["books"]}
        for b in inv["books"]:
            if b.get("has_images") and b.get("book_path") and norm(b["book_path"]) not in have and in_scope(b):
                b = dict(b, added_from_inventory=True)
                r["books"].append(b)
                have.add(norm(b["book_path"]))
                added.append((pid, b))
    return added


def added_rows(added, cols):
    where = {norm(p["url"].replace(BASE, "")): (c["slug"], c["name"], p["name"], p["slug"])
             for c in cols for p in c["parishes"]}
    return [(*where[pid], b) for pid, b in added]


def main():
    OUT.mkdir(exist_ok=True)
    cols = json.loads((WORK / "collections.json").read_text(encoding="utf-8"))
    recs = {}
    n_lines = 0
    for line in (WORK / "census.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        n_lines += 1
        recs[norm(r["parish_url"].replace(BASE, ""))] = r
    fails = []
    if (WORK / "failures.jsonl").exists():
        done = set(recs)
        for line in (WORK / "failures.jsonl").open(encoding="utf-8"):
            f = json.loads(line)
            if norm(f["parish_url"].replace(BASE, "")) not in done:
                fails.append(f)

    stats = Counter()
    stats["census_lines"] = n_lines
    added = add_from_inventory(recs)
    stats["books_added_from_inventory"] = len(added)
    nodes, edges = [], []
    root = "at"
    nodes.append({"id": root, "kind": "country", "label": "Österreich (Matricula)"})

    parish_rows, book_rows, col_rows = [], [], []
    seen_parish, book_parent = set(), {}
    type_counts = Counter()
    name_to_cols = defaultdict(set)
    sig_dupes = []
    tree = {"n": "Österreich", "c": []}

    # canonical parent per book: the parish whose path prefixes the book path, else the first parish seen
    owner = {}
    for c in cols:
        for p in c["parishes"]:
            pid = norm(p["url"].replace(BASE, ""))
            for b in (recs.get(pid) or {}).get("books", []):
                bid = norm(b["book_path"])
                if bid not in owner or (bid.startswith(pid) and not bid.startswith(owner[bid])):
                    owner[bid] = pid

    for c in cols:
        cid = f"/de/oesterreich/{c['slug']}/"
        nodes.append({"id": cid, "kind": "collection", "label": c["name"], "slug": c["slug"],
                      "collection_type": kind_of(c["name"]), "url": BASE + cid})
        edges.append({"source": root, "target": cid, "rel": "has_collection"})
        cstat = Counter()
        ct = {"n": c["name"], "s": c["slug"], "k": kind_of(c["name"]), "c": []}
        for p in c["parishes"]:
            pid = norm(p["url"].replace(BASE, ""))
            if pid in seen_parish:
                stats["parish_duplicates_merged"] += 1
                continue
            seen_parish.add(pid)
            name_to_cols[p["name"]].add(c["slug"])
            r = recs.get(pid)
            books = []
            if r:
                for b in r["books"]:
                    bid = norm(b["book_path"])
                    if owner.get(bid) != pid or bid in book_parent:
                        stats["book_duplicates_merged"] += 1
                        continue
                    book_parent[bid] = pid
                    books.append((bid, b))
            n_idx = sum(1 for _, b in books if is_index(b["register_type"]))
            nodes.append({"id": pid, "kind": "parish", "label": p["name"], "slug": p["slug"], "url": BASE + pid,
                          "books_1900_1938": len(books), "index_books": n_idx, "non_index_books": len(books) - n_idx,
                          "crawled": r is not None})
            edges.append({"source": cid, "target": pid, "rel": "has_parish"})
            sigs = Counter(b["signature"] for _, b in books)
            for s, k in sigs.items():
                if k > 1:
                    sig_dupes.append((c["slug"], p["slug"], s, k))
            pt = {"n": p["name"], "u": p["slug"], "c": []}
            for bid, b in books:
                is_idx = is_index(b["register_type"])
                type_counts[b["register_type"] or "(none)"] += 1
                nodes.append({"id": bid, "kind": "book", "label": b["name"], "archival_id": b["signature"],
                              "register_type": b["register_type"], "is_index": is_idx, "category": category(b["register_type"]),
                              "date_start": b["date_start"], "date_end": b["date_end"], "url": BASE + bid})
                edges.append({"source": pid, "target": bid, "rel": "has_book"})
                book_rows.append([c["slug"], c["name"], p["name"], p["slug"], b["signature"], b["name"],
                                  b["register_type"], "index" if is_idx else "non-index", category(b["register_type"]),
                                  b["date_start"], b["date_end"], b["date_label"], BASE + bid])
                pt["c"].append([b["signature"], b["register_type"], b["date_label"], 1 if is_idx else 0,
                                bid[len(pid):].strip("/")])
            ct["c"].append(pt)
            parish_rows.append([c["slug"], c["name"], p["name"], p["slug"], BASE + pid, "yes" if r else "NO",
                                len(books), n_idx, len(books) - n_idx,
                                len(r["undated_books"]) if r else "", "yes" if r and r["server_filter_fallback"] else ""])
            cstat["parishes"] += 1
            cstat["parishes_crawled"] += 1 if r else 0
            cstat["parishes_with_books"] += 1 if books else 0
            cstat["books"] += len(books)
            cstat["index"] += n_idx
            cstat["undated"] += len(r["undated_books"]) if r else 0
        col_rows.append([c["slug"], c["name"], kind_of(c["name"]), c.get("listed_parish_count"), cstat["parishes"],
                         cstat["parishes_crawled"], cstat["parishes_with_books"], cstat["books"], cstat["index"],
                         cstat["books"] - cstat["index"], cstat["undated"], BASE + cid])
        tree["c"].append(ct)

    # ---- validate non-overlap ----
    ids = [n["id"] for n in nodes]
    assert len(ids) == len(set(ids)), "duplicate node ids"
    parents = Counter(e["target"] for e in edges)
    assert all(v == 1 for v in parents.values()), "node with >1 parent"
    assert set(parents) == set(ids) - {root}, "orphan node"
    stats["nodes"] = len(nodes)
    stats["edges"] = len(edges)

    wcsv_rows = [[c, cn, pn, ps, b["signature"], b["name"], b["register_type"],
                  "index" if is_index(b["register_type"]) else "non-index", b["date_label"], b["date_start"],
                  b["date_end"] or "(open)", BASE + norm(b["book_path"])]
                 for c, cn, pn, ps, b in added_rows(added, cols)]

    def wcsv(name, header, rows):
        with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    wcsv("dioceses.csv", ["collection_slug", "collection_name", "collection_type", "parishes_listed_by_matricula",
                          "parishes", "parishes_crawled", "parishes_with_1900_1938_books", "books_1900_1938",
                          "index_books", "non_index_books", "undated_books_excluded", "url"], col_rows)
    wcsv("parishes.csv", ["collection_slug", "collection_name", "parish_name", "parish_slug", "parish_url", "crawled",
                          "books_1900_1938", "index_books", "non_index_books", "undated_books_excluded",
                          "server_filter_fallback"], parish_rows)
    wcsv("books_1900_1938.csv", ["collection_slug", "collection_name", "parish_name", "parish_slug", "archival_id",
                                 "book_name", "register_type", "index_flag", "category", "date_start", "date_end", "date_label",
                                 "book_url"], book_rows)
    wcsv("added_open_ended_books.csv", ["collection_slug", "collection_name", "parish_name", "parish_slug", "archival_id",
                                        "book_name", "register_type", "index_flag", "date_label", "date_start",
                                        "date_end", "book_url"], wcsv_rows)
    wcsv("register_types_1900_1938.csv", ["register_type", "index_flag", "category", "books"],
         [[t, "index" if is_index(t) else "non-index", category(t), n] for t, n in type_counts.most_common()])
    same_name = sorted((n, ";".join(sorted(s))) for n, s in name_to_cols.items() if len(s) > 1)
    wcsv("parish_same_name_across_collections.csv", ["parish_name", "collections"], same_name)
    wcsv("signature_repeats_within_parish.csv", ["collection_slug", "parish_slug", "archival_id", "times"], sig_dupes)
    (OUT / "knowledge_graph.json").write_text(json.dumps({
        "description": "Matricula Austria, books overlapping 1900-1938. Tree: country -> collection -> parish -> book.",
        "rules": __doc__, "nodes": nodes, "edges": edges}, ensure_ascii=False), encoding="utf-8")

    tot_b = sum(r[7] for r in col_rows)
    tot_i = sum(r[8] for r in col_rows)
    summary = {
        "collections": len(cols), "parishes": sum(r[4] for r in col_rows),
        "parishes_listed_by_matricula": sum(r[3] or 0 for r in col_rows),
        "parishes_crawled": sum(r[5] for r in col_rows), "parishes_failed": len(fails),
        "parishes_with_1900_1938_books": sum(r[6] for r in col_rows),
        "books_1900_1938": tot_b, "index_books": tot_i, "non_index_books": tot_b - tot_i,
        "undated_books_excluded": sum(r[10] for r in col_rows),
        "register_types": dict(type_counts.most_common()),
        "categories": dict(Counter(category(t) for t in type_counts.elements()).most_common()),
        "parishes_with_same_name_in_other_collection": len(same_name),
        "signature_repeats_within_parish": len(sig_dupes),
        **stats,
    }
    nolist = Counter()
    for r in recs.values():
        if r["server_rows"] == 0:
            nolist[r["region_slug"]] += 1
    summary["parishes_with_no_book_list_on_matricula"] = dict(nolist.most_common())
    summary["parishes_server_filter_fallback"] = sum(1 for r in recs.values() if r["server_filter_fallback"])
    summary["notes"] = ("Tirol (Tiroler Landesarchiv) parish pages on Matricula carry no book list; their images are hosted at "
                        "matriken.tirol.gv.at, so Tirol has 0 books here. noela and daw list no books overlapping 1900-1938.")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    if fails:
        wcsv("failed_parishes.csv", ["collection_slug", "parish_url", "error"],
             [[f["region_slug"], f["parish_url"], f["error"]] for f in fails])

    html = (HERE / "graph_template.html").read_text(encoding="utf-8")
    d3js = (HERE / "vendor" / "d3.v7.8.5.min.js").read_text(encoding="utf-8")
    html = html.replace('<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.8.5/d3.min.js"></script>',
                        "<script>" + d3js.replace("</script", "<\\/script") + "</script>")
    html = html.replace("/*DATA*/null", json.dumps(tree, ensure_ascii=False, separators=(",", ":")))
    html = html.replace("/*SUMMARY*/null", json.dumps(summary, ensure_ascii=False))
    (OUT / "austria_1900_1938_graph.html").write_text(html, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Austria -> diocese/collection -> parish hierarchy with book counts and
completion status, plus the non-index-books dashboard.

Inputs:  output/knowledge_graph.json (from build_census.py),
         <repo>/Parish Graph Dashboard/pipeline_status.json (live stages, written by sync_status.py) and
         <repo>/Parish Graph Dashboard/completed_books.csv (manual override: a book listed there as
         completed counts as complete whatever the live status says; key = book_path).
Outputs: output/austria_hierarchy.json, output/austria_non_index_dashboard.html

Two things are kept apart at every level:
  catalogue  - what Matricula lists (all years, from output/inventory_summary.json): books, index /
               non-index, before 1900 / covering 1900-1938 / after 1938, catalogue-only (no images).
  processing - the 1900-1938 books with images (the targets) on the status ladder
               Discovered -> Inventory complete -> Downloaded -> Validated -> OCR complete ->
               Decision complete -> QA complete (-> Parish complete).
               Decision complete = all per-half xlsx written and the book's surname CSV exists;
               QA complete = the per-spread Excel verification ran and every expected spread and surname cell is
               present (needs_review spreads are listed, not blocking), or the manual override.
A book's level is the last ladder step it reached without a gap. A parish's level is the lowest
level among its targets, so a parish with 5 of 20 books downloaded is "Inventory complete", never
"Downloaded". A parish is complete only when every target is QA complete.
Scope: targets are the non-index 1900-1938 books with images; index books are targets only in the parishes
listed in sync_sources.json "scope" (Pernegg). Elsewhere index books are shown as "Out of scope" catalogue
info and never block completion or count in any progress denominator.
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
            "books_all.csv", "inventory_summary.json", "level1_dioceses.csv", "added_open_ended_books.csv"]


def package():
    """Copy the deliverables into <repo>/Parish Graph Dashboard/."""
    import shutil
    PACKAGE.mkdir(exist_ok=True)
    for name in PACKAGED:
        src, dst = OUT / name, PACKAGE / name
        if src.exists() and (not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime
                             or src.stat().st_size != dst.stat().st_size):
            shutil.copy2(src, dst)
    if not (PACKAGE / "completed_books.csv").exists():  # the package copy is the one people edit
        shutil.copy2(HERE / "completed_books.csv", PACKAGE / "completed_books.csv")


LADDER = ["discovered", "inventoried", "downloaded", "validated", "ocr", "decision", "qa"]
LADDER_LABEL = {"discovered": "Discovered", "inventoried": "Inventory complete", "downloaded": "Downloaded",
                "validated": "Validated", "ocr": "OCR complete", "decision": "Decision complete",
                "qa": "QA complete", "complete": "Parish complete", "none": "No in-scope books",
                "out_of_scope": "Out of scope"}
SUM_KEYS = ["books_1900_1938", "books_1900_1938_all", "out_of_scope", "index_books", "non_index_books", "non_index_completed", "non_index_remaining",
            "in_pipeline", "complete", "download_failed", "running", "images_expected", "images_on_disk",
            "images_failed", "halves", "halves_ocr", "halves_written", "halves_flagged", "review_rows",
            "surname_books", "surname_occurrences", "surname_attested", "surname_possible_misread",
            "surname_new_or_rare", "spread_qa_books", "spreads", "spreads_aligned", "spreads_needs_review"] + \
           [f"reached_{k}" for k in LADDER]
INV_KEYS = ["books_all", "books_with_images", "catalogue_only", "index_books_all", "non_index_books_all",
            "before_1900", "covers_1900_1938", "after_1938", "undated", "covers_1900_1938_with_images"]


def book_status(bid, live, manual):
    """Ladder status of one target book: live snapshot, then the manual override."""
    b = live.get(bid)
    st = {"level": "discovered", "stage": "todo", "complete": False, "manual": False, "running": None,
          "ladder": {k: k == "discovered" for k in LADDER}}
    if b and "ladder" in b:
        st.update(level=b["level"], stage=b["stage"], complete=b["complete"], running=b.get("running"),
                  ladder=b["ladder"], validation=b.get("validation"), purged=b.get("purged"),
                  download=b.get("download"), ocr=b.get("ocr"), qa=b.get("qa"), loc=b.get("loc"),
                  mac=b.get("mac"), runtime=b.get("runtime"), surnames=b.get("surnames"),
                  spread_qa=b.get("spread_qa"), decision_state=b.get("decision_state"))
    if bid in manual:
        st.update(level="qa", stage="complete", complete=True, manual=True, ladder={k: True for k in LADDER})
    return st


def tally(c, st):
    """Processing counts; called for in-scope books only (books_1900_1938 = in-scope targets)."""
    c["books_1900_1938"] += 1
    c["in_pipeline"] += st["level"] != "discovered" or bool(st.get("download"))
    c["complete"] += st["complete"]
    c["running"] += bool(st.get("running"))
    for k in LADDER:
        c[f"reached_{k}"] += bool(st["ladder"].get(k)) and LADDER.index(k) <= LADDER.index(st["level"])
    d, o, q = st.get("download") or {}, st.get("ocr") or {}, st.get("qa") or {}
    c["download_failed"] += d.get("state") == "failed"
    c["images_expected"] += d.get("images_expected") or 0
    c["images_on_disk"] += d.get("images_on_disk") or 0
    c["images_failed"] += d.get("failed") or 0
    c["halves"] += o.get("halves_total") or 0
    c["halves_ocr"] += o.get("halves_done") or 0
    c["halves_written"] += q.get("halves_written") or 0
    c["halves_flagged"] += o.get("flagged_after_retry") or 0
    c["review_rows"] += q.get("review_rows") or 0
    sn, sp = st.get("surnames") or {}, st.get("spread_qa") or {}
    c["surname_books"] += bool(sn)
    c["surname_occurrences"] += sn.get("occurrences") or 0
    c["surname_attested"] += sn.get("attested") or 0
    c["surname_possible_misread"] += sn.get("possible_misread") or 0
    c["surname_new_or_rare"] += sn.get("new_or_rare") or 0
    c["spread_qa_books"] += bool(sp)
    c["spreads"] += sp.get("spreads") or 0
    c["spreads_aligned"] += sp.get("aligned") or 0
    c["spreads_needs_review"] += sp.get("needs_review") or 0


def group_level(c, inventoried=True):
    """Lowest ladder level reached by all targets (parish / diocese / country)."""
    n = c["books_1900_1938"]
    if n == 0:
        return "none"
    if c["complete"] == n:
        return "complete"
    level = "discovered"
    for k in LADDER:
        ok = inventoried if k == "inventoried" else c[f"reached_{k}"] == n
        if not ok:
            break
        level = k
    return level


def main():
    OUT.mkdir(exist_ok=True)
    src_of = lambda name: OUT / name if (OUT / name).exists() else PACKAGE / name   # works from the package alone
    kg = json.loads(src_of("knowledge_graph.json").read_text(encoding="utf-8"))
    invp = src_of("inventory_summary.json")
    inv = json.loads(invp.read_text(encoding="utf-8")) if invp.exists() else {"collections": {}, "parishes": {}}
    manual = {}
    src = PACKAGE / "completed_books.csv" if (PACKAGE / "completed_books.csv").exists() else HERE / "completed_books.csv"
    with src.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if (r.get("status") or "").strip().lower() == "completed":
                manual[norm(r["book_path"])] = r.get("note", "")
    snap = json.loads((PACKAGE / "pipeline_status.json").read_text(encoding="utf-8")) \
        if (PACKAGE / "pipeline_status.json").exists() else {}
    live = snap.get("books", {})
    nodes = {n["id"]: n for n in kg["nodes"]}
    kids = {}
    for e in kg["edges"]:
        kids.setdefault(e["source"], []).append(e["target"])
    unmatched = set(manual)
    scfg = json.loads((HERE / "sync_sources.json").read_text(encoding="utf-8")).get("scope", {}) \
        if (HERE / "sync_sources.json").exists() else {}
    idx_scope = {norm(x) for x in scfg.get("index_in_scope_parishes", [])}
    zero = lambda: {k: 0 for k in SUM_KEYS}
    izero = lambda: {k: 0 for k in INV_KEYS}

    def add(a, b):
        for k in a:
            a[k] += b[k]

    root = {"id": "at", "name": nodes["at"]["label"], "kind": "country", "counts": zero(), "inventory": izero(),
            "children": []}
    for cid in kids.get("at", []):
        cn = nodes[cid]
        slug = cid.strip("/").split("/")[-1]
        ci = inv["collections"].get(slug, {})
        col = {"id": cid, "slug": slug, "name": cn["label"], "kind": "diocese", "collection_type": cn["collection_type"],
               "url": cn["url"], "counts": zero(), "inventory": {k: ci.get(k, 0) for k in INV_KEYS},
               "parishes": 0, "parishes_with_records": ci.get("parishes_with_records"),
               "parishes_inventoried": ci.get("parishes_inventoried", 0),
               "year_min": ci.get("year_min"), "year_max": ci.get("year_max"),
               "parishes_complete": 0, "parishes_in_progress": 0, "children": []}
        for pid in kids.get(cid, []):
            pn = nodes[pid]
            pi = inv["parishes"].get(pid, {})
            c = zero()
            books, idx_books = [], []
            for bid in kids.get(pid, []):
                b = nodes[bid]
                st = book_status(bid, live, manual)
                unmatched.discard(bid)
                c["books_1900_1938_all"] += 1
                in_scope = not b["is_index"] or norm(pid) in idx_scope
                if in_scope:
                    tally(c, st)
                else:
                    c["out_of_scope"] += 1
                row = {"id": bid, "archival_id": b["archival_id"], "name": b["label"],
                       "register_type": b["register_type"], "category": b.get("category", ""),
                       "date_start": b["date_start"], "date_end": b["date_end"], "url": b["url"],
                       "status": "completed" if st["complete"] else "todo", "in_scope": in_scope,
                       "level": st["level"] if in_scope else "out_of_scope", "pipeline": st}
                if b["is_index"]:
                    c["index_books"] += 1
                    idx_books.append(row)
                    continue
                c["non_index_books"] += 1
                c["non_index_completed" if st["complete"] else "non_index_remaining"] += 1   # all non-index are in scope
                books.append(row)
            lvl = group_level(c, bool(pi.get("inventoried")))
            par = {"id": pid, "name": pn["label"], "kind": "parish", "collection": slug, "url": pn["url"],
                   "inventory": {k: pi.get(k, 0) for k in INV_KEYS},
                   "inventoried": bool(pi.get("inventoried")), "year_min": pi.get("year_min"),
                   "year_max": pi.get("year_max"), "counts": c, "level": lvl, "level_label": LADDER_LABEL[lvl],
                   "status": "complete" if lvl == "complete" else "none" if lvl == "none" else
                             "in_progress" if c["in_pipeline"] else "todo",
                   "surnames_summary": (snap.get("parish_surnames") or {}).get(pid),
                   "books": books, "index_book_list": idx_books}
            col["children"].append(par)
            col["parishes"] += 1
            col["parishes_complete"] += par["status"] == "complete"
            col["parishes_in_progress"] += par["status"] == "in_progress"
            add(col["counts"], c)
        col["level"] = group_level(col["counts"], col["parishes_inventoried"] == col["parishes"])
        col["status"] = "complete" if col["level"] == "complete" else "in_progress" if col["counts"]["in_pipeline"] else "todo"
        root["children"].append(col)
        add(root["counts"], col["counts"])
        add(root["inventory"], col["inventory"])
    root["dioceses"] = len(root["children"])
    root["parishes"] = sum(c["parishes"] for c in root["children"])
    root["parishes_with_records"] = sum(c["parishes_with_records"] or 0 for c in root["children"])
    root["parishes_complete"] = sum(c["parishes_complete"] for c in root["children"])
    root["parishes_in_progress"] = sum(c["parishes_in_progress"] for c in root["children"])
    root["level"] = group_level(root["counts"], all(c["parishes_inventoried"] == c["parishes"] for c in root["children"]))
    root["status"] = "complete" if root["level"] == "complete" else "in_progress"
    root["ladder"] = [LADDER_LABEL[k] for k in LADDER] + [LADDER_LABEL["complete"]]
    root["rules"] = (__doc__.split("Two things are kept apart")[1].strip() + " Targets = in-scope books (see Scope) with images whose "
                     "date range overlaps 1900-1938. " + inv.get("rules", ""))
    root["pipeline_snapshot"] = {k: snap.get(k) for k in ("synced_at", "vm_time", "stale", "last_error")} if snap else None
    if unmatched:
        root["completed_entries_not_found"] = sorted(unmatched)
    (OUT / "austria_hierarchy.json").write_text(json.dumps(root, ensure_ascii=False, indent=1), encoding="utf-8")

    def slim_inv(x, extra):
        i = x["inventory"]
        return {"all": i["books_all"], "img": i["books_with_images"], "cat": i["catalogue_only"],
                "idx": i["index_books_all"], "nidx": i["non_index_books_all"], "b19": i["before_1900"],
                "cov": i["covers_1900_1938"], "a38": i["after_1938"], "und": i["undated"],
                "y0": x.get("year_min"), "y1": x.get("year_max"), **extra}

    def slim_book(b, idx):
        p = b["pipeline"]
        det = None
        if p.get("download") or p.get("ocr") or p["manual"]:
            d, o, q = p.get("download") or {}, p.get("ocr") or {}, p.get("qa") or {}
            loc, mac, rt = p.get("loc") or {}, p.get("mac") or {}, p.get("runtime") or {}
            det = {"dl": [d.get("state"), d.get("images_on_disk"), d.get("images_expected"), d.get("failed") or 0,
                          1 if p.get("purged") else 0],
                   "o": [o.get("state"), o.get("halves_done"), o.get("halves_total"), o.get("flagged_after_retry"),
                         o.get("halves_missing")],
                   "q": [q.get("state"), q.get("halves_written"), q.get("review_rows")],
                   "loc": [loc.get("raw"), loc.get("ocr"), loc.get("xlsx"), loc.get("xlsx_files"),
                           loc.get("decision_csv") or [], mac.get("xlsx"), mac.get("decision_csv") or []],
                   "v": p.get("validation"), "rt": [rt.get("ocr_min"), rt.get("decision_min"), rt.get("ocr_halves_per_h")],
                   "run": p.get("running"), "m": 1 if p["manual"] else 0, "ds": p.get("decision_state")}
            sn, sp = p.get("surnames"), p.get("spread_qa")
            if sn:
                det["s"] = [sn.get("occurrences"), sn.get("attested"), sn.get("possible_misread"), sn.get("new_or_rare"),
                            sn.get("source") or "vm"]
            if sp:
                det["sp"] = [sp.get("spreads"), sp.get("aligned"), sp.get("needs_review"), sp.get("missing"),
                             sp.get("verify_failed"), sp.get("file")]
        return [b["archival_id"], b["register_type"], b["date_start"][:4] + "–" + b["date_end"][:4],
                b["level"], b["url"], idx, det, b["category"], 1 if p["complete"] and b["in_scope"] else 0,
                1 if b["in_scope"] else 0]

    tpl = (HERE / "dashboard_template.html").read_text(encoding="utf-8")
    d3js = (HERE / "vendor" / "d3.v7.8.5.min.js").read_text(encoding="utf-8")
    tpl = tpl.replace("<!--D3-->", "<script>" + d3js.replace("</script", "<\\/script") + "</script>")
    slim = {"n": root["name"], "k": root["counts"], "lv": root["level"],
            "inv": slim_inv(root, {"pr": root["parishes_with_records"]}),
            "c": [{"n": c["name"], "s": c["slug"], "t": c["collection_type"], "u": c["url"], "k": c["counts"],
                   "lv": c["level"], "pc": c["parishes_complete"], "pi": c["parishes_in_progress"],
                   "inv": slim_inv(c, {"pr": c["parishes_with_records"], "pinv": c["parishes_inventoried"]}),
                   "c": [{"n": p["name"], "u": p["url"], "k": p["counts"], "lv": p["level"], "s": p["status"],
                          **({"ss": {k: p["surnames_summary"].get(k) for k in ("generated", "distinct_forms", "occurrences")}}
                             if p.get("surnames_summary") else {}),
                          "inv": slim_inv(p, {"ok": 1 if p["inventoried"] else 0}),
                          "b": [slim_book(b, 0) for b in p["books"]] + [slim_book(b, 1) for b in p["index_book_list"]]}
                         for p in c["children"]]} for c in root["children"]],
            "pc": root["parishes_complete"], "pi": root["parishes_in_progress"],
            "rt": {k: snap.get(k) for k in ("synced_at", "vm_time", "stale", "last_error", "runtime")} if snap else None,
            "built": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds")}
    tpl = tpl.replace("/*DATA*/null", json.dumps(slim, ensure_ascii=False, separators=(",", ":")))
    (OUT / "austria_non_index_dashboard.html").write_text(tpl, encoding="utf-8")
    level1_csv(root)
    package()
    k = root["counts"]
    print(f"{root['dioceses']} dioceses, {root['parishes']} parishes; 1900-1938 books {k['books_1900_1938_all']}, "
          f"out of scope {k['out_of_scope']}, targets {k['books_1900_1938']} "
          + ", ".join(f"{x} {k['reached_' + x]}" for x in LADDER)
          + f"; complete {k['complete']}; parishes complete {root['parishes_complete']}, in progress {root['parishes_in_progress']}"
          + (f"; {len(unmatched)} completed entries not found" if unmatched else ""))


def level1_csv(root):
    """Level 1 table: one row per diocese / collection."""
    cols = ["collection", "name", "type", "parishes", "parishes_with_records", "books_all_years", "books_with_images",
            "catalogue_only", "index_books", "non_index_books", "covers_1900_1938", "before_1900", "after_1938",
            "undated", "books_1900_1938_with_images", "out_of_scope_index", "targets_in_scope", "downloaded", "validated", "ocr_complete", "decision_complete",
            "qa_complete", "parishes_complete", "level", "surname_books", "surname_occurrences", "attested",
            "possible_misread", "new_or_rare", "spreads_aligned", "spreads_needs_review"]
    with (OUT / "level1_dioceses.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for c in sorted(root["children"], key=lambda c: -c["inventory"]["books_all"]):
            i, k = c["inventory"], c["counts"]
            w.writerow([c["slug"], c["name"], c["collection_type"], c["parishes"], c["parishes_with_records"],
                        i["books_all"], i["books_with_images"], i["catalogue_only"], i["index_books_all"],
                        i["non_index_books_all"], i["covers_1900_1938"], i["before_1900"], i["after_1938"],
                        i["undated"], k["books_1900_1938_all"], k["out_of_scope"], k["books_1900_1938"], k["reached_downloaded"], k["reached_validated"],
                        k["reached_ocr"], k["reached_decision"], k["reached_qa"], c["parishes_complete"],
                        LADDER_LABEL[c["level"]], k["surname_books"], k["surname_occurrences"], k["surname_attested"],
                        k["surname_possible_misread"], k["surname_new_or_rare"], k["spreads_aligned"],
                        k["spreads_needs_review"]])


if __name__ == "__main__":
    main()

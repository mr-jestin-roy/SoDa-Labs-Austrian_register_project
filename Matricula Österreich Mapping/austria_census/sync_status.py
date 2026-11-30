#!/usr/bin/env python3
"""Pull live pipeline status from the GPU VM (read-only, over ssh), write a local
snapshot and rebuild the Parish Graph Dashboard.

    python3 sync_status.py              # one sync + rebuild
    python3 sync_status.py --every 600  # keep syncing every 10 minutes (Ctrl-C to stop)
    python3 sync_status.py --offline    # rebuild from the last snapshot, no ssh

What it reads on the VM (see sync_sources.json); nothing on the VM is written,
started or stopped. SQLite files are opened with mode=ro.
  - download status CSVs  /mnt/matricula/<collection>/download_status.csv
  - OCR state DBs         /mnt/matricula/<collection>[/<parish>]/work/state.sqlite (table halves)
  - legacy Pernegg run    /mnt/pernegg/{work/state.sqlite, download.log, raw/}

Writes <repo>/Parish Graph Dashboard/pipeline_status.json (per-book stages + runtime),
appends one line to pipeline_history.csv, then runs build_hierarchy.py.
If ssh fails the previous snapshot is kept (marked stale) and the dashboard is still rebuilt.
Safe to run repeatedly: a lock file stops two syncs overlapping; files are replaced atomically.
"""
import argparse
import csv
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent.parent / "Parish Graph Dashboard"
SNAP = PACKAGE / "pipeline_status.json"
HIST = PACKAGE / "pipeline_history.csv"

# Readers for the decision-model outputs; used on the VM (inside REMOTE) and on the Mac copies.
SHARED = r'''
def qa_books(path):
    """surnames_v2/qa_report.json -> {sig: per-book surname results}."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        rep = json.load(fh)
    res = {}
    for b in rep.get("books", []):
        o = b.get("outcomes") or {}
        res[str(b.get("book"))] = {"report": path, "occurrences": b.get("surname_occurrences"),
                                   "attested": o.get("attested", 0), "possible_misread": o.get("possible_misread", 0),
                                   "new_or_rare": o.get("new_or_rare", 0),
                                   "stoplist_removals": b.get("stoplist_removals"),
                                   "flagged_halves": b.get("flagged_halves_after_retry"),
                                   "halves_expected": b.get("halves_expected"), "xlsx_present": b.get("xlsx_present"),
                                   "missing_at_source": len(b.get("raw_missing_at_source") or [])}
    return res

def parish_summary(path):
    """surnames_v2/summary.json -> parish totals (distinct forms can't be summed from books)."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        s = json.load(fh)
    return {"file": path, "generated": s.get("generated"), "occurrences": s.get("occurrences"),
            "distinct_forms": s.get("distinct_forms"), "parish_lexicon_forms": s.get("parish_lexicon_forms"),
            "by_form": s.get("outcomes_by_form"), "by_occurrence": s.get("outcomes_by_occurrence")}

def spread_rows(path):
    """xlsx_spreads/QA_book_summary.csv -> {sig: per-spread Excel QA counts}."""
    if not os.path.exists(path):
        return {}
    num = lambda v: int(v) if str(v).strip().lstrip("-").isdigit() else None
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return {r["sig"]: {"file": path, "spreads": num(r.get("spread_files")), "single_pages": num(r.get("single_pages")),
                           "aligned": num(r.get("aligned")), "needs_review": num(r.get("needs_review")),
                           "missing": num(r.get("missing")), "verify_failed": num(r.get("verify_failed")),
                           "entries": num(r.get("entries")), "images": num(r.get("images")),
                           "missing_labels": r.get("missing_labels") or "",
                           "surname_items": num(r.get("surname_items")),
                           "surname_items_placed": num(r.get("surname_items_placed"))} for r in csv.DictReader(fh)}
'''
exec(SHARED, globals())

# Runs on the VM via `python3 -` (stdlib only, read-only).
REMOTE = r'''
import csv, glob, json, os, re, sqlite3, sys, time
cfg = json.loads(sys.argv[1])
out = {"host_time": time.time(), "downloads": [], "ocr": [], "errors": []}

def ro(p):
    return sqlite3.connect("file:%s?mode=ro" % p, uri=True, timeout=15)

#SHARED#

for pat in cfg["download_status_globs"]:
    for f in sorted(glob.glob(pat)):
        try:
            with open(f, newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            out["downloads"].append({"file": f, "collection": os.path.basename(os.path.dirname(f)),
                                     "mtime": os.path.getmtime(f), "rows": rows})
        except Exception as e:
            out["errors"].append("%s: %s" % (f, e))

for s in cfg["legacy"]:                      # older layout: download.log + raw/<prefix><sig>/
    rows = {}
    try:
        for ln in open(s["download_log"], encoding="utf-8", errors="replace"):
            m = re.match(r"\[([^\]]+)\] done: (\d+) on disk, (\d+) failed", ln)
            if m:
                rows.setdefault(m.group(1), {})["done"] = (int(m.group(2)), int(m.group(3)))
                continue
            m = re.match(r"\[([^\]]+)\] (.*): (\d+) images", ln)
            if m:
                rows.setdefault(m.group(1), {})["expected"] = int(m.group(3))
        for sig, r in rows.items():
            d = os.path.join(s["raw_dir"], s["raw_prefix"] + sig)
            on_disk = sum(1 for x in os.listdir(d) if x.lower().endswith((".jpg", ".jpeg", ".png"))) if os.path.isdir(d) else 0
            nbytes = sum(os.path.getsize(os.path.join(d, x)) for x in os.listdir(d)) if os.path.isdir(d) else 0
            done, failed = r.get("done", (None, 0))
            out["downloads"].append({"file": s["download_log"], "collection": s["collection"], "legacy": True, "rows": [{
                "parish_slug": s["parish"], "archival_id": sig, "images_expected": r.get("expected", ""),
                "images_on_disk": on_disk, "failed": failed, "bytes": nbytes,
                "status": "done" if done is not None else "downloading"}]})
    except Exception as e:
        out["errors"].append("%s: %s" % (s.get("download_log"), e))

dbs = [(s["state_db"], s["collection"], s["parish"]) for s in cfg["legacy"]]
for pat in cfg["ocr_db_globs"]:
    for f in sorted(glob.glob(pat)):
        parts = f.split("/")
        i = parts.index("work")
        rel = parts[3:i] if parts[1:3] == ["mnt", "matricula"] else parts[1:i]
        dbs.append((f, rel[0] if rel else "", rel[1] if len(rel) > 1 else ""))
seen = set()
for f, coll, parish in dbs:
    if f in seen or not os.path.exists(f):
        continue
    seen.add(f)
    try:
        c = ro(f)
        books = {}
        for sig, st, n, flag, retr, tok, o0, o1, rev, u0, u1 in c.execute(
                "select sig, status, count(*), sum(flags_final is not null and flags_final not in ('', '[]')), "
                "sum(retried), sum(completion_tokens), min(ocr_start), max(ocr_end), sum(n_review), "
                "min(updated), max(updated) from halves group by sig, status"):
            b = books.setdefault(sig, {"status": {}, "flagged": 0, "retried": 0, "tokens": 0,
                                       "ocr_start": None, "ocr_end": None, "review_rows": 0,
                                       "written_first": None, "written_last": None})
            if st == "written":
                b["written_first"], b["written_last"] = u0, u1
            b["status"][st] = n
            b["flagged"] += flag or 0
            b["retried"] += retr or 0
            b["tokens"] += tok or 0
            b["review_rows"] += rev or 0
            if o0 is not None:
                b["ocr_start"] = o0 if b["ocr_start"] is None else min(b["ocr_start"], o0)
            if o1 is not None:
                b["ocr_end"] = o1 if b["ocr_end"] is None else max(b["ocr_end"], o1)
        runs = []
        for rid, t0, t1, args in c.execute("select id, started, ended, args from runs order by id"):
            hi = t1 or out["host_time"]
            n_ocr, a, z = c.execute("select count(*), min(ocr_start), max(ocr_end) from halves "
                                     "where ocr_start >= ? and ocr_start <= ?", (t0, hi)).fetchone()
            n_wr, wa, wz = c.execute("select count(*), min(updated), max(updated) from halves "
                                      "where status = 'written' and updated >= ? and updated <= ?", (t0, hi)).fetchone()
            runs.append({"id": rid, "started": t0, "ended": t1, "args": json.loads(args or "{}"),
                         "ocr_halves": n_ocr, "ocr_first": a, "ocr_last": z,
                         "written_halves": n_wr, "written_first": wa, "written_last": wz})
        last = c.execute("select max(updated) from halves").fetchone()[0]
        recent = c.execute("select count(*) from halves where status = 'written' and updated >= ?",
                           (out["host_time"] - 600,)).fetchone()[0]
        recent_ocr = c.execute("select count(*) from halves where ocr_end >= ?", (out["host_time"] - 600,)).fetchone()[0]
        c.close()
        root = os.path.dirname(os.path.dirname(f))
        legacy = next((s for s in cfg["legacy"] if s["state_db"] == f), None)
        dec_files, surn, spread, psum = [], {}, {}, None
        for dd in cfg.get("decision_dirs", []):
            dd = dd.format(root=root)
            for dp, _, fs in os.walk(dd):
                dec_files += [os.path.join(dp, x) for x in fs if x.lower().endswith("_surnames.csv")]
            try:
                surn.update(qa_books(os.path.join(dd, "qa_report.json")))
                psum = psum or parish_summary(os.path.join(dd, "summary.json"))
            except Exception as e:
                out["errors"].append("%s: %s" % (dd, e))
        for sp in cfg.get("spread_qa", []):
            try:
                spread.update(spread_rows(sp.format(root=root)))
            except Exception as e:
                out["errors"].append("%s: %s" % (sp, e))
        def cnt(d, ext=None):
            if not os.path.isdir(d):
                return None
            return sum(1 for x in os.listdir(d) if ext is None or x.lower().endswith(ext))
        for sig, b in books.items():
            raw = (os.path.join(legacy["raw_dir"], legacy["raw_prefix"] + sig) if legacy else
                   os.path.join("/mnt/matricula", coll, "raw", parish, sig))
            loc = {"raw": raw, "raw_images": cnt(raw, (".jpg", ".jpeg", ".png")),
                   "halves": os.path.join(root, "halves", sig), "halves_files": cnt(os.path.join(root, "halves", sig)),
                   "ocr": os.path.join(root, "work", "ocr", sig), "ocr_files": cnt(os.path.join(root, "work", "ocr", sig)),
                   "xlsx": os.path.join(root, "out", "xlsx", sig), "xlsx_files": cnt(os.path.join(root, "out", "xlsx", sig), ".xlsx"),
                   "decision_csv": [x for x in dec_files if re.search(r"(^|[^0-9A-Za-z])" + re.escape(sig) + r"([^0-9A-Za-z]|$)", os.path.basename(x))]}
            b["loc"] = loc
            b["surnames"] = surn.get(sig)
            b["spread_qa"] = spread.get(sig)
        out["ocr"].append({"db": f, "collection": coll, "parish": parish, "books": books, "runs": runs,
                           "surnames_summary": psum,
                           "last_update": last, "written_last_10min": recent, "ocr_last_10min": recent_ocr})
    except Exception as e:
        out["errors"].append("%s: %s" % (f, e))
print(json.dumps(out))
'''.replace("#SHARED#", SHARED)


def norm(p):
    p = unquote(unquote(urlparse(p.strip()).path if p.strip().startswith("http") else p.strip()))
    return p if p.endswith("/") else p + "/"


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).astimezone().isoformat(timespec="seconds") if t else None


def to_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def pull(cfg):
    remote_cfg = {k: cfg.get(k, []) for k in ("download_status_globs", "ocr_db_globs", "legacy", "decision_dirs", "spread_qa")}
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", cfg["host"],
           "python3 - " + "'" + json.dumps(remote_cfg).replace("'", "'\\''") + "'"]
    r = subprocess.run(cmd, input=REMOTE, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"ssh exit {r.returncode}: {r.stderr.strip()[-400:]}")
    return json.loads(r.stdout)


def census_index():
    kg = json.loads((HERE / "output" / "knowledge_graph.json").read_text(encoding="utf-8"))
    books, by_parish, by_coll = {}, {}, {}
    nodes = {n["id"]: n for n in kg["nodes"]}
    for e in kg["edges"]:
        b = nodes[e["target"]]
        if b["kind"] != "book":
            continue
        pid = e["source"]
        coll = pid.strip("/").split("/")[2]
        books[b["id"]] = {"parish": pid, "is_index": b["is_index"]}
        by_parish[(pid, b["archival_id"])] = b["id"]
        by_coll.setdefault((coll, b["archival_id"]), []).append(b["id"])
    return books, by_parish, by_coll


def derive(raw, cfg):
    books, by_parish, by_coll = census_index()
    snap = {"books": {}, "unmatched": []}

    def find(coll, parish, aid, url=None):
        if url and norm(url) in books:
            return norm(url)
        if parish:
            bid = by_parish.get((f"/de/oesterreich/{coll}/{parish}/", aid))
            if bid:
                return bid
        hits = by_coll.get((coll, aid), [])
        return hits[0] if len(hits) == 1 else None

    def slot(bid):
        return snap["books"].setdefault(bid, {"is_index": books[bid]["is_index"]})

    sig_parish = {}                      # (collection, archival_id) -> parish slug, from the download lists
    for src in raw["downloads"]:
        for r in src["rows"]:
            aid = (r.get("archival_id") or "").strip()
            bid = find(src["collection"], r.get("parish_slug"), aid, r.get("book_url"))
            if not bid:
                snap["unmatched"].append(f"download {src['collection']}/{r.get('parish_slug')}/{aid}")
                continue
            sig_parish[(src["collection"], aid)] = r.get("parish_slug")
            st = (r.get("status") or "").strip().lower() or "queued"
            slot(bid)["download"] = {"state": st, "purged_at": r.get("purged_at") or None,
                                     "images_in_book": to_int(r.get("images_in_book")),
                                     "images_expected": to_int(r.get("images_expected")),
                                     "images_on_disk": to_int(r.get("images_on_disk")),
                                     "failed": to_int(r.get("failed")) or 0, "bytes": to_int(r.get("bytes")),
                                     "started_at": r.get("started_at") or None, "finished_at": r.get("finished_at") or None}

    active_any = False
    for db in raw["ocr"]:
        live = db["last_update"] and raw["host_time"] - db["last_update"] < 900
        open_run = next((r for r in reversed(db["runs"]) if not r["ended"]), None)
        db["active"] = bool(live and open_run)
        active_any |= db["active"]
        for sig, b in db["books"].items():
            parish = db["parish"] or sig_parish.get((db["collection"], sig))
            bid = find(db["collection"], parish, sig)
            if not bid:
                snap["unmatched"].append(f"ocr {db['collection']}/{parish}/{sig}")
                continue
            s = b["status"]
            total = sum(n for k, n in s.items() if k not in ("missing", "skipped"))
            ocr_done = sum(s.get(k, 0) for k in ("ocr_done", "parsed", "decided", "written"))
            decided = s.get("decided", 0) + s.get("written", 0)
            written = s.get("written", 0)
            run_mode = (open_run or {}).get("args", {})
            ocr_running = db["active"] and not run_mode.get("decide_only") and (
                (run_mode.get("only_index") and books[bid]["is_index"]) or
                (run_mode.get("skip_index") and not books[bid]["is_index"]) or
                (not run_mode.get("only_index") and not run_mode.get("skip_index")))
            qa_running = db["active"] and not run_mode.get("ocr_only") and not (
                run_mode.get("skip_index") and books[bid]["is_index"]) and not (
                run_mode.get("only_index") and not books[bid]["is_index"])
            book = slot(bid)
            book["ocr"] = {"state": "done" if total and ocr_done == total else
                           "running" if ocr_done or ocr_running else "pending",
                           "halves_total": total, "halves_done": ocr_done, "halves_missing": s.get("missing", 0),
                           "flagged_after_retry": b["flagged"], "retried": b["retried"], "errors": s.get("ocr_error", 0),
                           "tokens": b["tokens"], "started": iso(b["ocr_start"]), "ended": iso(b["ocr_end"])}
            book["loc"] = b.get("loc")
            book["surnames"], book["spread_qa"] = b.get("surnames"), b.get("spread_qa")
            if db.get("surnames_summary") and parish:
                snap.setdefault("parish_surnames", {})[f"/de/oesterreich/{db['collection']}/{parish}/"] = db["surnames_summary"]
            book["runtime"] = {"ocr_min": round((b["ocr_end"] - b["ocr_start"]) / 60, 1) if b["ocr_start"] and b["ocr_end"] else None,
                               "decision_min": round((b["written_last"] - b["written_first"]) / 60, 1)
                               if b.get("written_first") and b.get("written_last") else None,
                               "ocr_halves_per_h": round(ocr_done / ((b["ocr_end"] - b["ocr_start"]) / 3600))
                               if b["ocr_start"] and b["ocr_end"] and b["ocr_end"] > b["ocr_start"] + 60 else None}
            book["qa"] = {"state": "done" if total and written == total else
                          "running" if (decided and decided < total) or (qa_running and ocr_done == total and written < total)
                          else "pending",
                          "halves_decided": decided, "halves_written": written, "errors": s.get("decide_error", 0),
                          "review_rows": b["review_rows"]}
            if "download" not in book:      # OCR state implies the images were there
                book["download"] = {"state": "done", "images_expected": None, "images_on_disk": None, "failed": 0}

    apply_mac(snap, cfg)

    snap["runtime"] = runtime(raw, cfg)
    snap["sources"] = {"downloads": sorted({s["file"] for s in raw["downloads"]}),
                       "ocr_dbs": [d["db"] for d in raw["ocr"]], "errors": raw["errors"]}
    return snap


LADDER = ["discovered", "inventoried", "downloaded", "validated", "ocr", "decision", "qa"]
DONE_DL = ("done", "ocr_done_purged", "purged")


def apply_mac(snap, cfg):
    """Merge the Mac copies into the snapshot and (re)compute every book's ladder.
    Also run offline, so copies that reach the Mac after the VM is gone still count."""
    mac = mac_copies(cfg)
    for bid, b in snap["books"].items():
        ladder(bid, b, mac["books"].get(bid, {}))
    for pid, s in mac["parishes"].items():
        snap.setdefault("parish_surnames", {}).setdefault(pid, s)


def qa_ok(sp, missing_at_source=0):
    """Spread-Excel QA passed: the verification ran, no spread failed it, every expected spread is there
    (except images that don't exist at the source) and every surname cell was placed (none lost).
    Spreads flagged needs_review are listed for manual checking but don't block completion."""
    if not sp or sp.get("spreads") is None:
        return False
    lost = (sp.get("surname_items") or 0) - (sp.get("surname_items_placed") or 0)
    return not sp.get("verify_failed") and (sp.get("missing") or 0) <= missing_at_source and lost <= 0


def ladder(bid, b, mac):
    """Status ladder for one target book. Purged images still count as downloaded + validated.
    Decision complete = every per-half xlsx written AND the book's surname CSV exists.
    QA complete = decision complete AND the per-spread Excel QA ran with nothing missing or lost (see qa_ok)."""
    d, o, q = b.get("download", {}), b.get("ocr") or {}, b.get("qa") or {}
    loc = b.get("loc") or {}
    purged = d.get("state") in ("ocr_done_purged", "purged") or bool(d.get("purged_at"))
    exp, disk, fail = d.get("images_expected"), d.get("images_on_disk"), d.get("failed") or 0
    has_halves = bool(o.get("halves_total"))
    dec_csv = (loc.get("decision_csv") or []) + (mac.get("decision_csv") or [])
    for k in ("surnames", "spread_qa"):            # VM values win; Mac values are refreshed every time
        if not b.get(k) or b[k].get("source") == "mac":
            b[k] = dict(mac[k], source="mac") if mac.get(k) else None
    # Per-half xlsx on the Mac: one file per expected half means every half was written. This lets
    # books finish after the last VM sync (and after the VM is gone).
    need = (o.get("halves_total") or 0) - (o.get("halves_missing") or 0)
    mac_written = bool(need) and (mac.get("xlsx_files") or 0) >= need
    b["written_on_mac"] = mac_written and q.get("state") != "done"
    written = q.get("state") == "done" or mac_written
    s = {"discovered": True,
         "inventoried": bool(d) or has_halves,      # listed in a download plan (image count follows on fetch)
         "downloaded": d.get("state") in DONE_DL or purged or has_halves,
         "validated": purged or has_halves or (d.get("state") == "done" and exp is not None and disk is not None
                                               and disk + fail >= exp),
         "ocr": o.get("state") == "done" or mac_written,
         "decision": written and bool(dec_csv),
         "qa": written and bool(dec_csv) and qa_ok(b.get("spread_qa"), max(
             fail, (b.get("surnames") or {}).get("missing_at_source") or 0))}
    level = "discovered"
    for k in LADDER:
        if not s[k]:
            break
        level = k
    running = (d.get("state") == "downloading" and "download") or (o.get("state") == "running" and "ocr") or \
              (q.get("state") == "running" and "decision") or None
    if b["written_on_mac"]:
        running = None                              # finished per the Mac copies since the last VM sync
    b["decision_state"] = ("done" if s["decision"] else "running" if q.get("state") == "running" and not mac_written else
                           "surnames only" if dec_csv and not written else
                           "xlsx only" if written else "pending")
    b.update(ladder=s, level=level, purged=purged, running=running,
             complete=s["qa"] and level == "qa",
             mac={k: mac[k] for k in ("xlsx", "xlsx_files", "decision_csv") if k in mac} or None,
             validation=("purged after OCR" if purged else
                         f"{fail} image(s) missing at source" if fail else
                         "ok" if s["validated"] else
                         "count mismatch" if d.get("state") == "done" else "pending"))
    b["stage"] = ("complete" if b["complete"] else "failed" if d.get("state") == "failed" else
                  "qa" if s["decision"] else "decision" if s["ocr"] else "ocr" if s["validated"] else
                  "validate" if s["downloaded"] else "download" if s["inventoried"] or d else "todo")


def mac_entries(cfg):
    """Explicit mac_copies plus every parish folder found under each mac_output_roots root.
    A folder is matched to a parish of the root's collection by display name or slug."""
    repo = HERE.parent.parent
    entries = list(cfg.get("mac_copies", []))
    roots = cfg.get("mac_output_roots", [])
    if not roots:
        return entries
    kgp = HERE / "output" / "knowledge_graph.json"
    kgp = kgp if kgp.exists() else PACKAGE / "knowledge_graph.json"
    names = {}
    for n in json.loads(kgp.read_text(encoding="utf-8"))["nodes"]:
        if n["kind"] == "parish":
            coll = n["id"].strip("/").split("/")[2]
            for key in (n["label"], n["slug"]):
                names.setdefault((coll, key.strip().lower()), n["slug"])
    for r in roots:
        base = repo / r["root"]
        if not base.exists():
            continue
        for d in sorted(x for x in base.iterdir() if x.is_dir()):
            slug = names.get((r["collection"], d.name.strip().lower()))
            if not slug:
                print(f"note: {d} matches no {r['collection']} parish; skipped", file=sys.stderr)
                continue
            entries.append({"collection": r["collection"], "parish": slug, "root": str(d.relative_to(repo)),
                            **{k: r[k] for k in ("decision_dirs", "spread_qa", "xlsx_dir") if k in r}})
    return entries


def mac_copies(cfg):
    """Local (Mac) copies of outputs, so locations and results survive the VM going away."""
    out = {"books": {}, "parishes": {}}
    repo = HERE.parent.parent
    rel = lambda p: str(Path(p).relative_to(repo))
    for m in mac_entries(cfg):
        root = repo / m["root"]
        if not root.exists():
            continue
        dirs = [root / d for d in m.get("decision_dirs", []) if (root / d).exists()]
        dec = [p for d in dirs for p in d.rglob("*_surnames.csv")]
        surn, spread = {}, {}
        for d in dirs:
            surn.update(qa_books(str(d / "qa_report.json")))
            ps = parish_summary(str(d / "summary.json"))
            if ps:
                out["parishes"][f"/de/oesterreich/{m['collection']}/{m['parish']}/"] = dict(ps, file=rel(ps["file"]), source="mac")
        for sp in m.get("spread_qa", []):
            spread.update(spread_rows(str(root / sp)))
        xdir = root / m.get("xlsx_dir", "out/xlsx")
        sigs = {p.name for p in xdir.iterdir() if p.is_dir()} if xdir.exists() else set()
        sigs |= set(surn) | set(spread)
        for sig in sigs:
            bid = f"/de/oesterreich/{m['collection']}/{m['parish']}/{sig}/"
            x = xdir / sig
            out["books"][bid] = {
                "xlsx": rel(x) if x.exists() else None,
                "xlsx_files": sum(1 for _ in x.glob("*.xlsx")) if x.exists() else 0,
                "decision_csv": [rel(p) for p in dec
                                 if re.search(r"(^|[^0-9A-Za-z])" + re.escape(sig) + r"([^0-9A-Za-z]|$)", p.name)],
                "surnames": dict(surn[sig], report=rel(surn[sig]["report"])) if sig in surn else None,
                "spread_qa": dict(spread[sig], file=rel(spread[sig]["file"])) if sig in spread else None}
    return out


def runtime(raw, cfg):
    rt = {"baseline": cfg.get("baseline", {}), "runs": [], "active": [], "measured": {}, "download": {}}
    for db in raw["ocr"]:
        for r in db["runs"]:
            a = r["args"]
            kind = ("decider" if a.get("decide_only") else "index OCR" if a.get("only_index")
                    else "non-index OCR" if a.get("skip_index") else "OCR + decider")
            ocr_h = (r["ocr_last"] - r["ocr_first"]) / 3600 if r["ocr_halves"] and r["ocr_last"] else 0
            wr_h = (r["written_last"] - r["written_first"]) / 3600 if r["written_halves"] and r["written_last"] else 0
            row = {"db": db["db"], "run": r["id"], "kind": kind, "started": iso(r["started"]), "ended": iso(r["ended"]),
                   "active": db["active"] and not r["ended"] and r is db["runs"][-1],
                   "ocr_halves": r["ocr_halves"], "ocr_wall_min": round(ocr_h * 60, 1),
                   "ocr_halves_per_h": round(r["ocr_halves"] / ocr_h) if ocr_h > 0.05 else None,
                   "written_halves": r["written_halves"], "written_wall_min": round(wr_h * 60, 1),
                   "written_halves_per_h": round(r["written_halves"] / wr_h) if wr_h > 0.05 else None,
                   "concurrency": a.get("decider_concurrency") if a.get("decide_only") else a.get("concurrency")}
            rt["runs"].append(row)
            if row["active"]:
                rem = sum(sum(n for k, n in b["status"].items() if k not in ("missing", "skipped", "written"))
                          for b in db["books"].values())
                rate10 = db["written_last_10min"] * 6 if kind == "decider" else db["ocr_last_10min"] * 6
                rt["active"].append({"run": r["id"], "kind": kind, "db": db["db"], "halves_left_in_db": rem,
                                     "halves_per_h_last_10min": rate10,
                                     "eta_min": round(rem / rate10 * 60) if rate10 else None})
    for kind in ("non-index OCR", "index OCR", "decider"):
        key = "written_halves_per_h" if kind == "decider" else "ocr_halves_per_h"
        best = max((r for r in rt["runs"] if r["kind"] == kind and r[key]),
                   key=lambda r: r["written_halves" if kind == "decider" else "ocr_halves"], default=None)
        rt["measured"][kind] = {"halves_per_h": best[key], "images_per_h": round(best[key] / 2), "run": best["run"],
                                "halves": best["written_halves" if kind == "decider" else "ocr_halves"]} if best else None
    for src in raw["downloads"]:            # current download batch rate
        if src.get("legacy"):
            continue
        rows = src["rows"]
        st = [r.get("status", "") for r in rows]
        fin = [r for r in rows if r.get("status") == "done" and r.get("started_at") and r.get("finished_at")]
        imgs = sum(to_int(r.get("images_on_disk")) or 0 for r in rows)
        rate = None
        if fin:
            t0 = min(datetime.fromisoformat(r["started_at"]) for r in fin)
            t1 = max(datetime.fromisoformat(r["finished_at"]) for r in fin)
            h = (t1 - t0).total_seconds() / 3600
            rate = round(sum(to_int(r.get("images_on_disk")) or 0 for r in fin) / h) if h > 0.02 else None
        rt["download"][src["collection"]] = {"books": len(rows), "done": st.count("done"), "downloading": st.count("downloading"),
                                             "queued": st.count("queued"), "failed": st.count("failed"),
                                             "images_on_disk": imgs, "images_per_h": rate,
                                             "file_updated": iso(src.get("mtime"))}
    return rt


def write_atomic(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def sync(offline=False):
    cfg = json.loads((HERE / "sync_sources.json").read_text(encoding="utf-8"))
    PACKAGE.mkdir(exist_ok=True)
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    if not offline:
        try:
            raw = pull(cfg)
            snap = derive(raw, cfg)
            snap.update(synced_at=now, vm_time=iso(raw["host_time"]), stale=False, last_error=None)
            write_atomic(SNAP, json.dumps(snap, ensure_ascii=False, indent=1))
            idx_scope = set(cfg.get("scope", {}).get("index_in_scope_parishes", []))
            scoped = [b for bid, b in snap["books"].items()
                      if not b.get("is_index") or bid.rsplit("/", 2)[0] + "/" in idx_scope]
            tot = {s: sum(b["level"] == s for b in scoped) for s in LADDER}
            header = ["synced_at", "books_in_scope_tracked"] + [f"at_{k}" for k in LADDER] + ["active_runs"]
            if HIST.exists() and HIST.read_text(encoding="utf-8").split("\n", 1)[0] != ",".join(header):
                n = 1                                                    # older column layout: keep it aside
                while HIST.with_name(f"pipeline_history_v{n}.csv").exists():
                    n += 1
                HIST.rename(HIST.with_name(f"pipeline_history_v{n}.csv"))
            new = not HIST.exists()
            with HIST.open("a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(header)
                w.writerow([now, len(scoped)] + [tot[k] for k in LADDER]
                           + [";".join(f"{a['kind']}#{a['run']}" for a in snap["runtime"]["active"])])
            print(f"[{now}] synced: {len(snap['books'])} books tracked, {len(scoped)} in scope {tot}"
                  + (f"; {len(snap['unmatched'])} unmatched" if snap["unmatched"] else "")
                  + (f"; remote errors: {raw['errors']}" if raw["errors"] else ""))
        except Exception as e:
            print(f"[{now}] sync failed, keeping previous snapshot: {e}", file=sys.stderr)
            if SNAP.exists():
                snap = json.loads(SNAP.read_text(encoding="utf-8"))
                snap.update(stale=True, last_error=f"{now}: {e}"[:500])
                if snap.get("books"):
                    apply_mac(snap, cfg)        # Mac copies may still have moved on
                write_atomic(SNAP, json.dumps(snap, ensure_ascii=False, indent=1))
    else:                                   # no VM: refresh from the Mac copies only
        if SNAP.exists():
            snap = json.loads(SNAP.read_text(encoding="utf-8"))
            if snap.get("books"):
                apply_mac(snap, cfg)
                write_atomic(SNAP, json.dumps(snap, ensure_ascii=False, indent=1))
    import build_hierarchy
    build_hierarchy.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=int, default=0, help="repeat every N seconds")
    ap.add_argument("--offline", action="store_true", help="no ssh; rebuild from the last snapshot")
    a = ap.parse_args()
    (HERE / "work").mkdir(exist_ok=True)
    with open(HERE / "work" / "sync.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("another sync_status.py is running; exiting")
        while True:
            sync(a.offline)
            if not a.every:
                break
            time.sleep(a.every)


if __name__ == "__main__":
    main()

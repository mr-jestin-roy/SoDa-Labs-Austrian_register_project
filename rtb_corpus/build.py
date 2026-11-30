#!/usr/bin/env python3
"""Build the RTB 1942 surname corpus (SQLite) from the mapped RTB master files.

Sources (repo-relative):
  Matricula Österreich Mapping/RTB_mapped/master_RTB_{1..5}_*_mapped.csv
      1,883,448 RTB rows = the cleaned master_RTB_*_clean.xlsx rows + region/Town/ReichsGau mapping,
      with batch (page_NNNN_bNN) and cells (colX_secYY) locating each row on the scanned page.
  Core AI Paper Implementations/lexicon_guided_htr/build_lexicon.py, build_kg_v2.py
      the surname rule (first comma field, capitalised, not an institution) -> same ~179k surnames
  Core AI Paper Implementations/lexicon_guided_htr/artifacts/kg_v2/ocr_variant_map.tsv
      RTB's own OCR misreadings merged into their canonical surname (e.g. Mülter -> Müller)
Output: rtb_corpus/data/rtb_surnames_v<VERSION>.sqlite   (see README.md for the schema)

    python rtb_corpus/build.py            # ~2-3 min
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LEX = REPO / "Core AI Paper Implementations" / "lexicon_guided_htr"
SRC = REPO / "Matricula Österreich Mapping" / "RTB_mapped"
VARIANTS = LEX / "artifacts" / "kg_v2" / "ocr_variant_map.tsv"
VERSION = "1"
OUT = HERE / "data" / f"rtb_surnames_v{VERSION}.sqlite"

sys.path.insert(0, str(LEX))
sys.path.insert(0, str(HERE.parent))
from build_kg_v2 import is_person_surname  # noqa: E402
from build_lexicon import parse_entry  # noqa: E402

from rtb_corpus.phonetics import koelner_phonetik  # noqa: E402

VOL_RE = re.compile(r"master_RTB_(\d)_")
PAGE_RE = re.compile(r"page_(\d+)(?:_b(\d+))?")

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE regions (id INTEGER PRIMARY KEY, region TEXT, town TEXT, gau TEXT, gau_source TEXT,
                      styria INTEGER, austria INTEGER, volume INTEGER, rows INTEGER);
CREATE TABLE records (id INTEGER PRIMARY KEY, volume INTEGER, file_row INTEGER, page INTEGER, block INTEGER,
                      cell TEXT, region_id INTEGER, surname TEXT, canonical TEXT, text TEXT);
CREATE TABLE surnames (name TEXT PRIMARY KEY, canonical TEXT, raw_count INTEGER, count INTEGER,
                       styria_count INTEGER, austria_count INTEGER, n_regions INTEGER, n_volumes INTEGER,
                       koeln TEXT, is_canonical INTEGER);
CREATE TABLE surname_regions (name TEXT, region_id INTEGER, count INTEGER);
"""


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    files = sorted(SRC.glob("master_RTB_*_mapped.csv"))
    assert len(files) == 5, files
    variant = {}
    with open(VARIANTS, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            variant[r["variant"]] = r["canonical"]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript(SCHEMA)

    regions: dict[str, int] = {}
    region_rows = Counter()
    raw_count = Counter()
    canon_count, canon_styria, canon_austria = Counter(), Counter(), Counter()
    canon_regions, canon_vols = defaultdict(set), defaultdict(set)
    name_region = Counter()
    rec_id = 0
    stats = {"rows_total": 0, "rows_with_surname": 0, "rows_institution_filtered": 0, "per_volume": {}}
    csv.field_size_limit(10 ** 8)
    for f in files:
        vol = int(VOL_RE.search(f.name).group(1))
        n_vol = 0
        batch_recs = []
        with open(f, newline="", encoding="utf-8") as fh:
            for file_row, r in enumerate(csv.DictReader(fh), start=2):     # 2 = spreadsheet row (1 = header)
                n_vol += 1
                region = (r.get("region") or "").strip()
                if not region:
                    continue
                if region not in regions:
                    gau, gsrc = (r.get("ReichsGau") or "").strip(), (r.get("gau_source") or "").strip()
                    resolved = gsrc in ("rtb_qualifier", "matricula_match") and gau
                    styria = int((resolved and gau == "Steiermark") or "steierm" in region.lower())
                    austria = int(bool(resolved) or styria)
                    regions[region] = len(regions) + 1
                    db.execute("INSERT INTO regions VALUES (?,?,?,?,?,?,?,?,0)",
                               (regions[region], region, (r.get("Town") or "").strip(), gau, gsrc, styria, austria, vol))
                rid = regions[region]
                region_rows[rid] += 1
                text = (r.get("raw_transcribed_text") or "").strip()
                if not text:
                    continue
                s, _, _ = parse_entry(text)
                if not s:
                    continue
                if not is_person_surname(s):
                    stats["rows_institution_filtered"] += 1
                    continue
                canon = variant.get(s, s)
                m = PAGE_RE.search(r.get("batch") or "")
                page, block = (int(m.group(1)), int(m.group(2) or 0)) if m else (None, None)
                rec_id += 1
                batch_recs.append((rec_id, vol, file_row, page, block, (r.get("cells") or "")[:40], rid, s, canon,
                                   text[:120]))
                raw_count[s] += 1
                canon_count[canon] += 1
                canon_regions[canon].add(rid)
                canon_vols[canon].add(vol)
                name_region[(canon, rid)] += 1
                if len(batch_recs) >= 50000:
                    db.executemany("INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?)", batch_recs)
                    batch_recs = []
        db.executemany("INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?)", batch_recs)
        stats["rows_total"] += n_vol
        stats["per_volume"][vol] = n_vol
        print(f"vol {vol}: {n_vol:,} rows ({time.time() - t0:.0f}s)", flush=True)
    stats["rows_with_surname"] = rec_id

    styria_ids = {rid for (rid,) in db.execute("SELECT id FROM regions WHERE styria=1")}
    austria_ids = {rid for (rid,) in db.execute("SELECT id FROM regions WHERE austria=1")}
    for (canon, rid), c in name_region.items():
        if rid in styria_ids:
            canon_styria[canon] += c
        if rid in austria_ids:
            canon_austria[canon] += c
    db.executemany("UPDATE regions SET rows=? WHERE id=?", [(c, rid) for rid, c in region_rows.items()])
    rows = []
    names = set(raw_count) | set(canon_count)
    for name in names:
        canon = variant.get(name, name)
        rows.append((name, canon, raw_count.get(name, 0), canon_count.get(canon, 0), canon_styria.get(canon, 0),
                     canon_austria.get(canon, 0), len(canon_regions.get(canon, ())), len(canon_vols.get(canon, ())),
                     koelner_phonetik(name), int(canon == name)))
    db.executemany("INSERT INTO surnames VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
    db.executemany("INSERT INTO surname_regions VALUES (?,?,?)",
                   [(n, rid, c) for (n, rid), c in name_region.items()])
    db.executescript("""
        CREATE INDEX idx_records_canon ON records(canonical);
        CREATE INDEX idx_records_surname ON records(surname);
        CREATE INDEX idx_sr_name ON surname_regions(name);
        CREATE INDEX idx_surnames_koeln ON surnames(koeln);
        CREATE INDEX idx_surnames_canon ON surnames(canonical);
    """)
    canon_names = [n for n in canon_count]
    stats.update({
        "distinct_raw_surnames": len(raw_count), "distinct_canonical_surnames": len(canon_names),
        "variants_merged": sum(1 for n in raw_count if variant.get(n, n) != n),
        "regions": len(regions), "styria_regions": len(styria_ids), "austria_regions": len(austria_ids),
        "styria_rows": sum(canon_styria.values()), "styria_surnames": sum(1 for v in canon_styria.values() if v),
        "canonical_freq_ge": {k: sum(v >= k for v in canon_count.values()) for k in (1, 2, 3, 5, 10, 50)},
    })
    meta = {"version": VERSION, "built": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sources": {p.name: sha256(p) for p in [*files, VARIANTS]}, "stats": stats}
    db.executemany("INSERT INTO meta VALUES (?,?)", [(k, json.dumps(v, ensure_ascii=False)) for k, v in meta.items()])
    db.commit()
    db.execute("VACUUM")
    db.close()
    tmp.replace(OUT)
    (HERE / "data" / f"rtb_surnames_v{VERSION}.stats.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(stats, indent=1, ensure_ascii=False))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Small cross-parish summary of the text-only surname dictionary runs.

    python ring_summary.py roethelstein st-dionysen-oberaich breitenau --name ring1
Reads /mnt/matricula/graz-seckau/<slug>/out/surnames_v2/summary.json for each parish and writes
/mnt/matricula/graz-seckau/surnames_v2_<name>_summary.json and .csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parishes", nargs="+")
    ap.add_argument("--name", default="ring1")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    base = C.MATRICULA_ROOT / C.DIOCESE
    rows, full = [], {}
    for slug in a.parishes:
        p = base / slug / "out" / "surnames_v2" / "summary.json"
        if not p.exists():
            rows.append({"parish": slug, "status": "no summary.json"})
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        oc = s["outcomes_by_occurrence"]
        rows.append({"parish": slug, "status": "ok", "books": len(s.get("books", {})),
                     "book_list": "; ".join(f"{k} {v}" for k, v in s.get("books", {}).items()),
                     "surname_occurrences": s["occurrences"], "distinct_forms": s["distinct_forms"],
                     "attested": oc.get("attested", 0), "possible_misread": oc.get("possible_misread", 0),
                     "new_or_rare": oc.get("new_or_rare", 0), "parish_lexicon_forms": s["parish_lexicon_forms"],
                     "total_s": s["timings"]["total_s"], "scoring_s": s["timings"]["candidate_scoring_s"],
                     "forms_per_s": s["timings"]["forms_per_s"]})
        full[slug] = {"row": rows[-1], "top_possible_misread": s["top20_possible_misread"][:a.top],
                      "outcomes_by_form": s["outcomes_by_form"]}
    out_j = base / f"surnames_v2_{a.name}_summary.json"
    out_j.write_text(json.dumps(full, ensure_ascii=False, indent=1))
    cols = ["parish", "status", "books", "surname_occurrences", "distinct_forms", "attested", "possible_misread",
            "new_or_rare", "parish_lexicon_forms", "total_s", "scoring_s", "forms_per_s", "book_list"]
    with open(base / f"surnames_v2_{a.name}_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(full, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

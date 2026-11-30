# rtb_corpus — Reichstelefonbuch 1942 surname corpus (shared resource)

A parish-independent surname resource built from the cleaned RTB 1942 master files, with
frequencies (overall, Styria, Austria, per RTB town/region), record-level provenance, and
handwriting-aware candidate generation. Any pipeline can use it:

```python
import sys; sys.path.insert(0, "<repo root>")      # or the directory that contains rtb_corpus/
from rtb_corpus import RTBCorpus
rtb = RTBCorpus()                                   # data/rtb_surnames_v1.sqlite (or $RTB_CORPUS)
rtb.lookup("Volkmer")        # {'canonical','raw_count','count','styria_count','austria_count','n_regions','n_volumes','koeln'}
rtb.freq("Sommer", "Steiermark")   # region: None (all), 'Steiermark'/'Styria', 'Austria', or an RTB town/region heading
rtb.provenance("Sommer", 3)  # RTB records (Styrian first): volume, page, block, cell, file_row, region, text
RTBCorpus.cite(rec)          # "RTB 1942 vol 4 p. 1266 col3_sec05.png (row 241179, record 135177): Bruck (Mur)[Steiermark] – "…""
rtb.candidates("Sornmer", k=5)     # [Candidate(name='Sommer', cost=0.3, confusions=['m read as rn'], explainable=True, count=807, styria_count=4, …)]
```

## Build

```bash
venv/bin/python rtb_corpus/build.py        # ~20 s, writes data/rtb_surnames_v1.sqlite (+ .stats.json)
```

Sources (sha256 of each recorded in the `meta` table):
- `Matricula Österreich Mapping/RTB_mapped/master_RTB_{1..5}_*_mapped.csv` — the 1,883,448 rows of
  `master_RTB_*_clean.xlsx`, plus `region`, `Town`, `ReichsGau`, `gau_source` (Reichsgau mapping) and the
  scan location `batch` (page_NNNN_bNN) and `cells` (colX_secYY).
- Surname rule = `lexicon_guided_htr/build_lexicon.parse_entry` + `build_kg_v2.is_person_surname` (first comma
  field, capitalised, institutions removed) — identical to `lexicon.json` / `kg_v2`.
- `lexicon_guided_htr/artifacts/kg_v2/ocr_variant_map.tsv` — 4,041 RTB-internal OCR misreadings merged into their
  canonical name (Mülter → Müller); the raw spelling is kept in `records.surname`.

Stats (v1): 1,883,448 rows; 1,077,448 rows with a person surname; 179,018 distinct raw surnames → 174,977 canonical
(81,675 with count ≥ 2); 18,966 RTB regions, of which 381 Styrian (Reichsgau Steiermark resolved, or "Steiermark"
in the heading) holding 3,290 surname rows / 2,202 surnames, and 2,259 Austrian regions. Styrian coverage is thin:
the RTB resolves a Gau for only ~3% of rows, so the Styria weight is a bonus, not a filter.

## Schema (SQLite)
| table | content |
|---|---|
| `meta` | version, build time, source sha256, stats |
| `regions` | id, region heading, town, gau, gau_source, styria, austria, volume, rows |
| `records` | id (record id), volume, file_row (row in the master file, 1 = header), page, block, cell, region_id, surname (raw), canonical, text (≤120 chars) |
| `surnames` | name (raw or canonical), canonical, raw_count, count (canonical total), styria_count, austria_count, n_regions, n_volumes, koeln (Kölner Phonetik), is_canonical |
| `surname_regions` | canonical name, region_id, count — the per-town frequency distribution |

## Candidates (`confusions.py`, `phonetics.py`)
`candidates(reading)` pools RTB surnames (count ≥ 2) by rapidfuzz similarity (≥ 60) plus the same Kölner Phonetik
code, then aligns each against the reading with a weighted edit distance whose cheap operations are known
Kurrent/OCR confusions and spelling variants: rn↔m, in/ni↔m, n↔u, n↔m, ü↔ii, e↔n, c↔e, i↔l, i↔j, h↔k, h↔b,
long s↔f, r↔n, r↔v, t↔l, o↔a, e↔o, cl↔d, li↔h, K↔R, N↔H, w↔m, umlaut dots, ä/ae ö/oe ü/ue, ß/ss/sz, y/i, ey/ei,
ai/ei, ie/i, th/t, dt/t, tz/z, ck/k, ph/f, v/f, w/v, c/k, c/z, d/t, g/k, b/p, double↔single consonant, dropped e,
silent h. Anything else costs 1 and is labelled "unexplained". A candidate is **explainable** when the total cost is
within budget (0.8 for ≤5 letters, 1.3 for ≤8, 1.6 otherwise) with at most one unexplained edit (none for ≤5
letters). Ranking: −2·cost + 0.35·log(1+count) + 0.8·log(1+Styria count) + 0.4 if the Kölner code matches.
Each candidate's `confusions` list is the human-readable reason.

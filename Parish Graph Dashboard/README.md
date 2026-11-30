# Parish Graph Dashboard

A census of Matricula Online's modern Austria section (20 collections, 2,873 parishes), crawled 30 Nov – 1 Dec 2026, plus a dashboard that follows every in-scope book through the processing pipeline on the GPU VM. Everything opens from this folder alone, with no network needed.

## Open first

**`austria_non_index_dashboard.html`** is a single self-contained file that works offline.
- **Top of the side panel:** "Last synced from the VM" with a live / stale / age marker, and the time the page was built.
- **Catalogue tiles:** what Matricula lists, all years.
- **Processing tiles:** the in-scope targets on the status ladder, plus surname and spread-QA totals.
- **Runtime panel:** active runs with an ETA, measured rates and download progress.

**Tables view** (the default) is a drill-down. Click a row to go one level deeper; click a column header to sort; the breadcrumb takes you back.
- **Level 1, diocese / collection:**
  - catalogue: parishes, parishes with records, books in all years, index / non-index, before 1900 / 1900–1938 / after 1938;
  - processing: in-scope targets, then downloaded / OCR / decision / QA as completed / total;
  - surname occurrences, spread QA, and the level.
- **Level 2, parish:** the same counts plus the parish's date range and Matricula link. Filters: hide parishes without records, and only parishes in the pipeline.
- **Level 3, book:** archival ID and register type, category, index flag (and "out of scope"), years, images (with failed / purged), page halves, download location, OCR output, xlsx output, decision-model CSV and decision state, surnames, spread QA, validation, runtime, and the level. Locations show the VM path and, where one exists, the Mac copy.

**Tree view** draws the same hierarchy as a collapsible tree, coloured by ladder level, with a QA progress arc.

**Search:** type a parish name or an exact archival ID.

## Scope and status ladder

- **In scope (targets):** non-index books with images whose date range overlaps 1900–1938. In **Pernegg** the index books are in scope too; that parish list is in `sync_sources.json` → `scope`.
  - Every other index book shows as **Out of scope**. It is catalogue information only: it never blocks Parish complete and is never in an x / n count.
  - Books without images on Matricula ("catalogue only") can't be downloaded, so they are never targets.
- **Ladder per target:** Discovered → Inventory complete → Downloaded → Validated → OCR complete → Decision complete → QA complete → (Parish complete). A book's level is the last step it reached with no gap before it.
  - **Inventory complete:** the book is in a download plan (`download_status.csv`) or has page halves.
  - **Downloaded:** status `done`, `ocr_done_purged` or `purged`, or it has halves. **Purged images still count as downloaded, validated and OCR'd, never as a regression.**
  - **Validated:** images on disk plus failures at source equal the expected count, or the book was purged after OCR, or it has halves.
  - **OCR complete:** every existing half has been OCR'd (status `ocr_done`, `parsed`, `decided` or `written`).
  - **Decision complete:** every per-half xlsx is `written` **and** the book's surname CSV `surnames_v2/books/<parish>_<sig>_surnames.csv` exists.
  - **QA complete:** decision complete, and the per-spread Excel verification (`out/xlsx_spreads/QA_book_summary.csv`) has **run with every expected spread and surname cell present**: missing spreads ≤ images missing at the source, `surname_items_placed` = `surname_items`, and no verification failure. Spreads flagged `needs_review` are shown for manual checking but **don't block completion**. A `completed` row in `completed_books.csv` (the manual override) also counts.
- **Parish / diocese level:** the level of the *least*-advanced target. A parish with 20 targets and 5 downloaded shows "Inventory complete", never "Downloaded". At group level "Inventory complete" means the parish's full catalogue has been crawled. **Parish complete** = every in-scope target is QA complete.
- **Catalogue vs processing:** the catalogue counts (all years) come from the full inventory crawl. Processing counts only ever cover in-scope targets. The two are kept in separate blocks (`inventory` / `counts`) at every level.

## Level 1: dioceses and collections

Built 1 Dec 2026 02:02, from the live sync at that time.

| Diocese / collection | Parishes | With records | Books (all years) | Index | Non-index | Before 1900 | 1900–1938 | After 1938 | In scope | Downloaded | OCR | Decision | QA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oberösterreich: Rk. Diözese Linz | 427 | 427 | 160,248 | 3,295 | 156,953 | 106,220 | 51,486 | 2,542 | 48,830 | 0 | 0 | 0 | 0 |
| Wien/Niederösterreich (Osten): Rk. Erzdiözese Wien | 567 | 567 | 20,300 | 949 | 19,351 | 12,250 | 7,953 | 1 | 7,614 | 0 | 0 | 0 | 0 |
| Steiermark: Rk. Diözese Graz-Seckau | 358 | 358 | 15,005 | 5,585 | 9,420 | 10,294 | 4,711 | 0 | 2,374 | 41 | 23 | 18 | 17 |
| Kärnten: Rk. Diözese Gurk | 328 | 326 | 10,066 | 2,283 | 7,783 | 6,869 | 3,152 | 45 | 1,988 | 0 | 0 | 0 | 0 |
| Niederösterreich (Westen): Rk. Diözese St. Pölten | 410 | 408 | 8,235 | 809 | 7,426 | 5,796 | 2,428 | 0 | 2,309 | 0 | 0 | 0 | 0 |
| Salzburg: Rk. Erzdiözese Salzburg | 137 | 137 | 3,034 | 439 | 2,595 | 1,988 | 1,041 | 0 | 965 | 0 | 0 | 0 | 0 |
| Wien: Ev. Kirche A.B. | 16 | 16 | 1,351 | 86 | 1,265 | 200 | 1,130 | 14 | 668 | 0 | 0 | 0 | 0 |
| Vorarlberg: Matriken (Land Vorarlberg) | 127 | 127 | 1,156 | 134 | 1,022 | 583 | 567 | 0 | 495 | 0 | 0 | 0 | 0 |
| Steiermark: Ev. Kirche A.B | 27 | 27 | 870 | 0 | 870 | 178 | 485 | 207 | 459 | 0 | 0 | 0 | 0 |
| Kärnten: Ev. Kirche A.B | 32 | 32 | 550 | 0 | 550 | 127 | 315 | 108 | 315 | 0 | 0 | 0 | 0 |
| Burgenland: Ev. Kirchen A.B. und H.B. | 29 | 29 | 529 | 6 | 523 | 160 | 195 | 170 | 194 | 0 | 0 | 0 | 0 |
| Wien: Ev. Kirche H.B. | 4 | 4 | 297 | 1 | 296 | 87 | 210 | 0 | 128 | 0 | 0 | 0 | 0 |
| Wien, Diözesanarchiv | 1 | 1 | 272 | 0 | 272 | 266 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Niederösterreich: Ev. Kirche A.B. | 21 | 21 | 167 | 0 | 167 | 18 | 109 | 40 | 105 | 0 | 0 | 0 | 0 |
| Oberösterreich: Ev. Kirche A.B | 20 | 20 | 117 | 13 | 104 | 47 | 43 | 27 | 39 | 0 | 0 | 0 | 0 |
| Niederösterreich: NÖ Landesarchiv | 2 | 2 | 72 | 0 | 72 | 69 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| Metropolis von Austria, griech.-orth. Kirche | 2 | 2 | 34 | 2 | 32 | 20 | 14 | 0 | 12 | 0 | 0 | 0 | 0 |
| Tirol: Matriken Tirol Online (Tiroler Landesarchiv) | 353 | 2 | 29 | 0 | 29 | 29 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Altösterreich (evangelisch) | 10 | 10 | 21 | 0 | 21 | 6 | 15 | 0 | 15 | 0 | 0 | 0 | 0 |
| Burgenland: Rk. Pfarren | 2 | 2 | 20 | 0 | 20 | 14 | 6 | 0 | 6 | 0 | 0 | 0 | 0 |
| **Total** | **2,873** | **2,518** | **222,373** | **13,602** | **208,771** | **145,221** | **73,862** | **3,154** | **66,516** | **41** | **23** | **18** | **17** |

- Index / non-index and the era columns cover the whole catalogue, in all years. 136 books are undated, and 2,251 are catalogue-only (no images).
- "In scope" = 71,888 books with images covering 1900–1938, minus 5,372 index books that are out of scope.
- **Graz-Seckau:** 4,563 books covering 1900–1938 with images, of which 2,374 are in scope (2,371 non-index plus Pernegg's 3 index books) and 2,189 index books are out of scope.
- **Linz** catalogues one book per parish per year, so its book count isn't comparable with other dioceses'.
- **Tirol** lists only 29 books on Matricula; its registers are on matriken.tirol.gv.at.
- **36 open-ended books were added** (35 in Graz-Seckau, 1 in St. Pölten): ranges such as "1938 –" have a start date but no end date, so Matricula's year filter left them out of the census crawl. They are taken from the full inventory with the same overlap rule and listed in `added_open_ended_books.csv`. 18 are non-index and in scope (17 Graz-Seckau, 1 St. Pölten); the 18 index books stay out of scope.

## Decision-model results

Per book, from `surnames_v2/qa_report.json`: surname occurrences split into attested / possible_misread / new_or_rare, plus the surname CSV path. Per parish, from `summary.json`: distinct forms. Per spread, from `xlsx_spreads/QA_book_summary.csv`: spreads aligned / needing review / missing. These roll up by summing to parish, diocese and Austria (`counts.surname_*`, `counts.spreads_*`).

Sources, read-only, listed in `sync_sources.json`:
- **On the VM:** `/mnt/pernegg/out/surnames_v2/` and `/mnt/matricula/graz-seckau/<parish>/out/surnames_v2/`, plus `{root}/out/xlsx_spreads/QA_book_summary.csv` once it exists.
- **On the Mac:** `Google Drive Excel outputs for Paul/<Parish>/{surnames_v2, xlsx_spreads, xlsx}`. Each parish folder holds what used to be the run's `out/`.
  - Folders are discovered automatically (`sync_sources.json` → `mac_output_roots`) and matched to a Graz-Seckau parish by display name or slug, so new parishes need no config change. A folder that matches no parish is reported and skipped.
  - VM values win where both exist; Mac values are re-read on every sync, including `--offline` and failed syncs.
  - **Per-half xlsx on the Mac count as written:** if `xlsx/<sig>/` holds one file per expected half, the book counts as OCR'd and written even when the last VM sync predates it. This is how books finish after the VM is gone.

## Files

| File | What it is |
|---|---|
| `austria_non_index_dashboard.html` | The dashboard (data embedded) |
| `austria_hierarchy.json` | Austria → diocese → parish → book. Each level has `inventory` (catalogue), `counts` (processing: `books_1900_1938` = in-scope targets, `books_1900_1938_all`, `out_of_scope`, `reached_<step>`, image / halves / surname / spread totals), `level` and `level_label`. Each book has `in_scope`, `level` and a `pipeline` block |
| `added_open_ended_books.csv` | The 36 open-ended books added to the targets (collection, parish, archival ID, name, register type, index flag, date label, dates, URL). The download session can queue the non-index Graz-Seckau ones from it |
| `level1_dioceses.csv` | The Level 1 table above, with extra columns (catalogue-only, undated, out-of-scope index, parishes complete, surname and spread totals) |
| `books_all.csv` | **Every catalogued book, all years** (222,373 rows): collection, parish_slug, parish, book_id (Matricula path; URL = `https://data.matricula-online.eu` + book_id; books without images get `<parish path>#<detail id>`), archival_id, name, register_type, category, index_flag, has_images, date_label, date_start, date_end, year_from, year_to, era (`before_1900` / `covers_1900_1938` / `after_1938` / `undated`) |
| `inventory_summary.json` | Catalogue counts per collection and parish, with the era rules |
| `pipeline_status.json` | The latest VM snapshot: per-book download / OCR / decision / surnames / spread QA, locations, runtime, `synced_at`, `stale` |
| `pipeline_history.csv` | One line per sync: in-scope books at each ladder level (older layouts in `pipeline_history_v*.csv`) |
| `completed_books.csv` | Manual override: a `completed` row (key `book_path`) marks a book QA complete. Empty by default |
| `knowledge_graph.json`, `austria_1900_1938_graph.html`, `dioceses.csv`, `parishes.csv`, `books_1900_1938.csv`, `register_types_1900_1938.csv`, `summary.json`, `parish_same_name_across_collections.csv` | The 1900–1938 census (see the rules below), now 71,888 books including the 36 open-ended ones |

## Census rules (1900–1938 set)

- **In range:** a book's date range overlaps 1900–1938 (start ≤ 1938 and end ≥ 1900). The range comes from Matricula's "Beginn/Ende Datumsbereich" fields.
  - Matricula's own filter `year_from=1900` has no upper bound, so on its own it also returns books that start after 1938.
  - When nothing in a parish matches, Matricula returns the parish's whole list instead of an empty one. This happened for 61 parishes. Every returned row is therefore re-checked locally.
- **Index:** the register type contains "Index" (for example `Index - Taufen`, `Index Tote`, `Geburtsbuch - Index`). There are 115 distinct register types; see `register_types_1900_1938.csv`.
- **Non-overlapping graph** (`knowledge_graph.json`, 74,746 nodes and 74,745 edges): Austria → collection → parish → book. Every node has exactly one parent, and the build checks this.
  - **IDs:** node IDs are Matricula URL paths. Archival IDs (signatures) are attributes, not IDs, because they repeat across parishes.
  - **Merging:** a parish or book reached twice is merged into one node. A book reachable from two parishes goes under the parish whose path contains it.
  - **Same names:** 54 parish names appear in more than one collection, for example Catholic and Protestant parishes of the same town. These stay as separate nodes; see `parish_same_name_across_collections.csv`.

## Updating and offline use

The code is in `Matricula Österreich Mapping/austria_census/`. Run these commands from there.

```
python3 sync_status.py              # pull the VM (read-only, ~5 s) and rebuild
python3 sync_status.py --every 600  # keep syncing every 10 minutes
python3 sync_status.py --offline    # no ssh: re-read the Mac copies and rebuild from the last snapshot
```

- **The VM is never changed.** Access is ssh `RTB_Backed_VLM_Machine1` with SQLite opened `mode=ro`; no processes or GPU are touched. If ssh fails, the previous snapshot is kept and marked stale.
- **Overlapping runs:** a lock file prevents them, and files are replaced atomically.
- **After the VM reservation ends (2 Dec 2026):** run `--offline`. It needs only this folder (`knowledge_graph.json`, `inventory_summary.json`, `pipeline_status.json`) plus the Mac copies. The page shows the last-synced time and how old it is.
- **Full inventory:** `crawl_inventory.py` crawls every parish's unfiltered list, with a 0.5 s gap, 2 workers and a cache, and is resumable. The raw crawl is in `work/inventory.jsonl.gz`. Then run `build_inventory.py` and `sync_status.py --offline`.
- **Recrawling the 1900–1938 census:** run `crawl_census.py`, then `build_census.py`, then `build_hierarchy.py`.

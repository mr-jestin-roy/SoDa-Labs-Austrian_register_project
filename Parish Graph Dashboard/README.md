# Parish Graph Dashboard

This folder is a census of Matricula Online's Austria section, crawled on 30 Nov 2026. It covers Austria, every diocese or collection under it, every parish under those, and every book whose date range overlaps 1900–1938. It also has a dashboard that tracks which non-index books have been processed.

## Open first

- **`austria_non_index_dashboard.html`**: the dashboard. It's one self-contained file that works offline.
  - **What it shows:** only non-index books, the registers to OCR. A light-green circle with an outline means the book is completed. A light-red circle means it isn't done yet. Parish and diocese circles are sized by their number of non-index books, and a green arc shows how much is done.
  - **Using it:** type a parish name or an archival ID in the search box to narrow the tree. Click a circle to open or close it. Click a book to open it on Matricula.
- **`austria_hierarchy.json`**: the hierarchy the dashboard is built from: Austria → diocese → parish. Every level has `counts` (books_1900_1938, index_books, non_index_books, non_index_completed, non_index_remaining) and a `status`. Each parish lists its non-index books with archival ID, register type, dates, URL and status.

## Totals (books overlapping 1900–1938)

| | Count |
|---|---|
| Dioceses / collections | 20 |
| Parishes | 2,873 (all crawled; 0 failures) |
| Parishes with at least 1 book in range | 2,454 |
| Books in range | 71,852 |
| Non-index books | 66,495 (23,035 baptism, 21,649 marriage, 21,034 death, 52 combined, 725 other) |
| Index books | 5,357 |
| Non-index books completed | 6 (Pernegg) |

| Diocese / collection | Type | Parishes | Parishes with books | Books | Non-index | Index |
|---|---|---:|---:|---:|---:|---:|
| Oberösterreich: Rk. Diözese Linz | Catholic | 427 | 425 | 50,212 | 48,830 | 1,382 |
| Wien/Niederösterreich (Osten): Rk. Erzdiözese Wien | Catholic | 567 | 560 | 7,940 | 7,614 | 326 |
| Steiermark: Rk. Diözese Graz-Seckau | Catholic | 358 | 354 | 4,528 | 2,354 | 2,174 |
| Kärnten: Rk. Diözese Gurk | Catholic | 328 | 323 | 3,148 | 1,988 | 1,160 |
| Niederösterreich (Westen): Rk. Diözese St. Pölten | Catholic | 410 | 408 | 2,421 | 2,308 | 113 |
| Salzburg: Rk. Erzdiözese Salzburg | Catholic | 137 | 134 | 1,035 | 965 | 70 |
| Wien: Ev. Kirche A.B. | Protestant | 16 | 13 | 742 | 668 | 74 |
| Vorarlberg: Matriken (Land Vorarlberg) | State archive | 127 | 124 | 547 | 495 | 52 |
| Steiermark: Ev. Kirche A.B | Protestant | 27 | 22 | 459 | 459 | 0 |
| Kärnten: Ev. Kirche A.B | Protestant | 32 | 23 | 315 | 315 | 0 |
| Burgenland: Ev. Kirchen A.B. und H.B. | Protestant | 29 | 28 | 194 | 194 | 0 |
| Wien: Ev. Kirche H.B. | Protestant | 4 | 4 | 128 | 128 | 0 |
| Niederösterreich: Ev. Kirche A.B. | Protestant | 21 | 15 | 105 | 105 | 0 |
| Oberösterreich: Ev. Kirche A.B | Protestant | 20 | 12 | 43 | 39 | 4 |
| Altösterreich (evangelisch) | Protestant | 10 | 6 | 15 | 15 | 0 |
| Metropolis von Austria, griech.-orth. Kirche | Orthodox | 2 | 2 | 14 | 12 | 2 |
| Burgenland: Rk. Pfarren | Catholic | 2 | 1 | 6 | 6 | 0 |
| Tirol: Matriken Tirol Online (Tiroler Landesarchiv) | State archive | 353 | 0 | 0 | 0 | 0 |
| Niederösterreich: NÖ Landesarchiv | State archive | 2 | 0 | 0 | 0 | 0 |
| Wien, Diözesanarchiv | Catholic | 1 | 0 | 0 | 0 | 0 |

**Reading the numbers**
- **Linz** dominates because it catalogues one book per parish per year: for example Aurolzmünster has signatures `306/1917`, `306/1918`, … So its book count is not comparable with other dioceses' page counts.
- **Tirol** shows 0 books because its Matricula pages list no books. They link to the Tiroler Landesarchiv's own image archive (matriken.tirol.gv.at) instead.

**Pernegg check:** Graz-Seckau → Pernegg has 9 books: 6 non-index (8708, 12276, 6346-TB-09, 11197, 12287, 8758), all completed, and 3 index (8762, 8766, 8769). This matches the OCR run.

## Rules

- **In range:** a book's date range overlaps 1900–1938 (start ≤ 1938 and end ≥ 1900). The range comes from Matricula's "Beginn/Ende Datumsbereich" fields.
  - Matricula's own filter `year_from=1900` has no upper bound, so on its own it also returns books that start after 1938.
  - When nothing in a parish matches, Matricula returns the parish's whole list instead of an empty one. This happened for 61 parishes. Every returned row is therefore re-checked locally.
- **Index:** the register type contains "Index" (for example `Index - Taufen`, `Index Tote`, `Geburtsbuch - Index`). There are 115 distinct register types; see `register_types_1900_1938.csv`.
- **Non-overlapping graph** (`knowledge_graph.json`, 74,746 nodes and 74,745 edges): Austria → collection → parish → book. Every node has exactly one parent, and the build checks this.
  - **IDs:** node IDs are Matricula URL paths. Archival IDs (signatures) are attributes, not IDs, because they repeat across parishes.
  - **Merging:** a parish or book reached twice is merged into one node. A book reachable from two parishes goes under the parish whose path contains it.
  - **Same names:** 54 parish names appear in more than one collection, for example Catholic and Protestant parishes of the same town. These stay as separate nodes; see `parish_same_name_across_collections.csv`.

## Other files

| File | What it is |
|---|---|
| `knowledge_graph.json` | Nodes and edges of the full graph, index and non-index books included |
| `austria_1900_1938_graph.html` | Tree view of every book (index and register), coloured by index or non-index |
| `dioceses.csv`, `parishes.csv` | Counts per diocese or collection and per parish |
| `books_1900_1938.csv` | All 71,852 books: archival ID, name, register type, index flag, category, dates, URL |
| `register_types_1900_1938.csv` | The 115 register types with their index flag and category |
| `summary.json` | Totals and crawl statistics |
| `completed_books.csv` | **Edit this to mark books completed** (key: `book_path` from the book's URL) |

## Updating

The code is in `Matricula Österreich Mapping/austria_census/`. The crawl caches every page, so rebuilding needs no network.

To mark more books completed:
1. Add rows to `completed_books.csv` in this folder.
2. Run `python3 build_hierarchy.py` from `Matricula Österreich Mapping/austria_census/`. It regenerates the dashboard and JSON and copies them into this folder. Your `completed_books.csv` is never overwritten.

To recrawl Matricula, empty `austria_census/cache/` and `work/`, then run `crawl_census.py`, `build_census.py` and `build_hierarchy.py` in that order.

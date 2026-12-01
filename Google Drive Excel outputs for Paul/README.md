# Austrian parish registers 1900–1938: Excel outputs

OCR and surname-suggestion outputs for six parishes of the Diocese of Graz-Seckau (Styria), from the Matricula scans: Pernegg and its five neighbours (Ring 1). Pernegg includes its index books; the neighbouring parishes cover their main (non-index) registers only.

| Parish | Books | Half-pages | Spread Excel files (aligned / total) | Surnames read | Attested | Possible misreads | New / rare |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pernegg | 9 (6 registers + 3 indexes) | 3,059 | 1,113 / 1,520 | 30,503 | 18,862 | 2,814 | 8,827 |
| Breitenau | 6 | 2,420 | 970 / 1,204 | 13,899 | 8,930 | 522 | 4,447 |
| St. Dionysen-Oberaich | 4 | 948 | 303 / 470 | 3,543 | 2,096 | 111 | 1,336 |
| Roethelstein | 4 | 482 | 187 / 237 | 1,993 | 1,089 | 61 | 843 |
| Frohnleiten | 9 | 3,926 | 1,606 / 1,954 | 25,767 | 15,368 | 989 | 9,410 |
| Bruck an der Mur | 22 | 11,782 | 5,258 / 5,869 | 49,162 | 30,559 | 2,036 | 16,567 |
| **Total** | **54** | **22,617** | **9,437 / 11,254** | **124,867** | **76,904** | **6,533** | **41,430** |

Page 269 ("Seite 264 (K)") of Pernegg book 12276 is missing on Matricula itself.

## What is in each parish folder

| Folder / file | What it holds |
|---|---|
| `xlsx_spreads_clean/<book>/<page>.xlsx` | **Main deliverable, easiest to read.** One Excel file per scanned double page with the left and right halves rejoined, so each register entry is one row. Only the register's own columns, header in row 1, no added columns. Sheets: `Entries` (rejoined), `Left_Page` / `Right_Page` (each half as OCR'd). |
| `xlsx_spreads/<book>/<page>.xlsx` | The same spreads, annotated: entry number and year, and next to each surname column the suggested surname, its confidence, the outcome and alternatives, plus QA columns. |
| `xlsx_spreads/<parish>_parish_all_books.xlsx` | All books of the parish in one workbook, plus the surname dictionary and QA. |
| `xlsx_spreads/QA_*.csv` | Verification per page and per book: every spread present, both halves included, no cell lost, aligned or needs review. |
| `surnames_v2/books/<parish>_<book>_surnames.csv` | **Surname suggestions, one CSV per book**: every surname read, with page, row, the OCR text, suggested surname, alternatives, confidence, the RTB 1942 record it relies on, the reason, and review status. |
| `surnames_v2/<parish>_all_books_surnames.csv` | The same for the whole parish in one file. |
| `surnames_v2/surname_dictionary_<parish>.csv` | One row per distinct OCR spelling, with up to 5 candidate surnames and confidences. |
| `xlsx/<book>/<page>_L.xlsx`, `_R.xlsx` | Per half-page Excel as OCR'd (before rejoining). |
| `html/` | Raw OCR output (Chandra OCR-2) per half-page. |
| `review/review_list_consolidated.xlsx` | Half-pages and rows flagged during OCR (truncated or repeated output, likely filler rows, date-range issues). |
| `run_summary.json`, `run_summary_per_book.csv` | Counts and timings per book. |

## How to read the surname columns

- **Attested**: the surname as read exists in the RTB 1942 corpus (~179,000 surnames) or recurs in the parish's own registers.
- **Possible misread**: a surname common in the region explains the OCR spelling through a typical Kurrent misreading (for example capital S read as F/L/R/G, rn read as m, u as n). The suggestion and its confidence are given; the alternatives list the other candidates.
- **New / rare**: no attested match and no convincing alternative, so it may be a genuine surname not in the corpus. It is kept as read.

Suggestions never change the transcribed text. Every suggestion has Review status "Pending".

**Aligned / needs review**: a spread is *aligned* when both halves contain the same number of entries; otherwise it is flagged for a manual check. Nothing is dropped in either case.

Method, timings and scaling estimates: see Poster 6 in `Parish Pernegg Workshop Poster/`.

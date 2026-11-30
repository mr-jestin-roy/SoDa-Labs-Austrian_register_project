# Pernegg OCR + decision pipeline (Chandra OCR 2 + Decider Flash)

Runs on the GPU VM (`ssh RTB_Backed_VLM_Machine1`), code at `~/pernegg/pipeline`, Python from
`/mnt/pernegg/venv`. The servers are started separately (`/mnt/pernegg/services/start_servers.sh`):
Chandra OCR 2 on `127.0.0.1:8010/v1` (served name `chandra`) and the decider on `127.0.0.1:8020`.

## Stages (one status marker per half in `/mnt/pernegg/work/state.sqlite`)

| status | step | code |
|---|---|---|
| split | half found in `/mnt/pernegg/halves/<sig>/` (`split_manifest.csv`) | `run_pipeline.discover` |
| ocr_done | Chandra OCR, `--concurrency` in flight (default 12), max_tokens 4096, temperature 0.1, Chandra's own `ocr_layout` prompt; truncated / looping / text-block answers get one retry (repetition_penalty 1.05, answer forced to start with `<table`) | `chandra_client.py`, `detectors.py` |
| parsed | HTML → rows (8 CPU workers), date-range check, surname columns + RTB candidates | `html_parser.py`, `postprocess.py`, `rtb.py` |
| decided | decider: page type per half, filler yes/no per row, RTB surname pick (OCR reading, up to 4 RTB candidates, "none of these") | `decider_client.py`, `postprocess.py` |
| written | `/mnt/pernegg/out/xlsx/<sig>/<label>_<side>.xlsx` | `xlsx_writer.py` |

Other markers: `missing` (not on disk, logged), `skipped` (`--skip-single`), `ocr_error` / `decide_error`
(retried on the next start). A restart resumes every half at its first unfinished step.

Outputs: raw HTML `out/html/<sig>/` (first pass kept as `.pass1.html` when retried); JSON sidecars
`work/{ocr,parsed,decided}/<sig>/`; review workbook `out/review/review_list_consolidated.xlsx`
(half-page issues, filler rows p>0.5, RTB name suggestions, date-range violations, missing, per-book
summary); `out/run_summary.json` and `out/run_summary_per_book.csv`; log `work/pipeline.log`.

## Commands (on the VM)

```bash
cd ~/pernegg/pipeline
PY=/mnt/pernegg/venv/bin/python
# deps (once):  ~/.local/bin/uv pip install --python $PY -r requirements.txt
$PY run_pipeline.py --skip-index --dry-run                       # inventory, no requests
$PY run_pipeline.py --books 8758 --limit 10 --concurrency 12     # pilot
tmux new-session -d -s pernegg_run "cd ~/pernegg/pipeline && $PY run_pipeline.py --skip-index --concurrency 12 2>&1 | tee -a /mnt/pernegg/out/run.log"
tmux new-session -d -s pernegg_index "cd ~/pernegg/pipeline && $PY run_pipeline.py --only-index --concurrency 12 2>&1 | tee -a /mnt/pernegg/out/run_index.log"
$PY run_pipeline.py --skip-index --report-only                   # rebuild review workbook + summary
$PY -m unittest discover -s tests                                # offline tests
```

Monitor: `grep throughput /mnt/pernegg/out/run.log | tail`, `tmux attach -t pernegg_run` (detach Ctrl-b d),
`sqlite3 /mnt/pernegg/work/state.sqlite "select sig,status,count(*) from halves group by 1,2"`.
Stop cleanly with Ctrl-C in the tmux window; markers stay valid.

Other flags: `--books SIG ...`, `--labels "Seite 11-12"`, `--no-rtb`, `--skip-single`,
`--prompt ocr_layout|ocr|phase1|FILE`, `--wait-servers SECONDS`, `--root DIR` (test copy).

## Notes
- Decider is text-only (row cells + header); its API accepts images but GPU memory beside Chandra is tight.
  503 (OOM) answers are split into smaller batches automatically.
- `review` column reasons: `filler` (p_filler > 0.5), `date YYYY` (year outside the book's range:
  after_book_end / before_book_start (110-year slack for birth years) / implausible ≥ 2000), `rtb`
  (decider picked a different spelling or abstained). Later marginal notes (e.g. a death year in a
  baptism book) are flagged too; they are review hints, not errors.
- Probabilities are calibrated ranking scores, not proof (see the Run Poster's limits).

## Spread recombination (`spread_merge.py` + `spread_template.py`, runs on the Mac)

Joins each spread's `<label>_L.xlsx` + `<label>_R.xlsx` into complete register entries with a fixed
column template per register type, text-only surname suggestions and a Year column.

```bash
python3 pipeline/spread_merge.py                                  # Pernegg: build + verify (~40 s)
python3 pipeline/spread_merge.py --parish frohnleiten --sync      # pull that parish's out/ from the VM, then build
```

Each parish lives in `Google Drive Excel outputs for Paul/<Display name>/` (change with `--root`):
it reads `xlsx/<book>/`, `surnames_v2/books/*_<book>_surnames.csv` and `run_summary_per_book.csv`, and
writes `xlsx_spreads/`. `state.sqlite` stays in the pipeline folders (`run_2026-11-30/work/` for
Pernegg, `Graz-Seckau OCR/vm_snapshot/<slug>/work/` otherwise), raw manifests in `vm_snapshot/raw/`.
Book types and year ranges come from `books_1900_1938.csv`. A missing surname CSV only leaves those
columns empty. Needs only `openpyxl`.
Outside Pernegg only non-index books are in scope; index books are left out of the build and the QA.

Outputs: `<sig>/<label>.xlsx` (sheets `Entries`, verbatim `Left_Page` / `Right_Page`, `Column_map`,
`Text blocks`), `<sig>/_book_<sig>_all_spreads.xlsx`, `<parish>_parish_all_books.xlsx` (a sheet per
book, surname dictionary, QA), `QA_spread_report.csv`, `QA_book_summary.csv`, `mapping_coverage.csv`, and `QA_verification_<parish>.csv` (per book: spreads
expected from the raw manifest + state db vs files present, both halves, canonical header, cells lost,
surname IDs matching their OCR cell, aligned / needs_review, one-line verdict). A book whose halves
carry the older death form ("Zeit des Sterbens", e.g. Roethelstein 16302) or the older marriage form
(no Post-Nr., e.g. St. Dionysen 9407) or the 12-column death form (Breitenau 8791) gets that form's
columns. `form_check` in the verification report warns when a book's usual table width does not match
the chosen form; look at the columns of any new parish before relying on them.

- Layout: baptism / marriage L + R side by side; death entries stacked with a `side` column; index
  one row per name (`Register, Name, Datum, Seite`).
- Template mapping uses header, content (priest, age, cause-of-death) and position anchors. Chandra's
  grid is often shifted against its own header, so a mapped column can still hold the neighbouring
  field. Cells it cannot place are in `unmapped`; the original layout is in `Left_Page` / `Right_Page`.
- Surnames: suggestion, confidence and alternatives/reason are filled only for `possible_misread`;
  other outcomes show the outcome only. OCR cells are never changed. All suggestions are unreviewed.
- `Year basis` says how `Year` was found; anything starting `derived:` is not read from the entry.
- `aligned` means L and R entry counts agree (death / index: both halves had a table). It has **not**
  been checked against page images. In `needs_review` side-by-side files, R cells on a row must not be
  trusted as belonging to the L entry.
- The verifier checks that every non-empty half-file table cell is in its mapped column and that the
  `Left_Page` / `Right_Page` copies are identical. It does not measure OCR or mapping accuracy.

#!/usr/bin/env bash
# Move this run's deliverables (Excel, CSV, HTML, QA) into one folder for Paul.
# Logs, status databases and working state stay in the pipeline folders.
#   bash move_deliverables.sh            # dry run: prints what would move
#   bash move_deliverables.sh --go       # move
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$REPO/Google Drive Excel outputs for Paul"
GO=${1:-}
DELIV=(xlsx_spreads xlsx surnames_v2 html review run_summary.json run_summary_per_book.csv)

# parish display name | source out/ folder
PARISHES=(
  "Pernegg|$REPO/Phase 2 Parish Pernegg/run_2026-11-30/out"
  "Roethelstein|$REPO/Graz-Seckau OCR/vm_snapshot/roethelstein/out"
  "St. Dionysen-Oberaich|$REPO/Graz-Seckau OCR/vm_snapshot/st-dionysen-oberaich/out"
  "Breitenau|$REPO/Graz-Seckau OCR/vm_snapshot/breitenau/out"
)

for entry in "${PARISHES[@]}"; do
  name="${entry%%|*}"; src="${entry#*|}"
  dst="$DEST/$name"
  [ -d "$src" ] || { echo "skip $name: $src not found"; continue; }
  for item in "${DELIV[@]}"; do
    [ -e "$src/$item" ] || continue
    if [ "$GO" = "--go" ]; then
      mkdir -p "$dst"
      if [ -e "$dst/$item" ]; then
        # merge into an existing folder (e.g. after a sync), then drop the source
        rsync -a "$src/$item" "$dst/" && rm -rf "$src/$item"
      else
        mv "$src/$item" "$dst/"
      fi
      echo "moved $name/$item"
    else
      echo "would move: $src/$item -> $dst/$item"
    fi
  done
  # leftovers from the dropped image-crop approach are not deliverables
  [ "$GO" = "--go" ] && rm -rf "$dst/surnames_v2/crop_check"
done
[ "$GO" = "--go" ] && du -sh "$DEST"/* && find "$DEST" -name '*.jpg' | wc -l | xargs echo "images in folder:"

#!/usr/bin/env bash
# Copy OCR/decision outputs, manifests and logs from the Nectar VM to this repo. Never copies images.
#   bash sync_outputs_to_mac.sh            # once
#   bash sync_outputs_to_mac.sh 1800       # every 30 min until stopped
# Deliverables (Excel, CSV, HTML, QA) go to "Google Drive Excel outputs for Paul/<Parish>/";
# logs, status DBs and working state stay in the pipeline folders.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
HOST=RTB_Backed_VLM_Machine1
PAUL="$REPO/Google Drive Excel outputs for Paul"
SNAP="$REPO/Graz-Seckau OCR/vm_snapshot"
PERNEGG_RUN="$REPO/Phase 2 Parish Pernegg/run_2026-11-30"
RS=(rsync -a --prune-empty-dirs -e "ssh -o BatchMode=yes -o ConnectTimeout=20"
    --exclude '*.jpg' --exclude '*.jpeg' --exclude '*.png' --exclude '*.part' --exclude 'halves/'
    --exclude 'crop_check/')

display_name() {   # parish slug -> folder name in the Paul folder
  case "$1" in
    roethelstein) echo "Roethelstein" ;;
    st-dionysen-oberaich) echo "St. Dionysen-Oberaich" ;;
    breitenau) echo "Breitenau" ;;
    frohnleiten) echo "Frohnleiten" ;;
    bruck-an-der-mur) echo "Bruck an der Mur" ;;
    *) echo "$1" ;;
  esac
}

sync_once() {
  echo "$(date '+%F %T') sync start"
  # Pernegg: deliverables to the Paul folder, logs + working state to the run folder
  "${RS[@]}" --exclude '*.log' "$HOST:/mnt/pernegg/out/" "$PAUL/Pernegg/"
  "${RS[@]}" --include '*.log' --exclude '*' "$HOST:/mnt/pernegg/out/" "$PERNEGG_RUN/logs/"
  "${RS[@]}" "$HOST:/mnt/pernegg/work/" "$PERNEGG_RUN/work/"
  # Graz-Seckau: download status, manifests and top-level logs stay in the snapshot
  "${RS[@]}" --include '*/' --include 'manifest.csv' --include '*.log' --include '*.csv' \
      --exclude 'out/' --exclude 'work/' --exclude '*' \
      "$HOST:/mnt/matricula/graz-seckau/" "$SNAP/"
  # per parish: out/ deliverables to the Paul folder, work/ to the snapshot
  for slug in $(ssh -o BatchMode=yes -o ConnectTimeout=20 "$HOST" \
                 'for d in /mnt/matricula/graz-seckau/*/out; do basename "$(dirname "$d")"; done' 2>/dev/null); do
    name="$(display_name "$slug")"
    "${RS[@]}" --exclude '*.log' "$HOST:/mnt/matricula/graz-seckau/$slug/out/" "$PAUL/$name/"
    "${RS[@]}" "$HOST:/mnt/matricula/graz-seckau/$slug/work/" "$SNAP/$slug/work/"
  done
  date '+%F %T' > "$PAUL/LAST_SYNC.txt"
  echo "$(date '+%F %T') sync done: $(du -sh "$PAUL" | cut -f1) deliverables"
}

mkdir -p "$PAUL" "$SNAP"
if [ "${1:-}" ]; then
  while true; do sync_once; sleep "$1"; done
else
  sync_once
fi

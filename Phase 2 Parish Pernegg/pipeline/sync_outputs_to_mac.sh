#!/usr/bin/env bash
# Copy OCR/decision outputs, manifests and logs from the Nectar VM to this repo. Never copies images.
#   bash sync_outputs_to_mac.sh            # once
#   bash sync_outputs_to_mac.sh 1800       # every 30 min until stopped
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
HOST=RTB_Backed_VLM_Machine1
RS=(rsync -a --prune-empty-dirs -e "ssh -o BatchMode=yes -o ConnectTimeout=20"
    --exclude '*.jpg' --exclude '*.jpeg' --exclude '*.png' --exclude '*.part' --exclude 'halves/')

sync_once() {
  echo "$(date '+%F %T') sync start"
  # Pernegg run: outputs (HTML, xlsx, CSV, review, surnames_v2), state DB + parsed JSON, logs
  "${RS[@]}" "$HOST:/mnt/pernegg/out/" "$REPO/Phase 2 Parish Pernegg/run_2026-11-30/out/"
  "${RS[@]}" "$HOST:/mnt/pernegg/work/" "$REPO/Phase 2 Parish Pernegg/run_2026-11-30/work/"
  # Graz-Seckau: per-parish out/ + work/, download status, manifests, logs (no raw images)
  "${RS[@]}" --include '*/' --include 'manifest.csv' --include '*.log' --include '*.csv' \
      --include 'out/***' --include 'work/***' --exclude '*' \
      "$HOST:/mnt/matricula/graz-seckau/" "$REPO/Graz-Seckau OCR/vm_snapshot/"
  date '+%F %T' > "$REPO/Graz-Seckau OCR/vm_snapshot/LAST_SYNC.txt"
  echo "$(date '+%F %T') sync done: $(du -sh "$REPO/Graz-Seckau OCR/vm_snapshot" | cut -f1) Graz-Seckau, $(du -sh "$REPO/Phase 2 Parish Pernegg/run_2026-11-30" | cut -f1) Pernegg"
}

mkdir -p "$REPO/Graz-Seckau OCR/vm_snapshot"
if [ "${1:-}" ]; then
  while true; do sync_once; sleep "$1"; done
else
  sync_once
fi

#!/usr/bin/env bash
# Two-phase Pernegg run, unattended:
#   phase 1  Chandra OCR 2 only (HTML + parsed rows), non-index books then index books
#   switch   stop Chandra, start N decider replicas on the freed GPU
#   phase 2  decider + RTB checks + Excel for all 9 books, spread over the replicas
# Usage (on the VM, in tmux):  bash run_chain.sh [replicas=4] [ocr_concurrency=28]
set -u
REPLICAS=${1:-4}
OCR_CONC=${2:-28}
PY=/mnt/pernegg/venv/bin/python
SVC=/mnt/pernegg/services
OUT=/mnt/pernegg/out
cd "$(dirname "$0")"
log() { echo "$(date +%H:%M:%S) CHAIN: $*" | tee -a "$OUT/chain.log"; }

# 1a. wait for any phase-1 run already going (non-index, started separately)
while pgrep -f "^$PY run_pipeline.py .*--ocr-only" >/dev/null; do sleep 30; done
log "non-index phase 1 finished (or was not running); making sure it is complete"
$PY run_pipeline.py --skip-index --ocr-only --concurrency "$OCR_CONC" >>"$OUT/run_ocr.log" 2>&1

# 1b. index books, OCR only
log "index phase 1 starting"
$PY run_pipeline.py --only-index --ocr-only --concurrency "$OCR_CONC" >>"$OUT/run_ocr_index.log" 2>&1
log "index phase 1 finished"

# 2. swap Chandra for decider replicas
tmux kill-session -t chandra_srv 2>/dev/null
for i in $(seq 1 60); do pgrep -f "vllm serve" >/dev/null || break; sleep 2; done
log "Chandra stopped; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
URLS=""
for k in $(seq 0 $((REPLICAS - 1))); do
  port=$((8020 + k))
  tmux kill-session -t "decider_$port" 2>/dev/null
  tmux new-session -d -s "decider_$port" "$SVC/run_decider_port.sh $port 2>&1 | tee -a $SVC/decider_$port.log"
  for i in $(seq 1 120); do curl -sf "127.0.0.1:$port/health" >/dev/null && break; sleep 5; done
  log "decider replica on :$port up; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  URLS="${URLS:+$URLS,}http://127.0.0.1:$port"
done

# 3. phase 2 for all books (non-index first, then index), then the report
log "phase 2 starting with $REPLICAS replicas: $URLS"
$PY run_pipeline.py --skip-index --decide-only --decider-url "$URLS" --decider-concurrency $((REPLICAS * 4)) --wait-servers 900 >>"$OUT/run_decide.log" 2>&1
$PY run_pipeline.py --only-index --decide-only --decider-url "$URLS" --decider-concurrency $((REPLICAS * 4)) --wait-servers 900 >>"$OUT/run_decide.log" 2>&1
log "phase 2 finished; building report"
$PY run_pipeline.py --report-only >>"$OUT/run_decide.log" 2>&1
log "ALL DONE"

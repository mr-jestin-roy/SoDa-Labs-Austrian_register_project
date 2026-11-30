#!/usr/bin/env bash
# Restart the decider as N smaller copies (8,192-token batches, ~12 GB each) and resume
# the decide-only stage for the given parishes.
#   BATCH_TOKENS=16384 bash restart_deciders.sh 4 st-dionysen-oberaich breitenau
# Memory per copy: ~12 GB at 8,192-token batches, 15–25 GB at 16,384.
set -u
N=${1:-6}; shift
BT=${BATCH_TOKENS:-8192}
PARISHES=("$@")
SVC=/mnt/pernegg/services
tmux kill-session -t gs_decide 2>/dev/null   # stop the decide run first; its status markers make it resumable
sleep 3
for s in $(tmux ls 2>/dev/null | cut -d: -f1 | grep '^decider_'); do tmux kill-session -t "$s"; done
for i in $(seq 1 60); do nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . || break; sleep 2; done
echo "GPU after stop: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
URLS=""
for k in $(seq 0 $((N - 1))); do
  p=$((8020 + k))
  tmux new-session -d -s "decider_$p" "DECIDER_BATCH_TOKENS=$BT $SVC/run_decider_port.sh $p 2>&1 | tee -a $SVC/decider_$p.log"
  for i in $(seq 1 60); do curl -sf "127.0.0.1:$p/health" >/dev/null && break; sleep 5; done
  URLS="${URLS:+$URLS,}http://127.0.0.1:$p"
done
echo "GPU with $N idle copies: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
CMD="cd ~/pernegg/pipeline && for s in ${PARISHES[*]}; do /mnt/pernegg/venv/bin/python run_pipeline.py --parish \$s --skip-index --decide-only --decider-url $URLS --decider-concurrency $((N * 4)) --wait-servers 600; /mnt/pernegg/venv/bin/python run_pipeline.py --parish \$s --report-only; done 2>&1 | tee -a /mnt/matricula/graz-seckau/decide_ring1.log"
tmux kill-session -t gs_decide 2>/dev/null
tmux new-session -d -s gs_decide "$CMD"
echo "gs_decide started with $N copies: $URLS"

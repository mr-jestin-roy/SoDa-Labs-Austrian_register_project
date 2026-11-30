#!/usr/bin/env bash
# pplx-decider-flash-v1.2 replica; usage: run_decider_port.sh PORT (model card reference path, transformers)
export HF_HOME=/mnt/hf
export HF_HUB_OFFLINE=1
export DECIDER_BATCH_TOKENS=${DECIDER_BATCH_TOKENS:-16384}
export TMPDIR=/mnt/pernegg/services/tmp
mkdir -p "$TMPDIR"
cd /mnt/pernegg/services
exec /mnt/pernegg/venv-decider/bin/uvicorn decider_server:app --host 127.0.0.1 --port ${1:-8020} --workers 1

#!/usr/bin/env bash
# Phase 1 (OCR only, decider stopped): Chandra OCR 2 on vLLM 0.34.0, OpenAI-compatible API on 127.0.0.1:8010
export HF_HOME=/mnt/hf
export HF_HUB_OFFLINE=1
export TMPDIR=/mnt/pernegg/services/tmp
export VLLM_CACHE_ROOT=/mnt/pernegg/services/vllm_cache
export TORCHINDUCTOR_CACHE_DIR=/mnt/pernegg/services/inductor_cache
export TRITON_CACHE_DIR=/mnt/pernegg/services/triton_cache
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT"
exec /mnt/pernegg/venv/bin/vllm serve datalab-to/chandra-ocr-2 \
  --revision af93b47dba1b47b6640c86ccf487ed2260ab9a09 \
  --host 127.0.0.1 --port 8010 \
  --served-model-name chandra \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 \
  --max-model-len 32768 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --enable-prefix-caching \
  --enable-chunked-prefill

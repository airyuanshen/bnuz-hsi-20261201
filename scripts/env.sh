#!/bin/bash
# env.sh — source this before running anything (keeps every path inside ./hsi)
ROOT="${HSI_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}"
export HSI_ROOT="$ROOT"
if [ -f "$HSI_ROOT/code/main.py" ]; then
    export HSI_CODE="${HSI_CODE:-$HSI_ROOT/code}"
else
    export HSI_CODE="${HSI_CODE:-$HSI_ROOT}"
fi
export HSI_DATA=$HSI_ROOT/data
export HSI_WORK=$HSI_ROOT/work
export HSI_OUT=$HSI_ROOT/out
export PATH=$HSI_ROOT/env/venv/bin:$PATH
export PYTHONPATH=$HSI_CODE/src:${PYTHONPATH:-}
export HF_ENDPOINT=https://hf-mirror.com          # hf.co is blocked, mirror is reachable
export HF_HOME=$HSI_ROOT/env/hf_cache
export TORCH_HOME=$HSI_ROOT/env/torch_cache
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
# auto = use the GPU when the allocation has one, fall back to CPU otherwise
export BNUZ_DEVICE=${BNUZ_DEVICE:-auto}
export BNUZ_HSI_DATA=$HSI_DATA                    # consumed by bnuz_hsi.config
export HSI_DATA_HSI=$HSI_DATA/HSI
export HSI_DATA_DSM=$HSI_DATA/DSM
export HSI_DATA_KML=$HSI_DATA/KML
mkdir -p "$HF_HOME" "$TORCH_HOME"

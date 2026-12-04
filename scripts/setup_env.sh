#!/bin/bash
# setup_env.sh — build an ISOLATED virtualenv for the HSI project.
# Nothing outside the configured HSI_ROOT is modified.
set -u
export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com
ROOT="${HSI_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}"
VENV=$ROOT/env/venv
LOG=$ROOT/logs/env_setup.log
mkdir -p "$ROOT/logs" "$ROOT/env"

{
  echo "=== $(date -Is) start"
  if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV" || { echo "venv FAILED"; exit 1; }
  fi
  P="$VENV/bin/python -m pip"
  $P install -q -U pip setuptools wheel
  echo "=== $(date -Is) core scientific stack"
  $P install -q numpy scipy scikit-learn scikit-image pandas tifffile pillow matplotlib joblib tqdm requests
  echo "=== $(date -Is) torch cu126"
  $P install -q torch torchvision --index-url https://download.pytorch.org/whl/cu126
  echo "=== $(date -Is) gradient boosting + vision models"
  $P install -q xgboost timm transformers huggingface_hub safetensors
  $P install -q opencv-python-headless || echo "WARN opencv failed"
  $P install -q catboost || echo "WARN catboost failed (optional)"
  echo "=== $(date -Is) versions"
  "$VENV/bin/python" - <<'PY'
import sys
print("python", sys.version.split()[0])
for m in ("numpy","scipy","sklearn","skimage","pandas","tifffile","torch","torchvision","xgboost","timm","transformers","cv2"):
    try:
        mod=__import__(m); print(f"  {m:12s}", getattr(mod,"__version__","?"))
    except Exception as e:
        print(f"  {m:12s} MISSING ({type(e).__name__})")
try:
    import torch; print("  torch.cuda build:", torch.version.cuda, "available:", torch.cuda.is_available())
except Exception: pass
PY
  echo "=== $(date -Is) done"
} >>"$LOG" 2>&1

echo "setup_env finished, see $LOG"

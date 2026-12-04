#!/bin/bash
# setup_env2.sh — repaired installer: wheels only (login-node gcc 4.8.5 cannot build
# anything), torch pinned to a version that exists in this cluster's pip snapshot.
set -u
export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com
ROOT="${HSI_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}"
VENV=$ROOT/env/venv
LOG=$ROOT/logs/env_setup.log
mkdir -p "$ROOT/logs" "$ROOT/env"
exec >>"$LOG" 2>&1

echo "=== $(date -Is) setup_env2 start"
rm -rf "$VENV"
python3 -m venv "$VENV" || { echo "venv FAILED"; exit 1; }
P="$VENV/bin/python -m pip"
$P install -q -U pip setuptools wheel || exit 1
echo "--- pip $($VENV/bin/python -m pip --version)"

W="--only-binary=:all: --no-cache-dir"
echo "=== core (wheels only)"
$P install -q $W numpy scipy scikit-learn scikit-image pandas tifffile pillow matplotlib joblib tqdm requests || echo "WARN core partial"
echo "=== boosting"
$P install -q $W xgboost || echo "WARN xgboost failed"
$P install -q $W catboost || echo "WARN catboost failed (optional)"
echo "=== torch (pypi linux wheel already bundles CUDA)"
$P install -q $W "torch==2.6.0" || echo "WARN torch from pypi failed"
$P install -q $W "torchvision==0.21.0" || echo "WARN torchvision failed (optional)"
echo "=== vision / VFM"
$P install -q $W timm transformers huggingface_hub safetensors || echo "WARN timm/transformers failed"
$P install -q $W opencv-python-headless || echo "WARN opencv failed"

echo "=== $(date -Is) versions"
"$VENV/bin/python" - <<'PY'
import sys
print("python", sys.version.split()[0])
for m in ("numpy","scipy","sklearn","skimage","pandas","tifffile","torch","torchvision","xgboost","timm","transformers","cv2","matplotlib"):
    try:
        mod=__import__(m); print(f"  {m:12s}", getattr(mod,"__version__","?"))
    except Exception as e:
        print(f"  {m:12s} MISSING ({type(e).__name__})")
try:
    import torch
    print("  torch.version.cuda =", torch.version.cuda)
except Exception:
    pass
PY
echo "=== $(date -Is) setup_env2 done"

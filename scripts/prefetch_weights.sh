#!/bin/bash
# prefetch_weights.sh — warm the HuggingFace cache for the DINOv2 / DINOv3-SAT backbones
# used by `python main.py extract-dino`.  Runs after setup_env.sh finished.
set -u
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
LOG=$HSI_ROOT/logs/prefetch_weights.log
{
  echo "=== $(date -Is) prefetch (HF_ENDPOINT=$HF_ENDPOINT)"
  python - <<'PY'
import os, traceback
from huggingface_hub import snapshot_download
targets = [
    "timm/vit_base_patch14_reg4_dinov2.lvd142m",
    "timm/vit_large_patch16_dinov3.sat493m",
]
for t in targets:
    try:
        p = snapshot_download(t, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.bin", "*.npz"])
        print("OK", t, "->", p, flush=True)
    except Exception as e:
        print("FAIL", t, type(e).__name__, str(e)[:200], flush=True)
print("--- timm load check ---")
try:
    import timm, torch
    for name in ("vit_base_patch14_reg4_dinov2.lvd142m",):
        m = timm.create_model(name, pretrained=True, num_classes=0)
        print("timm ok", name, sum(p.numel() for p in m.parameters())/1e6, "M params", flush=True)
except Exception:
    traceback.print_exc()
PY
  echo "=== $(date -Is) done"
} >>"$LOG" 2>&1
echo "prefetch finished -> $LOG"

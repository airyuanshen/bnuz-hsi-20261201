#!/bin/bash
# run_pipeline.sh — run any subset of the BNUZ-HSI pipeline stages, in order.
#   bash scripts/run_pipeline.sh                      # full chain (CPU+GPU stages)
#   bash scripts/run_pipeline.sh qa mosaic features   # subset
#   bash scripts/run_pipeline.sh train infer
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$HSI_CODE"
export BNUZ_HSI_DATA="$HSI_DATA"

STAGES=("$@")
if [ ${#STAGES[@]} -eq 0 ]; then
  STAGES=(qa mosaic features dataset extract-dino train infer)
fi

for s in "${STAGES[@]}"; do
  echo "===== $(date -Is)  stage: $s ====="
  case "$s" in
    extract-dino) python main.py extract-dino --backbone dinov3_sat ;;
    train)        python main.py train --preset "${PRESET:-champion_v3}" --bundle "${BUNDLE:-champion_v3}" ;;
    infer)        python main.py infer --bundle "${BUNDLE:-champion_v3}" ;;
    *)            python main.py "$s" ;;
  esac
done
echo "===== $(date -Is)  all stages done ====="

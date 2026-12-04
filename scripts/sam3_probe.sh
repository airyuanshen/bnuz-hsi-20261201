#!/bin/bash
# sam3_probe.sh — queue the SAM-family probe on a GPU node (after the user's jobs).
set -uo pipefail
ROOT="${HSI_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}"
source "$ROOT/scripts/env.sh"
source "$ROOT/scripts/env.sh"
D="${DEP:-}"
if [ -z "$D" ] && [ -z "${NODEPS:-}" ]; then
  D=$(squeue -h -u "$USER" -o "%i %j" | awk '$2 !~ /^hsi-/ {print $1}' | paste -sd: -)
fi
ARGS=(--parsable --job-name="hsi-sam3" --partition=gpu-smx --nodes=1 --ntasks=1
      --cpus-per-task=8 --gres=gpu:a800:1 --time=01:00:00 --requeue
      --chdir="$HSI_CODE" --output="$ROOT/logs/sam3_%j.log")
[ -n "$D" ] && { ARGS+=(--dependency="afterany:$D"); echo "queued after: $D"; }
JID=$(sbatch "${ARGS[@]}" --wrap "source $ROOT/scripts/env.sh; cd $HSI_CODE; python $ROOT/scripts/probe_sam3.py --tiles ${TILES:-3} --model ${SAM_MODEL:-facebook/sam3}")
echo "submitted: $JID"; echo "$JID $(date -Is) sam3-probe" >> "$ROOT/logs/SUBMIT_LEDGER.txt"

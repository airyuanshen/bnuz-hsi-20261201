#!/bin/bash
# submit.sh — queue a HSI job *after* the user's currently running jobs finish.
#     bash scripts/submit.sh train infer          # waits for current jobs
#     NODEPS=1 bash scripts/submit.sh info        # queue immediately
#     DEP=<jobid> bash scripts/submit.sh infer    # explicit dependency
set -uo pipefail
ROOT="${HSI_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}"
source "$ROOT/scripts/env.sh"
mkdir -p "$ROOT/logs"
NAME="hsi-$(date +%m%d-%H%M%S)"

DEP="${DEP:-}"
if [ -z "$DEP" ] && [ -z "${NODEPS:-}" ]; then
  # jobs of this user that are still alive and are NOT ours
  DEP=$(squeue -h -u "$USER" -o "%i %j" | grep -v " ${NAME} " | awk '$2 !~ /^hsi-/ {print $1}' | paste -sd: -)
fi

ARGS=(--parsable --job-name="$NAME" --partition=gpu-smx --nodes=1 --ntasks=1
      --cpus-per-task=8 --gres=gpu:a800:1 --time=04:00:00 --requeue
      --chdir="$HSI_CODE" --output="$ROOT/logs/${NAME}_%j.log")
if [ -n "$DEP" ]; then
  ARGS+=(--dependency="afterany:$DEP")
  echo "queued AFTER job(s): $DEP"
else
  echo "no dependency (queueing immediately)"
fi
JID=$(sbatch "${ARGS[@]}" "$ROOT/scripts/hsi_job.sh" "$@")
echo "submitted job: $JID"
echo "$JID $(date -Is) $*" >> "$ROOT/logs/SUBMIT_LEDGER.txt"
squeue -j "$JID" -o "%.10i %.20j %.9T %.10M %R" || true

#!/bin/bash
# run_shared.sh — run project stages inside an ALREADY RUNNING job's allocation
# (same physical GPU, no new gres request => the account's 1-GPU quota is untouched).
#
# Owner-first policy is enforced twice:
#   1) hard allocator ceiling  HSI_VRAM_GIB (default 10 GiB)
#   2) watchdog: free < HSI_VRAM_LOW_GIB (default 5.5 GiB)  => our process exits(97)
#
#   bash scripts/run_shared.sh 294348            # VRAM probe only (HSI_PROBE=1 default here)
#   bash scripts/run_shared.sh 294348 infer
#   bash scripts/run_shared.sh 294348 extract-dino train infer
#
#   HSI_PROBE=1 bash scripts/run_shared.sh 294348
set -uo pipefail
JID=${1:-}
[ -z "$JID" ] && { echo "usage: run_shared.sh <jobid> [stage...]"; exit 2; }
shift
ROOT="${HSI_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)}"
source "$ROOT/scripts/env.sh"
export HSI_VRAM_GIB=${HSI_VRAM_GIB:-10}
export HSI_VRAM_LOW_GIB=${HSI_VRAM_LOW_GIB:-5.5}
export HSI_VRAM_START_GIB=${HSI_VRAM_START_GIB:-16.5}
export HSI_GUARD_TAG=${HSI_GUARD_TAG:-shared}

STATE=$(squeue -j "$JID" -h -o "%T" 2>/dev/null)
[ "$STATE" = "RUNNING" ] || { echo "job $JID state=$STATE (need RUNNING)"; exit 3; }
echo "sharing job $JID | budget ${HSI_VRAM_GIB} GiB | yield when free < ${HSI_VRAM_LOW_GIB} GiB"

if [ "${HSI_PROBE:-0}" = "1" ] || [ $# -eq 0 ]; then set -- probe; fi

srun --jobid="$JID" --overlap --nodes=1 --ntasks=1 --cpus-per-task="${HSI_CPUS:-6}" \
     --export=ALL --unbuffered bash -c '
       cd -- "$HSI_CODE" || exit 1
       nvidia-smi --query-gpu=memory.used,memory.total,memory.free,utilization.gpu --format=csv,noheader
       for stage in "$@"; do
         case "$stage" in
           probe)        entry=("$HSI_ROOT/scripts/probe_vram.py");;
           extract-dino) entry=(main.py extract-dino --backbone dinov3_sat);;
           train)        entry=(main.py train --preset "${PRESET:-champion_v3}" --bundle "${BUNDLE:-champion_v3}");;
           infer)        entry=(main.py infer --bundle "${BUNDLE:-champion_v3}");;
           *)            entry=(main.py "$stage");;
         esac
         printf "===== stage: %s\n" "$stage"
         python "$HSI_ROOT/scripts/run_capped.py" "${entry[@]}" || exit "$?"
       done
     ' bash "$@"
RC=$?
if [ $RC -eq 97 ]; then
  echo "!! yielded to the owner job (free VRAM hit the low-water mark). Rerun later; caches are on disk."
fi
exit $RC

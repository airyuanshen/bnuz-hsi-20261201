#!/bin/bash
#SBATCH --job-name=hsi
#SBATCH --partition=gpu-smx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a800:1
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=slurm_%j.log
# ^ keep --dependency / --job-name / --output overrides on the sbatch command line
#
# hsi_job.sh — Slurm entry point. Pass pipeline stages as arguments.
#   sbatch scripts/hsi_job.sh train infer
#   sbatch scripts/hsi_job.sh qa mosaic features dataset extract-dino
set -euo pipefail
source "${HSI_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/env.sh"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) $(date -Is)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
bash "$HSI_ROOT/scripts/run_pipeline.sh" "$@"

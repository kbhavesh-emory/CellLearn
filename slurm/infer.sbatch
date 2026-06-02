#!/bin/bash
#SBATCH --job-name=celllearn-infer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1                 # 1x Tesla P100 16GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-0                  # set 0-(N-1) to fan out over N slides
#SBATCH --output=runs/logs/slurm-infer-%A_%a.out

set -euo pipefail
mkdir -p runs/logs

module load cuda/12.4 2>/dev/null || true
source "${VENV:-/nashome/bhavesh/mlwork/.venv}/bin/activate"

export BDSA_API_KEY="${BDSA_API_KEY:?export BDSA_API_KEY before submitting}"
export HF_TOKEN="${HF_TOKEN:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

CONFIG="${CONFIG:-configs/default.yaml}"

# Map the array index to one slide id from $ITEMS (space-separated), else run all.
if [[ -n "${ITEMS:-}" ]]; then
  read -ra IDS <<< "$ITEMS"
  ITEM="${IDS[$SLURM_ARRAY_TASK_ID]}"
  # Stages 6 -> 9 -> 8 for this slide
  celllearn -c "$CONFIG" upload "$ITEM"
  celllearn -c "$CONFIG" review "$ITEM"
else
  celllearn -c "$CONFIG" run
fi

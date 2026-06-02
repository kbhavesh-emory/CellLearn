#!/bin/bash
#SBATCH --job-name=celllearn-predict
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nashome/bhavesh/mlwork/ROI-BDSA/runs/logs/slurm-predict-%j.out

# Reuse the already-trained model (runs/models/dinov2_classifier.pt) and run
# Stages 6 -> 9 -> 8 on one slide:  infer -> upload AI_Cell_v1 -> push Review_Cell.
set -euo pipefail
PROJ=/nashome/bhavesh/mlwork/ROI-BDSA
VENV=/nashome/bhavesh/mlwork/.venv
mkdir -p "$PROJ/runs/logs"; cd "$PROJ"
source "$VENV/bin/activate"

export BDSA_API_KEY="${BDSA_API_KEY:-ubZivjIYXmFfzj88ZBIW0nHwqmXttYeFIsQOa0Iv}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ITEM="${ITEM:-69b8863371869a7386223fdd}"
echo "host=$(hostname) job=${SLURM_JOB_ID:-NA} item=$ITEM"

python -m celllearn.cli \
  --set model.encoder=dinov2 \
  --set inference.tile_size=${TILE:-2048} \
  --set inference.overlap=${OVERLAP:-0.0} \
  --set inference.max_cells=${MAXCELLS:-2000} \
  --set detection.per_tile_cap=${CAP:-300} \
  --set detection.classify_threshold=${THR:-0.85} \
  -c configs/default.yaml \
  predict "$ITEM"

echo "=== predict finished ==="

#!/bin/bash
#SBATCH --job-name=celllearn-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1                 # 1x Tesla P100 16GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=runs/logs/slurm-train-%j.out

set -euo pipefail
mkdir -p runs/logs

# --- environment -----------------------------------------------------------
module load cuda/12.4 2>/dev/null || true
source "${VENV:-/nashome/bhavesh/mlwork/.venv}/bin/activate"

export BDSA_API_KEY="${BDSA_API_KEY:?export BDSA_API_KEY before submitting}"
export HF_TOKEN="${HF_TOKEN:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# P100 has no bf16/TF32; keep fp16 AMP (model.amp=true in config)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CONFIG="${CONFIG:-configs/default.yaml}"

# Stage 1 -> 4: harvest, build dataset, train the foundation-model classifier
celllearn -c "$CONFIG" harvest
celllearn -c "$CONFIG" dataset
celllearn -c "$CONFIG" train --set model.encoder="${ENCODER:-phikon}" \
                             model.batch_size="${BATCH:-64}" \
                             model.grad_accum="${ACCUM:-2}"
# Stage 7: build the similarity index from the (now updated) annotations
celllearn -c "$CONFIG" index

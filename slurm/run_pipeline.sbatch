#!/bin/bash
#SBATCH --job-name=celllearn-run
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nashome/bhavesh/mlwork/ROI-BDSA/runs/logs/slurm-run-%j.out

# End-to-end continuous-learning pipeline on one GPU node:
#   harvest -> dataset -> train -> index -> infer -> upload -> review
set -euo pipefail

PROJ=/nashome/bhavesh/mlwork/ROI-BDSA
VENV=/nashome/bhavesh/mlwork/.venv
mkdir -p "$PROJ/runs/logs"
cd "$PROJ"
source "$VENV/bin/activate"

# BDSA key: prefer env, else the dev fallback baked into configs/default.yaml
export BDSA_API_KEY="${BDSA_API_KEY:-ubZivjIYXmFfzj88ZBIW0nHwqmXttYeFIsQOa0Iv}"
export HF_TOKEN="${HF_TOKEN:-}"
# weights are pre-cached on the shared FS -> run offline, no compute-node internet needed
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "host=$(hostname)  job=${SLURM_JOB_ID:-NA}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python -m celllearn.cli \
  --set model.encoder=${ENCODER:-dinov2} \
  --set model.torch_compile=false \
  --set model.epochs=${EPOCHS:-15} \
  --set model.num_workers=${SLURM_CPUS_PER_TASK:-8} \
  -c configs/default.yaml \
  run

echo "=== pipeline finished ==="

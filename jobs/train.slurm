#!/bin/bash
#SBATCH --job-name=raven_train
#SBATCH --time=168:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --output=jobs/slurm-%j.out
#SBATCH --error=jobs/slurm-%j.err

set -euo pipefail
BUNDLE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BUNDLE_DIR"
export TORCH_HOME="$BUNDLE_DIR/weights/torch"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Activate your environment before submission, or uncomment a local command:
# source "$BUNDLE_DIR/.venv/bin/activate"
srun python train.py "$@"

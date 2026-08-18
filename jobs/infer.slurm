#!/bin/bash
#SBATCH --job-name=raven_infer
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=jobs/slurm-%j.out
#SBATCH --error=jobs/slurm-%j.err

set -euo pipefail
BUNDLE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BUNDLE_DIR"
export TORCH_HOME="$BUNDLE_DIR/weights/torch"

# Example: sbatch jobs/infer.slurm nifti input.nii.gz output.nii.gz
srun python infer.py "$@"

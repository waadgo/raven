#!/bin/bash
#SBATCH --job-name=f2_nodegrade_nfg64_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.05_3dlpips_AEv5.sh
#SBATCH --account=def-zeighami
#SBATCH --time=140:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=150G
#SBATCH --output=slurms/output_f2_nodegrade_nfg64_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.05_3dlpips_AEv5_%j.out
#SBATCH --error=slurms/error_f2_nodegrade_nfg64_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.05_3dlpips_AEv5_%j.err
#SBATCH --mail-user=walter.adamegonzalez@mail.mcgill.ca  
#SBATCH --mail-type=BEGIN
# Load necessary moduless
module load python/3.10.13

# Activate the conda environment
source /home/walterag/projects/def-zeighami/walterag/envs/taming/bin/activate

# Navigate to the directory containing your script
cd /home/walterag/projects/def-zeighami/walterag/superresolution/networks/taming-transformers/
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Execute the command
srun python main_hdf5_3d_v6_5.py --base configs/raven_f2_nodegrade_nfg64_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.05_3dlpips_AEv5.yaml -t True --accelerator gpu --devices -1 --resume logs/2025-05-30T17-12-20_raven_f2_nodegrade_nfg64_nfd64_dw5e0_lpw2.0_l1w0.0_lrgtod0.05_3dlpips_AEv5/checkpoints/epoch=000001-step=021602-val_rec_loss=0.2185.ckpt

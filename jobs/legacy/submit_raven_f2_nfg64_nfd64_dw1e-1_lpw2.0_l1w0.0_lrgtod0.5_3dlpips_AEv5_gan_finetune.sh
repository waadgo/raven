#!/bin/bash
#SBATCH --job-name=f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_gan_finetune.sh
#SBATCH --account=def-mdadar
#SBATCH --time=168:00:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=60G
#SBATCH --output=slurms/output_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_gan_finetune_%j.out
#SBATCH --error=slurms/error_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_gan_finetune_%j.err
#SBATCH --mail-user=walter.adamegonzalez@mail.mcgill.ca  
#SBATCH --mail-type=BEGIN,END
# Load necessary moduless
module load python/3.10.13

# Activate the conda environment
source /home/walterag/projects/def-zeighami/walterag/envs/taming/bin/activate

# Navigate to the directory containing your script
cd /home/walterag/projects/def-zeighami/walterag/superresolution/networks/taming-transformers/
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Execute the command
srun python main_hdf5_3d_v6_5.py --base configs/raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_gan_finetune.yaml -t True --accelerator gpu --devices -1 --resume logs/2025-06-17T15-07-23_raven_f2_nfg64_nfd64_dw1e-1_lpw2.0_l1w0.0_lrgtod0.5_3dlpips_AEv5_test_afterwarmup/checkpoints/last.ckpt

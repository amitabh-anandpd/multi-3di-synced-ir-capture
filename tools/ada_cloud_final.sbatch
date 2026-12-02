#!/bin/bash
# The final point-cloud ensemble on every person of dataset v2 (for tools/apply_correction.py --cloud):
#   cd ~/multi-3di-synced-ir-capture && sbatch tools/ada_cloud_final.sbatch
#SBATCH --job-name=hand_cloud_final
#SBATCH --account=biosona
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=30G
#SBATCH --time=02:00:00
#SBATCH --exclude=gnode011,gnode012,gnode042,gnode066,gnode069   # 2026-12-02: no usable GPU or hung
#SBATCH --output=logs/ada_cloud_final_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/multi-3di-synced-ir-capture}"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate base
echo "job ${SLURM_JOB_ID:-local} on $(hostname), GPU: $(timeout 60 nvidia-smi --query-gpu=name --format=csv,noheader || echo hung)"
timeout 120 python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'no usable GPU: add this node to --exclude')"
mkdir -p models
python -u tools/cloud_correct.py training_results/cloud/cloud_v2.npz --points 512 --epochs 40 --ensemble 5 \
    --save-model models/cloud_correct_v2.pt

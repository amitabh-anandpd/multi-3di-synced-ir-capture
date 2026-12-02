#!/bin/bash
# Train train_kaggle_v1.ipynb on Ada (IIIT Hyderabad): dataset v1.1, all test people, baseline + improved model.
#
#   cd ~/multi-3di-synced-ir-capture && sbatch tools/ada_train.sbatch
#   extra settings:  sbatch tools/ada_train.sbatch --set EPOCHS=1
#   finish a stopped run:  OUT_DIR=$PWD/training_results/v1_1_ada_<job> sbatch tools/ada_train.sbatch --set RESUME=True
#
# Data: the 61 zips are copied from the shared Drive with rclone, read-only, using the token in
# ~/.config/hand_drive_ro_token, and the Google client that issued it in ~/.config/hand_drive_ro_client (line 1 id,
# line 2 secret; both chmod 600), onto the node's local /scratch, and deleted when the job ends.
# Results: training_results/v1_1_ada_<job>/ (results.json, best_<model>_<person>.pt); log: logs/ada_train_<job>.log
#SBATCH --job-name=hand_v1_1
#SBATCH --account=biosona
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --exclude=gnode011,gnode012,gnode042,gnode066,gnode069   # 2026-12-02: CUDA unknown error (011/066 at start, 069 mid-run); 012 hung at nvidia-smi
#SBATCH --output=logs/ada_train_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/multi-3di-synced-ir-capture}"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate base

export WORK_DIR="/scratch/$USER/hand_${SLURM_JOB_ID:-local}"
export INPUT_DIR="$WORK_DIR/input"
export OUT_DIR="${OUT_DIR:-$PWD/training_results/v1_1_ada_${SLURM_JOB_ID:-local}}"  # preset it + --set RESUME=True to finish a stopped run
mkdir -p "$WORK_DIR" "$INPUT_DIR" "$OUT_DIR"
trap 'rm -rf "$WORK_DIR"' EXIT   # /scratch is shared with other users: leave nothing behind
RCLONE_TOKEN="$(cat "$HOME/.config/hand_drive_ro_token")"
RCLONE_CLIENT_ID="$(sed -n 1p "$HOME/.config/hand_drive_ro_client")"
RCLONE_CLIENT_SECRET="$(sed -n 2p "$HOME/.config/hand_drive_ro_client")"
export RCLONE_TOKEN RCLONE_CLIENT_ID RCLONE_CLIENT_SECRET

echo "job ${SLURM_JOB_ID:-local} on $(hostname)"
echo "GPU: $(timeout 60 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "nvidia-smi failed or hung on $(hostname): add it to --exclude")"
echo "code: $(git log -1 --format='%h %s' 2>/dev/null || echo 'not a git checkout')"
# Some nodes give PyTorch no working GPU ("CUDA unknown error", or a hang); stop now rather than after the download
timeout 120 python -c "import torch, socket, sys; sys.exit(0) if torch.cuda.is_available() else sys.exit(
    'PyTorch sees no usable GPU on ' + socket.gethostname() + ': add it to --exclude in this script and resubmit')"
python -u tools/run_notebook.py train_kaggle_v1.ipynb --set "MANIFEST_URL='dataset_v1_1.json'" "$@"

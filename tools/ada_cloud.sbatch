#!/bin/bash
# Point-cloud model on Ada: the controlled runs of PLAN.md, leave one person out, one GPU per test person
# (more people than GPUs: they share them). Dataset v3: sbatch --export=ALL,PEOPLE="P01 P02 P03 P04",
# DATA=training_results/cloud/cloud_v3.npz,ONLY=full_ens5 tools/ada_cloud.sbatch
#
#   cd ~/multi-3di-synced-ir-capture && sbatch tools/ada_cloud.sbatch
#
# Needs training_results/cloud/cloud_v2.npz (tools/cloud_prep.py, made on the PC; copy it over with scp).
# Each GPU runs every variant for its person, one after another; predictions go to training_results/cloud/ada_<variant>/
# (pred_<person>.npz, summary_<person>.json), scored on the PC with tools/leap_correct.py --external and compared frame
# by frame with tools/compare_models.py. Logs: logs/ada_cloud_<job>.log and logs/ada_cloud_<job>_<variant>_<person>.log
#SBATCH --job-name=hand_cloud
#SBATCH --account=biosona
#SBATCH --partition=u22
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=10
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --exclude=gnode011,gnode012,gnode042,gnode066,gnode069   # 2026-12-02: no usable GPU or hung (042: CUDA unknown error)
#SBATCH --output=logs/ada_cloud_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/multi-3di-synced-ir-capture}"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate base
JOB="${SLURM_JOB_ID:-local}"
DATA="${DATA:-training_results/cloud/cloud_v2.npz}"  # v3: DATA=training_results/cloud/cloud_v3.npz
echo "job $JOB on $(hostname)"
echo "GPUs: $(timeout 60 nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd ';' || echo 'nvidia-smi failed or hung')"
timeout 120 python -c "import torch, sys; n = torch.cuda.device_count() if torch.cuda.is_available() else 0
sys.exit(0) if n >= 1 else sys.exit(f'{n} usable GPUs: add this node to --exclude')"

# variant name and its options; full settings: 512 points per step, 40 epochs
VARIANTS=(
  "full|--points 512 --epochs 40"
  "small|--points 512 --epochs 40 --small"
  "strongaug|--points 512 --epochs 40 --aug-strong"
  "small_strongaug|--points 512 --epochs 40 --small --aug-strong"
  "full_ens5|--points 512 --epochs 40 --ensemble 5"
  "full_ens5_members|--points 512 --epochs 40 --ensemble 5"
)
if [ -n "${ONLY:-}" ]; then  # e.g. sbatch --export=ALL,ONLY=full_ens5_members tools/ada_cloud.sbatch
  keep=(); for v in "${VARIANTS[@]}"; do [ "${v%%|*}" = "$ONLY" ] && keep+=("$v"); done; VARIANTS=("${keep[@]}")
fi
read -ra PEOPLE <<< "${PEOPLE:-P01 P02 P03}"   # v3: PEOPLE="P01 P02 P03 P04"
NGPU=$(nvidia-smi -L | wc -l)
pids=()
for k in "${!PEOPLE[@]}"; do
  p="${PEOPLE[$k]}"
  (
    for v in "${VARIANTS[@]}"; do
      name="${v%%|*}"; opts="${v#*|}"
      mkdir -p "training_results/cloud/ada_$name"
      echo "$p $name start $(date +%T)"
      CUDA_VISIBLE_DEVICES=$(( k % NGPU )) python -u tools/cloud_correct.py "$DATA" --test "$p" $opts \
          --out "training_results/cloud/ada_$name" > "logs/ada_cloud_${JOB}_${name}_$p.log" 2>&1 \
        && grep "^TEST $p: per-frame" "logs/ada_cloud_${JOB}_${name}_$p.log" \
        || echo "$p $name FAILED (see logs/ada_cloud_${JOB}_${name}_$p.log)"
    done
  ) &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "done $(date +%T)"

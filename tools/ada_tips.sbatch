#!/bin/bash
# Fingertip refiner on the fused cloud (tools/tip_cloud_refiner.py) on Ada: leave one person out, one or more variants.
#
#   sbatch --export=ALL,DATA=$HOME/hand_cache/tip_cloud_v3.npz,VARIANTS="base|;nocam|--no-cam" tools/ada_tips.sbatch
#
# DATA: tools/tip_cloud_prep.py's output, copied to Ada. VARIANTS: "name|tip_cloud_refiner options" separated by ';', run
# one after the other on the GPU. Results: training_results/tips_ada/<name>/tip_refiner.json and tip_pred.npz;
# log logs/ada_tips_<job>.log
#SBATCH --job-name=hand_tips
#SBATCH --account=biosona
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --exclude=gnode011,gnode012,gnode042,gnode066,gnode069
#SBATCH --output=logs/ada_tips_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/multi-3di-synced-ir-capture}"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate base
DATA="${DATA:?set DATA}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname), GPU: $(timeout 60 nvidia-smi --query-gpu=name --format=csv,noheader || echo hung)"
python -c "import torch; assert torch.cuda.is_available(), 'no usable GPU'; print('torch', torch.__version__, 'cuda ok')"
IFS=';' read -ra VS <<< "${VARIANTS:-base|}"
for v in "${VS[@]}"; do
  name="${v%%|*}"; opts="${v#*|}"
  echo "== $name  [$(date +%T)]  $opts"
  python -u tools/tip_cloud_refiner.py --data "$DATA" --out "training_results/tips_ada/$name" $opts
done
echo "done [$(date +%T)]"

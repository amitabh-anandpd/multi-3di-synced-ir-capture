#!/bin/bash
# Ultraleap-free hand model on the fused cloud (tools/free_model.py) on Ada: leave one person out, variants.
#
#   sbatch --export=ALL,DATA=$HOME/hand_cache/free_v3.npz,VARIANTS="base|;nohint|--no-hint" tools/ada_free.sbatch
#
# DATA: tools/free_prep.py output, copied to Ada. VARIANTS: "name|free_model options" separated by ;, one after
# the other. Results: training_results/free/<name>/free.json, pred.npz; log logs/ada_free_<job>.log

#SBATCH --job-name=hand_free
#SBATCH --account=biosona
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --exclude=gnode011,gnode012,gnode042,gnode066,gnode069
#SBATCH --output=logs/ada_free_%j.log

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
  python -u tools/free_model.py --data "$DATA" --out "training_results/free/$name" $opts
done
echo "done [$(date +%T)]"

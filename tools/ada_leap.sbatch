#!/bin/bash
# Joints-correction experiments (tools/leap_correct.py) on Ada, several variants in parallel on one node (CPU).
#
#   sbatch --export=ALL,VARIANTS="base|;size10|--size-aug 0.1" tools/ada_leap.sbatch
#
# Needs the paired-joints cache in ~/hand_cache/ (pairs_<manifest>.npz, copied from the PC) and the manifest in the
# repo. VARIANTS: "name|leap_correct options" separated by ';'. Results: training_results/leap_ada/<name>.json and
# <name>_pred.npz (scored again on the PC for the hand-click check, which needs the sessions); logs
# logs/ada_leap_<job>_<name>.log.
#SBATCH --job-name=hand_leap_exp
#SBATCH --account=biosona
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --exclude=gnode011,gnode012,gnode042,gnode066,gnode069
#SBATCH --output=logs/ada_leap_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/multi-3di-synced-ir-capture}"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate base
JOB="${SLURM_JOB_ID:-local}"
MANIFEST="${MANIFEST:-dataset_v2.json}"
mkdir -p training_results/leap_ada
IFS=';' read -ra VS <<< "${VARIANTS:?set VARIANTS}"
n=${#VS[@]}
threads=$(( ${SLURM_CPUS_PER_TASK:-20} / n )); [ "$threads" -lt 1 ] && threads=1
echo "job $JOB on $(hostname): ${n} variants, ${threads} threads each"
pids=()
for v in "${VS[@]}"; do
  name="${v%%|*}"; opts="${v#*|}"
  OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads python -u tools/leap_correct.py --manifest "$MANIFEST" \
      --cache "$HOME/hand_cache" --out "training_results/leap_ada/$name.json" \
      --save-pred "training_results/leap_ada/${name}_pred.npz" $opts > "logs/ada_leap_${JOB}_$name.log" 2>&1 &
  pids+=($!)
done
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "${VS[$i]%%|*}: done"; else echo "${VS[$i]%%|*}: FAILED"; fi
done
for v in "${VS[@]}"; do name="${v%%|*}"; echo "== $name"; grep -A5 "^SUMMARY" "logs/ada_leap_${JOB}_$name.log" | tail -1; done

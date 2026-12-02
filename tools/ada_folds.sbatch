#!/bin/bash
# Train train_kaggle_v1.ipynb's leave-one-person-out folds IN PARALLEL on Ada: one node, one GPU per test person.
# About 3x faster than tools/ada_train.sbatch, which trains the folds one after another.
#
#   cd ~/multi-3di-synced-ir-capture && sbatch tools/ada_folds.sbatch --upto 7 --then tools/leap_images.py
#   (arguments go to tools/run_notebook.py, as with ada_train.sbatch)
#
# Data, fastest first: while the job waits (WAIT_MIN minutes, default 45), copy the dataset zips from a PC straight
# into the node's /scratch through the gateway, then create READY:
#   scp -J ada-gw1.iiit.ac.in drive_upload/<the 61 zips> sangameshwar@<node>:/scratch/sangameshwar/hand_<job>/zips/
#   ssh -J ada-gw1.iiit.ac.in sangameshwar@<node> touch /scratch/sangameshwar/hand_<job>/zips/READY
# (~10 MB/s from campus; Drive gave 1.5-6 MB/s). Without READY in time, or for zips not copied, the notebook fetches
# them from the Drive with rclone as in ada_train.sbatch. Either way the data is unpacked once and the three folds read
# it in place. Results: training_results/folds_ada_<job>/<person>/; logs: logs/ada_folds_<job>[_<person>].log
#SBATCH --job-name=hand_folds
#SBATCH --account=biosona
#SBATCH --partition=u22
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=10
#SBATCH --mem=110G
#SBATCH --time=08:00:00
#SBATCH --exclude=gnode011,gnode012,gnode042,gnode066,gnode069   # 2026-12-02: no usable GPU or hung (042: CUDA unknown error)
#SBATCH --output=logs/ada_folds_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/multi-3di-synced-ir-capture}"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate base

JOB="${SLURM_JOB_ID:-local}"
ROOT="/scratch/$USER/hand_$JOB"
OUT_ROOT="${OUT_DIR:-$PWD/training_results/folds_ada_$JOB}"
PEOPLE=(P01 P02 P03)
mkdir -p "$ROOT/zips" "$OUT_ROOT"
trap 'rm -rf "$ROOT"' EXIT   # /scratch is shared with other users: leave nothing behind
RCLONE_TOKEN="$(cat "$HOME/.config/hand_drive_ro_token")"
RCLONE_CLIENT_ID="$(sed -n 1p "$HOME/.config/hand_drive_ro_client")"
RCLONE_CLIENT_SECRET="$(sed -n 2p "$HOME/.config/hand_drive_ro_client")"
export RCLONE_TOKEN RCLONE_CLIENT_ID RCLONE_CLIENT_SECRET

echo "job $JOB on $(hostname)"
echo "GPUs: $(timeout 60 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | paste -sd ';' || echo "nvidia-smi failed or hung on $(hostname): add it to --exclude")"
echo "code: $(git log -1 --format='%h %s' 2>/dev/null || echo 'not a git checkout')"
timeout 120 python -c "import torch, socket, sys; n = torch.cuda.device_count() if torch.cuda.is_available() else 0
sys.exit(0) if n >= 3 else sys.exit(f'PyTorch sees {n} usable GPUs on {socket.gethostname()}, 3 needed: add it to --exclude')"

WAIT_MIN="${WAIT_MIN:-45}"
echo "waiting up to $WAIT_MIN min for $ROOT/zips/READY (copy the zips there first; see the top of this script)"
for _ in $(seq $((WAIT_MIN * 6))); do [ -f "$ROOT/zips/READY" ] && break; sleep 10; done
echo "$( [ -f "$ROOT/zips/READY" ] && echo READY || echo 'no READY: the notebook downloads what is missing' ): $(ls "$ROOT/zips" | grep -c '\.zip$') zips in $ROOT/zips  [$(date +%T)]"

# Unpack once (and download anything missing): the notebook's cells 1-4, into $ROOT/data/sessions
INPUT_DIR="$ROOT/zips" WORK_DIR="$ROOT/data" OUT_DIR="$OUT_ROOT" \
    python -u tools/run_notebook.py train_kaggle_v1.ipynb --set "MANIFEST_URL='dataset_v1_1.json'" --upto 4
rm -f "$ROOT"/zips/*.zip   # unpacked: free the disk

# One process per test person, each on its own GPU, reading the unpacked sessions in place
pids=()
for k in "${!PEOPLE[@]}"; do
    p="${PEOPLE[$k]}"
    mkdir -p "$OUT_ROOT/$p"
    CUDA_VISIBLE_DEVICES=$k INPUT_DIR="$ROOT/data/sessions" WORK_DIR="$ROOT/w_$p" OUT_DIR="$OUT_ROOT/$p" \
        python -u tools/run_notebook.py train_kaggle_v1.ipynb --set "MANIFEST_URL='dataset_v1_1.json'" \
        --set "TEST_PERSONS=['$p']" "$@" > "logs/ada_folds_${JOB}_$p.log" 2>&1 &
    pids+=($!)
    echo "started $p on GPU $k (pid $!), log logs/ada_folds_${JOB}_$p.log"
done
fail=0
for k in "${!pids[@]}"; do
    if wait "${pids[$k]}"; then echo "${PEOPLE[$k]}: done  [$(date +%T)]"; else echo "${PEOPLE[$k]}: FAILED (see its log)"; fail=1; fi
done
for p in "${PEOPLE[@]}"; do echo "== $p"; grep -E "^TEST $p|median over" "logs/ada_folds_${JOB}_$p.log" || true; done
echo "results in $OUT_ROOT/<person>/"
exit $fail

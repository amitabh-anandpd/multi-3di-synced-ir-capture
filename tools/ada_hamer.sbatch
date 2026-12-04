#!/bin/bash
# Run HaMeR (github.com/geopavlakos/hamer, MIT) on our IR hand crops, on Ada. Everything heavy lives in the node's
# /scratch and is deleted at the end (the home folder has too little space): a Python 3.10 environment with HaMeR's
# model-side dependencies only (no detectron2/ViTPose: we give the boxes), its demo checkpoint, and MANO_RIGHT.pkl.
#
#   sbatch --export=ALL,CROPS=$HOME/hamer_crops_v2 tools/ada_hamer.sbatch
#
# Needs: ~/hamer (git clone of HaMeR), ~/.hamer_mano/MANO_RIGHT.pkl (your MANO licence; the numpy version made by
# tools/convert_mano.py), $CROPS (tools/hamer_crops.py output). Writes $CROPS/hamer_pred.npz; log logs/ada_hamer_<job>.log
#SBATCH --job-name=hand_hamer
#SBATCH --account=biosona
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=03:00:00
#SBATCH --exclude=gnode011,gnode012,gnode042,gnode066,gnode069
#SBATCH --output=logs/ada_hamer_%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/multi-3di-synced-ir-capture}"
REPO="$PWD"
CROPS="${CROPS:?set CROPS}"
W="/scratch/$USER/hamer_${SLURM_JOB_ID:-local}"
mkdir -p "$W"
trap 'rm -rf "$W"' EXIT
echo "job ${SLURM_JOB_ID:-local} on $(hostname), GPU: $(timeout 60 nvidia-smi --query-gpu=name --format=csv,noheader || echo hung)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"

echo "== environment  [$(date +%T)]"
conda create -y -q -p "$W/env" python=3.10 > "$W/conda.log" 2>&1
conda activate "$W/env"
export PIP_CACHE_DIR="$W/pipcache"
pip install -q "setuptools<70" wheel
pip install -q torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -q "numpy<1.24" pytorch-lightning==2.1.3 smplx==0.1.28 yacs timm==0.9.16 einops opencv-python-headless \
    scikit-image pyrender trimesh rich pyrootutils hydra-core webdataset braceexpand
pip install -q --no-deps -e "$HOME/hamer"
python -c "import torch; assert torch.cuda.is_available(), 'no usable GPU'; print('torch', torch.__version__, 'cuda ok')"
python -c "import sys; sys.path.insert(0, '$HOME/hamer'); import pytorch_lightning, smplx, timm, hamer.datasets.vitdet_dataset; print('imports ok')"

echo "== MANO check  [$(date +%T)]"
cd "$W"
mkdir -p _DATA/data/mano
python "$REPO/tools/mano_np1.py" "$HOME/.hamer_mano/MANO_RIGHT.pkl" _DATA/data/mano/MANO_RIGHT.pkl
python -c "import smplx; smplx.MANO(model_path='_DATA/data/mano', is_rhand=True, use_pca=False, flat_hand_mean=False); print('MANO loads')"

echo "== HaMeR data  [$(date +%T)]"
# one connection to the authors' server gives ~1 MB/s (6 GB = 90 min); 16 ranged connections in parallel ~4x that
URL=https://www.cs.utexas.edu/~pavlakos/hamer/data/hamer_demo_data.tar.gz
SIZE=$(curl -sI "$URL" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}')
N=16; CH=$(( (SIZE + N - 1) / N ))
for i in $(seq 0 $((N - 1))); do
  curl -s --retry 5 --retry-delay 5 -r $((i * CH))-$((i * CH + CH - 1)) -o "part$(printf %02d $i)" "$URL" &
done
wait
[ "$(cat part?? | wc -c)" -eq "$SIZE" ] || { echo "download incomplete"; exit 1; }
cat part?? > hamer_demo_data.tar.gz
rm part??
tar --warning=no-unknown-keyword --exclude=".*" -xf hamer_demo_data.tar.gz
rm hamer_demo_data.tar.gz
du -sh _DATA

echo "== inference  [$(date +%T)]"
python -u "$REPO/tools/hamer_infer.py" --hamer "$HOME/hamer" --crops "$CROPS" --out "$CROPS/hamer_pred.npz"
echo "done [$(date +%T)]"

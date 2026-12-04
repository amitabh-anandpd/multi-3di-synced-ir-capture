"""Correction model + fingertip refiner, as per-person prediction files that tools/leap_correct.py --external scores like
any other model (headline metric, finger pose, the hand-click check).

  python tools/tip_external.py --pred training_results/leap_correct_v3/pred_ens5_bone1.npz \
      --tips training_results/tips_ada/base_all/apply_pred.npz --out training_results/tips/external_base [--scale 1]

Each frame: the correction model's 21 joints (--pred, held out), with the 5 fingertips moved by the refiner's offset
(apply_pred.npz from tools/tip_cloud_refiner.py --apply: every fold refines only its own test person, so every frame is
still from models that never saw its person). --scale multiplies the offsets (0.5 = half strength).
Writes <out>/pred_<person>.npz (rows of leap_correct's cache, joints).
"""
import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)
ap.add_argument("--key", default="mlp")
ap.add_argument("--tips", required=True)
ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--only", choices=["all", "fingers", "tips"], default="all",
                help="keep the refiner's offsets only on these joints: fingers = middle joints, end joints and tips (not the "
                     "knuckles or the wrist, which sit inside the palm surface)")
ap.add_argument("--out", required=True)
args = ap.parse_args()

Z = np.load(args.pred, allow_pickle=True)
J = Z[args.key].astype(np.float64).copy()
A = np.load(args.tips, allow_pickle=True)
JIDX = np.array(A["jidx"]) if "jidx" in A.files else np.array([16, 17, 18, 19, 20])  # refiner id -> MANO joint
KEEP = {"all": range(21), "fingers": [2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 16, 17, 18, 19, 20], "tips": [16, 17, 18, 19, 20]}[args.only]
jt = JIDX[A["tip"]]
k = np.isin(jt, list(KEEP))
np.add.at(J, (A["row"][k], jt[k]), args.scale * A["offset_camA"][k])
os.makedirs(args.out, exist_ok=True)
use = Z["use"].astype(bool)
for p in sorted(set(Z["person"])):
    m = (Z["person"] == p) & use
    np.savez(os.path.join(args.out, f"pred_{p}.npz"), rows=Z["rows"][m], joints=J[m])
    print(f"{p}: {m.sum()} frames, {np.isin(np.where(m)[0], A['row']).sum()} with refined tips")

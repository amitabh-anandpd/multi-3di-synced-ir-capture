"""Where is the remaining error of a model? Breaks its held-out error down by joint, Ultraleap's confidence, distance
from the camera, tracking camera and hand, and measures what is left as systematic bias.

  python tools/error_analysis.py training_results/compare/pred_avg_ens.npz --pairs <leap_correct cache>/pairs_dataset_v2.json.npz

Input: a tools/leap_correct.py --save-pred file (every frame predicted by a model that never saw its person) and the
paired-joints cache (for Ultraleap's confidence, tracking camera and hand). Per-frame mean joint error unless noted.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leap_features import hand_frame  # noqa: E402

JOINTS = ["wrist", "index1", "index2", "index3", "middle1", "middle2", "middle3", "pinky1", "pinky2", "pinky3",
          "ring1", "ring2", "ring3", "thumb1", "thumb2", "thumb3", "thumb_tip", "index_tip", "middle_tip",
          "ring_tip", "pinky_tip"]
ap = argparse.ArgumentParser()
ap.add_argument("pred")
ap.add_argument("--pairs", required=True)
args = ap.parse_args()

Z = np.load(args.pred, allow_pickle=True)
D = np.load(args.pairs)
m = Z["use"]
rows = Z["rows"][m]
P, U, Y = (Z[k][m].astype(np.float64) for k in ("mlp", "ultraleap", "label"))
person = Z["person"][m]
conf, src, left = D["conf"][rows], D["src"][rows], D["left"][rows]
e_m = np.linalg.norm(P - Y, axis=-1)  # (n, 21)
e_u = np.linalg.norm(U - Y, axis=-1)
print(f"{len(rows)} held-out frames; per-frame mean joint error: Ultraleap {np.median(e_u.mean(1)):.1f}, "
      f"model {np.median(e_m.mean(1)):.1f} mm (median over frames)\n")

print("by joint (median over frames, mm):  Ultraleap -> model   (share of the model's total error)")
tot = e_m.mean(0).sum()
for j in np.argsort(-e_m.mean(0)):
    print(f"  {JOINTS[j]:<11}{np.median(e_u[:, j]):6.1f} -> {np.median(e_m[:, j]):5.1f}   ({e_m[:, j].mean() / tot:5.1%})")


def table(name, groups):
    print(f"\nby {name}:{'frames':>16}{'Ultraleap':>11}{'model':>8}{'gain':>7}")
    for label, g in groups:
        if g.sum() < 50:
            continue
        a, b = np.median(e_u[g].mean(1)), np.median(e_m[g].mean(1))
        print(f"  {label:<22}{g.sum():7d}{a:11.1f}{b:8.1f}{a - b:7.1f}")


qs = np.quantile(conf, [0.25, 0.5, 0.75])
table("Ultraleap confidence (quartiles)", [(f"< {qs[0]:.2f}", conf < qs[0]), (f"{qs[0]:.2f}-{qs[1]:.2f}", (conf >= qs[0]) & (conf < qs[1])),
                                          (f"{qs[1]:.2f}-{qs[2]:.2f}", (conf >= qs[1]) & (conf < qs[2])), (f">= {qs[2]:.2f}", conf >= qs[2])])
z = U[:, 0, 2]  # Ultraleap's wrist depth in cam_A's frame
table("distance of the wrist from cam_A", [("< 200 mm", z < 200), ("200-250 mm", (z >= 200) & (z < 250)),
                                            ("250-300 mm", (z >= 250) & (z < 300)), (">= 300 mm", z >= 300)])
table("tracking camera / hand", [(f"{('cam_A', 'cam_B')[s]} / {('right', 'left')[int(l)]}", (src == s) & (left == l))
                                 for s in (0, 1) for l in (True, False)])
table("person", [(p, person == p) for p in sorted(set(person))])

# what is left: systematic bias (the mean residual per joint, in the hand's own frame, per person) vs scatter
F = hand_frame(U, left)
R = np.einsum("nij,nkj->nki", F, Y - P)  # label minus model, hand frame (n, 21, 3)
R0 = np.einsum("nij,nkj->nki", F, Y - U)  # label minus Ultraleap
print("\nwhat is left, per person: mean residual per joint (a bias a correction could still remove) vs all of it")
for p in sorted(set(person)):
    g = person == p
    bias_m, bias_u = np.linalg.norm(R[g].mean(0), axis=-1).mean(), np.linalg.norm(R0[g].mean(0), axis=-1).mean()
    print(f"  {p}: Ultraleap bias {bias_u:5.1f} of {np.linalg.norm(R0[g], axis=-1).mean():5.1f} mm  ->  model bias "
          f"{bias_m:4.1f} of {np.linalg.norm(R[g], axis=-1).mean():5.1f} mm")

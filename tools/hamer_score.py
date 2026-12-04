"""Score HaMeR's hands (tools/hamer_infer.py) against our labels, next to Ultraleap and our corrections, on the same
frames: the articulation only (PA-MPJPE: each predicted hand rotated, scaled and moved onto the label first; the
standard hand-pose measure), and the articulation with scale kept (rigid alignment only), per person, pose, joint type.

  python tools/hamer_score.py <crops folder with meta.npz and hamer_pred.npz>

Our corrections are held-out (each frame from a model that never saw its person); HaMeR never saw any of our data.
"""
import json
import os
import sys

import numpy as np

d = sys.argv[1]
M = np.load(os.path.join(d, "meta.npz"), allow_pickle=True)
H = np.load(os.path.join(d, "hamer_pred.npz"))["joints"].astype(np.float64)
Y = M["label"].astype(np.float64)
methods = {"Ultraleap": M["ultraleap"].astype(np.float64), "our live model": M["live"].astype(np.float64),
           "our blend": M["blend"].astype(np.float64), "HaMeR (off the shelf)": H}
TYPES = {"wrist": [0], "knuckle": [1, 4, 7, 10, 13], "middle joint": [2, 5, 8, 11, 14], "end joint": [3, 6, 9, 12, 15],
         "tip": [16, 17, 18, 19, 20]}


def align(P, T, scale=True):
    """P aligned onto T (21, 3) by the best rotation, translation and (optionally) scale."""
    mp, mt = P.mean(0), T.mean(0)
    p, t = P - mp, T - mt
    U, S, Vt = np.linalg.svd(p.T @ t)
    dsign = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1, 1, dsign])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (p ** 2).sum() if scale else 1.0
    return s * p @ R + mt


ok = np.isfinite(H).all((1, 2))
print(f"{ok.sum()} of {len(H)} crops with a HaMeR hand")
E, Er = {}, {}
for k, P in methods.items():
    E[k] = np.array([np.linalg.norm(align(P[i], Y[i]) - Y[i], axis=1) for i in np.where(ok)[0]])  # PA, (n, 21)
    Er[k] = np.array([np.linalg.norm(align(P[i], Y[i], scale=False) - Y[i], axis=1) for i in np.where(ok)[0]])
person, pose = M["person"][ok], M["pose"][ok]
names = list(methods)
w = 24
print(f"\nPA-MPJPE (articulation only; mean over joints, median over frames, mm):\n{'':<{w}}" + "".join(f"{n:>22}" for n in names))
rows = [("all", np.ones(ok.sum(), bool))] + [(p, person == p) for p in sorted(set(person))]
out = {}
for label, m in rows:
    print(f"{label:<{w}}" + "".join(f"{np.median(E[n][m].mean(1)):>22.1f}" for n in names))
    out[label] = {n: round(float(np.median(E[n][m].mean(1))), 2) for n in names}
print(f"{'rigid only (scale kept)':<{w}}" + "".join(f"{np.median(Er[n].mean(1)):>22.1f}" for n in names))
out["rigid_only"] = {n: round(float(np.median(Er[n].mean(1))), 2) for n in names}
print(f"\nby joint type (PA, median):\n{'':<{w}}" + "".join(f"{n:>22}" for n in names))
for t, j in TYPES.items():
    print(f"{t:<{w}}" + "".join(f"{np.median(E[n][:, j]):>22.1f}" for n in names))
print(f"\nby pose (PA, median):\n{'':<{w}}" + "".join(f"{n:>22}" for n in names) + f"{'frames':>8}")
for q in sorted(set(pose), key=lambda q: -np.sum(pose == q)):
    m = pose == q
    print(f"{q[:w - 1]:<{w}}" + "".join(f"{np.median(E[n][m].mean(1)):>22.1f}" for n in names) + f"{m.sum():>8}")
    out[f"pose: {q}"] = {n: round(float(np.median(E[n][m].mean(1))), 2) for n in names}
b = E["HaMeR (off the shelf)"].mean(1) < E["our blend"].mean(1)
print(f"\nHaMeR better than our blend (articulation) in {b.mean():.0%} of frames")
json.dump(out, open(os.path.join(d, "hamer_score.json"), "w"), indent=1)

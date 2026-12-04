"""Which labels are wrong? Candidate flags per labelled frame, checked against the hand clicks (which never saw the fit,
Ultraleap or the training):
  flip    distance (fitted steps) to a palm/back flip of the fit (mano/smoothed.npz flip_dist)
  jump    the label's frame-to-frame joint motion relative to its session's typical motion (sudden jumps)
  disagree  how far the held-out best model is from the label (models that never saw the person)
For the clicked moments, by flag level: the label's and the model's distance to the clicks. Where the model is closer
than the label, the label is the one that is wrong there: those frames are what a refit should target.

  python tools/label_flags.py [--variant training_results/variants/joints+j21_nontips_half+tips5]
Writes training_results/label_flags.npz (per frame of the pairs cache: flip, jump, disagree) for the refit.
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from clicks3d import clicked_pairs, triangulate  # noqa: E402
from stereo import Unit  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="dataset_v3.json")
ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "leap_correct"))
ap.add_argument("--pred", default="training_results/leap_correct_v3/pred_ens5_bone1.npz")
ap.add_argument("--variant", default="training_results/variants/joints+j21_nontips_half+tips5")
ap.add_argument("--out", default="training_results/label_flags.npz")
args = ap.parse_args()

man = json.load(open(args.manifest))
D = np.load(os.path.join(args.cache, f"pairs_{os.path.basename(args.manifest)}.npz"), allow_pickle=True)
Y, SESS, FR, PER = D["Y"].astype(np.float64), D["sess"], D["frame"], D["person"]
n = len(Y)

# jump: per session in frame order, the mean joint displacement to the previous labelled frame, per camera frame
# step, divided by the session's median of that (robust to fast vs slow takes)
jump = np.full(n, np.nan)
for s in dict.fromkeys(SESS):
    k = np.where(SESS == s)[0]
    k = k[np.argsort(FR[k])]
    if len(k) < 3:
        continue
    step = np.maximum(np.diff(FR[k]), 1)
    v = np.linalg.norm(np.diff(Y[k], axis=0), axis=2).mean(1) / step
    v = np.concatenate([[v[0]], v])
    jump[k] = v / max(np.median(v), 1e-6)
flip = D["flip"].astype(np.float64)

# disagree: held-out best model vs label (frames Ultraleap tracks)
disagree = np.full(n, np.nan)
Z = np.load(args.pred, allow_pickle=True)
for f in os.listdir(args.variant):
    if f.startswith("pred_"):
        v = np.load(os.path.join(args.variant, f))
        disagree[v["rows"]] = np.linalg.norm(v["joints"] - Y[v["rows"]], axis=2).mean(1)
M = np.full_like(Y, np.nan)
for f in os.listdir(args.variant):
    if f.startswith("pred_"):
        v = np.load(os.path.join(args.variant, f))
        M[v["rows"]] = v["joints"]
np.savez(args.out, flip=flip, jump=jump, disagree=disagree, sess=SESS, frame=FR, person=PER)

print(f"{n} labelled frames. jump (x session median): median {np.nanmedian(jump):.2f}, 99th pct "
      f"{np.nanpercentile(jump, 99):.1f}; disagree: median {np.nanmedian(disagree):.1f} mm, 90th pct "
      f"{np.nanpercentile(disagree, 90):.1f}; frames within 20 steps of a flip: {np.sum((flip >= 0) & (flip <= 20))}")

# the clicks
idx = {(s, int(f)): i for i, (s, f) in enumerate(zip(SESS, FR))}
in_set = {r["session"] for r in man["list"]}
C = []
for (sess, fa), cc in sorted(clicked_pairs(lambda s: s in in_set).items()):
    i = idx.get((sess, int(fa)))
    d = os.path.join(ROOT, "sessions", sess)
    if len(cc) < 2 or i is None or not os.path.exists(f"{d}/session.json"):
        continue
    meta = json.load(open(f"{d}/session.json"))
    X = triangulate(d, cc["cam_A"], cc["cam_B"], Unit(meta["cameras"]["cam_A"]), Unit(meta["cameras"]["cam_B"]))
    if np.isfinite(X).all(1).sum() < 10:
        continue
    lab = np.nanmean(np.linalg.norm(Y[i] - X, axis=1)[np.r_[1:21]])  # wrist left out: a different landmark
    mod = np.nanmean(np.linalg.norm(M[i] - X, axis=1)[np.r_[1:21]]) if np.isfinite(M[i]).all() else np.nan
    C.append((i, lab, mod))
ci = np.array([c[0] for c in C])
lab = np.array([c[1] for c in C])
mod = np.array([c[2] for c in C])
print(f"\n{len(C)} clicked moments (both cameras, on disk). Mean distance to the clicks over joints 1-20 (wrist left out), "
      f"median over moments, mm:")


def rows(name, val, bins):
    print(f"\n  by {name}:\n    {'':<18}{'moments':>8}{'label':>8}{'model':>8}{'model closer':>14}")
    for lo, hi, tag in bins:
        m = (val[ci] >= lo) & (val[ci] < hi)
        mm = m & np.isfinite(mod)
        if not m.any():
            continue
        print(f"    {tag:<18}{m.sum():>8}{np.median(lab[m]):>8.1f}"
              f"{(np.median(mod[mm]) if mm.any() else np.nan):>8.1f}{(np.mean(mod[mm] < lab[mm]) if mm.any() else np.nan):>13.0%}")


f2 = np.where(np.isnan(flip), 1e9, np.where(flip < 0, 1e9, flip))
rows("distance to a palm/back flip (steps)", f2, [(0, 5, "0-4"), (5, 20, "5-19"), (20, 1e10, ">= 20 / none")])
rows("label jump (x session median)", jump, [(0, 2, "< 2"), (2, 4, "2-4"), (4, 1e9, ">= 4")])
rows("model-label disagreement (mm)", disagree, [(0, 8, "< 8"), (8, 12, "8-12"), (12, 18, "12-18"), (18, 1e9, ">= 18")])

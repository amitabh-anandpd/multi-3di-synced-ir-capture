"""The refined fingertips stop short of the labels (2.5-4.7 mm along the last bone, every finger): the fused cloud ends
at the finger's surface, so every voting point lies behind the tip. Fix tested here: move each fingertip along its last
bone by a per-finger shift, learned for each held-out person from the OTHER people's labels only (never the test
person, never the clicks).

  python tools/tip_extend.py --variant training_results/variants/joints+j21_nontips_half+tips5 \
      --out training_results/variants/joints+j21_nontips_half+tips5+extend

Writes <out>/pred_<person>.npz (for tools/leap_correct.py --external) and the shifts (<out>/shifts.json), and prints the
headline metric before / after. The shift for the final model (all people) is also stored, for apply_correction.py.
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pred", default="training_results/leap_correct_v3/pred_ens5_bone1.npz")
ap.add_argument("--variant", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

TIPS = {"thumb": (16, 15), "index": (17, 3), "middle": (18, 6), "ring": (19, 12), "pinky": (20, 9)}
Z = np.load(args.pred, allow_pickle=True)
use = Z["use"].astype(bool)
Y, per, sess, rows = Z["label"][use].astype(np.float64), Z["person"][use], Z["sess"][use], Z["rows"][use]
pos = {r: i for i, r in enumerate(rows)}
B = np.full_like(Y, np.nan)
for f in os.listdir(args.variant):
    if f.startswith("pred_"):
        v = np.load(os.path.join(args.variant, f))
        B[[pos[r] for r in v["rows"]]] = v["joints"]


def along(P, t, e):
    u = P[:, t] - P[:, e]  # the prediction's own last bone (available at run time; the label's is not)
    return u / np.linalg.norm(u, axis=1, keepdims=True)


A = {n: ((Y[:, t] - B[:, t]) * along(B, t, e)).sum(1) for n, (t, e) in TIPS.items()}
out = B.copy()
shifts = {}
for p in sorted(set(per)):
    m = per == p
    shifts[p] = {}
    for n, (t, e) in TIPS.items():
        s = float(np.median(A[n][~m]))
        shifts[p][n] = round(s, 2)
        out[m, t] += s * along(B[m], t, e)
shifts["final (all people)"] = {n: round(float(np.median(A[n])), 2) for n in TIPS}


def headline(P):
    e = np.median(np.linalg.norm(P - Y, axis=2), 1)
    r = {p: float(np.median([np.median(e[(per == p) & (sess == s)]) for s in sorted(set(sess[per == p]))]))
         for p in sorted(set(per))}
    tip = float(np.median(np.linalg.norm(P[:, 16:] - Y[:, 16:], axis=2)))
    return r, float(np.mean(list(r.values()))), tip


for tag, P in (("before", B), ("after", out)):
    r, mean, tip = headline(P)
    print(f"{tag:<7}" + "  ".join(f"{p} {v:.2f}" for p, v in r.items()) + f"  mean {mean:.2f}  tips {tip:.1f} mm")
print("shifts (mm, per held-out person):", json.dumps(shifts))
os.makedirs(args.out, exist_ok=True)
for p in sorted(set(per)):
    m = per == p
    np.savez(os.path.join(args.out, f"pred_{p}.npz"), rows=rows[m], joints=out[m])
json.dump(shifts, open(os.path.join(args.out, "shifts.json"), "w"), indent=1)

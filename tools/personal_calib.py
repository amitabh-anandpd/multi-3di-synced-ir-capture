"""Per-person calibration of a correction model's leftover offset: zero-shot vs personalised (docs/prompt.md protocol).

  python tools/personal_calib.py training_results/compare/pred_blend_bone1.npz [--manifest dataset_v2.json]

The held-out predictions (each frame from a model that never saw its person) leave a steady per-joint offset that
differs per person (STATUS 2026-12-02: 2.3-3.6 mm). Here a new person records one or two short calibration takes; their
labels come from our own stereo pipeline (fusion + MANO fit, no hand clicks), and the mean leftover offset per joint in
the hand's own frame is subtracted from every later frame of that person and hand. Scored only on the person's OTHER
sessions, never on the calibration takes. Calibration sets:
  open        the open-hand still only (one ~3 s take)
  open+spread the open and spread stills
  any1        one moving take (open-close slow), to test whether stills are needed
Shrinkage k: offset x n / (n + k) with n calibration frames (k=0: none).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leap_features import hand_frame  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("pred")
ap.add_argument("--manifest", default="dataset_v2.json")
ap.add_argument("--key", default="mlp", help="the prediction array in the npz")
ap.add_argument("--out")
args = ap.parse_args()

Z = dict(np.load(args.pred, allow_pickle=True))
man = {r["session"]: r for r in json.load(open(args.manifest))["list"]}
use = Z["use"].astype(bool) & np.isfinite(Z["label"]).all((1, 2)) & np.isfinite(Z[args.key]).all((1, 2))
P, Y, L = Z[args.key][use], Z["label"][use], Z["ultraleap"][use]
S, person = Z["sess"][use], Z["person"][use]
hand = np.array([man[s]["hand"] for s in S])
pose = np.array([man[s]["pose"].removeprefix("N9 ") for s in S])
R = hand_frame(L.copy(), hand == "left")                       # (n, 3, 3) rows = hand axes
loc = lambda V: np.einsum("nij,nkj->nki", R, V)                # cam -> hand frame, per joint
glob_ = lambda V: np.einsum("nji,nkj->nki", R, V)              # hand frame -> cam
res = loc(Y - P)                                               # leftover offset, hand frame

CAL = {"open": ["open still"], "open+spread": ["open still", "spread still"], "any1": ["open close slow"]}


def score(Q, m):  # headline: median over sessions of the per-frame median joint error; and per-frame mean
    e = np.linalg.norm(Q[m] - Y[m], axis=2)
    ss = S[m]
    return float(np.median([np.median(np.median(e[ss == s], 1)) for s in np.unique(ss)])), float(np.median(e.mean(1)))


out = {}
for cal, poses in CAL.items():
    for k in (0, 100, 300):
        Q = P.copy()
        test = np.zeros(len(P), bool)
        for p in np.unique(person):
            for h in ("left", "right"):
                g = (person == p) & (hand == h)
                c = g & np.isin(pose, poses)
                if not c.any():
                    continue
                n = c.sum()
                off = res[c].mean(0) * n / (n + k)
                t = g & ~c
                if t.any():
                    Q[t] = P[t] + np.einsum("nji,nkj->nki", R[t], np.broadcast_to(off, (t.sum(), 21, 3)))
                    test |= t
        rows = {}
        for p in list(np.unique(person)) + ["all"]:
            m = test & ((person == p) if p != "all" else True)
            z, pz = score(P, m), score(Q, m)
            rows[str(p)] = {"zero_shot": round(z[0], 2), "personalised": round(pz[0], 2),
                            "zero_shot_mean": round(z[1], 2), "personalised_mean": round(pz[1], 2)}
        out[f"{cal} k={k}"] = rows
        print(f"{cal:<12} k={k:<4}" + "".join(f"  {p}: {r['zero_shot']:.2f} -> {r['personalised']:.2f}"
                                             for p, r in rows.items()))
tip = [16, 17, 18, 19, 20]
print("\nleftover offset per person (hand frame, mm; length of the mean per-joint offset, mean over joints / tips):")
for p in np.unique(person):
    for h in ("left", "right"):
        g = (person == p) & (hand == h)
        o = np.linalg.norm(res[g].mean(0), axis=1)
        print(f"  {p} {h:<5} {o.mean():.2f} / tips {o[tip].mean():.2f}   ({g.sum()} frames)")
if args.out:
    json.dump(out, open(args.out, "w"), indent=1)

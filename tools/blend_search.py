"""How to combine the corrections best, chosen fairly: every weight used for a test person is picked on the OTHER two
people's held-out predictions only (nested leave-one-person-out), never on the person being scored.

  python tools/blend_search.py training_results/compare/pred_joints_ensemble.npz \
      training_results/compare/pred_cloud_full_ens5.npz training_results/compare/pred_single_with_linear.npz

Inputs: tools/leap_correct.py --save-pred files (joints ensemble, cloud ensemble, and one that holds the linear model).
Candidates, each written as <out>/<candidate>/pred_<person>.npz for tools/leap_correct.py --external:
  avg        joints and cloud averaged 50/50 (the current blend)
  w_global   one cloud weight w (0..1)
  w_joint    one cloud weight per joint (21)
  w_curl     one cloud weight per hand-curl tercile; curl from Ultraleap's own joints (fingertips to wrist / hand size),
             known live and in recordings
  three      weights over joints, cloud and linear models (grid, sum 1)
  <best>_smooth  the best of these smoothed over time per recording (Gaussian sigma chosen the same nested way)
Objective for every choice: mean over frames of the per-frame mean joint error on the other two people.
"""
import argparse
import itertools
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d

ap = argparse.ArgumentParser()
ap.add_argument("joints")
ap.add_argument("cloud")
ap.add_argument("linear")
ap.add_argument("--out", default="training_results/blend")
args = ap.parse_args()

J, C, Lz = (dict(np.load(p, allow_pickle=True)) for p in (args.joints, args.cloud, args.linear))
common = sorted(set(J["rows"][J["use"]]) & set(C["rows"][C["use"]]) & set(Lz["rows"][Lz["use"]]))
rows = np.array(common)


def take(z, key):
    pos = {r: i for i, r in enumerate(z["rows"])}
    return z[key][[pos[r] for r in rows]].astype(np.float64)


PJ, PC, PL = take(J, "mlp"), take(C, "mlp"), take(Lz, "linear")
U, Y = take(J, "ultraleap"), take(J, "label")
person = take(J, "person").astype(str) if J["person"].dtype.kind != "U" else J["person"][[{r: i for i, r in enumerate(J["rows"])}[r] for r in rows]]
sess = J["sess"][[{r: i for i, r in enumerate(J["rows"])}[r] for r in rows]]
people = sorted(set(person))
print(f"{len(rows)} frames common to the three prediction files; people {people}")

# hand curl from Ultraleap's joints only: mean fingertip-to-wrist distance / wrist-to-middle-knuckle length
curl = np.linalg.norm(U[:, 16:21] - U[:, :1], axis=-1).mean(1) / np.linalg.norm(U[:, 4] - U[:, 0], axis=-1)


def err(P, m):
    return np.linalg.norm(P[m] - Y[m], axis=-1).mean()  # mean over frames and joints


W = np.round(np.arange(0, 1.0001, 0.05), 2)
out = {k: np.zeros_like(PJ) for k in ("avg", "w_global", "w_joint", "w_curl", "three")}
chosen = {}
for p in people:
    te, tr = person == p, person != p
    ch = {}
    out["avg"][te] = (PJ[te] + PC[te]) / 2
    # one global weight
    w = W[np.argmin([err((1 - w) * PJ + w * PC, tr) for w in W])]
    out["w_global"][te] = (1 - w) * PJ[te] + w * PC[te]
    ch["w_global"] = float(w)
    # one weight per joint
    wj = np.zeros(21)
    for j in range(21):
        e = [np.linalg.norm(((1 - w) * PJ[tr, j] + w * PC[tr, j]) - Y[tr, j], axis=-1).mean() for w in W]
        wj[j] = W[np.argmin(e)]
    out["w_joint"][te] = (1 - wj)[None, :, None] * PJ[te] + wj[None, :, None] * PC[te]
    ch["w_joint"] = [float(x) for x in wj]
    # one weight per curl tercile (cut points from the training people)
    cuts = np.quantile(curl[tr], [1 / 3, 2 / 3])
    bins = np.digitize(curl, cuts)
    wc = []
    for b in range(3):
        mb = tr & (bins == b)
        w = W[np.argmin([err((1 - w) * PJ + w * PC, mb) for w in W])]
        wc.append(float(w))
        mt = te & (bins == b)
        out["w_curl"][mt] = (1 - w) * PJ[mt] + w * PC[mt]
    ch["w_curl"] = {"cuts": [float(c) for c in cuts], "weights": wc}
    # three models, weights on a 0.1 grid summing to 1
    best, bw = 1e9, None
    for a, b in itertools.product(np.arange(0, 1.01, 0.1), repeat=2):
        if a + b > 1.0001:
            continue
        e = err(a * PJ + b * PC + (1 - a - b) * PL, tr)
        if e < best:
            best, bw = e, (round(a, 1), round(b, 1), round(1 - a - b, 1))
    out["three"][te] = bw[0] * PJ[te] + bw[1] * PC[te] + bw[2] * PL[te]
    ch["three"] = {"joints": bw[0], "cloud": bw[1], "linear": bw[2]}
    chosen[p] = ch

# which candidate wins on the training people of each fold decides the one to smooth (also nested)
print("\nper test person: choices made on the other two people")
for p in people:
    print(f"  {p}: w_global {chosen[p]['w_global']}, w_curl {chosen[p]['w_curl']['weights']} (cuts "
          f"{[round(c, 2) for c in chosen[p]['w_curl']['cuts']]}), three {chosen[p]['three']}, "
          f"w_joint min/median/max {min(chosen[p]['w_joint']):.2f}/{np.median(chosen[p]['w_joint']):.2f}/{max(chosen[p]['w_joint']):.2f}")


def smooth(P, sigma, m):
    Q = P.copy()
    if sigma <= 0:
        return Q
    for s in set(sess[m]):
        k = np.where(m & (sess == s))[0]  # rows are in time order within a recording
        Q[k] = gaussian_filter1d(P[k], sigma, axis=0, mode="nearest")
    return Q


cands = ["avg", "w_global", "w_joint", "w_curl", "three"]
out_s = np.zeros_like(PJ)
for p in people:
    te, tr = person == p, person != p
    # pick the candidate and sigma on the training people (their predictions are out-of-fold too)
    scores = {c: err(out[c], tr) for c in cands}
    c = min(scores, key=scores.get)
    sig = min((0, 0.5, 1, 1.5, 2), key=lambda s: err(smooth(out[c], s, tr), tr))
    out_s[te] = smooth(out[c], sig, te)[te]
    chosen[p]["smooth"] = {"candidate": c, "sigma": sig}
    print(f"  {p}: best on the other two = {c}, smoothing sigma {sig}")
out["best_smooth"] = out_s

print("\nmean per-frame mean joint error (mm), all three people, each person scored with choices made without them:")
print(f"  {'Ultraleap':<12}{np.linalg.norm(U - Y, axis=-1).mean():6.2f}")
for k, P in (("joints", PJ), ("cloud", PC), ("linear", PL), *out.items()):
    print(f"  {k:<12}{np.linalg.norm(P - Y, axis=-1).mean():6.2f}   " +
          "  ".join(f"{p} {np.linalg.norm(P[person == p] - Y[person == p], axis=-1).mean():5.2f}" for p in people))

for k, P in out.items():
    d = os.path.join(args.out, k)
    os.makedirs(d, exist_ok=True)
    for p in people:
        m = person == p
        np.savez(os.path.join(d, f"pred_{p}.npz"), rows=rows[m], joints=P[m].astype(np.float32))
json.dump(chosen, open(os.path.join(args.out, "choices.json"), "w"), indent=1)
print(f"\nwrote {args.out}/<candidate>/pred_<person>.npz and choices.json")

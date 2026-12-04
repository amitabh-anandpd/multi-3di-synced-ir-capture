"""Is MANO's fingertip the fingertip a person clicks? For every moment clicked in both cameras, the 3D offset from a
fingertip (label, or the best model's) to the clicked fingertip, split into: along the finger's last bone (positive =
the click lies beyond the tip), and across it. A steady along-bone offset would be a convention bias of the labels
(fixable with a constant shift); scatter would not. The shift is tested leave-one-person-out (estimated on the other
people's clicks only).

  python tools/tip_convention.py [--manifest dataset_v3.json] [--variant training_results/variants/<name>]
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
args = ap.parse_args()

TIPS = {"thumb": (16, 15), "index": (17, 3), "middle": (18, 6), "ring": (19, 12), "pinky": (20, 9)}  # tip, end joint
man = json.load(open(args.manifest))
in_set = {r["session"] for r in man["list"]}
D = np.load(os.path.join(args.cache, f"pairs_{os.path.basename(args.manifest)}.npz"), allow_pickle=True)
idx = {(s, int(f)): i for i, (s, f) in enumerate(zip(D["sess"], D["frame"]))}
Z = np.load(args.pred, allow_pickle=True)
zpos = {r: i for i, r in enumerate(Z["rows"])}
best = {}
for f in os.listdir(args.variant):
    if f.startswith("pred_"):
        v = np.load(os.path.join(args.variant, f))
        best.update({int(r): j for r, j in zip(v["rows"], v["joints"])})


def sdir(s):
    d = os.path.join(ROOT, "sessions", s)
    return d if os.path.exists(os.path.join(d, "session.json")) else None


rows = []  # (person, finger, along_label, across_label, along_best, across_best)
for (sess, fa), cc in sorted(clicked_pairs(lambda s: s in in_set).items()):
    i = idx.get((sess, int(fa)))
    d = sdir(sess)
    if len(cc) < 2 or i is None or d is None:
        continue
    meta = json.load(open(f"{d}/session.json"))
    X = triangulate(d, cc["cam_A"], cc["cam_B"], Unit(meta["cameras"]["cam_A"]), Unit(meta["cameras"]["cam_B"]))
    Y = D["Y"][i].astype(np.float64)
    B = best.get(i)
    for name, (t, e) in TIPS.items():
        if not np.isfinite(X[t]).all():
            continue
        u = Y[t] - Y[e]
        u /= np.linalg.norm(u)
        out = [D["person"][i], name]
        for P in (Y, B):
            if P is None:
                out += [np.nan, np.nan]
                continue
            v = X[t] - P[t]
            a = float(v @ u)
            out += [a, float(np.linalg.norm(v - a * u))]
        rows.append(out)

R = np.array([r[2:] for r in rows], float)
per = np.array([r[0] for r in rows])
fin = np.array([r[1] for r in rows])
print(f"{len(rows)} clicked fingertips (moments clicked in both cameras, sessions on disk)\n")
print("offset to the clicked tip, median mm: along the last bone (+ = click beyond the tip) / across it / total")
print(f"  {'':<10}{'n':>5}{'label along':>13}{'across':>8}{'total':>8}{'model along':>13}{'across':>8}{'total':>8}")
for g in list(TIPS) + ["all"]:
    m = np.ones(len(R), bool) if g == "all" else fin == g
    tl = np.hypot(R[m, 0], R[m, 1])
    tb = np.hypot(R[m, 2], R[m, 3])
    print(f"  {g:<10}{m.sum():>5}{np.median(R[m, 0]):>13.1f}{np.median(R[m, 1]):>8.1f}{np.median(tl):>8.1f}"
          f"{np.nanmedian(R[m, 2]):>13.1f}{np.nanmedian(R[m, 3]):>8.1f}{np.nanmedian(tb):>8.1f}")
print("\nby person (label along / across):  " + ", ".join(
    f"{p} {np.median(R[per == p, 0]):+.1f} / {np.median(R[per == p, 1]):.1f}" for p in sorted(set(per))))

# leave-one-person-out: shift every label tip along its bone by the per-finger median of the OTHER people
print("\nconstant along-bone shift per finger, chosen on the other people (leave one person out), total offset median mm:")
for col, tag in ((0, "label"), (2, "model")):
    before, after = [], []
    for p in sorted(set(per)):
        for g in TIPS:
            tr = (per != p) & (fin == g) & np.isfinite(R[:, col])
            te = (per == p) & (fin == g) & np.isfinite(R[:, col])
            if tr.sum() < 5 or not te.any():
                continue
            s = np.median(R[tr, col])
            before += list(np.hypot(R[te, col], R[te, col + 1]))
            after += list(np.hypot(R[te, col] - s, R[te, col + 1]))
    print(f"  {tag}: {np.median(before):.1f} -> {np.median(after):.1f} mm ({len(before)} tips)")

"""How usable is a hand Ultraleap names the wrong side? On labelled frames where no camera names the recording's side,
compare Ultraleap's wrong-side skeleton with the MANO label: as given, with the fingers relabelled (thumb <-> pinky,
index <-> ring: a mirrored hand model laid on the real hand), and the same after removing the per-frame offset of
the wrist (shape of the pose only). Frames where Ultraleap names the side right are the reference.

  python tools/wrong_side_diag.py [--manifest dataset_v3.json]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leap_features import leap21

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="dataset_v3.json")
args = ap.parse_args()

# MANO order: 0 wrist, 1-3 index, 4-6 middle, 7-9 pinky, 10-12 ring, 13-15 thumb, 16-20 tips thumb index middle ring pinky
SWAP = np.arange(21)
for a, b in ((1, 10), (2, 11), (3, 12), (7, 13), (8, 14), (9, 15), (16, 20), (17, 19)):
    SWAP[a], SWAP[b] = b, a

E = {k: [] for k in ("right", "wrong", "wrong_swap", "right_c", "wrong_c", "wrong_swap_c")}
per = {}
for r in json.load(open(args.manifest))["list"]:
    s = r["session"]
    d = os.path.join("sessions", s)
    if not (os.path.exists(f"{d}/groups.json") and os.path.exists(f"{d}/mano/smoothed.npz")):
        continue
    z = np.load(f"{d}/mano/smoothed.npz")
    get = leap21(d, json.load(open(f"{d}/session.json")), r["hand"], b_fallback=True, wrong_ok=True)
    for f, Y in zip(z["frames"], z["joints"]):
        g = get(int(f))
        if g is None:
            continue
        P = g[0]
        wrong = g[2].get("wrong_side", False)
        for tag, Q in (("wrong", P), ("wrong_swap", P[SWAP])) if wrong else (("right", P),):
            e = np.linalg.norm(Q - Y, axis=1).mean()
            ec = np.linalg.norm((Q - Q[0]) - (Y - Y[0]), axis=1).mean()
            E[tag].append(e); E[tag + "_c"].append(ec)
        if wrong:
            k = f"{r['person']} {r['hand']} {r['pose'].split(' ', 1)[1]}"
            per.setdefault(k, []).append((np.linalg.norm(P - Y, axis=1).mean(), np.linalg.norm(P[SWAP] - Y, axis=1).mean()))

print("per-frame mean joint error to the label, median mm (wrist-relative in brackets):")
for tag in ("right", "wrong", "wrong_swap"):
    if E[tag]:
        print(f"  {tag:<12}{len(E[tag]):>7} frames  {np.median(E[tag]):6.1f}  ({np.median(E[tag + '_c']):.1f})")
print("\nwrong-side frames by take (as given / fingers relabelled):")
for k, v in sorted(per.items(), key=lambda x: -len(x[1])):
    if len(v) >= 30:
        v = np.array(v)
        print(f"  {k:<36}{len(v):>5}  {np.median(v[:, 0]):6.1f} / {np.median(v[:, 1]):6.1f}")

"""Training data for the fingertip refiner from the fused cloud: the points around each predicted fingertip.

  python tools/tip_cloud_prep.py --pred training_results/leap_correct_v3/pred_ens5_bone1.npz --manifest dataset_v3.json

The fused cloud (both cameras, the same cloud the MANO labels were fitted to) is the main source. Per session of the
manifest, up to --per labelled frames spread over the recording where the held-out correction (--pred: every frame from a
model that never saw its person) exists; for each of the 5 fingertips the cloud points within --radius mm of the
predicted tip, --k of them at random (repeats if fewer), relative to that tip and turned into the hand's own frame (built
from Ultraleap's joints, mirrored for left hands: what the correction model uses). Also the target (label tip minus
predicted tip, same frame), the direction of the predicted last finger bone, and the frame itself (to turn the refinement
back). Clouds of sessions no longer in sessions/ (P01's older ones) are read from raw_archive/P01/P01_raw_sessions.zip.
Writes --out (default training_results/tips/tip_cloud_v3.npz).
"""
import argparse
import json
import os
import sys
import tempfile
import time
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from leap_features import hand_frame  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)
ap.add_argument("--key", default="mlp")
ap.add_argument("--manifest", default=os.path.join(ROOT, "dataset_v3.json"))
ap.add_argument("--per", type=int, default=200)
ap.add_argument("--radius", type=float, default=60.0)
ap.add_argument("--k", type=int, default=512)
ap.add_argument("--joints", choices=["tips", "all"], default="tips", help="the 5 fingertips, or all 21 joints")
ap.add_argument("--out", default=os.path.join(ROOT, "training_results", "tips", "tip_cloud_v3.npz"))
args = ap.parse_args()
T0 = time.time()

TIPS = [16, 17, 18, 19, 20]           # thumb, index, middle, ring, little
PARENT = [15, 3, 6, 12, 9]            # the joint before each tip (MANO order)
if args.joints == "all":              # every joint; the "bone" of the wrist points from the middle knuckle to it
    TIPS = list(range(21))
    PARENT = [4, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14, 15, 3, 6, 12, 9]
Z = dict(np.load(args.pred, allow_pickle=True))
use = Z["use"].astype(bool) & np.isfinite(Z["label"]).all((1, 2)) & np.isfinite(Z[args.key]).all((1, 2))
man = json.load(open(args.manifest))["list"]
arc = zipfile.ZipFile(os.path.join(ROOT, "raw_archive", "P01", "P01_raw_sessions.zip"))
tmp = tempfile.mkdtemp()
rng = np.random.default_rng(0)
out = {k: [] for k in ("pts", "cam", "n_in", "target", "dir", "frame_R", "base_err", "tip", "left", "person", "session", "row")}

for r in man:
    s, left = r["session"], r["hand"] == "left"
    rows = np.where((Z["sess"] == s) & use)[0]
    if not len(rows):
        continue
    pick = rows[np.unique(np.linspace(0, len(rows) - 1, min(args.per, len(rows))).astype(int))]
    p = os.path.join(ROOT, "sessions", s, "fused", "hands.npz")
    extracted = None
    if not os.path.exists(p):
        extracted = arc.extract(f"archive 1/{s}/fused/hands.npz", tmp)
        p = extracted
    z = np.load(p)
    P, C, O, F = z["points"], z["camera"], z["offsets"], z["frames"]
    where = {int(f): i for i, f in enumerate(F[:, 0])}
    n0 = len(out["tip"])
    for row in pick:
        i = where.get(int(Z["frame"][row]))
        if i is None:
            continue
        q, c = P[O[i]:O[i + 1]].astype(np.float64), C[O[i]:O[i + 1]]
        pred, lab = Z[args.key][row].astype(np.float64), Z["label"][row].astype(np.float64)
        R = hand_frame(Z["ultraleap"][row][None].astype(np.float64).copy(), np.array([left]))[0]  # rows = hand axes
        for k, (t, par) in enumerate(zip(TIPS, PARENT)):
            d = np.linalg.norm(q - pred[t], axis=1)
            m = np.nonzero(d < args.radius)[0]
            if len(m) < 8:
                continue
            sel = m[rng.choice(len(m), args.k, replace=len(m) < args.k)]
            bone = pred[t] - pred[par]
            out["pts"].append(((q[sel] - pred[t]) @ R.T).astype(np.float16))
            out["cam"].append(c[sel].astype(np.uint8))
            out["n_in"].append(len(m))
            out["target"].append((lab[t] - pred[t]) @ R.T)
            out["dir"].append((bone / (np.linalg.norm(bone) + 1e-6)) @ R.T)
            out["frame_R"].append(R)
            out["base_err"].append(np.linalg.norm(lab[t] - pred[t]))
            for key, val in (("tip", k), ("left", left), ("person", r["person"]), ("session", s), ("row", int(row))):
                out[key].append(val)
    del z, P, C
    if extracted:
        os.remove(extracted)
    got = len(out["tip"]) - n0
    print(f"  {s} {r['person']} {r['hand']:<5} {r['pose'].removeprefix('N9 ')[:20]:<20} {got} tips, median "
          f"{int(np.median(out['n_in'][n0:])) if got else 0} points within {args.radius:.0f} mm [{time.time() - T0:.0f} s]", flush=True)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
np.savez(args.out, **{k: np.array(v) for k, v in out.items()}, radius=args.radius, k=args.k, jidx=np.array(TIPS))
print(f"{len(out['tip'])} tips -> {args.out} ({os.path.getsize(args.out) / 1e6:.0f} MB) in {time.time() - T0:.0f} s")

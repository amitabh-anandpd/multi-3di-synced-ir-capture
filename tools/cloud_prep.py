"""Training data for the point-cloud model: each labelled frame's fused hand cloud, cropped and thinned, next to
Ultraleap's joints and the label (one self-contained .npz for tools/cloud_correct.py, local or on Ada).

  python tools/cloud_prep.py --pairs <leap_correct cache>/pairs_dataset_v2.json.npz

Rows are those of tools/leap_correct.py's paired-joints cache (same order, same frames). Per row where Ultraleap tracks
the hand: the points of <session>/fused/hands.npz (both cameras, cam_A's frame) within CROP mm of the centre of
Ultraleap's joints (what is known live), K of them at random (with repeats if fewer), stored relative to Ultraleap's
wrist (float16, mm) with each point's camera. Sessions whose fused cloud is not in sessions/ (P01's older ones) are
read from raw_archive/P01/P01_raw_sessions.zip, one at a time.
"""
import argparse
import os
import tempfile
import time
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--pairs", required=True, help="tools/leap_correct.py's cache: pairs_<manifest>.npz")
ap.add_argument("--k", type=int, default=1024, help="points kept per frame")
ap.add_argument("--crop", type=float, default=140, help="mm around the centre of Ultraleap's joints")
ap.add_argument("--out", default=os.path.join(ROOT, "training_results", "cloud", "cloud_v2.npz"))
args = ap.parse_args()
T0 = time.time()

D = dict(np.load(args.pairs))
L = D["L"].astype(np.float64)
has = np.isfinite(L).all((1, 2))
N = len(L)
pts = np.zeros((N, args.k, 3), np.float16)
cam = np.zeros((N, args.k), np.uint8)
n_crop = np.zeros(N, np.int32)
rng = np.random.default_rng(0)
arc = zipfile.ZipFile(os.path.join(ROOT, "raw_archive", "P01", "P01_raw_sessions.zip"))
tmp = tempfile.mkdtemp()

for s in dict.fromkeys(D["sess"]):
    rows = np.where((D["sess"] == s) & has)[0]
    p = os.path.join(ROOT, "sessions", s, "fused", "hands.npz")
    extracted = None
    if not os.path.exists(p):
        extracted = arc.extract(f"archive 1/{s}/fused/hands.npz", tmp)
        p = extracted
    z = np.load(p)
    P, C, O, F = z["points"], z["camera"], z["offsets"], z["frames"]
    where = {int(f): i for i, f in enumerate(F[:, 0])}
    for r in rows:
        i = where.get(int(D["frame"][r]))
        if i is None:
            continue
        q, c = P[O[i]:O[i + 1]], C[O[i]:O[i + 1]]
        m = np.linalg.norm(q - L[r].mean(0), axis=1) < args.crop
        n_crop[r] = m.sum()
        if not m.any():
            continue
        k = rng.choice(m.sum(), args.k, replace=m.sum() < args.k)
        pts[r] = (q[m][k] - L[r][0]).astype(np.float16)
        cam[r] = c[m][k]
    del z, P, C
    if extracted:
        os.remove(extracted)
    print(f"  {s}: {len(rows)} frames, median {int(np.median(n_crop[rows])) if len(rows) else 0} points in the crop "
          f"[{time.time() - T0:.0f} s]", flush=True)

keep = ("Y", "L", "src", "conf", "pw", "left", "person", "ht", "flip", "sess", "frame")
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
np.savez(args.out, pts=pts, cam=cam, n_crop=n_crop, k=args.k, crop=args.crop,
         **{k: D[k].astype(np.float32) if k in ("Y", "L") else D[k] for k in keep})
ok = has & (n_crop > 0)
print(f"{ok.sum()} of {has.sum()} tracked frames have points in the crop (median {int(np.median(n_crop[ok]))}); "
      f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.0f} MB) in {time.time() - T0:.0f} s")

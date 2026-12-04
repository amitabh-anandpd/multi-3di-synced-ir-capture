"""Training data for a hand model that does not need Ultraleap: every labelled frame (whether Ultraleap has the hand
or not), its fused cloud cropped around the cloud's OWN centre (median of the fused hand points), and Ultraleap's
skeleton only as an optional hint:
  hint_kind 0 = Ultraleap names the recording's side (cam_A, else cam_B: as apply_correction.py), 1 = only a hand named
  the other side exists (a mirrored, wrong pose; tools/wrong_side_diag.py), 2 = no Ultraleap hand at all.

  python tools/free_prep.py --manifest dataset_v3.json --out training_results/cloud/free_v3.npz

Rows follow tools/leap_correct.py's pairs cache (same frames, same order). Stored per row: pts (K, 3) float16 relative
to the crop centre (cam_A frame, mm), cam (K,), centre (3,), hint (21, 3) relative to the centre (NaN if none),
hint_kind, and the label Y, person, sess, frame, left, ht, flip as in the cache. Sessions not in sessions/ take their
small files from drive_upload/<session>.zip and the fused cloud from raw_archive/P01/P01_raw_sessions.zip.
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
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from leap_features import leap21  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="dataset_v3.json")
ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "leap_correct"))
ap.add_argument("--k", type=int, default=1024)
ap.add_argument("--crop", type=float, default=140, help="mm around the median of the frame's fused hand points")
ap.add_argument("--out", default=os.path.join(ROOT, "training_results", "cloud", "free_v3.npz"))
args = ap.parse_args()
T0 = time.time()

D = dict(np.load(os.path.join(args.cache, f"pairs_{os.path.basename(args.manifest)}.npz"), allow_pickle=True))
man = {r["session"]: r for r in json.load(open(args.manifest))["list"]}
N = len(D["Y"])
pts = np.zeros((N, args.k, 3), np.float16)
cam = np.zeros((N, args.k), np.uint8)
centre = np.full((N, 3), np.nan, np.float32)
hint = np.full((N, 21, 3), np.nan, np.float32)
kind = np.full(N, 2, np.int8)
n_crop = np.zeros(N, np.int32)
rng = np.random.default_rng(0)
arc = zipfile.ZipFile(os.path.join(ROOT, "raw_archive", "P01", "P01_raw_sessions.zip"))
tmp = tempfile.mkdtemp()
SMALL = ["session.json", "groups.json", "rig.json", "mano/smoothed.npz", "cam_A/tracking.csv", "cam_B/tracking.csv"]


def small_dir(s):
    d = os.path.join(ROOT, "sessions", s)
    if all(os.path.exists(os.path.join(d, p)) for p in SMALL):
        return d
    d = os.path.join(args.cache, s)
    if not all(os.path.exists(os.path.join(d, p)) for p in SMALL):
        with zipfile.ZipFile(os.path.join(ROOT, "drive_upload", f"{s}.zip")) as z:
            for p in SMALL:
                z.extract(f"{s}/{p}", args.cache)
    return d


for s in dict.fromkeys(D["sess"]):
    rows = np.where(D["sess"] == s)[0]
    d = small_dir(s)
    get = leap21(d, json.load(open(f"{d}/session.json")), man[s]["hand"], b_fallback=True, wrong_ok=True)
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
        q, c = P[O[i]:O[i + 1]].astype(np.float64), C[O[i]:O[i + 1]]
        if len(q) < 50:
            continue
        ctr = np.median(q, 0)
        m = np.linalg.norm(q - ctr, axis=1) < args.crop
        n_crop[r] = m.sum()
        k = rng.choice(m.sum(), args.k, replace=m.sum() < args.k)
        pts[r] = (q[m][k] - ctr).astype(np.float16)
        cam[r] = c[m][k]
        centre[r] = ctr
        g = get(int(D["frame"][r]))
        if g is not None:
            hint[r] = g[0] - ctr
            kind[r] = 1 if g[2].get("wrong_side") else 0
    del z, P, C
    if extracted:
        os.remove(extracted)
    print(f"  {s}: {len(rows)} frames, hint right/wrong/none {np.sum(kind[rows] == 0)}/{np.sum(kind[rows] == 1)}/"
          f"{np.sum(kind[rows] == 2)} [{time.time() - T0:.0f} s]", flush=True)

keep = ("Y", "person", "ht", "flip", "sess", "frame", "left")
np.savez(args.out, pts=pts, cam=cam, centre=centre, hint=hint, hint_kind=kind, n_crop=n_crop, k=args.k,
         crop=args.crop, **{k: D[k].astype(np.float32) if k == "Y" else D[k] for k in keep})
ok = n_crop > 0
print(f"{ok.sum()} of {N} labelled frames have a cloud; hint right {np.sum(ok & (kind == 0))}, wrong side "
      f"{np.sum(ok & (kind == 1))}, none {np.sum(ok & (kind == 2))}; wrote {args.out} "
      f"({os.path.getsize(args.out) / 1e6:.0f} MB) in {time.time() - T0:.0f} s")

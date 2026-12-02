"""Correct Ultraleap's hand tracking of a recorded session with the trained correction (tools/leap_correct.py).

  python tools/apply_correction.py sessions/2026-11-30_214627
  python tools/apply_correction.py sessions/<session> --hand left --leap-space --out corrected.csv

Reads only what Ultraleap records: <session>/session.json, groups.json, rig.json, cam_A/ and cam_B/tracking.csv (and
units/<serial>.json). Per cam_A frame where Ultraleap tracks the hand: cam_A's own tracking, else cam_B's moved over
with the rig, and only when Ultraleap calls the hand the right side (--hand; else dataset.json's row for the session,
else the side cam_A reports most often).

Writes a CSV (default <session>/corrected_joints.csv): frame_id, source (cam_A / cam_B), method (joints, or
joints+cloud where the recording's fused cloud is used too: the best model, see --cloud-model), then the 21 corrected joints
(MANO order: wrist, index1..3, middle1..3, pinky1..3, ring1..3, thumb1..3, then the five tips) as <joint>_x/_y/_z, and
Ultraleap's own as raw_<joint>_x/_y/_z. Millimetres, in cam_A's rectified-left frame (the frame of the MANO labels), or
with --leap-space in cam_A's Ultraleap tracking space (the axes and origin of tracking.csv).
If the session has MANO labels (mano/smoothed.npz), also prints both errors against them.

The model (default models/leap_correct_v2.pt) was trained on dataset v2's three people; on a person it never saw the
correction took Ultraleap from ~17 to ~10-11 mm (docs/STATUS.md). It cannot fix a pose Ultraleap got badly wrong (fists,
grasps, wrist rotation gain least).
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from leap_features import Correction, features, leap21, leap_baseline  # noqa: E402
from stereo import Unit  # noqa: E402

JOINTS = ["wrist", "index1", "index2", "index3", "middle1", "middle2", "middle3", "pinky1", "pinky2", "pinky3",
          "ring1", "ring2", "ring3", "thumb1", "thumb2", "thumb3", "thumb_tip", "index_tip", "middle_tip",
          "ring_tip", "pinky_tip"]

ap = argparse.ArgumentParser()
ap.add_argument("session")
ap.add_argument("--hand", choices=["left", "right"])
ap.add_argument("--model", default=os.path.join(ROOT, "models", "leap_correct_v2.pt"))
ap.add_argument("--out", help="CSV to write (default <session>/corrected_joints.csv)")
ap.add_argument("--cloud-model", default=os.path.join(ROOT, "models", "cloud_correct_v2.pt"),
                help="point-cloud ensemble; where the recording has a fused cloud (fused/hands.npz) for a frame, the "
                     "result is the average of both corrections (the best model: 9.98 vs 10.20 mm on people never "
                     "trained on, docs/STATUS.md)")
ap.add_argument("--no-cloud", action="store_true", help="joints-only correction everywhere (as live)")
ap.add_argument("--leap-space", action="store_true", help="write cam_A's Ultraleap tracking space, not cam_A's frame")
args = ap.parse_args()

s = args.session.rstrip("/\\")
name = os.path.basename(s)
meta = json.load(open(f"{s}/session.json"))
side = args.hand
if side is None:
    row = json.load(open(os.path.join(ROOT, "dataset.json")))["sessions"].get(name, {})
    side = row.get("hand")
if side is None:
    types = collections.Counter(r["type"] for r in csv.DictReader(open(f"{s}/cam_A/tracking.csv")))
    side = types.most_common(1)[0][0] if types else "right"
    print(f"hand side not given: cam_A's tracking says {side} most often ({dict(types)})")

get = leap21(s, meta, side)
fr, P, src, conf, pw = [], [], [], [], []
for f in get.frames:
    g = get(f)
    if g is None:
        continue
    fr.append(f); P.append(g[0]); src.append(g[1])
    conf.append(float(g[2]["confidence"])); pw.append(float(g[2]["palm_width"]))
if not fr:
    sys.exit(f"Ultraleap never tracks a {side} hand in {s}")
P = np.array(P)
corr = Correction.load(args.model)
cfg = corr.meta.get("features", {})
if cfg.get("second_view") or cfg.get("window"):
    sys.exit(f"{args.model} uses features this tool does not build yet ({cfg})")
X, F = features(P, np.full(len(P), side == "left"), np.array(src), np.array(conf), np.array(pw),
               scale=cfg.get("scale", False), pose_only=cfg.get("pose_only", False))
C = corr.apply(P, F, X)
method = np.array(["joints"] * len(fr), dtype=object)
cloud_file = f"{s}/fused/hands.npz"
if not args.no_cloud and os.path.exists(args.cloud_model) and os.path.exists(cloud_file):
    from cloud_model import CloudCorrection
    from leap_features import to_cam
    cc = CloudCorrection(args.cloud_model)
    zc = np.load(cloud_file)
    c_pts, c_cam, c_off = zc["points"], zc["camera"], zc["offsets"]  # read once: indexing zc[...] re-reads the file
    where = {int(f): i for i, f in enumerate(zc["frames"][:, 0])}
    idx, pts, cams = [], [], []
    for i, f in enumerate(fr):
        j = where.get(f)
        if j is None:
            continue
        o0, o1 = c_off[j], c_off[j + 1]
        got = cc.crop(c_pts[o0:o1].astype(np.float64), c_cam[o0:o1], P[i])
        if got is not None:
            idx.append(i); pts.append(got[0]); cams.append(got[1])
    if idx:
        idx = np.array(idx)
        dl = np.concatenate([cc.local(X[idx[b:b + 256]], F[idx[b:b + 256]], np.array(pts[b:b + 256]),
                                      np.array(cams[b:b + 256])) for b in range(0, len(idx), 256)])
        # the blend: average of the two corrections. Fused clouds exist on every 2nd-3rd frame only, so the cloud's
        # adjustment (half its correction minus the joints' one, in the hand frame) is interpolated over the frames in
        # between (gaps up to MAX_GAP frames): every frame gets the blend, without jumping between methods
        MAX_GAP = 10
        adj = (dl - corr.local(X[idx])) / 2  # (m, 21, 3), hand frame
        fa = np.array(fr)
        fi = fa[idx]
        near = np.abs(fa[:, None] - fi[None]).min(1) <= MAX_GAP // 2
        gap_ok = near & (fa >= fi[0]) & (fa <= fi[-1])
        A = np.zeros((len(fa), 21, 3))
        for jt in range(21):
            for ax in range(3):
                A[:, jt, ax] = np.interp(fa, fi, adj[:, jt, ax])
        C[gap_ok] = to_cam(C[gap_ok], F[gap_ok], A[gap_ok])
        method[gap_ok] = "joints+cloud (interpolated)"
        method[idx] = "joints+cloud"
    print(f"point cloud: {len(idx)} of {len(fr)} frames have a fused cloud; joints + cloud on "
          f"{np.sum(method != 'joints')} (between cloud frames interpolated), joints only on the rest "
          f"({os.path.basename(args.cloud_model)}, trained on {cc.meta.get('people')})")
elif not args.no_cloud:
    print("joints-only correction: " + ("no fused cloud in this recording" if not os.path.exists(cloud_file)
                                       else f"{args.cloud_model} not found"))
print(f"{name}: {side} hand, Ultraleap tracks {len(fr)} frames (cam_A {src.count(0)}, cam_B {src.count(1)}); "
      f"model {os.path.basename(args.model)} (trained on {corr.meta.get('people')}, {corr.meta.get('manifest')})")

lab = f"{s}/mano/smoothed.npz"
if os.path.exists(lab):
    z = np.load(lab)
    k = {int(f): i for i, f in enumerate(z["frames"])}
    m = [i for i, f in enumerate(fr) if f in k]
    if m:
        Y = z["joints"][[k[fr[i]] for i in m]]
        e_raw = np.linalg.norm(P[m] - Y, axis=-1).mean(1)
        e_cor = np.linalg.norm(C[m] - Y, axis=-1).mean(1)
        print(f"against this session's MANO labels ({len(m)} frames; per-frame mean joint error): Ultraleap "
              f"{np.median(e_raw):.1f} mm median ({e_raw.mean():.1f} mean) -> corrected {np.median(e_cor):.1f} mm "
              f"({e_cor.mean():.1f}); better in {np.mean(e_cor < e_raw):.0%} of frames")

if args.leap_space:  # inverse of depth.leap_to_unit for cam_A: (x, y, z)_unit = ((-x + b/2, z, y)_leap) @ R1^T
    unit, b = Unit(meta["cameras"]["cam_A"]), leap_baseline(meta, "cam_A")
    back = lambda Q: np.stack([b / 2 - (Q @ unit.R1)[..., 0], (Q @ unit.R1)[..., 2], (Q @ unit.R1)[..., 1]], -1)  # noqa: E731
    C, P = back(C), back(P)
out = args.out or f"{s}/corrected_joints.csv"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["frame_id", "source", "method"] + [f"{j}_{a}" for j in JOINTS for a in "xyz"]
               + [f"raw_{j}_{a}" for j in JOINTS for a in "xyz"])
    for i, f in enumerate(fr):
        w.writerow([f, ("cam_A", "cam_B")[src[i]], method[i]] + [f"{v:.2f}" for v in C[i].ravel()]
                   + [f"{v:.2f}" for v in P[i].ravel()])
print(f"wrote {out} ({'cam_A Ultraleap tracking space' if args.leap_space else 'cam_A rectified-left frame'}, mm)")

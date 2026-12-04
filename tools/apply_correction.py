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

The model (default models/leap_correct_v3_1.pt, cam_B fallback in training) was trained on dataset v3's four people; on a person it never saw the
correction took Ultraleap from ~17 to ~10-11 mm, and the fused-cloud blend and fingertip refiner to ~10 mm with the
fingertips almost at the labels' accuracy (docs/STATUS.md). It cannot fix a pose Ultraleap got badly wrong (fists,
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
ap.add_argument("--model", default=os.path.join(ROOT, "models", "leap_correct_v3_1.pt"))
ap.add_argument("--out", help="CSV to write (default <session>/corrected_joints.csv)")
ap.add_argument("--cloud-model", default=os.path.join(ROOT, "models", "cloud_correct_v3.pt"),
                help="whole-hand point-cloud ensemble, used only with --blend")
ap.add_argument("--blend", action="store_true",
                help="average the joints correction with the whole-hand cloud model before the local refiners (off by "
                     "default: with the refiners it is slightly worse, 11.7 vs 11.6 mm from the hand clicks, docs/STATUS.md)")
ap.add_argument("--no-cloud", action="store_true", help="joints-only correction everywhere (as live)")
ap.add_argument("--joint-model", default=os.path.join(ROOT, "models", "joint_refiner_v3.pt"),
                help="local point-cloud refiner for all 21 joints (tools/tip_cloud_refiner.py --final on the 21-joint data): "
                     "used on every joint but the fingertips, at --joint-scale (docs/STATUS.md)")
ap.add_argument("--joint-scale", type=float, default=0.5, help="multiply the 21-joint refiner's offsets (0.5 = half)")
ap.add_argument("--tip-model", default=os.path.join(ROOT, "models", "tip_refiner_v3.pt"),
                help="local point-cloud refiner for the five fingertips (closest to the hand clicks at the tips)")
ap.add_argument("--no-tips", action="store_true", help="skip the point-cloud refiner")
ap.add_argument("--free-model", default=os.path.join(ROOT, "models", "free_v3.pt"),
                help="Ultraleap-free cloud model (tools/free_model.py): frames with a fused cloud but no Ultraleap hand of the recording's side (Ultraleap names it the other side: 47.9 -> 23.0 mm on people never trained on) get its prediction, method \"cloud only\"")
ap.add_argument("--free-tips", action="store_true",
                help="also refine the free model's fingertips with --free-tip-model. Off by default: held out (people the free "
                     "model never saw) wrong-side frames 21.4 -> 20.0 mm, but P02 not better, and on the training people's own "
                     "recordings it over-corrects (2026-12-03_000019 cloud-only 12.0 -> 13.0 mm); check on P05 first")
ap.add_argument("--free-tip-model", default=os.path.join(ROOT, "models", "free_j21_refiner_v3.pt"),
                help="21-joint point-cloud refiner trained on the free model's held-out (larger) errors")
ap.add_argument("--no-free", action="store_true", help="leave frames without a right-side Ultraleap hand out")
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

get = leap21(s, meta, side, b_fallback=True)  # cam_A calls it the other side -> cam_B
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
if not args.no_cloud and os.path.exists(cloud_file):
    from leap_features import to_cam
    blend = args.blend and os.path.exists(args.cloud_model)
    if blend:
        from cloud_model import CloudCorrection
        cc = CloudCorrection(args.cloud_model)
    zc = np.load(cloud_file)
    c_pts, c_cam, c_off = zc["points"], zc["camera"], zc["offsets"]  # read once: indexing zc[...] re-reads the file
    where = {int(f): i for i, f in enumerate(zc["frames"][:, 0])}
    idx, pts, cams = [], [], []
    for i, f in enumerate(fr):
        j = where.get(f)
        if j is None:
            continue
        if not blend:
            idx.append(i)
            continue
        o0, o1 = c_off[j], c_off[j + 1]
        got = cc.crop(c_pts[o0:o1].astype(np.float64), c_cam[o0:o1], P[i])
        if got is not None:
            idx.append(i); pts.append(got[0]); cams.append(got[1])
    idx = np.array(idx, dtype=int)
    MAX_GAP = 10  # fused clouds exist on every 2nd-3rd frame: cloud-based adjustments are interpolated over gaps up to this
    if len(idx):
        fa = np.array(fr)
        fi = fa[idx]
        near = np.abs(fa[:, None] - fi[None]).min(1) <= MAX_GAP // 2
        gap_ok = near & (fa >= fi[0]) & (fa <= fi[-1])
    if blend and len(idx):
        dl = np.concatenate([cc.local(X[idx[b:b + 256]], F[idx[b:b + 256]], np.array(pts[b:b + 256]),
                                      np.array(cams[b:b + 256])) for b in range(0, len(idx), 256)])
        # the blend: average of the two corrections. Fused clouds exist on every 2nd-3rd frame only, so the cloud's
        # adjustment (half its correction minus the joints' one, in the hand frame) is interpolated over the frames in
        # between (gaps up to MAX_GAP frames): every frame gets the blend, without jumping between methods
        adj = (dl - corr.local(X[idx])) / 2  # (m, 21, 3), hand frame
        A = np.zeros((len(fa), 21, 3))
        for jt in range(21):
            for ax in range(3):
                A[:, jt, ax] = np.interp(fa, fi, adj[:, jt, ax])
        C[gap_ok] = to_cam(C[gap_ok], F[gap_ok], A[gap_ok])
        method[gap_ok] = "joints+cloud (interpolated)"
        method[idx] = "joints+cloud"
    REF = [(args.joint_model, [j for j in range(21) if j not in (16, 17, 18, 19, 20)], args.joint_scale),
           (args.tip_model, [16, 17, 18, 19, 20], 1.0)]
    REF = [r for r in REF if os.path.exists(r[0])]
    if not args.no_tips and REF and len(idx):
        # the local refiners read the cloud around each joint of the corrected hand; both offsets are computed around
        # the same hand (as evaluated), turned into the hand frame and interpolated over the frames between clouds
        from tip_cloud_model import TipRefiner
        offl = np.zeros((len(idx), 21, 3))
        for path, keep, scale in REF:
            tr = TipRefiner(path)
            mask = np.zeros(21)
            mask[keep] = scale
            for n, i in enumerate(idx):
                j = where[fr[i]]
                o0, o1 = c_off[j], c_off[j + 1]
                off = tr.offsets(C[i], P[i], side == "left", c_pts[o0:o1].astype(np.float64), c_cam[o0:o1])
                offl[n] += (off @ F[i].T) * mask[:, None]  # cam_A -> hand frame (F rows = hand axes)
            print(f"local refiner: {os.path.basename(path)} on joints {keep} x{scale}, trained on {tr.meta.get('people')}")
        Bt = np.zeros((len(fa), 21, 3))
        for jt in range(21):
            for ax in range(3):
                Bt[:, jt, ax] = np.interp(fa, fi, offl[:, jt, ax])
        C[gap_ok] = to_cam(C[gap_ok], F[gap_ok], Bt[gap_ok])
        method[gap_ok] = "joints+cloud+local (interpolated)"
        method[idx] = "joints+cloud+local"
    print(f"point cloud: {len(idx)} of {len(fr)} frames have a fused cloud; cloud-based adjustment on "
          f"{np.sum(method != 'joints')} (between cloud frames interpolated), joints only on the rest"
          + (f"; blend with {os.path.basename(args.cloud_model)}, trained on {cc.meta.get('people')}" if blend else ""))
elif not args.no_cloud:
    print("joints-only correction: no fused cloud in this recording")

# frames with a fused cloud but no Ultraleap hand of this side: the Ultraleap-free cloud model (a hand Ultraleap names
# the other side is passed as a flagged hint). Their raw columns hold that wrong-side hand, or NaN.
n_tracked = len(fr)
if not args.no_cloud and not args.no_free and os.path.exists(args.free_model) and os.path.exists(cloud_file):
    from free_net import FreeModel
    fm = FreeModel(args.free_model)
    fref = None
    if args.free_tips and not args.no_tips and os.path.exists(args.free_tip_model):
        from tip_cloud_model import TipRefiner
        fref = TipRefiner(args.free_tip_model)
    zc2 = np.load(cloud_file)
    pts2, cam2, off2 = zc2["points"], zc2["camera"], zc2["offsets"]
    getw = leap21(s, meta, side, b_fallback=True, wrong_ok=True)
    have = set(fr)
    add_f, add_C, add_P, add_m = [], [], [], []
    for j, f in enumerate(zc2["frames"][:, 0].astype(int)):
        if f in have or off2[j + 1] - off2[j] < 50:
            continue
        g = getw(int(f))
        hint = g[0] if g is not None else None
        J = fm.predict(pts2[off2[j]:off2[j + 1]], cam2[off2[j]:off2[j + 1]], side == "left", hint, 1 if hint is not None else 2)
        if fref is not None:  # fingertips only (all joints helps less evenly across people, docs/STATUS.md)
            o = fref.offsets(J, J, side == "left", pts2[off2[j]:off2[j + 1]].astype(np.float64), cam2[off2[j]:off2[j + 1]])
            J = J.copy()
            J[16:21] += o[16:21]
        add_f.append(int(f)); add_C.append(J)
        add_P.append(hint if hint is not None else np.full((21, 3), np.nan))
        add_m.append("cloud only (Ultraleap: other side)" if hint is not None else "cloud only (no Ultraleap)")
        src.append(g[1] if g is not None else -1)
    if add_f:
        fr = list(fr) + add_f
        C = np.concatenate([C, np.array(add_C)])
        P = np.concatenate([P, np.array(add_P)])
        method = np.concatenate([method, np.array(add_m, dtype=object)])
        order = np.argsort(fr, kind="stable")
        fr, C, P, method = [fr[i] for i in order], C[order], P[order], method[order]
        src = [src[i] for i in order]
    print(f"Ultraleap-free cloud model ({os.path.basename(args.free_model)}, trained on {fm.meta.get('people')}): "
          f"{len(add_f)} more frames with a fused cloud but no {side}-side Ultraleap hand")
trk = [x for x, mth in zip(src, method) if not str(mth).startswith("cloud only")]
print(f"{name}: {side} hand, Ultraleap tracks {n_tracked} frames (cam_A {trk.count(0)}, cam_B {trk.count(1)}); "
      f"model {os.path.basename(args.model)} (trained on {corr.meta.get('people')}, {corr.meta.get('manifest')})")

lab = f"{s}/mano/smoothed.npz"
if os.path.exists(lab):
    z = np.load(lab)
    k = {int(f): i for i, f in enumerate(z["frames"])}
    m = [i for i, f in enumerate(fr) if f in k]
    if m:
        free = np.array([str(method[i]).startswith("cloud only") for i in m])
        m_all = np.array(m)
        for tag, mm in (("Ultraleap-tracked", m_all[~free]), ("cloud-only (Ultraleap: other side or none)", m_all[free])):
            if not len(mm):
                continue
            Y = z["joints"][[k[fr[i]] for i in mm]]
            e_raw = np.linalg.norm(P[mm] - Y, axis=-1).mean(1)
            e_cor = np.linalg.norm(C[mm] - Y, axis=-1).mean(1)
            print(f"against this session's MANO labels, {tag} ({len(mm)} frames; per-frame mean joint error): "
                  f"Ultraleap {np.nanmedian(e_raw):.1f} mm median -> model {np.median(e_cor):.1f} mm "
                  f"({e_cor.mean():.1f} mean)")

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
        w.writerow([f, ("cam_A", "cam_B", "none")[src[i]], method[i]] + [f"{v:.2f}" for v in C[i].ravel()]
                   + [f"{v:.2f}" for v in P[i].ravel()])
print(f"wrote {out} ({'cam_A Ultraleap tracking space' if args.leap_space else 'cam_A rectified-left frame'}, mm)")

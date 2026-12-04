"""Fingertip patches for the tip refiner: small stereo image patches around where the model thinks each fingertip is.

  python tools/tip_patches.py --pred training_results/leap_correct_v3/pred_ens5_bone1.npz --manifest dataset_v3.json \
      --per 80 --out <folder>

Per session of the manifest (from drive_upload/<session>.zip, one at a time), up to --per labelled frames spread over the
recording where the held-out correction (--pred, every frame from a model that never saw its person) exists. For each of
the 5 fingertips: the predicted tip is moved into the camera the hand faces (left hand: cam_A, right hand: cam_B) and
projected into its rectified image; a patch of --mm millimetres across (scale-free: always the same physical size) is cut
from the left image and from the right image (shifted by the disparity the predicted depth implies, so the patch pair holds
the stereo residual), 64x64 px, 2 channels. Three variants per tip: the prediction as it is, and two copies where the
centre is moved by a random error (sigma --sxy mm sideways, --sz mm in depth), which the refiner must undo: the label
minus the (moved) centre is its target, in the camera's frame. Writes <out>/patches.npz:
  patch (n, 2, 64, 64) uint8, centre (n, 3) mm camera frame, target (n, 3) mm camera frame, base_err (n,) the unmoved
  prediction's tip error, tip (n,) 0-4, right (n,) bool, variant (n,), person, session, row (n,) rows of the pred file.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import zipfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from segment import Segmenter  # noqa: E402
from clicks3d import to_camera  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True, help="npz from leap_correct.py --save-pred")
ap.add_argument("--key", default="mlp")
ap.add_argument("--manifest", default=os.path.join(ROOT, "dataset_v3.json"))
ap.add_argument("--per", type=int, default=80)
ap.add_argument("--mm", type=float, default=80.0, help="patch side, millimetres")
ap.add_argument("--size", type=int, default=64)
ap.add_argument("--sxy", type=float, default=6.0)
ap.add_argument("--sz", type=float, default=8.0)
ap.add_argument("--variants", type=int, default=3)
ap.add_argument("--only", nargs="*", help="only these sessions")
ap.add_argument("--out", required=True)
args = ap.parse_args()

Z = dict(np.load(args.pred, allow_pickle=True))
use = Z["use"].astype(bool) & np.isfinite(Z["label"]).all((1, 2)) & np.isfinite(Z[args.key]).all((1, 2))
man = json.load(open(args.manifest))
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(0)
TIPS = [16, 17, 18, 19, 20]
tmp = tempfile.mkdtemp()
out = {k: [] for k in ("patch", "centre", "target", "base_err", "tip", "right", "variant", "person", "session", "row")}


def cut(img, u, v, half_px, size, pad):
    """size x size patch of the padded image around (u, v) (unpadded pixel coordinates), half_px = half the side."""
    M = cv2.getAffineTransform(np.float32([[u - half_px, v - half_px], [u + half_px, v - half_px], [u - half_px, v + half_px]]),
                               np.float32([[0, 0], [size, 0], [0, size]]))
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_AREA, borderValue=0)


for r in man["list"]:
    s, side = r["session"], r["hand"]
    rows = np.where((Z["sess"] == s) & use)[0]
    if args.only and s not in args.only or not len(rows):
        continue
    pick = rows[np.unique(np.linspace(0, len(rows) - 1, min(args.per, len(rows))).astype(int))]
    zp = os.path.join(ROOT, "drive_upload", f"{s}.zip")
    if not os.path.exists(zp):
        print(f"  {s}: no zip")
        continue
    with zipfile.ZipFile(zp) as z:
        z.extractall(tmp)
    d = os.path.join(tmp, s)
    cam = "cam_A" if side == "left" else "cam_B"
    seg = Segmenter(d, cam)
    a2b = {g["frames"]["cam_A"]: g["frames"]["cam_B"] for g in json.load(open(f"{d}/groups.json"))["groups"]}
    u_ = seg.unit
    n0 = len(out["tip"])
    for row in pick:
        fa = int(Z["frame"][row])
        f = fa if cam == "cam_A" else a2b.get(fa)
        if f is None or f not in seg.cam.by_id:
            continue
        pred_t = to_camera(Z[args.key][row][TIPS], d, cam)
        lab_t = to_camera(Z["label"][row][TIPS], d, cam)
        if (pred_t[:, 2] < 60).any():
            continue
        L, R = seg.depth.rectify(f)
        p = seg.depth.max_disp
        for k in range(5):
            for v in range(args.variants):
                shift = np.zeros(3) if v == 0 else np.array([rng.normal(0, args.sxy), rng.normal(0, args.sxy), rng.normal(0, args.sz)])
                c = pred_t[k] + shift
                if c[2] < 60:
                    continue
                uu, vv = u_.f * c[0] / c[2] + u_.cx, u_.f * c[1] / c[2] + u_.cy
                half = args.mm / 2 * u_.f / c[2]
                disp = u_.f * u_.baseline / c[2]
                pl = cut(L[:, p:], uu, vv, half, args.size, p)
                pr = cut(R, uu - disp + p, vv, half, args.size, p)  # right image (padded): same row, shifted by the disparity
                if pl.max() == 0:
                    continue
                out["patch"].append(np.stack([pl, pr]))
                out["centre"].append(c)
                out["target"].append(lab_t[k] - c)
                out["base_err"].append(np.linalg.norm(lab_t[k] - pred_t[k]))
                for key, val in (("tip", k), ("right", side == "right"), ("variant", v), ("person", r["person"]), ("session", s), ("row", int(row))):
                    out[key].append(val)
    shutil.rmtree(d, ignore_errors=True)
    print(f"  {s} {r['person']} {side:<5} {r['pose'][:20]:<20} {len(out['tip']) - n0} patches", flush=True)
np.savez_compressed(os.path.join(args.out, "patches.npz"), **{k: np.array(v) for k, v in out.items()})
print(f"{len(out['tip'])} patches -> {args.out}")

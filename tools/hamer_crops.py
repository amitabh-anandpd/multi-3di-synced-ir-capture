"""Hand crops of labelled IR frames for an off-the-shelf image model (HaMeR), with everything needed to score it.

  python tools/hamer_crops.py --per 25 --out <folder>

Per session of dataset v2 (from drive_upload/<session>.zip, one at a time), up to --per labelled frames spread over the
recording, where Ultraleap tracks the hand and our held-out predictions exist. Image: the rectified left image of the
camera the hand faces (left hand: cam_A, right hand: cam_B), a clean pinhole view. Crop box: from Ultraleap's joints
projected into that image (known at run time; no label used). Writes <out>/crops/<i>.png (grayscale) and
<out>/meta.npz: box (x0, y0, x1, y1 in the crop), is_right, and the label, Ultraleap and our models' joints (cam_A's
frame, MANO order) for the same frames.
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
from segment import Segmenter  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default=os.path.join(ROOT, "dataset_v2.json"))
ap.add_argument("--pairs", required=True, help="leap_correct.py's cache pairs_dataset_v2.json.npz")
ap.add_argument("--live", default=os.path.join(ROOT, "training_results/compare/pred_ensreg_bone1.npz"))
ap.add_argument("--blend", default=os.path.join(ROOT, "training_results/compare/pred_blend_bone1.npz"))
ap.add_argument("--per", type=int, default=25)
ap.add_argument("--size", type=int, default=384, help="crop side, px")
ap.add_argument("--out", required=True)
args = ap.parse_args()

D = dict(np.load(args.pairs))
live, blend = dict(np.load(args.live, allow_pickle=True)), dict(np.load(args.blend, allow_pickle=True))
lv = {r: i for i, r in enumerate(live["rows"])}
bl = {r: i for i, r in enumerate(blend["rows"])}
man = json.load(open(args.manifest))
os.makedirs(os.path.join(args.out, "crops"), exist_ok=True)
tmp = tempfile.mkdtemp()
meta = {k: [] for k in ("row", "session", "frame", "person", "pose", "is_right", "cam", "box", "label", "ultraleap",
                        "live", "blend")}
k = 0
for r in man["list"]:
    s, side = r["session"], r["hand"]
    rows = np.where((D["sess"] == s) & np.isfinite(D["L"]).all((1, 2)))[0]
    rows = [x for x in rows if x in lv and x in bl and live["use"][lv[x]]]
    if not rows:
        continue
    pick = [rows[i] for i in np.unique(np.linspace(0, len(rows) - 1, min(args.per, len(rows))).astype(int))]
    with zipfile.ZipFile(os.path.join(ROOT, "drive_upload", f"{s}.zip")) as z:
        z.extractall(tmp)
    d = os.path.join(tmp, s)
    cam = "cam_A" if side == "left" else "cam_B"
    seg = Segmenter(d, cam)
    a2b = {g["frames"]["cam_A"]: g["frames"]["cam_B"] for g in json.load(open(f"{d}/groups.json"))["groups"]}
    n_ok = 0
    for row in pick:
        fa = int(D["frame"][row])
        f = fa if cam == "cam_A" else a2b.get(fa)
        if f is None or f not in seg.cam.by_id:
            continue
        jt = seg.joints(f, side=side)
        if jt is None:
            continue
        P = np.vstack([jt[0], jt[1]])
        uv = seg.project(P)
        x0, y0 = uv.min(0)
        x1, y1 = uv.max(0)
        c, half = (np.array([x0 + x1, y0 + y1]) / 2), max(x1 - x0, y1 - y0) * 1.0  # crop: 2x the hand box
        L = seg.depth.rectify(f)[0][:, seg.depth.max_disp:]
        M = cv2.getAffineTransform(np.float32([c - half, [c[0] + half, c[1] - half], [c[0] - half, c[1] + half]]),
                                   np.float32([[0, 0], [args.size, 0], [0, args.size]]))
        crop = cv2.warpAffine(L, M, (args.size, args.size), flags=cv2.INTER_LINEAR, borderValue=0)
        sc = args.size / (2 * half)
        box = [(x0 - c[0] + half) * sc, (y0 - c[1] + half) * sc, (x1 - c[0] + half) * sc, (y1 - c[1] + half) * sc]
        cv2.imwrite(os.path.join(args.out, "crops", f"{k}.png"), crop)
        for key, v in (("row", int(row)), ("session", s), ("frame", fa), ("person", r["person"]),
                       ("pose", r["pose"].removeprefix("N9 ")), ("is_right", side == "right"), ("cam", cam), ("box", box),
                       ("label", D["Y"][row]), ("ultraleap", D["L"][row]), ("live", live["mlp"][lv[row]]),
                       ("blend", blend["mlp"][bl[row]])):
            meta[key].append(v)
        k += 1
        n_ok += 1
    shutil.rmtree(d, ignore_errors=True)
    print(f"  {s} {r['person']} {side:<5} {r['pose'][:22]:<22} {n_ok} crops", flush=True)
np.savez(os.path.join(args.out, "meta.npz"), **{key: np.array(v) for key, v in meta.items()})
print(f"{k} crops -> {args.out}")

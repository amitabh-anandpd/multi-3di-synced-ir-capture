"""Run HaMeR (Pavlakos et al., CVPR 2024; MIT licence) on hand crops from tools/hamer_crops.py. Runs in HaMeR's own
environment (see tools/ada_hamer.sbatch), from a folder holding its _DATA (checkpoint, MANO_RIGHT.pkl).

  python tools/hamer_infer.py --hamer ~/hamer --crops <folder with crops/ and meta.npz> --out hamer_pred.npz

Per crop: the box and the hand side from meta.npz -> HaMeR's 21 3D keypoints, put back in MANO order (wrist, index1-3,
middle1-3, pinky1-3, ring1-3, thumb1-3, tips thumb/index/middle/ring/pinky: the order of our labels; the tips are the same
MANO vertices) and un-mirrored for left hands (HaMeR predicts a right hand from the mirrored crop).
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--hamer", required=True)
ap.add_argument("--crops", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()
sys.path.insert(0, args.hamer)
from hamer.configs import CACHE_DIR_HAMER, get_config  # noqa: E402
from hamer.datasets.vitdet_dataset import ViTDetDataset  # noqa: E402
from hamer.models import HAMER  # noqa: E402

ckpt = f"{CACHE_DIR_HAMER}/hamer_ckpts/checkpoints/hamer.ckpt"
cfg = get_config(os.path.join(os.path.dirname(os.path.dirname(ckpt)), "model_config.yaml"), update_cachedir=True)
cfg.defrost()
if cfg.MODEL.BACKBONE.TYPE == "vit" and "BBOX_SHAPE" not in cfg.MODEL:
    cfg.MODEL.BBOX_SHAPE = [192, 256]
if "PRETRAINED_WEIGHTS" in cfg.MODEL.BACKBONE:
    cfg.MODEL.BACKBONE.pop("PRETRAINED_WEIGHTS")
cfg.freeze()
model = HAMER.load_from_checkpoint(ckpt, strict=False, cfg=cfg, init_renderer=False).cuda().eval()

# HaMeR's keypoints are MANO joints reordered to OpenPose order with mano_to_openpose; undo it
MANO_TO_OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
meta = np.load(os.path.join(args.crops, "meta.npz"), allow_pickle=True)
n = len(meta["box"])
out = np.full((n, 21, 3), np.nan, np.float32)
items = []
for i in range(n):
    img = cv2.imread(os.path.join(args.crops, "crops", f"{i}.png"))  # 3-channel BGR from the grayscale crop
    ds = ViTDetDataset(cfg, img, meta["box"][i][None].astype(np.float32), np.array([float(meta["is_right"][i])]),
                       rescale_factor=2.0)
    items.append(ds[0])
for b in range(0, n, args.batch):
    chunk = items[b:b + args.batch]
    batch = {k: torch.as_tensor(np.stack([c[k] for c in chunk])).cuda() for k in chunk[0] if k in ("img", "right")}
    with torch.no_grad():
        o = model(batch)
    kp = o["pred_keypoints_3d"].float().cpu().numpy()  # (b, 21, 3), OpenPose order, right-hand frame
    for j, c in enumerate(chunk):
        k = kp[j].copy()
        if c["right"] < 0.5:
            k[:, 0] *= -1  # the crop was mirrored to look like a right hand
        mano = np.empty_like(k)
        mano[MANO_TO_OPENPOSE] = k
        out[b + j] = mano * 1000  # m -> mm
    print(f"  {min(b + args.batch, n)}/{n}", flush=True)
np.savez(args.out, joints=out)
print(f"wrote {args.out}: {n} hands")

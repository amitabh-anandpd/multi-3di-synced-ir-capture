"""Turn the Ultraleap-free model's held-out predictions (tools/free_model.py, <out>/pred.npz) into leap_correct-style
prediction files, so the local refiners' data prep (tools/tip_cloud_prep.py) can start from them:
  --which cloud_only  every frame, the model's cloud-only prediction (hint removed): refiner TRAINING data with the
                      free model's own, larger starting errors
  --which wrong       frames where Ultraleap only has a wrong-side hand, the model's prediction with that hint: the
                      frames to refine
The hand frame for the refiner is built from the free model's own joints (key "ultraleap" holds them), not Ultraleap's.

  python tools/free_to_pred.py --free training_results/free/base/pred.npz --which cloud_only \
      --out training_results/free/pred_free_cloud_only.npz
"""
import argparse
import os
import tempfile

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--free", default="training_results/free/base/pred.npz")
ap.add_argument("--which", choices=["cloud_only", "wrong"], required=True)
ap.add_argument("--manifest", default="dataset_v3.json")
ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "leap_correct"))
ap.add_argument("--out", required=True)
args = ap.parse_args()

F = np.load(args.free)
D = np.load(os.path.join(args.cache, f"pairs_{os.path.basename(args.manifest)}.npz"), allow_pickle=True)
rows = F["rows"]
J = F["joints_cloud_only"] if args.which == "cloud_only" else F["joints"]
m = np.ones(len(rows), bool) if args.which == "cloud_only" else F["kind"] == 1
rows, J = rows[m], J[m].astype(np.float32)
np.savez(args.out, rows=rows, mlp=J, ultraleap=J, label=D["Y"][rows], sess=D["sess"][rows], frame=D["frame"][rows],
         person=D["person"][rows], use=np.ones(len(rows), bool))
e = np.linalg.norm(J - D["Y"][rows], axis=2).mean(1)
print(f"{len(rows)} frames ({args.which}); per-frame mean joint error to the label: median {np.median(e):.1f} mm -> {args.out}")

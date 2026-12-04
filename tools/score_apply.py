"""Score a refiner's --apply output (tools/tip_cloud_refiner.py <out>/apply_pred.npz) on the frames it refined.

  python tools/score_apply.py --pred training_results/free/pred_free_wrong.npz \
      --apply training_results/tips_ada/free_j21/apply_pred.npz

--pred is the leap_correct-style file the apply data was built from (tools/tip_cloud_prep.py --pred): its "mlp" joints are
the starting point, "label" the label. Prints the headline metric (median over sessions of each frame's median joint
error) per person and overall, unrefined vs refined at strength 1 and 0.5, for all 21 joints, the 16 non-tips and the tips;
also writes <apply dir>/score.json.
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)
ap.add_argument("--apply", required=True)
args = ap.parse_args()

Z = np.load(args.pred, allow_pickle=True)
A = np.load(args.apply, allow_pickle=True)
J0, Y, S, PER = Z["mlp"].astype(np.float64), Z["label"].astype(np.float64), Z["sess"], Z["person"]
jidx = A["jidx"]
OFF = np.zeros_like(J0)
OFF[A["row"], jidx[A["tip"]]] = A["offset_camA"]
done = np.zeros(len(J0), bool)
done[A["row"]] = True
TIPS = np.array([16, 17, 18, 19, 20])
NONTIP = np.setdiff1d(np.arange(21), TIPS)


def headline(J, m):
    e = np.median(np.linalg.norm(J - Y, axis=2), 1)
    return float(np.median([np.median(e[m & (S == s)]) for s in sorted(set(S[m]))]))


def variants():
    yield "unrefined", J0
    for w in (1.0, 0.5):
        yield f"all x{w}", J0 + w * OFF
        o = OFF.copy(); o[:, TIPS] = 0
        yield f"non-tips x{w}", J0 + w * o
        o = OFF.copy(); o[:, NONTIP] = 0
        yield f"tips x{w}", J0 + w * o


res = {}
for name, J in variants():
    res[name] = {p: headline(J, done & (PER == p)) for p in sorted(set(PER[done]))}
    res[name]["all"] = headline(J, done)
    res[name]["mean joint error (mean over frames)"] = float(np.linalg.norm(J - Y, axis=2).mean(1)[done].mean())
print(f"{done.sum()} frames refined")
for name, r in res.items():
    print(f"  {name:<14} " + "  ".join(f"{k} {v:.2f}" for k, v in r.items()))
json.dump(res, open(os.path.join(os.path.dirname(args.apply), "score.json"), "w"), indent=1)

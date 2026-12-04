"""Blend two corrections by how much each ensemble's own members disagree (deep-ensemble uncertainty, Lakshminarayanan
et al. 2017): where an ensemble's networks disagree on a joint, it gets less weight there. Per frame and per joint.

  python tools/disagree_blend.py training_results/compare/pred_ensreg_bone1_members.npz \
      training_results/cloud/ada_full_ens5_members [--out training_results/blend/disagree]

First: a tools/leap_correct.py --save-pred file with members (the joints ensemble). Second: a cloud_correct.py output
folder (pred_<person>.npz, with "members" if it was run with them). With both ensembles' members:
w_cloud = var_joints / (var_joints + var_cloud) (inverse-variance weighting, no tuning). With only the joints members:
w_cloud = var_joints / (var_joints + c), c chosen per test person on the OTHER two people's frames (nested).
"""
import argparse
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("joints")
ap.add_argument("cloud_dir")
ap.add_argument("--out", default="training_results/blend/disagree")
args = ap.parse_args()

J = dict(np.load(args.joints, allow_pickle=True))  # read once: indexing a lazy npz in a loop re-reads it
jm = {r: i for i, r in enumerate(J["member_rows"])}
jp = {r: i for i, r in enumerate(J["rows"])}
rows, PJ, MJ, PC, MC, Y, person = [], [], [], [], [], [], []
for p in ("P01", "P02", "P03"):
    C = dict(np.load(os.path.join(args.cloud_dir, f"pred_{p}.npz")))
    for k, r in enumerate(C["rows"]):
        i = jp.get(r)
        if i is None or not J["use"][i] or r not in jm:
            continue
        rows.append(r); PJ.append(J["mlp"][i]); MJ.append(J["members"][jm[r]]); PC.append(C["joints"][k])
        MC.append(C["members"][k] if "members" in C else None); Y.append(J["label"][i]); person.append(p)
rows, PJ, MJ, PC, Y, person = map(np.array, (rows, PJ, MJ, PC, Y, person))
have_cloud_members = all(m is not None for m in MC)
var_j = ((MJ - PJ[:, None]) ** 2).sum(-1).mean(1)  # (n, 21) mm^2, spread of the joints ensemble's members
if have_cloud_members:
    MC = np.array(MC)
    var_c = ((MC - PC[:, None]) ** 2).sum(-1).mean(1)
print(f"{len(rows)} frames; joints ensemble spread median {np.median(np.sqrt(var_j)):.2f} mm per joint"
      + (f", cloud {np.median(np.sqrt(var_c)):.2f} mm" if have_cloud_members else " (no cloud members: nested constant)"))


def err(P, m):
    return np.linalg.norm(P[m] - Y[m], axis=-1).mean()


out = np.zeros_like(PJ)
for p in sorted(set(person)):
    te, tr = person == p, person != p
    if have_cloud_members:
        w = var_j / (var_j + var_c + 1e-9)
        note = "inverse variance"
    else:
        grid = np.quantile(var_j[tr], [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
        best = min(grid, key=lambda c: err((1 - (var_j / (var_j + c))[..., None]) * PJ + (var_j / (var_j + c))[..., None] * PC, tr))
        w = var_j / (var_j + best)
        note = f"c = {best:.2f} mm^2 (chosen on the other two)"
    B = (1 - w[..., None]) * PJ + w[..., None] * PC
    out[te] = B[te]
    print(f"  {p}: {note}; mean cloud weight {w[te].mean():.2f}; mean error joints {err(PJ, te):.2f}, cloud "
          f"{err(PC, te):.2f}, average {err((PJ + PC) / 2, te):.2f}, disagreement-weighted {err(B, te):.2f} mm")

os.makedirs(args.out, exist_ok=True)
for p in sorted(set(person)):
    k = person == p
    np.savez(os.path.join(args.out, f"pred_{p}.npz"), rows=rows[k], joints=out[k].astype(np.float32))
print(f"wrote {args.out}/pred_<person>.npz")

"""A learned per-frame, per-joint weight between two corrections (a mixture-of-experts gate), trained fairly: for each
test person the gate learns only from the OTHER two people's held-out predictions (nested leave-one-person-out).

  python tools/gate_blend.py training_results/compare/pred_ensreg_bone1.npz training_results/compare/pred_cloud_full_ens5.npz \
      --pairs <leap_correct cache>/pairs_dataset_v2.json.npz --out training_results/blend/gate

Gate inputs (all known at run time): Ultraleap's 76 features (tools/leap_features.features) and how far apart the two
models put each joint (21). Output: a weight per joint for the second model (sigmoid), the first gets 1 - w. Loss: mean
joint error of the weighted blend. Writes <out>/pred_<person>.npz for tools/leap_correct.py --external.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leap_features import features  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("first")
ap.add_argument("second")
ap.add_argument("--pairs", required=True)
ap.add_argument("--out", default="training_results/blend/gate")
ap.add_argument("--epochs", type=int, default=30)
args = ap.parse_args()

A, B = np.load(args.first, allow_pickle=True), np.load(args.second, allow_pickle=True)
D = np.load(args.pairs)
ib = {r: i for i, r in enumerate(B["rows"])}
m = np.array([u and (r in ib) and B["use"][ib[r]] for r, u in zip(A["rows"], A["use"])])
rows = A["rows"][m]
PA = A["mlp"][m].astype(np.float64)
PB = B["mlp"][[ib[r] for r in rows]].astype(np.float64)
Y = A["label"][m].astype(np.float64)
person = A["person"][m]
L = D["L"][rows].astype(np.float64)
X, _ = features(L, D["left"][rows], D["src"][rows], D["conf"][rows], D["pw"][rows])
gap = np.linalg.norm(PA - PB, axis=-1) / 10  # (n, 21), cm
Z = np.concatenate([X, gap], 1).astype(np.float32)
print(f"{len(rows)} frames; gate inputs {Z.shape[1]}")

out = np.zeros_like(PA)
for p in sorted(set(person)):
    te, tr = person == p, person != p
    mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-6
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(Z.shape[1], 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 21))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)  # starts at 0.5 / 0.5: the plain average
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    z = torch.tensor((Z[tr] - mu) / sd)
    a, b, y = (torch.tensor(v[tr], dtype=torch.float32) for v in (PA, PB, Y))
    n = len(z)
    for ep in range(args.epochs):
        perm = torch.randperm(n)
        for k in range(0, n, 512):
            i = perm[k:k + 512]
            w = torch.sigmoid(net(z[i]))[..., None]
            loss = ((1 - w) * a[i] + w * b[i] - y[i]).norm(dim=-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        w = torch.sigmoid(net(torch.tensor((Z[te] - mu) / sd))).numpy()[..., None]
    out[te] = (1 - w) * PA[te] + w * PB[te]
    e = lambda P: np.linalg.norm(P[te] - Y[te], axis=-1).mean()  # noqa: E731
    print(f"  {p}: mean weight on the second model {w.mean():.2f} (p10 {np.percentile(w, 10):.2f}, p90 "
          f"{np.percentile(w, 90):.2f}); mean error first {e(PA):.2f}, second {e(PB):.2f}, average "
          f"{e((PA + PB) / 2):.2f}, gate {e(out):.2f} mm")

os.makedirs(args.out, exist_ok=True)
for p in sorted(set(person)):
    k = person == p
    np.savez(os.path.join(args.out, f"pred_{p}.npz"), rows=rows[k], joints=out[k].astype(np.float32))
print(f"wrote {args.out}/pred_<person>.npz")

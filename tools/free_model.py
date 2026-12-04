"""A hand model that does not need Ultraleap (data: tools/free_prep.py). A PointNet reads the frame's fused cloud,
cropped around the cloud's own centre, and predicts all 21 joints relative to that centre (cam_A frame). Ultraleap's
skeleton is an optional, flagged hint (right side / wrong side / none); in training the hint is dropped for --p-drop of
the frames and jittered, so the network learns to place the hand from the cloud alone.

  python tools/free_model.py --data training_results/cloud/free_v3.npz --out training_results/free/base
  python tools/free_model.py ... --final models/free_v3.pt        # train on every person

Leave one person out; checkpoint chosen on the training people's last 20 % of each recording (ht). Per test person,
the headline metric (median over sessions of each frame's median joint error), split by hint: Ultraleap right side
(with the hint, and with the hint removed = cloud only), wrong side, none. Writes <out>/free.json, <out>/pred.npz.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn  # noqa: F401
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="training_results/free/base")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--points", type=int, default=512)
ap.add_argument("--p-drop", type=float, default=0.5, help="share of training frames whose hint is removed")
ap.add_argument("--hint-noise", type=float, default=5.0, help="mm of jitter on the hint (per joint) in training")
ap.add_argument("--no-hint", action="store_true", help="ablation: never give the hint")
ap.add_argument("--rot", type=float, default=20.0, help="degrees of random rotation (training augmentation)")
ap.add_argument("--people", nargs="*", help="test people (default: every person)")
ap.add_argument("--final", help="train on every person and save the model here")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()

Z = np.load(args.data, allow_pickle=True)
pts_all, cam_all = Z["pts"], Z["cam"]
Y = Z["Y"].astype(np.float32) - Z["centre"][:, None]  # label relative to the crop centre
H = Z["hint"].astype(np.float32)
KIND = Z["hint_kind"].astype(np.int64)
PER, SESS, HT, LEFT = Z["person"], Z["sess"], Z["ht"].astype(bool), Z["left"].astype(bool)
flip = Z["flip"]
ok = (Z["n_crop"] > 0) & np.isfinite(Y).all((1, 2)) & ~((flip >= 0) & (flip <= 1))
S = 100.0  # mm per unit


from free_net import Net  # noqa: E402  (shared with the run-time FreeModel)


def rotz(n, deg, rng):
    """random rotations about the camera's viewing axis (z) and small tilts, (n, 3, 3)"""
    a = np.radians(rng.uniform(-deg, deg, (n, 3)) * np.array([0.3, 0.3, 1.0]))
    out = []
    for x, y, z in a:
        Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
        Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        Rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
        out.append(Rz @ Ry @ Rx)
    return np.array(out, np.float32)


def batch(idx, rng, train, drop_hint=False):
    sel = rng.integers(0, pts_all.shape[1], (len(idx), args.points))
    p = pts_all[idx[:, None], sel].astype(np.float32)
    c = cam_all[idx[:, None], sel].astype(np.float32)
    y, h, k = Y[idx].copy(), H[idx].copy(), KIND[idx].copy()
    if args.no_hint or drop_hint:
        k[:] = 2
    if train:
        R = rotz(len(idx), args.rot, rng)
        p, y = np.einsum("nij,nkj->nki", R, p), np.einsum("nij,nkj->nki", R, y)
        h = np.einsum("nij,nkj->nki", R, np.nan_to_num(h)) + rng.normal(0, args.hint_noise, h.shape)
        k[rng.random(len(idx)) < args.p_drop] = 2
        p = p + rng.normal(0, 1.5, p.shape)
    x = np.concatenate([p / S, c[..., None]], 2).transpose(0, 2, 1)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)  # noqa: E731
    return T(x), T(np.nan_to_num(h) / S), T(k, torch.long), T(LEFT[idx].astype(np.float32)), T(y / S)


def predict(net, idx, drop_hint=False):
    net.eval()
    rng = np.random.default_rng(1)
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), 512):
            x, h, k, l, _ = batch(idx[b:b + 512], rng, False, drop_hint)
            out.append(net(x, h, k, l).cpu().numpy() * S)
    return np.concatenate(out) if out else np.zeros((0, 21, 3))


def train(trn, val):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    steps = args.epochs * max(1, len(trn) // args.batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    best, state = 1e9, None
    for ep in range(args.epochs):
        net.train()
        perm = rng.permutation(trn)
        for b in range(0, len(perm) - args.batch + 1, args.batch):
            x, h, k, l, y = batch(perm[b:b + args.batch], rng, True)
            loss = (net(x, h, k, l) - y).norm(dim=-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        if len(val):
            v = np.linalg.norm(predict(net, val, drop_hint=True) - Y[val], axis=2).mean()
            if v < best:
                best, state = v, {k_: t.detach().clone() for k_, t in net.state_dict().items()}
            if (ep + 1) % 5 == 0:
                print(f"    epoch {ep + 1}/{args.epochs}: validation, cloud only {v:.2f} mm (best {best:.2f}) "
                      f"[{time.time() - T0:.0f} s]", flush=True)
    if state is not None:
        net.load_state_dict(state)
    return net, best


def headline(P, idx):
    e = np.median(np.linalg.norm(P - Y[idx], axis=2), 1)
    s = SESS[idx]
    return float(np.median([np.median(e[s == x]) for x in sorted(set(s))])) if len(idx) else float("nan")


os.makedirs(args.out, exist_ok=True)
people = sorted(set(PER[ok]))
print(f"{ok.sum()} frames with a cloud (hint right {np.sum(ok & (KIND == 0))}, wrong side {np.sum(ok & (KIND == 1))}, "
      f"none {np.sum(ok & (KIND == 2))}); people {people}; {dev}")
if args.final:
    idx = np.where(ok)[0]
    net, v = train(idx[~HT[idx]], idx[HT[idx]])
    torch.save({"state": net.state_dict(), "meta": {**vars(args), "people": people, "val_cloud_only_mm": float(v)}},
               args.final)
    print(f"saved {args.final}")
    raise SystemExit

RES, PRED, PRED_NOHINT, ROWS = {}, [], [], []
for p in args.people or people:
    te = np.where(ok & (PER == p))[0]
    tr = np.where(ok & (PER != p) & ~HT)[0]
    va = np.where(ok & (PER != p) & HT)[0]
    print(f"TEST {p}: train {len(tr)}, checkpoint choice {len(va)}, test {len(te)}", flush=True)
    net, v = train(tr, va)
    P = predict(net, te)
    P0 = predict(net, te, drop_hint=True)
    k = KIND[te]
    hint_err = np.linalg.norm(H[te] - Y[te], axis=2)
    r = {"frames": int(len(te)),
         "with hint, all frames": headline(P, te),
         "right side: with hint": headline(P[k == 0], te[k == 0]),
         "right side: cloud only": headline(P0[k == 0], te[k == 0]),
         "right side: Ultraleap itself": headline(H[te][k == 0], te[k == 0]),
         "wrong side: model": headline(P[k == 1], te[k == 1]),
         "wrong side: Ultraleap itself": headline(H[te][k == 1], te[k == 1]),
         "no hint: model": headline(P[k == 2], te[k == 2]),
         "frames right / wrong / none": [int(np.sum(k == 0)), int(np.sum(k == 1)), int(np.sum(k == 2))]}
    RES[p] = r
    print("  " + "; ".join(f"{a} {b:.1f}" if isinstance(b, float) else f"{a} {b}" for a, b in r.items()), flush=True)
    PRED.append(P); PRED_NOHINT.append(P0); ROWS.append(te)
rows = np.concatenate(ROWS)
np.savez(os.path.join(args.out, "pred.npz"), rows=rows, joints=np.concatenate(PRED) + Z["centre"][rows][:, None],
         joints_cloud_only=np.concatenate(PRED_NOHINT) + Z["centre"][rows][:, None], kind=KIND[rows])
keys = [k for k in next(iter(RES.values())) if k not in ("frames", "frames right / wrong / none")]
RES["mean"] = {k: float(np.nanmean([RES[p][k] for p in RES])) for k in keys}
json.dump({"args": vars(args), "results": RES}, open(os.path.join(args.out, "free.json"), "w"), indent=1)
print("mean over people: " + "; ".join(f"{k} {v:.2f}" for k, v in RES["mean"].items()))
print(f"wrote {args.out} [{time.time() - T0:.0f} s]")

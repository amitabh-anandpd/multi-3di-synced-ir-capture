"""Point-cloud model: correct Ultraleap's joints using the fused hand cloud as well (tools/cloud_prep.py's .npz).

  python tools/cloud_correct.py training_results/cloud/cloud_v2.npz --test P03          # one held-out person
  python tools/cloud_correct.py training_results/cloud/cloud_v2.npz --test P01 --test P02 --test P03
  python tools/cloud_correct.py ... --save-model models/cloud_correct_v2.pt              # all people, for use

Same task and split as tools/leap_correct.py (train on the other people, checkpoint on their last 20 % in time, test
on the held-out person), same output: a per-joint correction to Ultraleap in the hand's frame, starting from zero.
Inputs: Ultraleap's features (tools/leap_features.features) and K points of the hand's cloud, in that same hand frame,
with each point's camera; a PointNet (shared per-point MLP, max + mean pooling). Training samples a random half of
each frame's points and jitters them (2 mm).
Writes <out>/pred_<person>.npz (rows of the input, corrected joints in cam_A's frame) for tools/leap_correct.py
--external, which scores them exactly like the joints-only model (labels, metrics, hand clicks, poses).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from cloud_model import CloudNet  # noqa: E402
from leap_features import features, to_cam, to_local  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--test", action="append", default=[], help="held-out person (repeat for several folds)")
ap.add_argument("--save-model", help="train on every person and save the model here instead")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=128)
ap.add_argument("--points", type=int, default=512, help="points sampled per frame per step")
ap.add_argument("--ensemble", type=int, default=1)
ap.add_argument("--small", action="store_true", help="a smaller point network (32-64-128, head 256): less capacity to memorise the training people")
ap.add_argument("--aug-strong", action="store_true", help="training jitter 4 mm (not 2) and, for 30 %% of frames, one camera's points dropped (as when only one camera sees part of the hand)")
ap.add_argument("--no-leap-features", action="store_true", help="ablation: the cloud only (in Ultraleap's hand frame)")
ap.add_argument("--out", default=os.path.join(ROOT, "training_results", "cloud"))
ap.add_argument("--max-flip", type=float, default=1)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads())))
T0 = time.time()

Z = np.load(args.data)
L, Y = Z["L"].astype(np.float64), Z["Y"].astype(np.float64)
has = np.isfinite(L).all((1, 2)) & (Z["n_crop"] > 0)
flip = Z["flip"]
use = has & ~((flip >= 0) & (flip <= args.max_flip))
person, ht = Z["person"], Z["ht"]
idx = np.where(has)[0]
X = np.zeros((len(L), 76), np.float32)
Fr = np.zeros((len(L), 3, 3))
X[idx], Fr[idx] = features(L[idx], Z["left"][idx], Z["src"][idx], Z["conf"][idx], Z["pw"][idx])
T = np.zeros((len(L), 21, 3), np.float32)
T[idx] = to_local(Fr[idx], Y[idx], L[idx])  # the target: label minus Ultraleap, hand frame, mm
# points into the hand frame (they are stored relative to Ultraleap's wrist, in cam_A's frame), /100
PTS = np.zeros(Z["pts"].shape, np.float16)
PTS[idx] = (np.einsum("nij,nkj->nki", Fr[idx], Z["pts"][idx].astype(np.float64)) / 100).astype(np.float16)
CAM = Z["cam"]
print(f"{dev}; {use.sum()} usable frames with Ultraleap and a cloud, {Z['k']} points each "
      f"(median {int(np.median(Z['n_crop'][has]))} in the crop); {time.time() - T0:.0f} s", flush=True)


def batch(rows, mx, sx, train):
    k = args.points
    if train:  # a random subset of each frame's points, jittered
        sel = np.random.randint(0, PTS.shape[1], (len(rows), k))
        if args.aug_strong:  # 30 % of frames: only one camera's points (resampled from that camera), when it has some
            cams = CAM[rows]
            for i in np.where(np.random.rand(len(rows)) < 0.3)[0]:
                keep = np.where(cams[i] == np.random.randint(2))[0]
                if len(keep) >= 32:
                    sel[i] = keep[np.random.randint(0, len(keep), k)]
        sd = 0.04 if args.aug_strong else 0.02  # /100 units: 4 or 2 mm
        p = PTS[rows[:, None], sel].astype(np.float32) + np.random.normal(0, sd, (len(rows), k, 3)).astype(np.float32)
        c = CAM[rows[:, None], sel].astype(np.float32)
    else:  # fixed: every other stored point
        p = PTS[rows][:, ::max(1, PTS.shape[1] // k)][:, :k].astype(np.float32)
        c = CAM[rows][:, ::max(1, PTS.shape[1] // k)][:, :k].astype(np.float32)
    p = torch.from_numpy(np.concatenate([p, c[..., None]], 2)).permute(0, 2, 1).to(dev)
    f = torch.from_numpy((X[rows] - mx) / sx).float().to(dev)
    return p, f


def train(trn, val, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mx, sx = X[trn].mean(0), X[trn].std(0) + 1e-6
    net = CloudNet(X.shape[1], not args.no_leap_features, args.small).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    spe = int(np.ceil(len(trn) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=args.epochs * spe)
    Tt = torch.from_numpy(T).to(dev)
    best, state, t = 1e9, None, time.time()
    for ep in range(args.epochs):
        net.train()
        perm = np.random.permutation(trn)
        for b in range(spe):
            r = perm[b * args.batch:(b + 1) * args.batch]
            p, f = batch(r, mx, sx, True)
            loss = (net(p, f) - Tt[torch.from_numpy(r).to(dev)]).norm(dim=-1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        v = predict_local(net, val, mx, sx)
        e = np.linalg.norm(v - T[val], axis=-1).mean()
        if e < best:
            best, state = e, {k: x.detach().clone() for k, x in net.state_dict().items()}
        print(f"    epoch {ep + 1:3d}/{args.epochs}  val {e:5.2f} mm{' *' if e == best else ''}  "
              f"[{(time.time() - t) / (ep + 1) * (args.epochs - ep - 1) / 60:.1f} min left]", flush=True)
    net.load_state_dict(state)
    return net, mx, sx, best


@torch.no_grad()
def predict_local(net, rows, mx, sx):
    net.eval()
    out = [net(*batch(rows[b:b + 512], mx, sx, False)).cpu().numpy() for b in range(0, len(rows), 512)]
    net.train()
    return np.concatenate(out) if out else np.zeros((0, 21, 3))


os.makedirs(args.out, exist_ok=True)
if args.save_model:
    trn, val = np.where(use & ~ht)[0], np.where(use & ht)[0]
    nets = [train(trn, val, k) for k in range(args.ensemble)]
    torch.save({"models": [n.state_dict() for n, *_ in nets], "feat_mean": torch.tensor(nets[0][1]),
                "feat_std": torch.tensor(nets[0][2]), "points": args.points, "k": int(Z["k"]), "crop": float(Z["crop"]),
                "leap_features": not args.no_leap_features, "small": args.small, "aug_strong": args.aug_strong,
                "meta": {"people": sorted(str(p) for p in set(person[use])), "epochs": args.epochs,
                         "val_mm": [round(float(b), 2) for *_, b in nets]}}, args.save_model)
    print(f"saved {args.save_model}")
    sys.exit(0)

for test in args.test:
    te = np.where(has & (person == test))[0]  # every test frame with a cloud (the scorer applies the flip rule)
    trn = np.where(use & (person != test) & ~ht)[0]
    val = np.where(use & (person != test) & ht)[0]
    print(f"\nTEST {test}: train {len(trn)}, checkpoint choice {len(val)}, test {len(te)} frames", flush=True)
    locs, bests = [], []
    for k in range(args.ensemble):
        net, mx, sx, best = train(trn, val, k)
        locs.append(predict_local(net, te, mx, sx))
        bests.append(best)
    C = to_cam(L[te], Fr[te], np.mean(locs, 0))
    e_u = np.linalg.norm(L[te] - Y[te], axis=-1).mean(1)
    e_c = np.linalg.norm(C - Y[te], axis=-1).mean(1)
    m = use[te]
    print(f"TEST {test}: per-frame mean joint error, median: Ultraleap {np.median(e_u[m]):.1f} -> cloud model "
          f"{np.median(e_c[m]):.1f} mm (val {np.mean(bests):.2f}); {time.time() - T0:.0f} s", flush=True)
    members = np.stack([to_cam(L[te], Fr[te], lc) for lc in locs], 1).astype(np.float32)  # (n, members, 21, 3)
    np.savez(os.path.join(args.out, f"pred_{test}.npz"), rows=te, joints=C.astype(np.float32), members=members)
    json.dump({"test": test, "frames": int(m.sum()), "ultraleap_mm": float(np.median(e_u[m])),
               "cloud_mm": float(np.median(e_c[m])), "val_mm": [float(b) for b in bests],
               "settings": {k: v for k, v in vars(args).items() if k not in ("test", "data", "out")}},
              open(os.path.join(args.out, f"summary_{test}.json"), "w"), indent=1)

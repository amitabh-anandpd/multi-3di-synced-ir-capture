"""Fingertip refiner: a small CNN reads a stereo patch around each predicted fingertip and corrects the tip position.

  python tools/tip_refiner.py --patches <folder with patches.npz> --out <folder> [--epochs 30] [--people P01 P02 ...]

Leave one person out (tools/tip_patches.py made the patches from held-out predictions): train on the other people's
patches (the prediction as it is, plus two copies with the centre moved by a random error that the net must undo),
keep the epoch best on a tenth of the training sessions, score on the test person's unmoved predictions. Input: the left
and right image patch (80 mm across, 64x64, each normalised to zero mean and unit spread) and which fingertip, which
hand, the tip's depth and viewing angle. Output: the tip's 3D offset in the camera's frame (mm). Reports the tip error
of the correction model alone against the refined tip (and a half-strength refinement), per person, per fingertip.
Writes <out>/tip_refiner.json and <out>/tip_pred.npz (row, tip, person, offset the net predicts, for scoring elsewhere).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--patches", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--people", nargs="*")
ap.add_argument("--width", type=int, default=32)
ap.add_argument("--dropout", type=float, default=0.3)
ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-stereo", action="store_true", help="left image only (to test what the right image adds)")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(args.out, exist_ok=True)
D = dict(np.load(os.path.join(args.patches, "patches.npz")))
P = D["patch"]
person, session, variant, tip = D["person"], D["session"], D["variant"], D["tip"]
centre, target = D["centre"].astype(np.float32), D["target"].astype(np.float32)
extra = np.concatenate([np.eye(5, dtype=np.float32)[tip], D["right"][:, None].astype(np.float32),
                        (centre[:, 2:3] / 300), centre[:, :2] / centre[:, 2:3]], 1)
CH = 1 if args.no_stereo else 2
print(f"{len(P)} patches, {len(set(session))} sessions, people {sorted(set(person))}, device {dev}", flush=True)


class Net(nn.Module):
    def __init__(self, w=32, p=0.3):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1),
                                 nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.conv = nn.Sequential(blk(CH, w), blk(w, 2 * w), blk(2 * w, 4 * w), blk(4 * w, 4 * w))  # 64 -> 4
        self.head = nn.Sequential(nn.Linear(4 * w * 16 + extra.shape[1], 256), nn.ReLU(), nn.Dropout(p), nn.Linear(256, 3))

    def forward(self, x, e):
        return self.head(torch.cat([self.conv(x).flatten(1), e], 1))


def prep(idx, train):
    x = torch.as_tensor(P[idx][:, :CH]).float().to(dev) / 255
    if train:  # brightness curve and sensor noise: the patch is normalised after, so only the shape of the curve matters
        g = torch.empty(len(idx), 1, 1, 1, device=dev).uniform_(0.7, 1.4)
        x = x.clamp(1e-4, 1) ** g + 0.02 * torch.randn_like(x)
    m, s = x.mean((2, 3), keepdim=True), x.std((2, 3), keepdim=True) + 1e-3
    return (x - m) / s, torch.as_tensor(extra[idx]).to(dev), torch.as_tensor(target[idx]).to(dev) / 10


def predict(net, idx):
    net.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), 1024):
            x, e, _ = prep(idx[b:b + 1024], False)
            out.append(net(x, e).cpu().numpy() * 10)
    return np.concatenate(out)


people = args.people or sorted(set(person))
res, preds = {}, {k: [] for k in ("row", "tip", "person", "offset", "centre", "target")}
for test in people:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tr_s = sorted(set(session[person != test]))
    val_s = set(tr_s[::10])
    tr = np.where((person != test) & ~np.isin(session, list(val_s)))[0]
    va = np.where(np.isin(session, list(val_s)) & (variant == 0))[0]
    te = np.where((person == test) & (variant == 0))[0]
    net = Net(args.width, args.dropout).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=args.wd)
    spe = int(np.ceil(len(tr) / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=args.epochs * spe)
    best, state = 1e9, None
    for ep in range(args.epochs):
        net.train()
        perm = rng.permutation(tr)
        for b in range(spe):
            x, e, t = prep(perm[b * 256:(b + 1) * 256], True)
            loss = (net(x, e) - t).norm(dim=1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        v = np.linalg.norm(predict(net, va) - target[va], axis=1).mean()
        if v < best:
            best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
        if ep % 5 == 4 or ep == args.epochs - 1:
            print(f"  {test}: epoch {ep + 1}/{args.epochs} val tip error {v:.2f} mm (best {best:.2f}); unrefined val "
                  f"{np.linalg.norm(target[va], axis=1).mean():.2f}", flush=True)
    net.load_state_dict(state)
    off = predict(net, te)
    t = target[te]
    base = np.linalg.norm(t, axis=1)
    full = np.linalg.norm(t - off, axis=1)
    half = np.linalg.norm(t - 0.5 * off, axis=1)
    r = {"patches": int(len(te)), "base": float(base.mean()), "refined": float(full.mean()), "half": float(half.mean()),
         "base_median": float(np.median(base)), "refined_median": float(np.median(full)),
         "better_share": float((full < base).mean()), "val_best": float(best),
         "per_tip": {n: {"base": float(base[tip[te] == k].mean()), "refined": float(full[tip[te] == k].mean())}
                     for k, n in enumerate(["thumb", "index", "middle", "ring", "little"])}}
    res[test] = r
    print(f"{test}: tip error {r['base']:.2f} -> {r['refined']:.2f} mm (half-strength {r['half']:.2f}); better on "
          f"{r['better_share']:.0%} of tips; " + ", ".join(f"{n} {v['base']:.1f}->{v['refined']:.1f}" for n, v in r["per_tip"].items()),
          flush=True)
    for k, v in (("row", D["row"][te]), ("tip", tip[te]), ("person", person[te]), ("offset", off), ("centre", centre[te]),
                 ("target", t)):
        preds[k].append(v)
json.dump(res, open(os.path.join(args.out, "tip_refiner.json"), "w"), indent=1)
np.savez(os.path.join(args.out, "tip_pred.npz"), **{k: np.concatenate(v) for k, v in preds.items()})
allb = np.mean([v["base"] for v in res.values()])
allr = np.mean([v["refined"] for v in res.values()])
print(f"mean over people: tip error {allb:.2f} -> {allr:.2f} mm")

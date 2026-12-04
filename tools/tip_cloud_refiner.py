"""Fingertip refiner on the fused cloud: a small PointNet reads the cloud points around each predicted fingertip and
corrects that tip.

  python tools/tip_cloud_refiner.py --data training_results/tips/tip_cloud_v3.npz --out <folder> [--epochs 40]

Leave one person out (tools/tip_cloud_prep.py made the data from held-out predictions). Training: the other people's tips;
on two thirds of the steps the centre is moved by a random error (sigma --jitter mm per axis) that the net must undo
(points shifted, target shifted), and --sub of the stored points are used; the epoch best on a tenth of the training
sessions is kept. Scored on the test person's tips as predicted (no shift, all points). Input per point: position (hand
frame, relative to the predicted tip) and camera; per tip: which finger, which hand, the direction of the predicted last
bone, how many cloud points lie near it. Output: the 3D offset to the tip, hand frame, mm. Reports the tip error of the
correction model against the refined tip (and half strength), per person and finger. Writes <out>/tip_refiner.json and
<out>/tip_pred.npz (row, tip, person, offset in cam_A's frame).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn  # noqa: F401

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tip_cloud_model import Net  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--people", nargs="*")
ap.add_argument("--jitter", type=float, default=6.0)
ap.add_argument("--sub", type=int, default=256)
ap.add_argument("--dropout", type=float, default=0.3)
ap.add_argument("--wd", type=float, default=1e-2)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-cam", action="store_true", help="drop the per-point camera id")
ap.add_argument("--vote", action="store_true", help="point-wise regression (Ge et al., Point-to-Point, ECCV 2018): every point "
                "predicts its own offset to the tip and a weight; the tip is the weighted average of the points' votes")
ap.add_argument("--final", help="train ONE model on every person (validation: a tenth of the sessions) and save it here, "
                "e.g. models/tip_refiner_v3.pt; no leave-one-person-out scoring")
ap.add_argument("--apply", help="another tip_cloud_prep.py file (e.g. every frame): each fold also refines its test person's tips "
                "there; written to <out>/apply_pred.npz (row of the pred file, tip, offset in cam_A's frame)")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(args.out, exist_ok=True)


def load(path):
    d = dict(np.load(path, allow_pickle=True))
    nid = len(d["jidx"]) if "jidx" in d else 5   # which joint: one of the 5 tips, or one of 21 joints
    ex = np.concatenate([np.eye(nid, dtype=np.float32)[d["tip"]], d["left"][:, None].astype(np.float32),
                         d["dir"].astype(np.float32), np.minimum(d["n_in"], 4000)[:, None].astype(np.float32) / 1000], 1)
    return {"D": d, "PTS": torch.as_tensor(d["pts"].astype(np.float32)), "CAM": torch.as_tensor(d["cam"].astype(np.float32))[..., None],
            "T": d["target"].astype(np.float32), "EX": torch.as_tensor(ex)}


DS = load(args.data)
D, T, EX = DS["D"], DS["T"], DS["EX"]
tip, person, session = D["tip"], D["person"], D["session"]
AP = load(args.apply) if args.apply else None
NF = 3 if args.no_cam else 4
print(f"{len(T)} tips, {len(set(session))} sessions, people {sorted(set(person))}, device {dev}; "
      f"tip error of the correction model {np.linalg.norm(T, axis=1).mean():.2f} mm (mean)", flush=True)


def batch(idx, train, gen, ds=None):
    ds = ds or DS
    p = ds["PTS"][idx]
    t = torch.as_tensor(ds["T"][idx])
    if train:
        k = torch.randint(0, p.shape[1], (len(idx), args.sub), generator=gen)
        p = torch.gather(p, 1, k[..., None].expand(-1, -1, 3))
        c = torch.gather(ds["CAM"][idx], 1, k[..., None])
        move = (torch.rand(len(idx), 1, generator=gen) < 2 / 3).float() * torch.randn(len(idx), 3, generator=gen) * args.jitter
        p = p - move[:, None, :]
        t = t - move
    else:
        c = ds["CAM"][idx]
    x = (p / 30).permute(0, 2, 1) if args.no_cam else torch.cat([p / 30, c], 2).permute(0, 2, 1)
    return x.to(dev), ds["EX"][idx].to(dev), (t / 10).to(dev)


def predict(net, idx, ds=None):
    net.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), 2048):
            x, e, _ = batch(idx[b:b + 2048], False, None, ds)
            out.append(net(x, e).cpu().numpy() * 10)
    return np.concatenate(out) if out else np.zeros((0, 3))


NID = len(D["jidx"]) if "jidx" in D else 5
NAMES = ["thumb", "index", "middle", "ring", "little"] if NID == 5 else None
TYPE21 = {"wrist": [0], "knuckle": [1, 4, 7, 10, 13], "middle joint": [2, 5, 8, 11, 14], "end joint": [3, 6, 9, 12, 15],
          "tip": [16, 17, 18, 19, 20]}
people = args.people or sorted(set(person))
if args.final:
    people = ["(none)"]  # one fold whose "test person" is nobody: every person trains
res, preds = {}, {k: [] for k in ("row", "tip", "person", "offset_camA", "target_camA")}
applied = {k: [] for k in ("row", "tip", "person", "offset_camA")}
for test in people:
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tr_s = sorted(set(session[person != test]))
    val_s = list(tr_s[::10])
    tr = np.where((person != test) & ~np.isin(session, val_s))[0]
    va = np.where(np.isin(session, val_s))[0]
    te = np.where(person == test)[0]
    net = Net(NF, EX.shape[1], args.vote, args.dropout).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=args.wd)
    spe = int(np.ceil(len(tr) / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=args.epochs * spe)
    best, state = np.linalg.norm(T[va], axis=1).mean(), {k: x.clone() for k, x in net.state_dict().items()}
    base_va = best
    for ep in range(args.epochs):
        net.train()
        perm = rng.permutation(tr)
        for b in range(spe):
            x, e, t = batch(perm[b * 256:(b + 1) * 256], True, gen)
            loss = (net(x, e) - t).norm(dim=1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        v = np.linalg.norm(predict(net, va) - T[va], axis=1).mean()
        if v < best:
            best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
        if ep % 5 == 4 or ep == args.epochs - 1:
            print(f"  {test}: epoch {ep + 1}/{args.epochs} validation tip error {v:.2f} mm (best {best:.2f}, unrefined {base_va:.2f})", flush=True)
    net.load_state_dict(state)
    nothing = best >= base_va  # never beat "no change" on validation: refine nothing (a voting net does not start at zero)
    if nothing:
        print(f"  {test}: no epoch beat the unrefined validation error; this fold refines nothing", flush=True)
    if args.final:
        os.makedirs(os.path.dirname(os.path.abspath(args.final)), exist_ok=True)
        meta = {"jidx": [int(j) for j in (D["jidx"] if "jidx" in D else [16, 17, 18, 19, 20])], "radius": float(D["radius"]),
                "k": int(D["k"]), "vote": bool(args.vote), "no_cam": bool(args.no_cam), "jitter": args.jitter, "sub": args.sub,
                "epochs": args.epochs, "data": os.path.basename(args.data), "people": sorted(str(p) for p in set(person)),
                "val_best_mm": float(best), "val_unrefined_mm": float(base_va), "refines": not nothing}
        torch.save({"state": {k: v.cpu() for k, v in state.items()}, "meta": meta}, args.final)
        print(f"saved {args.final}: trained on {meta['people']}, validation error {base_va:.2f} -> {best:.2f} mm", flush=True)
        break
    off = np.zeros((len(te), 3)) if nothing else predict(net, te)
    t = T[te]
    base, full, half = (np.linalg.norm(t - a * off, axis=1) for a in (0, 1, 0.5))
    r = {"tips": int(len(te)), "base": float(base.mean()), "refined": float(full.mean()), "half": float(half.mean()),
         "base_median": float(np.median(base)), "refined_median": float(np.median(full)),
         "better_share": float((full < base).mean()), "val_best": float(best), "val_unrefined": float(base_va),
         "per_tip": ({n: {"base": float(base[tip[te] == k].mean()), "refined": float(full[tip[te] == k].mean())}
                      for k, n in enumerate(NAMES)} if NAMES else
                     {n: {"base": float(base[np.isin(D["jidx"][tip[te]], j)].mean()),
                          "refined": float(full[np.isin(D["jidx"][tip[te]], j)].mean())} for n, j in TYPE21.items()})}
    res[test] = r
    print(f"{test}: tip error {r['base']:.2f} -> {r['refined']:.2f} mm (half strength {r['half']:.2f}; median "
          f"{r['base_median']:.2f} -> {r['refined_median']:.2f}); better on {r['better_share']:.0%} of tips; "
          + ", ".join(f"{n} {v['base']:.1f}->{v['refined']:.1f}" for n, v in r["per_tip"].items()), flush=True)
    Rm = D["frame_R"][te]
    preds["row"].append(D["row"][te]); preds["tip"].append(tip[te]); preds["person"].append(person[te])
    preds["offset_camA"].append(np.einsum("nji,nj->ni", Rm, off))   # hand frame -> cam_A frame
    preds["target_camA"].append(np.einsum("nji,nj->ni", Rm, t))
    if AP is not None:
        ia = np.where(AP["D"]["person"] == test)[0]
        oa = np.zeros((len(ia), 3)) if nothing else predict(net, ia, AP)
        Ra = AP["D"]["frame_R"][ia]
        applied["row"].append(AP["D"]["row"][ia]); applied["tip"].append(AP["D"]["tip"][ia])
        applied["person"].append(AP["D"]["person"][ia]); applied["offset_camA"].append(np.einsum("nji,nj->ni", Ra, oa))
        ta = AP["T"][ia]
        print(f"  {test}: applied to {len(ia)} tips of every frame: tip error {np.linalg.norm(ta, axis=1).mean():.2f} -> "
              f"{np.linalg.norm(ta - oa, axis=1).mean():.2f} mm", flush=True)
if args.final:
    raise SystemExit(0)
json.dump(res, open(os.path.join(args.out, "tip_refiner.json"), "w"), indent=1)
np.savez(os.path.join(args.out, "tip_pred.npz"), **{k: np.concatenate(v) for k, v in preds.items()})
if AP is not None:
    np.savez(os.path.join(args.out, "apply_pred.npz"), **{k: np.concatenate(v) for k, v in applied.items()},
             jidx=AP["D"]["jidx"] if "jidx" in AP["D"] else np.array([16, 17, 18, 19, 20]))
print(f"mean over people: tip error {np.mean([v['base'] for v in res.values()]):.2f} -> "
      f"{np.mean([v['refined'] for v in res.values()]):.2f} mm (half strength {np.mean([v['half'] for v in res.values()]):.2f})")

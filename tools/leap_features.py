"""The Ultraleap correction's pieces, shared by tools/leap_correct.py (evaluation) and tools/apply_correction.py (use).

  leap21(session_dir, meta, side)  frame_id -> Ultraleap's 21 joints in cam_A's frame (MANO order), source, row
  features(P, left, src, conf, pw) the correction's inputs, and the hand frame its output lives in
  train_mlp(...)                   the correction network; Correction.save / Correction.load / Correction.apply

Coordinates: cam_A's rectified-left (unit) frame, mm, the frame of the MANO labels. A correction is a per-joint offset
in the hand's own frame (from Ultraleap's wrist and knuckles), so it moves and turns with the hand.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from depth import hand_joints, leap_to_unit, tracking_rows  # noqa: E402
from fit_mano import MANO_TO_LEAP  # noqa: E402
from stereo import Unit, rig_path  # noqa: E402


def leap_baseline(meta, cam):
    cal = meta["calibration"][cam]
    return cal["right"]["extrinsic"][0][3] - cal["left"]["extrinsic"][0][3]


def leap21(s_dir, meta, side):
    """frame_id (cam_A) -> (Ultraleap's 21 joints in cam_A's frame, MANO order; source 0 cam_A / 1 cam_B; row), or None.
    cam_A's own tracking, else cam_B's moved over with the rig (as tools/evaluate.py and segment.Segmenter do); the
    first hand only, and only when Ultraleap calls it `side` (the other side is a mirrored, wrong pose)."""
    units = {c: Unit(meta["cameras"][c]) for c in ("cam_A", "cam_B")}
    base = {c: leap_baseline(meta, c) for c in ("cam_A", "cam_B")}
    rig = json.load(open(rig_path(s_dir)))["cameras"]
    Ra, ta = np.array(rig["cam_A"]["R"]), np.array(rig["cam_A"]["t_mm"])
    Rb, tb = np.array(rig["cam_B"]["R"]), np.array(rig["cam_B"]["t_mm"])
    R, t = Ra.T @ Rb, Ra.T @ (tb - ta)  # cam_B frame -> cam_A frame
    a2b = {g["frames"]["cam_A"]: g["frames"]["cam_B"] for g in json.load(open(f"{s_dir}/groups.json"))["groups"]}
    tr = {c: tracking_rows(f"{s_dir}/{c}") for c in ("cam_A", "cam_B")}

    def get(fa):
        for src, c, f in ((0, "cam_A", fa), (1, "cam_B", a2b.get(fa))):
            rows = tr[c].get(f) if f is not None else None
            if not rows:
                continue
            r = rows[0]
            if r["type"] != side:
                return None
            J, _, wrist = hand_joints(r)
            P = leap_to_unit(np.vstack([J, wrist]), units[c], base[c])
            if c == "cam_B":
                P = P @ R.T + t
            return P[MANO_TO_LEAP], src, r
        return None
    get.frames = sorted(tr["cam_A"].keys() | set(a2b))  # every cam_A frame id with any tracking or a cam_B partner
    return get


def hand_frame(P, left):
    """(n, 3, 3) rows = axes (across the palm, wrist -> middle knuckle, palm normal), mirrored for left hands so a
    left and a right hand in the same pose get the same local coordinates."""
    y = P[:, 4] - P[:, 0]
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    n = np.cross(P[:, 1] - P[:, 0], P[:, 7] - P[:, 0])
    n[left] *= -1
    n -= (n * y).sum(1, keepdims=True) * y
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    x = np.cross(y, n)
    return np.stack([x, y, n], 1)


def features(P, left, src, conf, pw):
    """Inputs (n, 76) from Ultraleap's joints P (n, 21, 3) cam_A frame, side (bool, left), source (0 cam_A / 1 cam_B),
    confidence and palm width; and the hand frame F (n, 3, 3) the correction is expressed in."""
    n = len(P)
    left = np.asarray(left, bool)
    F = hand_frame(P, left)
    loc = np.einsum("nij,nkj->nki", F, P - P[:, :1])  # joints in the hand frame (mm)
    return np.concatenate([loc[:, 1:].reshape(n, -1) / 50, P[:, 0] / 300, F.reshape(n, -1),
                           left[:, None].astype(float), np.asarray(src, float)[:, None],
                           np.nan_to_num(np.asarray(conf, float))[:, None],
                           np.nan_to_num(np.asarray(pw, float))[:, None] / 80], 1), F


def to_local(F, Y, P):
    """Label Y minus Ultraleap P, in the hand frame F: the correction's target."""
    return np.einsum("nij,nkj->nki", F, Y - P)


def to_cam(P, F, d_local):
    """Ultraleap's joints P plus a correction given in the hand frame: corrected joints, cam_A frame."""
    return P + np.einsum("nji,nkj->nki", F, d_local)


class Correction:
    """The trained network with its input scaling. apply(P, F, X) -> corrected joints (n, 21, 3) mm, cam_A frame."""

    def __init__(self, net, mx, sx, meta=None):
        self.net, self.mx, self.sx, self.meta = net, mx, sx, meta or {}

    def local(self, X):
        import torch
        with torch.no_grad():
            return self.net(torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)).numpy().reshape(-1, 21, 3)

    def apply(self, P, F, X):
        return to_cam(P, F, self.local(X))

    def save(self, path):
        import torch
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        meta = json.loads(json.dumps(self.meta, default=str))  # plain types only: torch.load(weights_only) accepts them
        torch.save({"model": self.net.state_dict(), "n_in": int(len(self.mx)),
                    "feat_mean": torch.tensor(self.mx), "feat_std": torch.tensor(self.sx), "meta": meta}, path)

    @staticmethod
    def load(path):
        import torch
        c = torch.load(path, map_location="cpu")
        net = make_mlp(c["n_in"])
        net.load_state_dict(c["model"])
        net.eval()
        return Correction(net, c["feat_mean"].numpy(), c["feat_std"].numpy(), c["meta"])


def make_mlp(n_in):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.GELU(),
                         nn.Dropout(0.1), nn.Linear(256, 63))


def train_mlp(Xtr, Ttr, Xva, Tva, epochs, meta=None):
    """Train on (Xtr, Ttr) (targets (n, 63), hand frame, mm); keep the epoch best on (Xva, Tva). -> (Correction, best)."""
    import torch
    torch.manual_seed(0)
    mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: torch.tensor((X - mx) / sx, dtype=torch.float32)  # noqa: E731
    xt, tt, xv, tv = f(Xtr), torch.tensor(Ttr, dtype=torch.float32), f(Xva), torch.tensor(Tva, dtype=torch.float32)
    net = make_mlp(xt.shape[1])
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    spe = int(np.ceil(len(xt) / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * spe)
    loss_of = lambda o, t: (o.view(-1, 21, 3) - t.view(-1, 21, 3)).norm(dim=-1).mean()  # noqa: E731
    best, state = 1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for b in range(spe):
            i = perm[b * 256:(b + 1) * 256]
            loss = loss_of(net(xt[i]), tt[i])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            v = loss_of(net(xv), tv).item()
        if v < best:
            best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    return Correction(net, mx, sx, meta), best

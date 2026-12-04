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
# depth / fit_mano / stereo (cv2, smplx) are imported inside leap21 only: the features and the network need just
# numpy and torch, so the models also train where smplx is not installed (Ada)


def leap_baseline(meta, cam):
    cal = meta["calibration"][cam]
    return cal["right"]["extrinsic"][0][3] - cal["left"]["extrinsic"][0][3]


def leap21(s_dir, meta, side, b_fallback=False, wrong_ok=False):
    """frame_id (cam_A) -> (Ultraleap's 21 joints in cam_A's frame, MANO order; source 0 cam_A / 1 cam_B; row), or None.
    cam_A's own tracking, else cam_B's moved over with the rig (as tools/evaluate.py and segment.Segmenter do); the
    first hand only, and only when Ultraleap calls it `side` (the other side is a mirrored, wrong pose).
    b_fallback: when cam_A calls the hand the other side, try cam_B (as live mode does; 3.7 % of dataset v3's labelled
    frames; off by default so the dataset v3 training pairs stay as evaluated).
    wrong_ok: as a last resort return a hand Ultraleap calls the other side (a mirrored pose); the returned row then
    has row["wrong_side"] = True."""
    from depth import hand_joints, leap_to_unit, tracking_rows
    from fit_mano import MANO_TO_LEAP
    from stereo import Unit, rig_path
    units = {c: Unit(meta["cameras"][c]) for c in ("cam_A", "cam_B")}
    base = {c: leap_baseline(meta, c) for c in ("cam_A", "cam_B")}
    rig = json.load(open(rig_path(s_dir)))["cameras"]
    Ra, ta = np.array(rig["cam_A"]["R"]), np.array(rig["cam_A"]["t_mm"])
    Rb, tb = np.array(rig["cam_B"]["R"]), np.array(rig["cam_B"]["t_mm"])
    R, t = Ra.T @ Rb, Ra.T @ (tb - ta)  # cam_B frame -> cam_A frame
    a2b = {g["frames"]["cam_A"]: g["frames"]["cam_B"] for g in json.load(open(f"{s_dir}/groups.json"))["groups"]}
    tr = {c: tracking_rows(f"{s_dir}/{c}") for c in ("cam_A", "cam_B")}

    def joints(src, c, r):
        J, _, wrist = hand_joints(r)
        P = leap_to_unit(np.vstack([J, wrist]), units[c], base[c])
        if c == "cam_B":
            P = P @ R.T + t
        return P[MANO_TO_LEAP], src, r

    def get(fa):
        wrong = None  # first hand named the other side: returned only with wrong_ok, when no camera names it right
        for src, c, f in ((0, "cam_A", fa), (1, "cam_B", a2b.get(fa))):
            rows = tr[c].get(f) if f is not None else None
            if not rows:
                continue
            r = rows[0]
            if r["type"] != side:
                if wrong is None:
                    wrong = (src, c, dict(r, wrong_side=True))
                if b_fallback and src == 0:
                    continue
                break
            return joints(src, c, r)
        return joints(*wrong) if (wrong_ok and wrong) else None
    def other(fa):
        """cam_B's own view of the hand (cam_A frame) when cam_A tracks it too, or None: a second opinion."""
        f = a2b.get(fa)
        rows_a, rows_b = tr["cam_A"].get(fa), (tr["cam_B"].get(f) if f is not None else None)
        if not rows_a or not rows_b or rows_a[0]["type"] != side or rows_b[0]["type"] != side:
            return None
        J, _, wrist = hand_joints(rows_b[0])
        P = leap_to_unit(np.vstack([J, wrist]), units["cam_B"], base["cam_B"]) @ R.T + t
        return P[MANO_TO_LEAP], rows_b[0]

    get.frames = sorted(tr["cam_A"].keys() | set(a2b))  # every cam_A frame id with any tracking or a cam_B partner
    get.other = other
    return get


# the 20 bones of the 21-joint MANO order: wrist -> knuckle -> middle -> end joint -> tip, per finger
BONES = [(0, 1), (1, 2), (2, 3), (3, 17), (0, 4), (4, 5), (5, 6), (6, 18), (0, 7), (7, 8), (8, 9), (9, 20),
         (0, 10), (10, 11), (11, 12), (12, 19), (0, 13), (13, 14), (14, 15), (15, 16)]


def bone_lengths(P):
    """(..., 21, 3) joints -> (..., 20) bone lengths (mm)."""
    a, b = [i for i, _ in BONES], [j for _, j in BONES]
    return np.linalg.norm(P[..., b, :] - P[..., a, :], axis=-1)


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


def features(P, left, src, conf, pw, P2=None, conf2=None, PW=None, scale=False, pose_only=False):
    """Inputs from Ultraleap's joints P (n, 21, 3) cam_A frame, side (bool, left), source (0 cam_A / 1 cam_B),
    confidence and palm width; and the hand frame F (n, 3, 3) the correction is expressed in. 76 inputs, plus optionally:
      P2 (n, 21, 3), conf2: cam_B's own view when both cameras track the hand (NaN where not): its joints relative to
         P's, in P's hand frame, + present flag + its confidence (65)
      PW (n, K, 21, 3): Ultraleap's joints at K neighbouring frames (NaN where not tracked): each relative to P's, in
         P's hand frame, + present flag (64 each)
    scale: hand-size normalisation; F is divided by the hand's size (wrist to middle knuckle / 90 mm), so the inputs
      and the correction are in units of the hand's size (to_local / to_cam handle the scale).
    pose_only: leave out the hand's position, orientation and palm width (what could identify a person's sitting)."""
    n = len(P)
    left = np.asarray(left, bool)
    F = hand_frame(P, left)
    if scale:
        F = F / (np.linalg.norm(P[:, 4] - P[:, 0], axis=1) / 90)[:, None, None]
    rel = lambda Q: np.einsum("nij,nkj->nki", F, Q - P[:, :1])  # noqa: E731  (n, 21, 3) in P's hand frame, mm
    loc = rel(P)
    parts = [loc[:, 1:].reshape(n, -1) / 50]
    if not pose_only:
        parts += [P[:, 0] / 300, F.reshape(n, -1)]
    parts += [left[:, None].astype(float), np.asarray(src, float)[:, None],
              np.nan_to_num(np.asarray(conf, float))[:, None]]
    if not pose_only:
        parts += [np.nan_to_num(np.asarray(pw, float))[:, None] / 80]
    for Q, extra in ([(P2, [np.nan_to_num(np.asarray(conf2, float))[:, None]])] if P2 is not None else []) + \
            ([(PW[:, k], []) for k in range(PW.shape[1])] if PW is not None else []):
        ok = np.isfinite(Q).all((1, 2))
        d = np.where(ok[:, None, None], rel(np.nan_to_num(Q)) - loc, 0.0)
        parts += [np.clip(d.reshape(n, -1) / 20, -5, 5), ok[:, None].astype(float)] + extra
    return np.concatenate(parts, 1), F


def to_local(F, Y, P):
    """Label Y minus Ultraleap P, in the hand frame F: the correction's target."""
    return np.einsum("nij,nkj->nki", F, Y - P)


def to_cam(P, F, d_local):
    """Ultraleap's joints P plus a correction given in the hand frame: corrected joints, cam_A frame. F may be scaled
    (rows of length 1/s): its inverse is then F^T / |row|^2."""
    return P + np.einsum("nji,nkj->nki", F, d_local) / (F[:, :1] ** 2).sum(-1)[:, :, None]


class Correction:
    """The trained network(s) with their input scaling; several = an ensemble, averaged.
    apply(P, F, X) -> corrected joints (n, 21, 3) mm, cam_A frame. meta["features"] holds the features() options."""

    def __init__(self, nets, mx, sx, meta=None, width=256):
        self.nets = nets if isinstance(nets, list) else [nets]
        self.mx, self.sx, self.meta, self.width = mx, sx, meta or {}, width

    @staticmethod
    def ensemble(corrs, meta=None):
        """One Correction averaging several trained on the same inputs (same scaling)."""
        return Correction([n for c in corrs for n in c.nets], corrs[0].mx, corrs[0].sx, meta, corrs[0].width)

    def local(self, X):
        import torch
        x = torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)
        with torch.no_grad():
            return np.mean([n(x).numpy() for n in self.nets], 0).reshape(-1, 21, 3)

    def apply(self, P, F, X):
        return to_cam(P, F, self.local(X))

    def save(self, path):
        import torch
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        meta = json.loads(json.dumps(self.meta, default=str))  # plain types only: torch.load(weights_only) accepts them
        torch.save({"models": [n.state_dict() for n in self.nets], "n_in": int(len(self.mx)), "width": self.width,
                    "feat_mean": torch.tensor(self.mx), "feat_std": torch.tensor(self.sx), "meta": meta}, path)

    @staticmethod
    def load(path):
        import torch
        c = torch.load(path, map_location="cpu")
        nets = []
        for sd in c.get("models") or [c["model"]]:  # "model": a single network (files saved before ensembles)
            net = make_mlp(c["n_in"], c.get("width", 256))
            net.load_state_dict(sd)
            net.eval()
            nets.append(net)
        return Correction(nets, c["feat_mean"].numpy(), c["feat_std"].numpy(), c["meta"], c.get("width", 256))


def make_mlp(n_in, width=256, dropout=0.1):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(width, 63))


def train_mlp(Xtr, Ttr, Xva, Tva, epochs, meta=None, seed=0, width=256, dropout=0.1, wd=1e-3, huber=0, bone_w=0.0,
              Ltr=None, angle_w=0.0, palm_w=0.0):
    """Train on (Xtr, Ttr) (targets (n, 63), hand frame, mm); keep the epoch best on (Xva, Tva). -> (Correction, best).
    bone_w > 0: add bone_w x the mean bone-length error of the corrected hand (Ltr: Ultraleap's joints in the hand frame,
    (n, 63), so corrected joints = Ltr + output): an anatomical prior, the same for every person.
    angle_w > 0: add angle_w x how far (degrees) the 15 finger-joint bend angles of the corrected hand fall outside the
    range the training labels span (0.5 to 99.5 percentile); palm_w > 0: add palm_w x the mean error of the 15 distances
    between the wrist and the five knuckles, which a hand keeps whatever it does (Spurr et al., ECCV 2020)."""
    import torch
    torch.manual_seed(seed)
    mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: torch.tensor((X - mx) / sx, dtype=torch.float32)  # noqa: E731
    xt, tt, xv, tv = f(Xtr), torch.tensor(Ttr, dtype=torch.float32), f(Xva), torch.tensor(Tva, dtype=torch.float32)
    net = make_mlp(xt.shape[1], width, dropout)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=wd)
    spe = int(np.ceil(len(xt) / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * spe)
    loss_of = lambda o, t: (o.view(-1, 21, 3) - t.view(-1, 21, 3)).norm(dim=-1).mean()  # noqa: E731
    def train_loss(o, t):  # mean joint distance, or Huber on it (quadratic below `huber` mm: bad labels pull less)
        d = (o.view(-1, 21, 3) - t.view(-1, 21, 3)).norm(dim=-1)
        return (torch.where(d < huber, 0.5 * d ** 2 / huber, d - huber / 2) if huber else d).mean()
    ia = torch.tensor([i for i, _ in BONES])
    ib = torch.tensor([j for _, j in BONES])
    lt = torch.tensor(Ltr, dtype=torch.float32).view(-1, 21, 3) if (bone_w or angle_w or palm_w) and Ltr is not None else None

    def bone_loss(o, t, li):  # |bone length of the corrected hand - bone length of the label|, mm
        q, y = li + o.view(-1, 21, 3), li + t.view(-1, 21, 3)
        return ((q[:, ib] - q[:, ia]).norm(dim=-1) - (y[:, ib] - y[:, ia]).norm(dim=-1)).abs().mean()

    pj = [0, 1, 4, 7, 10, 13]
    pa = torch.tensor([pj[i] for i in range(6) for j in range(i + 1, 6)])
    pb = torch.tensor([pj[j] for i in range(6) for j in range(i + 1, 6)])

    def bend(q):  # (n, 21, 3) -> (n, 15) degrees between consecutive bones of each finger
        v = q[:, ib] - q[:, ia]
        v = (v / (v.norm(dim=-1, keepdim=True) + 1e-6)).view(-1, 5, 4, 3)
        return torch.rad2deg(torch.acos(((v[:, :, :-1] * v[:, :, 1:]).sum(-1)).clamp(-0.999, 0.999))).reshape(-1, 15)

    if angle_w and lt is not None:
        ba = bend(lt + tt.view(-1, 21, 3))
        lo, hi = torch.quantile(ba, 0.005, dim=0), torch.quantile(ba, 0.995, dim=0)

    def angle_loss(o, li):
        a = bend(li + o.view(-1, 21, 3))
        return (torch.relu(lo - a) + torch.relu(a - hi)).mean()

    def palm_loss(o, t, li):
        q, y = li + o.view(-1, 21, 3), li + t.view(-1, 21, 3)
        return ((q[:, pa] - q[:, pb]).norm(dim=-1) - (y[:, pa] - y[:, pb]).norm(dim=-1)).abs().mean()

    best, state = 1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for b in range(spe):
            i = perm[b * 256:(b + 1) * 256]
            o = net(xt[i])
            loss = train_loss(o, tt[i])
            if lt is not None:
                if bone_w:
                    loss = loss + bone_w * bone_loss(o, tt[i], lt[i])
                if angle_w:
                    loss = loss + angle_w * angle_loss(o, lt[i])
                if palm_w:
                    loss = loss + palm_w * palm_loss(o, tt[i], lt[i])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            v = loss_of(net(xv), tv).item()
        if v < best:
            best, state = v, {k: x.clone() for k, x in net.state_dict().items()}
    net.load_state_dict(state)
    net.eval()
    return Correction(net, mx, sx, meta, width), best

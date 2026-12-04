"""The local point-cloud refiner (tools/tip_cloud_refiner.py trains it): network and run-time use.

  ref = TipRefiner("models/tip_refiner_v3.pt")
  offsets = ref.offsets(C, P, left, points, cams)   # (21, 3) mm, cam_A frame; zero on joints it does not refine

C: the corrected joints (21, 3, cam_A frame, MANO order) to refine; P: Ultraleap's joints (the hand frame is built from
them, as in training); points / cams: the frame's fused cloud (cam_A frame, mm) and each point's camera.
"""
import numpy as np
import torch
import torch.nn as nn

from leap_features import hand_frame

TIP_IDX = [16, 17, 18, 19, 20]
TIP_PARENT = [15, 3, 6, 12, 9]
ALL_PARENT = [4, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14, 15, 3, 6, 12, 9]


class Net(nn.Module):
    """PointNet over the points near one joint (+ which joint, hand side, last-bone direction, point count) -> 3D offset
    (/10 mm). vote: every point predicts its own offset and a weight; the answer is the weighted average of the votes
    (Point-to-Point regression); else one pooled vector -> offset (last layer starts at zero = no change)."""

    def __init__(self, nf, nex, vote=False, p=0.3):
        super().__init__()
        self.vote = vote
        self.mlp = nn.Sequential(nn.Conv1d(nf, 64, 1), nn.BatchNorm1d(64), nn.ReLU(), nn.Conv1d(64, 128, 1),
                                 nn.BatchNorm1d(128), nn.ReLU(), nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(512 + nex, 256), nn.ReLU(), nn.Dropout(p), nn.Linear(256, 128), nn.ReLU(),
                                  nn.Linear(128, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        if vote:
            self.point = nn.Sequential(nn.Conv1d(256 + 512 + nex, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
                                       nn.Dropout(p), nn.Conv1d(256, 128, 1), nn.ReLU(), nn.Conv1d(128, 4, 1))

    def forward(self, x, e):  # x (b, nf, K): positions /30 (+ camera id)
        f = self.mlp(x)
        g = torch.cat([f.max(2).values, f.mean(2), e], 1)
        if not self.vote:
            return self.head(g)
        o = self.point(torch.cat([f, g[:, :, None].expand(-1, -1, f.shape[2])], 1))
        w = torch.softmax(o[:, 3], 1)
        return ((x[:, :3] * 3 + o[:, :3]) * w[:, None]).sum(2)


class TipRefiner:
    def __init__(self, path, k=None, seed=0):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.meta = ck["meta"]
        self.jidx = list(self.meta["jidx"])
        self.parent = TIP_PARENT if self.jidx == TIP_IDX else ALL_PARENT
        self.nid, self.no_cam = len(self.jidx), self.meta["no_cam"]
        self.radius, self.k = self.meta["radius"], k or self.meta["k"]
        self.net = Net(3 if self.no_cam else 4, self.nid + 5, self.meta["vote"])
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.rng = np.random.default_rng(seed)

    def offsets(self, C, P, left, points, cams):
        R = hand_frame(np.asarray(P, np.float64)[None].copy(), np.array([left]))[0]
        xs, es, ids = [], [], []
        for n, (j, par) in enumerate(zip(self.jidx, self.parent)):
            d = np.linalg.norm(points - C[j], axis=1)
            m = np.nonzero(d < self.radius)[0]
            if len(m) < 8:
                continue
            sel = m[self.rng.choice(len(m), self.k, replace=len(m) < self.k)]
            loc = (points[sel] - C[j]) @ R.T
            bone = C[j] - C[par]
            dirn = (bone / (np.linalg.norm(bone) + 1e-6)) @ R.T
            feat = loc / 30 if self.no_cam else np.concatenate([loc / 30, cams[sel][:, None]], 1)
            xs.append(feat.T)
            es.append(np.concatenate([np.eye(self.nid)[n], [float(left)], dirn, [min(len(m), 4000) / 1000]]))
            ids.append(j)
        out = np.zeros((21, 3))
        if not xs or not self.meta.get("refines", True):  # a model that never beat "no change" in training refines nothing
            return out
        with torch.no_grad():
            o = self.net(torch.as_tensor(np.array(xs), dtype=torch.float32),
                         torch.as_tensor(np.array(es), dtype=torch.float32)).numpy() * 10
        out[ids] = o @ R  # hand frame -> cam_A
        return out

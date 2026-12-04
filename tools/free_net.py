"""The Ultraleap-free hand model (trained by tools/free_model.py): network and run-time use.

  fm = FreeModel("models/free_v3.pt")
  J = fm.predict(points, cams, left, hint=None, hint_kind=2)   # (21, 3) mm, cam_A frame, MANO order

points / cams: the frame's fused hand cloud (fused/hands.npz, cam_A frame, mm) and each point's camera. hint: Ultraleap's
21 joints (cam_A frame) or None; hint_kind 0 = named the recording's side, 1 = named the other side (a mirrored, wrong
pose), 2 = none.
"""
import numpy as np
import torch
import torch.nn as nn

S = 100.0  # mm per network unit


class Net(nn.Module):
    def __init__(self, p=0.3):
        super().__init__()
        self.pn = nn.Sequential(nn.Conv1d(4, 64, 1), nn.BatchNorm1d(64), nn.ReLU(), nn.Conv1d(64, 128, 1),
                                nn.BatchNorm1d(128), nn.ReLU(), nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
                                nn.Conv1d(256, 512, 1), nn.BatchNorm1d(512), nn.ReLU())
        self.hint = nn.Sequential(nn.Linear(63 + 3 + 1, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(1024 + 256, 512), nn.ReLU(), nn.Dropout(p), nn.Linear(512, 256), nn.ReLU(),
                                  nn.Linear(256, 63))

    def forward(self, x, h, kind, left):
        f = self.pn(x)
        g = torch.cat([f.max(2).values, f.mean(2)], 1)
        k = torch.nn.functional.one_hot(kind, 3).float()
        e = self.hint(torch.cat([torch.nan_to_num(h).flatten(1) * (kind[:, None] < 2), k, left[:, None]], 1))
        return self.head(torch.cat([g, e], 1)).view(-1, 21, 3)


class FreeModel:
    def __init__(self, path, crop=140.0, seed=0):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.meta = ck["meta"]
        self.net = Net()
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.crop, self.points = crop, int(self.meta.get("points", 512))
        self.rng = np.random.default_rng(seed)

    def predict(self, points, cams, left, hint=None, hint_kind=2):
        points = np.asarray(points, np.float64)
        ctr = np.median(points, 0)
        m = np.linalg.norm(points - ctr, axis=1) < self.crop
        q, c = points[m] - ctr, np.asarray(cams)[m]
        k = self.rng.choice(len(q), self.points, replace=len(q) < self.points)
        x = np.concatenate([q[k] / S, c[k, None].astype(np.float64)], 1).T[None]
        h = np.zeros((1, 21, 3)) if hint is None or hint_kind == 2 else (np.asarray(hint)[None] - ctr) / S
        T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt)  # noqa: E731
        with torch.no_grad():
            out = self.net(T(x), T(h), T([hint_kind if hint is not None else 2], torch.long), T([float(left)]))
        return out[0].numpy() * S + ctr

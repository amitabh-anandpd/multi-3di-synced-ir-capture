"""The point-cloud correction network, shared by tools/cloud_correct.py (training) and tools/apply_correction.py --cloud.

CloudNet: a PointNet (per-point MLP, max + mean pooling) over the hand's fused cloud in Ultraleap's hand frame, plus
Ultraleap's features (tools/leap_features.features) -> a per-joint correction in that hand frame (mm).
CloudCorrection: a saved ensemble (cloud_correct.py --save-model) with the cropping of tools/cloud_prep.py, so a
recording's fused/hands.npz can be corrected exactly as the training frames were prepared.
"""
import numpy as np
import torch
import torch.nn as nn


class CloudNet(nn.Module):
    def __init__(self, n_feat, leap=True, small=False):
        super().__init__()
        self.leap = leap
        c1, c2, c3, hw = (32, 64, 128, 256) if small else (64, 128, 256, 512)
        self.point = nn.Sequential(nn.Conv1d(4, c1, 1), nn.GELU(), nn.Conv1d(c1, c2, 1), nn.GELU(),
                                   nn.Conv1d(c2, c3, 1))
        w = 2 * c3
        if leap:
            self.feat = nn.Sequential(nn.Linear(n_feat, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
            w += 256
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(w, hw), nn.GELU(), nn.Linear(hw, 63))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, p, f):  # p (n, 4, k): xyz in the hand frame /100 + camera; f (n, n_feat) scaled features
        g = self.point(p)
        h = torch.cat([g.max(2).values, g.mean(2)], 1)
        if self.leap:
            h = torch.cat([h, self.feat(f)], 1)
        return self.head(h).view(-1, 21, 3) * 10  # mm, hand frame


class CloudCorrection:
    """A saved cloud ensemble. crop() prepares one frame's cloud as cloud_prep.py does; local() -> corrections."""

    def __init__(self, path):
        c = torch.load(path, map_location="cpu")
        self.mean, self.std = c["feat_mean"].numpy(), c["feat_std"].numpy()
        self.points, self.k, self.crop_mm = c["points"], c["k"], c["crop"]
        self.meta = c.get("meta", {})
        self.nets = []
        for sd in c["models"]:
            net = CloudNet(len(self.mean), c.get("leap_features", True), c.get("small", False))
            net.load_state_dict({k: v.float() for k, v in sd.items()})
            net.eval()
            self.nets.append(net)
        self.rng = np.random.default_rng(0)

    def crop(self, cloud, cam, P):
        """One frame: the cloud's points (m, 3) in cam_A's frame and their camera (m,), Ultraleap's joints P (21, 3)
        -> (K points relative to Ultraleap's wrist, their camera), or None when no point is within the crop."""
        m = np.linalg.norm(cloud - P.mean(0), axis=1) < self.crop_mm
        if not m.any():
            return None
        k = self.rng.choice(m.sum(), self.k, replace=m.sum() < self.k)
        return cloud[m][k] - P[0], cam[m][k]

    @torch.no_grad()
    def local(self, X, F, pts_rel, cam):
        """X (n, 76) features, F (n, 3, 3) hand frames, pts_rel (n, K, 3), cam (n, K) -> corrections (n, 21, 3) mm."""
        step = max(1, self.k // self.points)  # the evaluation subset cloud_correct.py uses: every other stored point
        p = np.einsum("nij,nkj->nki", F, pts_rel) / 100
        p = np.concatenate([p[:, ::step][:, :self.points], cam[:, ::step][:, :self.points, None]], 2)
        p = torch.from_numpy(p.astype(np.float32)).permute(0, 2, 1)
        f = torch.from_numpy(((X - self.mean) / self.std).astype(np.float32))
        return np.mean([net(p, f).numpy() for net in self.nets], 0)

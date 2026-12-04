"""Is a person's hand shape measurable from Ultraleap's bone lengths?  (docs/prompt.md, step 1)

  python tools/shape_diag.py training_results/compare/pred_blend_bone1.npz

Per frame: the 20 bone lengths of Ultraleap's joints and of the label (the MANO fit). Reports (1) the spread of the
per-session median bone length within a person vs between people, (2) whether Ultraleap's lengths track the label's
(MANO) lengths across sessions, (3) whether a session's remaining error relates to its bone lengths.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("tools", 1)[0] + "tools")
from leap_features import BONES  # noqa: E402

Z = dict(np.load(sys.argv[1], allow_pickle=True))
L, Y, S, P, M = Z["ultraleap"], Z["label"], Z["sess"], Z["person"], Z["mlp"]
ok = np.isfinite(L).all((1, 2)) & np.isfinite(Y).all((1, 2))
a, b = np.array(BONES).T
bl = lambda J: np.linalg.norm(J[:, a] - J[:, b], axis=2)
BL, BY = bl(L[ok]), bl(Y[ok])
S, P = S[ok], P[ok]
err = np.linalg.norm(M[ok] - Y[ok], axis=2).mean(1)
sess = sorted(set(S))
ps = np.array([P[S == s][0] for s in sess])
med = lambda B: np.array([np.median(B[S == s], 0) for s in sess])
mL, mY = med(BL), med(BY)
eS = np.array([np.median(err[S == s]) for s in sess])
people = sorted(set(ps))
print(f"{len(sess)} sessions, people {people}\n")
for name, m in (("Ultraleap", mL), ("label (MANO fit)", mY)):
    within = np.mean([m[ps == p].std(0).mean() for p in people])
    pm = np.array([m[ps == p].mean(0) for p in people])
    between = pm.std(0).mean()
    print(f"{name:<18} mean bone {m.mean():5.1f} mm | spread within a person (session to session) {within:.2f} mm | "
          f"between the people's means {between:.2f} mm | ratio {between / within:.1f}")
print("\nper-person mean total of 20 bones (mm):  " + "  ".join(
    f"{p}: Ultraleap {mL[ps == p].sum(1).mean():.0f}, label {mY[ps == p].sum(1).mean():.0f}" for p in people))
within_frame = np.median([BL[S == s].std(0).mean() for s in sess])
print(f"frame-to-frame spread of Ultraleap's bone length within a session: {within_frame:.2f} mm")
r = [np.corrcoef(mL[:, k], mY[:, k])[0, 1] for k in range(20)]
print(f"across sessions, Ultraleap vs label bone length, correlation: mean {np.nanmean(r):.2f} (min {np.nanmin(r):.2f}, max {np.nanmax(r):.2f})")
tot_L, tot_Y = mL.sum(1), mY.sum(1)
print(f"total hand size, Ultraleap vs label across sessions: r = {np.corrcoef(tot_L, tot_Y)[0, 1]:.2f}; "
      f"label total explained by person alone: R2 = {1 - np.sum([(tot_Y[ps == p] - tot_Y[ps == p].mean()).var() * (ps == p).sum() for p in people]) / (tot_Y.var() * len(sess)):.2f}")
print(f"session error vs Ultraleap total size: r = {np.corrcoef(tot_L, eS)[0, 1]:.2f};  vs label total size: r = {np.corrcoef(tot_Y, eS)[0, 1]:.2f}")
rat = tot_L / tot_Y
print("Ultraleap size / label size per person: " + "  ".join(f"{p} {rat[ps == p].mean():.3f}" for p in people))

"""Palm/back flips of the raw MANO fit (orientation step > 90 deg between fitted frames, mano/params.npz) split a
session into stretches; fit_mano.py --post smooths each on its own. Which stretch is the wrong solution? Per stretch:
its length and the fit's distance to Ultraleap's hand of the same frames (wrist-relative, so a pose difference, not
a placement one), against the session's best stretch. A wrong stretch should be far from Ultraleap and short.
Also, where clicks exist (tools/click_joints.py, either camera), the labels' error by stretch class is checked later.

  python tools/flip_stretches.py [--manifest dataset_v3.json]
Writes training_results/flip_stretches.json (per session: stretches with start, end, frames, leap_mm).
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from leap_features import leap21  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="dataset_v3.json")
ap.add_argument("--out", default="training_results/flip_stretches.json")
args = ap.parse_args()

OUT = {}
summary = []
for r in json.load(open(args.manifest))["list"]:
    s = r["session"]
    d = os.path.join(ROOT, "sessions", s)
    if not (os.path.exists(f"{d}/mano/params.npz") and os.path.exists(f"{d}/groups.json")):
        continue
    z = np.load(f"{d}/mano/params.npz")
    fr, J = z["frames"], z["joints"]
    rot = Rotation.from_rotvec(z["orient"])
    cut = np.nonzero(np.degrees((rot[:-1].inv() * rot[1:]).magnitude()) > 90)[0] + 1
    if not len(cut):
        continue
    get = leap21(d, json.load(open(f"{d}/session.json")), r["hand"], b_fallback=True)
    L = np.full_like(J, np.nan)
    for i, f in enumerate(fr):
        g = get(int(f))
        if g is not None:
            L[i] = g[0]
    e = np.linalg.norm((J - J[:, :1]) - (L - L[:, :1]), axis=2).mean(1)  # wrist-relative pose difference
    st = []
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(fr)]):
        v = e[a:b][np.isfinite(e[a:b])]
        st.append({"start": int(a), "end": int(b), "frames": int(b - a),
                   "leap_mm": round(float(np.median(v)), 1) if len(v) else None})
    good = [x["leap_mm"] for x in st if x["leap_mm"] is not None]
    ref = min(good) if good else None
    for x in st:
        x["vs_best_mm"] = round(x["leap_mm"] - ref, 1) if (ref is not None and x["leap_mm"] is not None) else None
    OUT[s] = {"person": r["person"], "hand": r["hand"], "pose": r["pose"], "flips": len(cut), "stretches": st}
    summary.append((s, r["person"], r["hand"], r["pose"], len(cut), st))

json.dump(OUT, open(args.out, "w"), indent=1)
print(f"{len(OUT)} sessions with flips; {sum(v['flips'] for v in OUT.values())} flips\n")
allst = [x for v in OUT.values() for x in v["stretches"] if x["vs_best_mm"] is not None]
for lo, hi in ((1, 5), (5, 20), (20, 100), (100, 10 ** 9)):
    m = [x for x in allst if lo <= x["frames"] < hi]
    if m:
        vb = np.array([x["vs_best_mm"] for x in m])
        print(f"stretches of {lo}-{hi} fitted frames: {len(m):>4}, fit vs Ultraleap minus the session's best stretch: "
              f"median {np.median(vb):+.1f} mm, > +10 mm in {np.mean(vb > 10):.0%}")
print("\nsessions with the most flips:")
for s, p, h, pose, n, st in sorted(summary, key=lambda x: -x[4])[:12]:
    print(f"  {s} {p} {h:<5} {pose:<26} {n:>3} flips; stretches (frames: mm vs Ultraleap): " +
          " ".join(f"{x['frames']}:{x['leap_mm']}" for x in st[:10]) + (" ..." if len(st) > 10 else ""))

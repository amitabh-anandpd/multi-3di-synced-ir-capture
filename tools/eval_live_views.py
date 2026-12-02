"""python tools/eval_live_views.py <scratch dir>: offline test of two live-mode ideas, with held-out models (models/leap_correct_v2_without_<person>.pt):
 1. fallback: frames where cam_A names the wrong side but cam_B the right one (training dropped them): correct cam_B's
 2. fusion: frames where both cameras name the right side: average the two corrected views
Run from the repo root."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "tools")
from depth import hand_joints, leap_to_unit, tracking_rows  # noqa: E402
from fit_mano import MANO_TO_LEAP  # noqa: E402
from leap_features import Correction, features, leap_baseline  # noqa: E402
from stereo import Unit, rig_path  # noqa: E402

SP = sys.argv[1]  # the leap_correct.py --cache folder's parent (sessions only on the Drive zips are read from there)
man = json.load(open("dataset_v2.json"))
models = {p: Correction.load(f"models/leap_correct_v2_without_{p}.pt") for p in ("P01", "P02", "P03")}
pose_of = {r["session"]: r["pose"].removeprefix("N9 ") for r in man["list"]}


def sdir(s):
    d = f"sessions/{s}"
    if os.path.exists(f"{d}/cam_A/tracking.csv"):
        return d
    return f"{SP}/leap_correct/{s}"


def corrected(model, P, left, src, conf, pw):
    X, F = features(P, left, src, conf, pw)
    return model.apply(P, F, X)


R = {"fallback": [], "both": []}
for r in man["list"]:
    s, side, person = r["session"], r["hand"], r["person"]
    d = sdir(s)
    meta = json.load(open(f"{d}/session.json"))
    z = np.load(f"{d}/mano/smoothed.npz")
    if "flip_dist" in z.files:
        keep = ~((z["flip_dist"] >= 0) & (z["flip_dist"] <= 1))
    else:
        keep = np.ones(len(z["frames"]), bool)
    rig = json.load(open(rig_path(d)))["cameras"]
    Ra, ta, Rb, tb = (np.array(rig[c][k]) for c in ("cam_A", "cam_B") for k in ("R", "t_mm"))
    Rm, tm = Ra.T @ Rb, Ra.T @ (tb - ta)
    units = {c: Unit(meta["cameras"][c]) for c in ("cam_A", "cam_B")}
    base = {c: leap_baseline(meta, c) for c in ("cam_A", "cam_B")}
    a2b = {g["frames"]["cam_A"]: g["frames"]["cam_B"] for g in json.load(open(f"{d}/groups.json"))["groups"]}
    tr = {c: tracking_rows(f"{d}/{c}") for c in ("cam_A", "cam_B")}

    def view(c, row):
        J, _, w = hand_joints(row)
        P = leap_to_unit(np.vstack([J, w]), units[c], base[c])
        return (P @ Rm.T + tm if c == "cam_B" else P)[MANO_TO_LEAP]

    for i, fa in enumerate(z["frames"].astype(int)):
        if not keep[i]:
            continue
        ra, fb = tr["cam_A"].get(fa), a2b.get(fa)
        rb = tr["cam_B"].get(fb) if fb is not None else None
        a = ra[0] if ra else None
        b = rb[0] if rb else None
        a_ok, b_ok = a is not None and a["type"] == side, b is not None and b["type"] == side
        if a is not None and not a_ok and b_ok:
            R["fallback"].append((person, pose_of[s], z["joints"][i], view("cam_B", b), float(b["confidence"]),
                                  float(b["palm_width"]), side))
        elif a_ok and b_ok:
            R["both"].append((person, pose_of[s], z["joints"][i], view("cam_A", a), float(a["confidence"]),
                              float(a["palm_width"]), view("cam_B", b), float(b["confidence"]), float(b["palm_width"]), side))
    print(f"  {s} {person} {side}: fallback {sum(1 for x in R['fallback'] if x[0] == person)}, both {sum(1 for x in R['both'] if x[0] == person)}",
          flush=True)


def err(P, Y):
    return np.linalg.norm(P - Y, axis=-1).mean(-1)


print("\n1. FALLBACK frames (cam_A names the wrong side, cam_B the right one; training dropped these):")
for p in ("P01", "P02", "P03", "all"):
    rows = [x for x in R["fallback"] if p in ("all", x[0])]
    if not rows:
        continue
    Y = np.array([x[2] for x in rows]); B = np.array([x[3] for x in rows])
    left = np.array([x[6] == "left" for x in rows])
    C = np.concatenate([corrected(models[x[0]], B[k:k + 1], left[k:k + 1], [1], [x[4]], [x[5]]) for k, x in enumerate(rows)])
    eu, ec = err(B, Y), err(C, Y)
    print(f"  {p}: {len(rows):5d} frames: cam_B Ultraleap {np.median(eu):5.1f} mm -> corrected {np.median(ec):5.1f} mm "
          f"(better in {np.mean(ec < eu):.0%})")

print("\n2. BOTH cameras name the right side: cam_A corrected alone vs cam_B corrected alone vs their average")
by = {}
for p in ("P01", "P02", "P03"):
    rows = [x for x in R["both"] if x[0] == p]
    if not rows:
        continue
    Y = np.array([x[2] for x in rows]); A = np.array([x[3] for x in rows]); B = np.array([x[6] for x in rows])
    left = np.array([x[9] == "left" for x in rows])
    m = models[p]
    CA = corrected(m, A, left, np.zeros(len(A)), [x[4] for x in rows], [x[5] for x in rows])
    CB = corrected(m, B, left, np.ones(len(B)), [x[7] for x in rows], [x[8] for x in rows])
    e = {"Ultraleap cam_A": err(A, Y), "corrected cam_A": err(CA, Y), "corrected cam_B": err(CB, Y),
         "average of both": err((CA + CB) / 2, Y)}
    by[p] = (e, [x[1] for x in rows])
    print(f"  {p}: {len(rows):5d} frames  " + "  ".join(f"{k} {np.median(v):5.1f}" for k, v in e.items()))
allp = {k: np.concatenate([by[p][0][k] for p in by]) for k in next(iter(by.values()))[0]}
poses = np.concatenate([by[p][1] for p in by])
print(f"  all: {len(poses):5d} frames  " + "  ".join(f"{k} {np.median(v):5.1f}" for k, v in allp.items()))
print("  by pose (median mm):  Ultraleap A / corrected A / corrected B / average")
for q in sorted(set(poses), key=lambda q: -np.sum(poses == q)):
    mq = poses == q
    print(f"    {q:<22}{mq.sum():6d}  " + " / ".join(f"{np.median(v[mq]):5.1f}" for v in allp.values()))

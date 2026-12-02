"""Compare models frame by frame on exactly the same frames: per person and per pose, with how often one beats another.

  python tools/compare_models.py --manifest dataset_v2.json \
      single=training_results/compare/pred_joints_single.npz ensemble=training_results/compare/pred_joints_ensemble.npz \
      cloud=training_results/compare/pred_cloud.npz

Each file: tools/leap_correct.py --save-pred (rows, ultraleap, mlp, label, sess, person, use). Only frames every file
has and that pass the flip rule are used. Error per frame: mean joint distance to the label (mm). Reported per person x
pose: frames, sessions, median error of Ultraleap and each model, and for the last model against the first: the median
per-frame difference and the share of frames where the last is better. Thumb tip and index tip are reported separately
for grasping and pinching (the contact fingers).
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+", metavar="NAME=FILE")
ap.add_argument("--manifest", default="dataset_v2.json")
ap.add_argument("--poses", default="fist still,grasping object,wrist rotation,point still,pinch still,pinches each finger,"
                "edge of view,open still,free fast")
ap.add_argument("--out", help="write the table as JSON")
args = ap.parse_args()

M = {}
for m in args.models:
    name, path = m.split("=", 1)
    M[name] = dict(np.load(path))
names = list(M)
common = set(M[names[0]]["rows"][M[names[0]]["use"]])
for n in names[1:]:
    common &= set(M[n]["rows"][M[n]["use"]])
rows = np.array(sorted(common))


def take(n, key):
    z = M[n]
    order = {r: i for i, r in enumerate(z["rows"])}
    return z[key][[order[r] for r in rows]]


Y = take(names[0], "label")
E = {"ultraleap": np.linalg.norm(take(names[0], "ultraleap") - Y, axis=-1)}
for n in names:
    E[n] = np.linalg.norm(take(n, "mlp") - Y, axis=-1)  # (frames, 21)
sess = take(names[0], "sess")
person = take(names[0], "person")
pose_of = {r["session"]: r["pose"].removeprefix("N9 ") for r in json.load(open(args.manifest))["list"]}
pose = np.array([pose_of[s] for s in sess])
first, last = names[0], names[-1]
TIPS = {"thumb tip": 16, "index tip": 17}
print(f"{len(rows)} frames common to {', '.join(names)}; per-frame mean joint error (mm), median over frames; "
      f"'{last} vs {first}' = median per-frame difference and share of frames where {last} is better\n")
hdr = f"{'person':<7}{'pose':<21}{'frames':>7}{'sess':>5}" + "".join(f"{k:>11}" for k in ["ultraleap"] + names) \
    + f"{last + ' - ' + first:>16}{'better':>8}"
out = []
for q in ["(all)"] + args.poses.split(","):
    print(hdr if q == "(all)" else "", end="\n" if q == "(all)" else "")
    for p in ["P01", "P02", "P03", "all"]:
        m = ((pose == q) | (q == "(all)")) & ((person == p) | (p == "all"))
        if m.sum() < 30:
            continue
        e = {k: v[m].mean(1) for k, v in E.items()}
        d = e[last] - e[first]
        row = {"person": p, "pose": q, "frames": int(m.sum()), "sessions": len(set(sess[m])),
               **{k: round(float(np.median(v)), 2) for k, v in e.items()},
               "diff_median": round(float(np.median(d)), 2), "last_better": round(float(np.mean(d < 0)), 3)}
        if q in ("grasping object", "pinch still", "pinches each finger"):
            for t, j in TIPS.items():
                row[t] = {k: round(float(np.median(v[m, j])), 1) for k, v in E.items()}
        out.append(row)
        line = (f"{p:<7}{q:<21}{row['frames']:>7}{row['sessions']:>5}"
                + "".join(f"{row[k]:>11.1f}" for k in ["ultraleap"] + names)
                + f"{row['diff_median']:>+16.2f}{row['last_better']:>8.0%}")
        if "thumb tip" in row:  # contact fingers, median mm: Ultraleap / each model
            line += "   " + "  ".join(f"{t} " + "/".join(f"{row[t][k]:.0f}" for k in ["ultraleap"] + names)
                                      for t in TIPS)
        print(line)
    print()
if args.out:
    json.dump({"models": names, "frames": int(len(rows)), "rows": out}, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}")

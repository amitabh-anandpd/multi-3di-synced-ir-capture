"""Fast comparison of correction variants on the saved held-out predictions (no retraining): the headline metric (median
over sessions of each frame's median joint error) per person, plus error by joint type. Every frame comes from models
that never saw its person. The hand-click check still needs tools/leap_correct.py --external (slow) for the finalists.

  python tools/score_variants.py --joints training_results/leap_correct_v3/pred_ens5_bone1.npz \
      --cloud training_results/cloud/ada_full_ens5_v3 \
      --tips5 training_results/tips_ada/vote_all/apply_pred.npz \
      --tips21 training_results/tips_ada/j21_vote_all/apply_pred.npz --write training_results/variants

Variants: joints; cloud (joints where no cloud); blend (50/50); blend + 5-fingertip refiner; blend + 21-joint refiner on
all joints / finger joints (15) / tips only; each at full and half strength.
--write <dir>: also writes <dir>/<variant>/pred_<person>.npz for leap_correct.py --external.
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--joints", required=True)
ap.add_argument("--cloud", required=True)
ap.add_argument("--tips5")
ap.add_argument("--tips21")
ap.add_argument("--write")
ap.add_argument("--out", default="training_results/variants/scores.json")
args = ap.parse_args()

Z = np.load(args.joints, allow_pickle=True)
use = Z["use"].astype(bool)
J = Z["mlp"].astype(np.float64)
LAB, SESS, PER = Z["label"].astype(np.float64), Z["sess"], Z["person"]
pos = {r: i for i, r in enumerate(Z["rows"])}
PEOPLE = sorted(set(PER[use]))

C = J.copy()
has_cloud = np.zeros(len(J), bool)
for p in PEOPLE:
    c = np.load(os.path.join(args.cloud, f"pred_{p}.npz"))
    k = np.array([r in pos for r in c["rows"]])
    i = np.array([pos[r] for r in c["rows"][k]])
    C[i] = c["joints"][k]
    has_cloud[i] = True
B = (J + C) / 2

FINGERS = [2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 16, 17, 18, 19, 20]
TIPS = [16, 17, 18, 19, 20]


def add_tips(base, path, keep, scale):
    out = base.copy()
    A = np.load(path, allow_pickle=True)
    jidx = np.array(A["jidx"]) if "jidx" in A.files else np.array(TIPS)
    jt = jidx[A["tip"]]
    k = np.isin(jt, keep)
    np.add.at(out, (A["row"][k], jt[k]), scale * A["offset_camA"][k])
    return out


V = {"joints": J, "cloud": C, "blend": B}
for s, tag in ((1.0, ""), (0.5, "_half")):
    if args.tips5:
        V["blend+tips5" + tag] = add_tips(B, args.tips5, TIPS, s)
        V["joints+tips5" + tag] = add_tips(J, args.tips5, TIPS, s)
    if args.tips21:
        V["blend+j21_all" + tag] = add_tips(B, args.tips21, list(range(21)), s)
        V["blend+j21_fingers" + tag] = add_tips(B, args.tips21, FINGERS, s)
        V["blend+j21_tips" + tag] = add_tips(B, args.tips21, TIPS, s)
        V["joints+j21_fingers" + tag] = add_tips(J, args.tips21, FINGERS, s)

if args.tips5 and args.tips21:  # the 21-joint refiner on the 16 non-tip joints, the 5-tip refiner on the tips
    NONTIP = [j for j in range(21) if j not in TIPS]
    for s, tag in ((1.0, ""), (0.5, "_half")):
        V["blend+j21_nontips" + tag + "+tips5"] = add_tips(add_tips(B, args.tips21, NONTIP, s), args.tips5, TIPS, 1.0)
        V["joints+j21_nontips" + tag + "+tips5"] = add_tips(add_tips(J, args.tips21, NONTIP, s), args.tips5, TIPS, 1.0)

TYPES = {"wrist": [0], "knuckle": [1, 4, 7, 10, 13], "middle": [2, 5, 8, 11, 14], "end": [3, 6, 9, 12, 15], "tip": TIPS}
RES = {}
print(f"{len(PEOPLE)} people, {use.sum()} frames, {has_cloud[use].mean():.0%} with a cloud prediction\n")
hdr = "".join(f"{p:>8}" for p in PEOPLE)
print(f"{'variant':<24}{hdr}{'mean':>8}   " + "".join(f"{t:>8}" for t in TYPES))
for name, P in V.items():
    e = np.linalg.norm(P - LAB, axis=2)  # (n, 21)
    per = {}
    for p in PEOPLE:
        m = use & (PER == p)
        per[p] = float(np.median([np.median(np.median(e[m & (SESS == s)], 1)) for s in sorted(set(SESS[m]))]))
    types = {t: float(np.median(e[use][:, j])) for t, j in TYPES.items()}
    RES[name] = {"per_person": per, "mean": float(np.mean(list(per.values()))), "by_joint_type": types}
    print(f"{name:<24}" + "".join(f"{per[p]:8.2f}" for p in PEOPLE) + f"{RES[name]['mean']:8.2f}   " +
          "".join(f"{types[t]:8.1f}" for t in TYPES))
    if args.write:
        d = os.path.join(args.write, name)
        os.makedirs(d, exist_ok=True)
        for p in PEOPLE:
            m = use & (PER == p)
            np.savez(os.path.join(d, f"pred_{p}.npz"), rows=Z["rows"][m], joints=P[m])
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(RES, open(args.out, "w"), indent=1)
print(f"\nwrote {args.out}")

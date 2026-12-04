"""How much the correction depends on Ultraleap: labelled frames where Ultraleap gives no hand of the recording's side
(lost, or named the other side), the length of those gaps, and how the best model does where Ultraleap is badly wrong.

  python tools/leap_loss.py --manifest dataset_v3.json \
      --pred training_results/leap_correct_v3/pred_ens5_bone1.npz \
      --variant training_results/variants/joints+j21_nontips_half+tips5

Reads the leap_correct pairs cache (every labelled frame, Ultraleap's joints NaN where it has none) and the frozen
manifest (pose per session). --variant: a folder of pred_<person>.npz (tools/score_variants.py --write).
"""
import argparse
import json
import os
import tempfile

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="dataset_v3.json")
ap.add_argument("--cache", default=os.path.join(tempfile.gettempdir(), "leap_correct"))
ap.add_argument("--pred", default="training_results/leap_correct_v3/pred_ens5_bone1.npz")
ap.add_argument("--variant", default="training_results/variants/joints+j21_nontips_half+tips5")
ap.add_argument("--out", default="training_results/leap_loss.json")
args = ap.parse_args()

man = json.load(open(args.manifest))
pose = {r["session"]: r["pose"].split(" ", 1)[1] if r["pose"][:1] in "NS" and " " in r["pose"] else r["pose"]
        for r in man["list"]}
D = np.load(os.path.join(args.cache, f"pairs_{os.path.basename(args.manifest)}.npz"), allow_pickle=True)
L, SESS, PER, FR = D["L"], D["sess"], D["person"], D["frame"]
flip_ok = ~((D["flip"] >= 0) & (D["flip"] <= 1))
has = np.isfinite(L).all((1, 2))
POSE = np.array([pose.get(s, "?") for s in SESS])
RES = {}


def table(title, keys, groups):
    print(f"\n{title}\n  {'':<26}{'frames':>8}{'no Ultraleap':>14}{'gaps':>6}{'median gap':>12}{'longest':>9}")
    out = {}
    for g in groups:
        m = flip_ok & (keys == g)
        gaps = []
        for s in sorted(set(SESS[m])):
            k = m & (SESS == s)
            h = has[k]
            run = 0
            for x in h:  # runs of labelled frames without Ultraleap
                if not x:
                    run += 1
                elif run:
                    gaps.append(run); run = 0
            if run:
                gaps.append(run)
        miss = int((~has[m]).sum())
        out[str(g)] = {"frames": int(m.sum()), "missing": miss, "missing_pct": round(100 * miss / max(m.sum(), 1), 1),
                       "gaps": len(gaps), "median_gap": float(np.median(gaps)) if gaps else 0,
                       "longest_gap": int(max(gaps)) if gaps else 0}
        o = out[str(g)]
        print(f"  {str(g):<26}{o['frames']:>8}{o['missing']:>8} ({o['missing_pct']:4.1f}%){o['gaps']:>6}"
              f"{o['median_gap']:>12.0f}{o['longest_gap']:>9}")
    return out


print(f"{flip_ok.sum()} labelled frames (after the flip rule); Ultraleap has the recording's hand in "
      f"{(has & flip_ok).sum()} ({(has & flip_ok).mean() / flip_ok.mean():.1%}). Gaps in labelled frames "
      f"(labels exist on about every 2nd-3rd camera frame).")
RES["by_person"] = table("by person", PER, sorted(set(PER)))
order = sorted(set(POSE[flip_ok]), key=lambda p: -np.mean(~has[flip_ok & (POSE == p)]))
RES["by_pose"] = table("by pose (most lost first)", POSE, order)

# where Ultraleap is there but badly wrong: the best model vs Ultraleap, by Ultraleap's error
Z = np.load(args.pred, allow_pickle=True)
use = Z["use"].astype(bool)
lab, ul = Z["label"][use].astype(np.float64), Z["ultraleap"][use].astype(np.float64)
best = np.full_like(lab, np.nan)
pos = {r: i for i, r in enumerate(Z["rows"][use])}
for f in sorted(os.listdir(args.variant)):
    if f.startswith("pred_"):
        v = np.load(os.path.join(args.variant, f))
        best[[pos[r] for r in v["rows"]]] = v["joints"]
eu = np.linalg.norm(ul - lab, axis=2).mean(1)
eb = np.linalg.norm(best - lab, axis=2).mean(1)
pz = np.array([pose.get(s, "?") for s in Z["sess"][use]])
print(f"\nwhere Ultraleap has the hand: per-frame mean joint error by how wrong Ultraleap is (median, mm; best model "
      f"= {os.path.basename(args.variant)})\n  {'Ultraleap error':<18}{'frames':>8}{'Ultraleap':>11}{'best':>8}"
      f"{'still >= 25':>13}")
RES["by_ultraleap_error"] = {}
for lo, hi in ((0, 15), (15, 25), (25, 40), (40, 1e9)):
    m = (eu >= lo) & (eu < hi)
    r = {"frames": int(m.sum()), "ultraleap": float(np.median(eu[m])), "best": float(np.median(eb[m])),
         "still_ge25_pct": round(100 * float(np.mean(eb[m] >= 25)), 1)}
    RES["by_ultraleap_error"][f"{lo}-{hi:g}"] = r
    print(f"  {f'{lo}-{hi:g} mm':<18}{r['frames']:>8}{r['ultraleap']:>11.1f}{r['best']:>8.1f}{r['still_ge25_pct']:>12.1f}%")
bad = eu >= 40
print("  badly wrong (>= 40 mm) frames by pose: " +
      ", ".join(f"{p} {int(np.sum(bad & (pz == p)))}" for p in sorted(set(pz[bad]), key=lambda p: -np.sum(bad & (pz == p)))))
json.dump(RES, open(args.out, "w"), indent=1)
print(f"\nwrote {args.out}")

"""For every labelled frame of dataset v3 with no usable Ultraleap hand: what do the two cameras say?"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, "tools")
sys.path.insert(0, ".")
from depth import tracking_rows

man = json.load(open("dataset_v3.json"))
C = collections.Counter()
by_pose = collections.defaultdict(collections.Counter)
skipped = []
for r in man["list"]:
    s = r["session"]
    d = os.path.join("sessions", s)
    lab = os.path.join(d, "mano", "smoothed.npz")
    if not (os.path.exists(os.path.join(d, "groups.json")) and os.path.exists(lab)):
        skipped.append(s)
        continue
    side = r["hand"]
    frames = np.load(lab)["frames"]
    a2b = {g["frames"]["cam_A"]: g["frames"]["cam_B"] for g in json.load(open(f"{d}/groups.json"))["groups"]}
    tr = {c: tracking_rows(f"{d}/{c}") for c in ("cam_A", "cam_B")}
    pose = r["pose"].split(" ", 1)[1]
    for f in frames:
        f = int(f)
        ra = tr["cam_A"].get(f)
        fb = a2b.get(f)
        rb = tr["cam_B"].get(fb) if fb is not None else None
        a = "none" if not ra else ("ok" if ra[0]["type"] == side else "wrong")
        b = "none" if not rb else ("ok" if rb[0]["type"] == side else "wrong")
        if a == "ok":
            k = "A ok"
        elif b == "ok":
            k = f"A {a}, B ok"
        else:
            k = f"A {a}, B {b}"
        C[k] += 1
        by_pose[f"{r['person']} {side} {pose}"][k] += 1
n = sum(C.values())
print(f"{n} labelled frames in {len(man['list']) - len(skipped)} sessions on disk ({len(skipped)} not on disk)")
for k, v in C.most_common():
    print(f"  {k:<22}{v:>7} ({100 * v / n:.1f}%)")
print("\nsessions where cam_A names the wrong side but cam_B is right (rescuable frames):")
for p, c in sorted(by_pose.items(), key=lambda x: -x[1]["A wrong, B ok"]):
    if c["A wrong, B ok"] >= 20:
        print(f"  {p:<34} {c['A wrong, B ok']:>5} of {sum(c.values())}")
print("\nsessions with many frames no camera gets right:")
for p, c in sorted(by_pose.items(), key=lambda x: -(sum(x[1].values()) - x[1]["A ok"] - x[1]["A wrong, B ok"] - x[1]["A none, B ok"])):
    bad = sum(c.values()) - c["A ok"] - c["A wrong, B ok"] - c["A none, B ok"]
    if bad >= 50:
        print(f"  {p:<34} {bad:>5} of {sum(c.values())}: " + ", ".join(f"{k} {v}" for k, v in c.items() if not k.endswith("B ok") and k != "A ok"))

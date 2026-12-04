"""Give each hand session the candidate rig that fits ITS hands best: for every session, pin each rig in turn, measure
the two cameras' same-surface gap with tools/rig_check.py, keep the lowest.

  python tools/pick_rig.py sessions/S1 sessions/S2 ... --rigs sessions/BOARD1/rig.json sessions/BOARD2/rig.json

For a sitting where no single board fits every take (a camera nudged during the sitting, or each board covering only part
of the hand space). Uses only the hand clouds (no labels). The chosen rig stays pinned (tools/set_rig.py; the previous
one is kept as rig_prev.json); then run process.py on the sessions. Prints and returns the gap table.
"""
import argparse
import re
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--rigs", nargs="+", required=True, help="candidate rig.json files (or board session folders)")
ap.add_argument("sessions", nargs="+")
args = ap.parse_args()


def gap(session):
    out = subprocess.run([sys.executable, "tools/rig_check.py", session], capture_output=True, text=True).stdout
    m = re.search(r"gap ([0-9.]+) mm", out)
    return float(m.group(1)) if m else float("inf")


def pin(rig, session):
    subprocess.run([sys.executable, "tools/set_rig.py", rig, session], capture_output=True, text=True, check=True)


names = [r.replace("\\", "/").rstrip("/").split("/")[-2 if r.endswith(".json") else -1] for r in args.rigs]
print(f"{'session':<20}" + "".join(f"{n:>20}" for n in names) + "   chosen", flush=True)
for s in args.sessions:
    gaps = []
    for r in args.rigs:
        pin(r, s)
        gaps.append(gap(s))
    best = min(range(len(gaps)), key=gaps.__getitem__)
    pin(args.rigs[best], s)
    print(f"{s.split('/')[-1]:<20}" + "".join(f"{g:>17.2f} mm" for g in gaps)
          + f"   {names[best]} ({gaps[best]:.2f} mm{'' if gaps[best] <= 3 else ', above 3'})", flush=True)

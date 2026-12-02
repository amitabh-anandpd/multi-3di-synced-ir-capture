"""Run a notebook's code cells in order, as one plain Python script (no Jupyter): for SLURM jobs on Ada.

  python tools/run_notebook.py train_kaggle_v1.ipynb
  python tools/run_notebook.py train_kaggle_v1.ipynb --set EPOCHS=1 --set "TEST_PERSONS=['P02']"

  python tools/run_notebook.py train_kaggle_v1.ipynb --upto 7 --then tools/leap_images.py

--set NAME=VALUE (a Python expression) is applied right after the first code cell, which holds the settings.
--upto K runs only code cells 1..K; --then SCRIPT runs a script afterwards in the same namespace, so it can use the
notebook's data and helpers (X, Y, gx, set_split, ...). Stops at the first cell that raises, printing which cell it was.
"""
import argparse
import json
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("notebook")
ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
ap.add_argument("--upto", type=int, help="run only code cells 1..K")
ap.add_argument("--then", metavar="SCRIPT", help="run this script after the cells, in the same namespace")
args = ap.parse_args()

cells = [c for c in json.load(open(args.notebook, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
cells = cells[:args.upto] if args.upto else cells
g = {"__name__": "__main__"}
for k, c in enumerate(cells):
    src = "".join(c["source"])
    first = src.strip().splitlines()[0][:90] if src.strip() else ""
    print(f"\n===== cell {k + 1}/{len(cells)}: {first}  [{time.strftime('%H:%M:%S')}]", flush=True)
    try:
        exec(compile(src, f"{args.notebook}[code cell {k + 1}]", "exec"), g)
    except SystemExit as e:
        sys.exit(f"stopped in code cell {k + 1}: {e}")
    if k == 0:
        for s in args.set:
            name, val = s.split("=", 1)
            g[name.strip()] = eval(val, g)
            print(f"  set {name.strip()} = {g[name.strip()]!r}")
        if args.set and "VARIANTS" in g:  # the first cell derives these from VARIANTS
            g["WRIST_RELATIVE"], g["AUGMENT"] = g["VARIANTS"][0]
if args.then:
    print(f"\n===== {args.then}  [{time.strftime('%H:%M:%S')}]", flush=True)
    try:
        exec(compile(open(args.then, encoding="utf-8").read(), args.then, "exec"), g)
    except SystemExit as e:
        sys.exit(f"stopped in {args.then}: {e}")
print(f"\ndone [{time.strftime('%H:%M:%S')}]")

"""Run a notebook's code cells in order, as one plain Python script (no Jupyter): for SLURM jobs on Ada.

  python tools/run_notebook.py train_kaggle_v1.ipynb
  python tools/run_notebook.py train_kaggle_v1.ipynb --set EPOCHS=1 --set "TEST_PERSONS=['P02']"

--set NAME=VALUE (a Python expression) is applied right after the first code cell, which holds the settings.
Stops at the first cell that raises, printing which cell it was.
"""
import argparse
import json
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("notebook")
ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
args = ap.parse_args()

cells = [c for c in json.load(open(args.notebook, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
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
print(f"\ndone [{time.strftime('%H:%M:%S')}]")

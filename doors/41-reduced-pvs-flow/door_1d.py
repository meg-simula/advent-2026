"""Run only the reduced (1D) model of the authors' script_C12.py, for more
heartbeats, into its own results folder.

The published script runs two cycles of the 1D model and then the 3D model
(~2 h). The door's network card shows more heartbeats of the (cheap) reduced
model, so this driver executes the script's own text up to "Run 3D model"
with two lines substituted: the number of cycles (NB_CYCLES, default 4) and
the results folder (results/results_C12_1D<N>/). Everything else as published.

Run in the image from src/3D_to_1D/scripts (run.sh mounts it there):
    run.sh door_1d.py
"""

import os
import re

n = int(os.environ.get("NB_CYCLES", "4"))
with open("script_C12.py") as f:
    src = f.read()
head = src.split("### --------- Run 3D model")[0]
head, k1 = re.subn(
    r'^params\["nb_cycles"\] = 2$',
    f'params["nb_cycles"] = {n}',
    head,
    flags=re.MULTILINE,
)
head, k2 = re.subn(r"results/results_C12/", f"results/results_C12_1D{n}/", head)
if (k1, k2) != (1, 1):
    raise SystemExit(f"script_C12.py changed: substitutions {k1}, {k2}")
# runs the authors' published script itself, only nb_cycles and the output folder changed
exec(compile(head, "script_C12.py", "exec"), {"__name__": "__main__"})  # noqa: S102

"""The paper's signalling model alone (IGF1-AKT-FOXO-mTOR and the
myofibril population z; musclex.exercise_model.ExerciseModel, unchanged) on
the MWF (DeFreitas) protocol, for the signal card. Runs inside the authors'
image (make_video.sh: signal step). In the coupled run the protein synthesis
rate k1 is lowered by feedback; over the first training weeks it stays within
1 % of its start (growth_results.csv), so the uncoupled signalling shown here
is what the coupled model sees early on.
Usage (in the image): python signal_ode.py /out/signal.json
"""

import json
import sys

import numpy as np
from musclex.exercise_model import ExerciseModel
from musclex.protocol import DeFreitasProtocol

protocol = DeFreitasProtocol()
model = ExerciseModel(protocol, "config_files/exercise_eq_reduced_k1.yml")
model.simulate()
model.assemble_solution()
df = model.solution_dataframe()
keep = df["t"] <= 4 * 7 * 24  # the rest week and three training weeks
df = df[keep].iloc[::4]  # thin the 0.05 h steps for plotting
sessions = [
    [float(e.start_time), float(e.end_time)]
    for e in protocol.events
    if type(e).__name__ != "GrowthEvent" and e.start_time <= 4 * 7 * 24
]
out = {k: np.round(df[k].to_numpy(), 6).tolist() for k in df.columns}
out["sessions"] = sessions
with open(sys.argv[1], "w") as f:
    json.dump(out, f)
print(
    len(out["t"]),
    "points;",
    len(sessions),
    "sessions;",
    {k: [min(out[k]), max(out[k])] for k in ("igf1", "akt", "foxo", "mtor", "z")},
)

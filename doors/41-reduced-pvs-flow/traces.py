"""Daversin-Catty et al., Front Phys 2022: the comparison card's data and the
cost card's numbers, from the C12 run, the way the authors' notebook (notebooks/C12.ipynb, Fig. 6B) pairs them:
the full model's flux at the inlet (3D/inflow.txt, sign flipped as there)
and outlets (outflow1.txt ~ segment 1, outflow0.txt ~ segment 2) against the
reduced model's flux at the same centreline points (segment 0's last vertex,
segment 1's vertex 0, segment 2's vertex 2), in nL/s.

Costs: unknowns, seconds per time step and peak memory of both models, from
the run's log (the codes' own reports) and step time stamps.

Writes results/traces.json and results/results_C12/costs.json.
"""

import json
import re
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results/results_C12"


def flux_1d(seg, vertex):
    with h5py.File(RES / f"1D/XDMF/q1D{seg}.h5") as h:
        n = len(h["VisualisationVector"])
        return np.array([h[f"VisualisationVector/{k}"][vertex, 0] for k in range(n)])


def main():
    t1 = np.loadtxt(RES / "1D/q_inlet.txt")[:, 0]
    pairs = {
        "inlet": (np.loadtxt(RES / "3D/inflow.txt"), flux_1d(0, -1)),
        "outlet_1": (np.loadtxt(RES / "3D/outflow1.txt"), flux_1d(1, 0)),
        "outlet_2": (np.loadtxt(RES / "3D/outflow0.txt"), flux_1d(2, 2)),
    }
    data = {"t_ms": [round(1000 * t, 2) for t in t1]}
    for name, (full, red) in pairs.items():
        sign = -1.0 if name == "inlet" else 1.0
        tf, qf = full[:, 0], sign * full[:, 1]
        data[f"{name}_full"] = [round(1e3 * v, 4) for v in np.interp(t1, tf, qf)]
        data[f"{name}_reduced"] = [round(1e3 * v, 4) for v in red[: len(t1)]]
        pf, pr = np.max(np.abs(qf)), np.max(np.abs(red))
        print(
            f"{name}: peak |flux| full {1e3 * pf:.3f}, reduced {1e3 * pr:.3f} nL/s, "
            f"difference {100 * abs(pr - pf) / pf:.1f} %"
        )
    (HERE / "results/traces.json").write_text(json.dumps(data))

    log = (HERE / "run_C12_full.log").read_text()
    mem = [float(x) for x in re.findall(r"Memory usage: ([0-9.]+) \(mb\)", log)]
    dofs = [int(x) for x in re.findall(r"Num of dofs: ([0-9]+)", log)]
    loop = [float(x) for x in re.findall(r"Time per loop: ([0-9.]+)", log)]
    peak = re.findall(r"peak_anon=([0-9]+) MB", log)
    stamps = [
        datetime.fromisoformat(line[:26])
        for line in (HERE / "run_C12_full.timestamps.txt").read_text().splitlines()
        if "Solving for t" in line
    ]
    # the 3D steps are the second series of "Solving for t" lines (after the
    # 1D model's); their spacing is the 3D time per step
    gaps = np.diff([s.timestamp() for s in stamps])
    s3 = float(np.median(gaps[gaps > 10]))
    # the codes' own reports ("Memory and time usage"), as the paper's
    # Table 3; the step time stamps give a similar 3D step time
    costs = {
        "dofs_reduced": dofs[0],
        "dofs_full": dofs[1],
        "s_reduced": loop[0],
        "s_full": loop[1],
        "mb_reduced": mem[0],
        "mb_full": mem[1],
        "s_full_stamps": s3,
        "mb_full_anon_peak": float(peak[-1]) if peak else None,
    }
    (RES / "costs.json").write_text(json.dumps(costs, indent=1))
    print(costs)


if __name__ == "__main__":
    main()

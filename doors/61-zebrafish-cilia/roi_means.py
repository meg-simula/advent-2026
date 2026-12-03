"""Mean concentration per region of interest (ROI) from the transport runs.

The solver writes the integral of the concentration over each ROI per time
step (data/c_hats.npy; ROI 4 includes ROIs 1-3). As in the repo's
plot_compare_simulations_cilia_regions.py, the means are these integrals
divided by the ROI volumes (on the flow mesh, with the repo's ROI tags), and
the time to threshold is the first time a mean exceeds 0.25 (ROIs 2-4) or
0.10 (ROIs 5, 6).

Also writes the traces for the door's traces card (<out>.json next to the
.npz): the mean in the middle (ROI 4), anterior (ROI 5) and posterior (ROI 6)
ventricles for both runs, every 20th step (every heartbeat), time in minutes.

Usage: python roi_means.py [out.npz]   (zebrafish env; default results/roi_means.npz)
"""

import json
import sys
from pathlib import Path

import adios4dolfinx as a4d
import dolfinx as dfx
import numpy as np
import ufl
from mpi4py import MPI

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "external/zebrafish-cilia-csf/src"))
from utilities.mesh import create_ventricle_volumes_meshtags

F = 2.22  # Hz, heart rate
DT = 1 / F / 20
SCENARIOS = {"all_cilia": "all cilia", "rm_dorsal": "no dorsal cilia"}
RUN = "mesh=original_model=C_{}_dt=0.02252"
THRESHOLD = [0.25, 0.25, 0.25, 0.25, 0.10, 0.10]  # ROIs 1-6, as the paper
TRACES = {"middle": 3, "anterior": 4, "posterior": 5}  # ROI 4, 5, 6 (columns)


def volumes():
    mesh = a4d.read_mesh(
        HERE
        / "results/output/flow/checkpoints"
        / "velocity_mesh=original_model=C_ciliaScenario=all_cilia_dt=0.02252",
        MPI.COMM_WORLD,
        engine="BP4",
        ghost_mode=dfx.mesh.GhostMode.shared_facet,
    )
    ct, tags = create_ventricle_volumes_meshtags(mesh)
    dx = ufl.Measure("dx", domain=mesh, subdomain_data=ct)
    vol = [dfx.fem.assemble_scalar(dfx.fem.form(1 * dx(t))) for t in tags]
    vol[3] += vol[0] + vol[1] + vol[2]  # ROI 4 includes ROIs 1-3
    return np.array(vol)


def main(out):
    vol = volumes()
    res = {"volumes_mm3": vol}
    for key, label in SCENARIOS.items():
        d = (
            HERE
            / "results/output/transport"
            / RUN.format(f"molecule=D3_ciliaScenario={key}")
        )
        c = np.load(d / "data/c_hats.npy") / vol
        t = DT * np.arange(1, len(c) + 1)  # the means are taken after each step
        hat = [
            float(t[np.argmax(c[:, i] > th)]) if (c[:, i] > th).any() else np.nan
            for i, th in enumerate(THRESHOLD)
        ]
        res[f"c_{key}"], res[f"t_{key}"], res[f"that_{key}"] = c, t, np.array(hat)
        print(f"{label}: {len(c)} steps to t = {t[-1]:.1f} s")
        print("  final mean, ROIs 2-6:", np.round(c[-1, 1:], 2))
        print("  time to threshold (s), ROIs 2-6:", np.round(hat[1:], 1))
    np.savez_compressed(out, **res)
    tr = {
        "t_min": [0.0] + [round(float(x) / 60, 4) for x in res["t_all_cilia"][19::20]]
    }
    for name, col in TRACES.items():
        for key in SCENARIOS:
            c = res[f"c_{key}"][19::20, col]
            tr[f"{name}_{key}"] = [0.0] + [round(float(x), 5) for x in c]
    Path(out).with_suffix(".json").write_text(json.dumps(tr))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "results/roi_means.npz")

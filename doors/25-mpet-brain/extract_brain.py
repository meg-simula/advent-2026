"""The brain run's fields for the frames, as one small file.

The published script (brain/MPET-4networks-colin27.py) writes, per formulation and
time step (dt = 12.5 ms, 240 steps, three cardiac cycles), the displacement u and
the four network pressures as VTU files (vertex values on the 99,605-cell Colin27
mesh, lengths in mm). Kept here: the mesh, the displacement magnitude |u| (mm) of
both formulations, |u| at the paper's point x0 (postprocess_results.py:
"Origin", (89.9, 108.9, 82.3)) over all steps, and, for the total-pressure run
over the second and third cycles (steps 80-240; the paper's figures show the
third), the displacement u (mm) and the four network pressures p1-p4 (Pa:
1 extracellular/CSF, 2 arterial, 3 venous, 4 capillary).

Usage: python extract_brain.py <results_brain_transfer_* dir> <out.npz>
"""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

FORMS = {"standard": "standard", "total": "total_pressure"}
X0 = (89.9, 108.9, 82.3)  # the authors' point x0 (postprocess_results.py)
CYCLE = range(160, 241)  # the third cardiac cycle
MOVE = range(80, 241)  # the second and third (the brain cards)


def array(path):
    g = pv.read(path)
    return g, np.asarray(g.point_data[g.point_data.keys()[0]])


def main(folder, out):
    folder = Path(folder)
    res = {}
    for key, name in FORMS.items():
        d = next(folder.glob(f"*formulationtype_{name}_*")) / "pvd"
        steps = sorted(d.glob("u[0-9]*.vtu"))
        print(key, len(steps), "steps")
        mesh = pv.read(d / "mesh000000.vtu")  # the mesh alone, no point data
        if "points" not in res:
            res["points"] = mesh.points.astype(np.float32)
            res["cells"] = mesh.cells_dict[pv.CellType.TETRA].astype(np.int32)
        probe = pv.PolyData(np.array([X0]))
        umag, ux0, us = [], [], []
        for k, f in enumerate(steps):
            g, u = array(f)
            m = np.linalg.norm(u, axis=1)
            g.point_data["m"] = m
            ux0.append(float(probe.sample(g).point_data["m"][0]))
            if k in CYCLE:
                umag.append(m.astype(np.float32))
            if key == "total" and k in MOVE:
                us.append(u.astype(np.float32))
        res[f"{key}_umag"] = np.array(umag)
        res[f"{key}_ux0"] = np.array(ux0)
        if key == "total":
            res["move_u"] = np.array(us)
            ps = []
            for k in MOVE:
                ps.append(
                    [
                        array(d / f"p{j}{k:06d}.vtu")[1].astype(np.float32)
                        for j in range(1, 5)
                    ]
                )
            res["move_p"] = np.array(ps)  # (step, network, vertex), Pa
        print(
            f"  |u| over the third cycle up to {np.max(umag):.4f} mm; "
            f"|u(x0)| max {max(ux0):.4f} mm"
        )
    res["t"] = 0.0125 * np.array(list(CYCLE))
    res["move_t"] = 0.0125 * np.array(list(MOVE))
    res["t_all"] = 0.0125 * np.arange(len(res["total_ux0"]))
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

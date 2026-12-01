"""Separate the glia's drift from the spike's effect (stimulated - control).

The glia do not start at rest (README, membrane model): a control run with the
stimulus off (g_syn_bar 0, otherwise the door's config) shows the drift alone.
This compares the two runs' checkpoints on the same mesh:

- each glial cell's mean membrane potential (membrane dofs) over time: rise
  in the stimulated run, in the control, and the difference;
- the astrocyte's K+ rise at 2.5 ms (step 100, the glia card) on its membrane
  (what the card shows): range in each run and of the difference, and how the
  difference and the drift depend on the distance to the firing axon and on
  the depth below the astrocyte's membrane (thin processes: small depth);
- the trace card's astrocyte rows (mean astrocyte membrane potential, mean
  astrocyte K+), from both runs' traces.json.

Usage: python drift_check.py <stimulated results> <control results> <out.json>
(each with checkpoints/ and traces.json; run traces.py on the control first)
"""

import json
import sys

import adios4dolfinx as a4d
import basix.ufl
import dolfinx
import numpy as np
from mpi4py import MPI
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

AXON, ASTRO, ECS = 56, 100, 1
GLIA = (71, 90, 95, 100)
NM = 1e-9
STEP = 100  # 2.5 ms


def main(stim: str, ctrl: str, out: str) -> None:
    fs, fc = f"{stim}/checkpoints", f"{ctrl}/checkpoints"
    mesh = a4d.read_mesh(fs, comm=MPI.COMM_WORLD)
    ct = a4d.read_meshtags(fs, mesh, meshtag_name="ct")
    mesh.geometry.x[:] /= NM
    V = dolfinx.fem.functionspace(
        mesh, basix.ufl.element("Lagrange", mesh.basix_cell(), 1)
    )
    x = V.tabulate_dof_coordinates()

    def dofs(tag):
        return dolfinx.fem.locate_dofs_topological(V, 3, ct.find(tag))

    ecs = dofs(ECS)
    memb = {g: np.intersect1d(dofs(g), ecs) for g in GLIA}
    axon_m = np.intersect1d(dofs(AXON), ecs)
    astro, astro_m = dofs(ASTRO), memb[ASTRO]

    fn = {n: dolfinx.fem.Function(V) for n in ("phi_i", "phi_e", "K_i")}

    def read(f, s):
        for n, u in fn.items():
            a4d.read_function(f, u, time=s, name=n)
        return {n: u.x.array.copy() for n, u in fn.items()}

    res = {"glia_vm_rise_mV": {}, "steps": [0, 32, 60, 100, 120, 200]}
    vm = {"stim": {}, "ctrl": {}}
    for key, f in (("stim", fs), ("ctrl", fc)):
        for s in res["steps"]:
            u = read(f, s)
            vm[key][s] = {
                g: float(1e3 * (u["phi_i"][m] - u["phi_e"][m]).mean())
                for g, m in memb.items()
            }
            if s == 0:
                k0 = u["K_i"].copy()
            if s == STEP:
                vm[key]["dK"] = 1e3 * (u["K_i"] - k0)  # uM
    for g in GLIA:
        res["glia_vm_rise_mV"][str(g)] = {
            str(s): {
                "stim": vm["stim"][s][g] - vm["stim"][0][g],
                "ctrl": vm["ctrl"][s][g] - vm["ctrl"][0][g],
                "spike": (vm["stim"][s][g] - vm["stim"][0][g])
                - (vm["ctrl"][s][g] - vm["ctrl"][0][g]),
            }
            for s in res["steps"]
        }
    ds, dc = vm["stim"]["dK"][astro_m], vm["ctrl"]["dK"][astro_m]
    dd = ds - dc
    dist_axon = cKDTree(x[axon_m]).query(x[astro_m])[0]  # nm
    # depth below the membrane, for every astrocyte dof; on the membrane, the
    # depth of the deepest dof within 300 nm stands for the local thickness
    depth = cKDTree(x[astro_m]).query(x[astro])[0]
    tree = cKDTree(x[astro])
    thick = np.array([depth[i].max() for i in tree.query_ball_point(x[astro_m], 300.0)])
    near = dist_axon <= np.quantile(dist_axon, 0.1)
    far = dist_axon >= np.quantile(dist_axon, 0.5)
    slender = thick <= np.quantile(thick, 0.25)
    stout = thick >= np.quantile(thick, 0.75)

    def stats(v):
        return {
            "min": float(v.min()),
            "max": float(v.max()),
            "mean": float(v.mean()),
            "near_axon_10pct": float(v[near].mean()),
            "far_half": float(v[far].mean()),
            "slender_25pct": float(v[slender].mean()),
            "stout_25pct": float(v[stout].mean()),
            "spearman_vs_distance_to_axon": float(spearmanr(v, dist_axon)[0]),
            "spearman_vs_local_thickness": float(spearmanr(v, thick)[0]),
        }

    res["astro_K_rise_uM_at_2.5ms_membrane"] = {
        "stim": stats(ds),
        "ctrl": stats(dc),
        "spike": stats(dd),
        "n_membrane_dofs": len(astro_m),
        "dist_to_axon_nm": [float(dist_axon.min()), float(dist_axon.max())],
        "local_thickness_nm": [float(thick.min()), float(thick.max())],
    }
    t = {}
    for key, d in (("stim", stim), ("ctrl", ctrl)):
        with open(f"{d}/traces.json") as fh:
            t[key] = json.load(fh)
    tr = {}
    for k, scale in (("astro_vm", 1.0), ("astro_K", 1e3), ("gap_K", 1.0)):
        a = np.array(t["stim"][k]) - t["stim"][k][0]
        b = np.array(t["ctrl"][k]) - t["ctrl"][k][0]
        tr[k] = {
            "unit": "mV" if k == "astro_vm" else ("uM" if k == "astro_K" else "mM"),
            "stim_end": float(scale * a[-1]),
            "ctrl_end": float(scale * b[-1]),
            "spike_end": float(scale * (a - b)[-1]),
            "spike_max": float(scale * (a - b).max()),
            "spike_max_t_ms": float(t["stim"]["t_ms"][int((a - b).argmax())]),
        }
    res["traces_rise"] = tr
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])

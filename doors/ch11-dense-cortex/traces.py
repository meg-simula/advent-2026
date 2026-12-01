"""Time traces across compartments from the Ch.11 checkpoints, for the
coupling card: the axon's membrane potential, extracellular K+ next to the
stimulated stretch, the astrocyte's membrane potential and its K+ (cell 100).
All are averages over the relevant membrane or volume vertices (the run's own
point readouts are unreliable on this mesh).

Usage (knp-emi-cgx env, serial):
    python traces.py <results dir>   # writes <results dir>/traces.json
"""

import json
import sys

import adios4dolfinx as a4d
import basix.ufl
import dolfinx
import numpy as np
from mpi4py import MPI
from scipy.spatial import cKDTree

AXON, ASTRO, ECS = 56, 100, 1
NM = 1e-9


def main(results: str) -> None:
    f = f"{results}/checkpoints"
    mesh = a4d.read_mesh(f, comm=MPI.COMM_WORLD)
    ct = a4d.read_meshtags(f, mesh, meshtag_name="ct")
    mesh.geometry.x[:] /= NM
    V = dolfinx.fem.functionspace(
        mesh, basix.ufl.element("Lagrange", mesh.basix_cell(), 1)
    )
    x = V.tabulate_dof_coordinates()

    def dofs(tag):
        return dolfinx.fem.locate_dofs_topological(V, 3, ct.find(tag))

    axon, astro, ecs = dofs(AXON), dofs(ASTRO), dofs(ECS)
    axon_m, astro_m = np.intersect1d(axon, ecs), np.intersect1d(astro, ecs)
    stim_m = axon_m[(x[axon_m, 0] > 1150) & (x[axon_m, 0] < 1250)]
    d, _ = cKDTree(x[stim_m]).query(x[ecs])
    near = ecs[d < 300]  # extracellular space within 300 nm of the stimulated stretch

    u = {n: dolfinx.fem.Function(V) for n in ("phi_i", "phi_e", "K_e", "K_i")}
    out = {k: [] for k in ("t_ms", "axon_vm", "gap_K", "astro_vm", "astro_K")}
    for s in range(201):
        for n, fn in u.items():
            a4d.read_function(f, fn, time=s, name=n)
        pi, pe, Ke, Ki = (u[n].x.array for n in ("phi_i", "phi_e", "K_e", "K_i"))
        out["t_ms"].append(round(s * 0.025, 4))
        out["axon_vm"].append(float(1e3 * (pi[axon_m] - pe[axon_m]).mean()))
        out["gap_K"].append(float(Ke[near].mean()))
        out["astro_vm"].append(float(1e3 * (pi[astro_m] - pe[astro_m]).mean()))
        out["astro_K"].append(float(Ki[astro].mean()))
    with open(f"{results}/traces.json", "w") as fh:
        json.dump(out, fh)
    for k, values in out.items():
        if k != "t_ms":
            v = np.array(values)
            print(
                f"{k:9s} {v[0]:10.4f} -> min {v.min():10.4f} max {v.max():10.4f} end {v[-1]:10.4f}"
            )


if __name__ == "__main__":
    main(sys.argv[1])

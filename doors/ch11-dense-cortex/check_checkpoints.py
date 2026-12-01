"""Check the Ch.11 single-AP run against the chapter, from the checkpoints.

The code's own point readouts are unreliable on the regenerated mesh (two of
the chapter's coordinates land in other cells, and one ICS readout comes out as
an extrapolation), so this reads the full solution fields written by the run
(adios4dolfinx) and summarises them per cell instead:

- stimulated axon (cell 56): K_i, Na_i, and the membrane potential phi_i - phi_e
  on its membrane vertices;
- glial cell 100 (the astrocyte next to the axon): membrane potential;
- extracellular K_e: maximum, and mean within 0.5 um of the stimulus region;
- the chapter's point coordinates, evaluated in serial on the mesh scaled back
  to nm (at metre scale DOLFINx 0.9's point search picks wrong cells on this
  nm-sized mesh, which is what made the run's own readouts unreliable).

Usage (in the knp-emi-cgx env, serial):
    python check_checkpoints.py <results dir> [time steps ...]
"""

import sys

import adios4dolfinx as a4d
import basix.ufl
import dolfinx
import numpy as np
import scifem
from mpi4py import MPI
from scipy.spatial import cKDTree

AXON, GLIA, ECS = 56, 100, 1
NM = 1e-9  # the code scales the mesh (nm) to metres: mesh_conversion_factor
ICS_POINTS = np.array([[1200, 3102, 3497], [1200, 3302, 3476]], dtype=float)  # nm
ECS_POINTS = np.array([[1200, 3113, 3607], [1200, 1334, 3934]], dtype=float)


def cell_dofs(V, ct, tag):
    return dolfinx.fem.locate_dofs_topological(V, ct.dim, ct.find(tag))


def main(results: str, steps: list[int]) -> None:
    fname = f"{results}/checkpoints"
    mesh = a4d.read_mesh(fname, comm=MPI.COMM_WORLD)
    ct = a4d.read_meshtags(fname, mesh, meshtag_name="ct")
    mesh.geometry.x[:] /= NM  # back to nm, so point evaluation works
    V = dolfinx.fem.functionspace(
        mesh, basix.ufl.element("Lagrange", mesh.basix_cell(), 1)
    )
    x = V.tabulate_dof_coordinates()

    axon, glia, ecs = (cell_dofs(V, ct, t) for t in (AXON, GLIA, ECS))
    axon_m = np.intersect1d(axon, ecs)  # axon membrane vertices
    glia_m = np.intersect1d(glia, ecs)
    # ECS within 0.5 um of the axon's stimulated membrane (x in 1.15..1.25 um)
    stim_m = axon_m[(x[axon_m, 0] > 1150) & (x[axon_m, 0] < 1250)]
    dist, _ = cKDTree(x[stim_m]).query(x[ecs])
    near = ecs[dist < 500]
    print(
        f"dofs: axon {len(axon)} (membrane {len(axon_m)}), glia {len(glia)} (membrane {len(glia_m)}), "
        f"ECS {len(ecs)}, ECS near stimulus {len(near)}"
    )

    f = {n: dolfinx.fem.Function(V) for n in ("K_i", "Na_i", "phi_i", "K_e", "phi_e")}
    print(
        f"{'step':>4} {'t[ms]':>6} | {'axon K_i':>17} {'axon Na_i':>17} {'axon phi_m':>11} | "
        f"{'glia phi_m':>10} | {'K_e max':>7} {'K_e near':>8} | point readouts (serial)"
    )
    for s in steps:
        for n, u in f.items():
            a4d.read_function(fname, u, time=s, name=n)
        K_i, Na_i, phi_i, K_e, phi_e = (
            f[n].x.array for n in ("K_i", "Na_i", "phi_i", "K_e", "phi_e")
        )
        vm_axon = 1e3 * (phi_i[axon_m] - phi_e[axon_m]).mean()
        vm_glia = 1e3 * (phi_i[glia_m] - phi_e[glia_m]).mean()
        pi = scifem.evaluate_function(f["K_i"], ICS_POINTS).ravel()
        pe = scifem.evaluate_function(f["K_e"], ECS_POINTS).ravel()
        print(
            f"{s:>4} {s * 0.025:>6.3f} | {K_i[axon].mean():7.2f} ({K_i[axon].min():6.1f}..{K_i[axon].max():5.1f}) "
            f"{Na_i[axon].mean():6.2f} ({Na_i[axon].min():5.1f}..{Na_i[axon].max():5.1f}) {vm_axon:9.2f}   | "
            f"{vm_glia:9.3f}  | {K_e[ecs].max():7.3f} {K_e[near].mean():8.4f} | "
            f"K_i {pi.round(2)}  K_e {pe.round(3)}"
        )


if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2:]] or [0, 32, 120, 200])

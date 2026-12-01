"""eX3 vs workstation: the door's run, first 20 steps (0.5 ms).

Reads both checkpoints on the workstation run's mesh (adios4dolfinx maps
each to the original ordering, so the ranks' partitions don't matter) and
prints the largest difference per field and step, relative to the field's
range. Usage: python ex3/ident_check.py <workstation results> <eX3 results>
"""

import sys

import adios4dolfinx as a4d
import basix.ufl
import dolfinx
import numpy as np
from mpi4py import MPI

FIELDS = ("phi_i", "phi_e", "K_i", "K_e", "Na_i", "Na_e")


def main(a: str, b: str) -> None:
    fa, fb = f"{a}/checkpoints", f"{b}/checkpoints"
    mesh = a4d.read_mesh(fa, comm=MPI.COMM_WORLD)
    V = dolfinx.fem.functionspace(
        mesh, basix.ufl.element("Lagrange", mesh.basix_cell(), 1)
    )
    ua, ub = dolfinx.fem.Function(V), dolfinx.fem.Function(V)
    worst = 0.0
    for s in (1, 5, 10, 20):
        row = []
        for n in FIELDS:
            a4d.read_function(fa, ua, time=s, name=n)
            a4d.read_function(fb, ub, time=s, name=n)
            x, y = ua.x.array, ub.x.array
            rel = np.abs(x - y).max() / max(np.ptp(x), 1e-30)
            worst = max(worst, rel)
            row.append(f"{n} {rel:.1e}")
        print(f"step {s:3d}: " + ", ".join(row))
    print(f"largest relative difference {worst:.2e}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

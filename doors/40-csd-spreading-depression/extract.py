"""Read the Model A run (door_run.py) through the authors' Plotter reader and
write the space-time fields for the frames: every saved second, on the 8001
mesh vertices (volume fractions, DG0 per cell, on the 8000 cell midpoints).

Run in the FEniCS 2019.1.0 environment (run.sh's), cwd = the run directory,
the code directory on PYTHONPATH:
    python extract.py <n_seconds> [out.npz]
Fields (Plotter order): 0 alpha_N, 1 alpha_G, 2-4 Na_N/G/E, 5-7 K_N/G/E,
8-10 Cl_N/G/E, 11-13 Glu_N/G/E, 14-16 phi_N/G/E (V).
"""

import sys

import numpy as np
from dolfin import Constant, IntervalMesh
from plotter import Plotter
from problems import Problem

KEEP = {
    "alpha_N": 0,
    "alpha_G": 1,
    "Na_E": 4,
    "K_E": 7,
    "Cl_E": 10,
    "Glu_E": 13,
    "phi_N": 14,
    "phi_G": 15,
    "phi_E": 16,
}


def main():
    n_sec = int(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else "fields.npz"
    mesh = IntervalMesh(8000, 0, 0.01)
    problem = Problem(mesh, "near(x[0], 0.01)", Constant(0.0), Constant(0.0))
    P = Plotter(problem, "results/data/stim_excitatory_fluxes/")
    x_v = P.mesh.coordinates()[:, 0].copy()  # mm
    data = {k: [] for k in KEEP}
    x_dg = None
    for n in range(n_sec + 1):
        try:
            for k, i in KEEP.items():
                f = P.read_from_file(n, i)
                if i < 2:  # DG0: one value per cell, in dof order
                    if x_dg is None:
                        x_dg = f.function_space().tabulate_dof_coordinates()[:, 0]
                    data[k].append(f.vector().get_local().copy())
                else:  # CG1: values in vertex order
                    data[k].append(f.compute_vertex_values().copy())
        except RuntimeError:
            print(f"[extract] stopped at {n} s (not written yet)", flush=True)
            for k in data:
                data[k] = data[k][:n]
            break
    t = np.arange(len(data["K_E"]), dtype=float)
    order = np.argsort(x_dg)  # DG0 dofs sorted along x (mm)
    x_c = x_dg[order]
    arr = {k: np.array(v, dtype=np.float32) for k, v in data.items()}
    for k in ("alpha_N", "alpha_G"):
        arr[k] = arr[k][:, order]
    vorder = np.argsort(x_v)
    for k, i in KEEP.items():
        if i >= 2:
            arr[k] = arr[k][:, vorder]
    np.savez_compressed(
        out,
        t=t,
        x_vertex=np.sort(x_v),
        x_cell=x_c,
        alpha_N_init=float(problem.alpha_N_init),
        alpha_G_init=float(problem.alpha_G_init),
        **arr,
    )
    print(f"[extract] {len(t)} seconds -> {out}", flush=True)


if __name__ == "__main__":
    main()

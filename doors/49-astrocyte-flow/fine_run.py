"""The first seconds of M2 with fine output, to see the order in which the
coupled fields respond when the neurons start firing (10 s).

The same setup as the authors' run_model() (reproduce_main_results.py:
N = 400 on 300 um, dt = 1 ms, the reproduction script's input 9.15e-7
mol/(m^2 s), stimulus 10-210 s) and the authors' Model and Solver, unchanged.
Only the output spacing differs: the solver saves every second for the
constant stimulus and every time step otherwise (solve_system), so the
solver's own stim_protocol flag is set to save every step; the model keeps
the constant stimulus. Results go to ../results/data/M2_fine/ relative to
the working directory (one snapshot per ms, the first at t = 0).

Usage (as door_run.py): cd doors/49-astrocyte-flow/work && python ../fine_run.py [Tstop]
"""

import os
import sys
import time

import dolfin as df
from ffian import flow_model


def main():
    tstop = float(sys.argv[1]) if len(sys.argv) > 1 else 25.0
    N, L = 400, 3.0e-4
    mesh = df.IntervalMesh(N, 0, L)
    t_PDE = df.Constant(0.0)
    model = flow_model.Model("M2", mesh, L, t_PDE, 9.15e-7, 10, 210, "constant")
    path = "../results/data/M2_fine/"
    os.makedirs(path, exist_ok=True)
    S = flow_model.Solver(model, 1e-3, tstop)
    S.stim_protocol = "every step"  # the solver's save spacing only
    t0 = time.time()
    S.solve_system(path_results=path)
    print(f"[fine_run] M2 to {tstop:g} s: {time.time() - t0:.0f} s wall", flush=True)


if __name__ == "__main__":
    main()

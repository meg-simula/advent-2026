"""Ellingsrud et al., eNeuro 2022: the paper's Model A (wild type, CSD
triggered by excitatory fluxes) with the published code, unchanged.

This is run_CSD_simulation.py's own setup (mesh N = 8000 on 0-10 mm,
dt = 3.125 ms, the authors' Solver with the Godunov splitting, results every
second) for its problem B ("stim_excitatory_fluxes", the class `Problem`),
which is the paper's Model A, followed by the authors' Plotter calls (wave
speed, durations, amplitudes, space and time plots). Only the scenario list
is reduced to this one run, and LaTeX is switched off in the plots (no TeX in
this environment). The end time can be shortened for a smoke test.

Usage (cwd = the run directory; the code directory on PYTHONPATH):
    python door_run.py [Tstop in s, default 201]
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from dolfin import Constant, IntervalMesh
from plotter import Plotter
from problems import Problem
from solver_BDF2 import Solver

plt.rc("text", usetex=False)  # the authors' plotter turns LaTeX on at import


def main():
    tstop = int(sys.argv[1]) if len(sys.argv) > 1 else 201
    # run_CSD_simulation.py, unchanged values
    N = 8000
    L = 0.01
    mesh = IntervalMesh(N, 0, L)
    boundary_point = f"near(x[0], {L:g})"
    dt_value = 3.125e-3
    problem = Problem(mesh, boundary_point, Constant(0.0), Constant(0.0))
    path = "stim_excitatory_fluxes/"
    path_data = "results/data/" + path
    os.makedirs(path_data, exist_ok=True)
    S = Solver(problem, dt_value, tstop)
    S.solve_system_godenov(path_results=path_data)

    path_figs = "results/figures/" + path
    os.makedirs(path_figs, exist_ok=True)
    P = Plotter(problem, path_data)
    P.init_wavespeed()
    P.init_duration()
    for n in np.arange(tstop):
        n = int(n)
        P.get_wavespeed(n)
        P.get_duration(n)
    speeds = P.save_wavespeed(path_figs)
    P.save_duration(path_figs)
    if speeds:
        print(
            f"[door] mean wave speed {sum(speeds) / len(speeds):.2f} mm/min "
            f"(range {min(speeds):.2f}-{max(speeds):.2f}, {len(speeds)} intervals)",
            flush=True,
        )
    if tstop >= 60:
        P.make_spaceplot(path_figs, 60)
    if tstop >= 201:
        P.make_timeplot(path_figs, 201)


if __name__ == "__main__":
    main()

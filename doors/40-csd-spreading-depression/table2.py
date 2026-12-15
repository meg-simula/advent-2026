"""The paper's Table 2 amplitudes from the full Model A run, with the authors'
own Plotter: make_amplitude at t = 60 s (the paper: amplitudes are "the
maximal spatial difference ... (sampled at t = 60 s)"), and the wave front at
60 s by the Plotter's criterion (the paper: "the wave front has reached
5.25 mm after 60 s"). The durations come from the run itself (the Plotter's
duration.txt) and the mean wave speed from its log.

Run in the FEniCS 2019.1.0 environment, cwd = the run directory, the code
directory on PYTHONPATH (as extract.py):
    python table2.py <out dir>
"""

import sys
from pathlib import Path

from dolfin import Constant, IntervalMesh
from plotter import Plotter
from problems import Problem


def main():
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mesh = IntervalMesh(8000, 0, 0.01)
    problem = Problem(mesh, "near(x[0], 0.01)", Constant(0.0), Constant(0.0))
    P = Plotter(problem, "results/data/stim_excitatory_fluxes/")
    P.make_amplitude(str(out) + "/", 60)  # writes amplitude.txt
    phi_N = P.read_from_file(60, 14, scale=1.0e3).compute_vertex_values()
    x = P.mesh.coordinates()[:, 0]
    j = int(phi_N.argmax())
    print((out / "amplitude.txt").read_text())
    print(f"wave front at 60 s: {x[j]:.3f} mm (phi_N {phi_N[j]:.1f} mV)")


if __name__ == "__main__":
    main()

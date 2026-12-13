"""Vinje et al., Fluids Barriers CNS 2023: can the paper's own estimation of
the diffusion enhancement alpha and the clearance rate r recover them from the
synthetic twin's data, made with known values (twin.py: alpha = 3.5 in grey
matter, r = 0.186 per hour everywhere)?

Runs the paper's diffusion_reaction_simulations/optimal_ra.py, unchanged (with
--dti, as the paper's runs), on the twin's three snapshots at 6, 24 and 48 h
after injection (c0_obs, c1_obs, c2_obs) in place of MRI images. From outside
the script, three things change:

- the data reader: the script's MRI_Measurements reads concentration images
  (.mgz) of a patient; here a reader with the same interface hands it the
  twin's snapshots, keyed by their time after injection in seconds;
- a log of every evaluation of the objective (evaluations.csv: evaluation,
  alpha, r in 1/s, the objective) and of every accepted iterate
  (iterations.csv: iteration, the evaluation, alpha, r, the objective, time);
  the script itself appends alpha and r at each iteration to
  alpha_during_optim.txt and r_d_during_optim.txt;
- nothing else: the model, bounds, time stepping and the boundary data (the
  snapshots interpolated linearly in time, from zero at injection) are the
  script's own.

With --trim-tape, the recorded computation (dolfin-adjoint's tape) is cut to
what the objective depends on (pyadjoint's Tape.optimize_for_functionals)
before the optimiser starts. The script also records two things the objective
does not use: at every time step, the tracer projected onto the mesh for its
output files (a fresh LU factorisation each step), and its reference run
without enhancement and clearance (alpha 1, r 0), made after the objective.
Every evaluation of the objective replays the whole tape, so these would run
again each time. The objective and its gradient are the same either way.

Usage (in the twin's container, the data from twin.py --data-only):
    python3 fit_ra.py --data <twin data dir> --out <dir> [--iters N] [--iter-k K]
                      [--trim-tape]
"""

import argparse
import csv
import os
import runpy
import sys
import time

CODE = "/code/diffusion_reaction_simulations"
MESH = "/meshes/4/parenchyma32_with_DTI.h5"
SNAPSHOTS = {6.0: "c0_obs", 24.0: "c1_obs", 48.0: "c2_obs"}  # hours after injection


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True, help="the twin's data folder")
    p.add_argument("--out", required=True)
    p.add_argument("--iters", type=int, default=100, help="L-BFGS-B iterations")
    p.add_argument(
        "--iter-k", type=int, default=96, help="time steps over 48 h (96: 30 min)"
    )
    p.add_argument(
        "--alpha-init",
        type=float,
        default=1.0,
        help="start: extracellular diffusion (the script's default: 3)",
    )
    p.add_argument(
        "--r-init",
        type=float,
        default=1e-7,
        help="1/s; start: no clearance, at the script's lower bound 1e-7 (its "
        "default: 1e-5)",
    )
    p.add_argument(
        "--forward",
        nargs=2,
        type=float,
        metavar=("ALPHA", "R"),
        help="only the forward run at these values (the script's --alpha and "
        "--reaction_rate; its objective in export/fit/params, j_d_final)",
    )
    p.add_argument(
        "--trim-tape",
        action="store_true",
        help="replay only what the objective depends on (same objective and "
        "gradient, without the output projections and the reference run)",
    )
    args = p.parse_args()

    # a patient folder as the script expects it: <files>/<pat>/mesh/<mesh>
    # and <files>/<pat>/<concfolder>/ (empty: the reader below supplies the data)
    files = os.path.join(args.out, "patients")
    os.makedirs(os.path.join(files, "twin", "mesh"), exist_ok=True)
    os.makedirs(os.path.join(files, "twin", "FIGURES_CONC"), exist_ok=True)
    link = os.path.join(files, "twin", "mesh", os.path.basename(MESH))
    if not os.path.exists(link):
        os.symlink(MESH, link)

    sys.path.insert(0, CODE)
    import measurements
    from dolfin import HDF5File

    # dolfin-adjoint's Function, as the script's own reader makes them
    # (measurements.py imports dolfin and then dolfin_adjoint with *)
    Function = measurements.Function

    class TwinMeasurements(measurements.Measurements):
        """MRI_Measurements' interface, with the twin's snapshots as the data."""

        def __init__(self, params, data_filter=None, print_message=True, **kwargs):
            super().__init__(**kwargs)
            self.params = params
            self.time_filename_mapping = {
                self.timeformat(h * 3600.0): name for h, name in SNAPSHOTS.items()
            }
            self.measurements = {}

        def timeformat(self, t):
            return format(t, ".2f")

        def get_measurement(self, t):
            key = self.timeformat(float(t))
            if key not in self.measurements:
                name = self.time_filename_mapping[key]
                u = Function(self.function_space)
                mesh = self.function_space.mesh()
                f = HDF5File(
                    mesh.mpi_comm(), os.path.join(args.data, name + ".h5"), "r"
                )
                f.read(u, "/function")
                f.close()
                self.measurements[key] = u
            return self.measurements[key]

        def measurement_points(self):
            return sorted(float(k) for k in self.time_filename_mapping)

    measurements.MRI_Measurements = TwinMeasurements

    # the logs, from outside the script
    import dolfin_adjoint
    import pyadjoint
    from pyadjoint.reduced_functional import ReducedFunctional

    t0 = time.time()
    state = {"evaluations": 0, "iterations": 0, "last": None}
    ev_log = os.path.join(args.out, "evaluations.csv")
    it_log = os.path.join(args.out, "iterations.csv")
    with open(ev_log, "w") as f:
        csv.writer(f).writerow(("evaluation", "alpha", "r_per_s", "j"))
    with open(it_log, "w") as f:
        csv.writer(f).writerow(
            ("iteration", "evaluation", "alpha", "r_per_s", "j", "seconds")
        )

    def scalar(c):
        return float(c.values()[0])

    published_call = ReducedFunctional.__call__

    def call(self, values):
        j = published_call(self, values)
        state["evaluations"] += 1
        a, r = (scalar(v) for v in values)
        state["last"] = (state["evaluations"], a, r, float(j))
        with open(ev_log, "a") as f:
            csv.writer(f).writerow(state["last"])
        return j

    ReducedFunctional.__call__ = call

    def trim(rf):
        """Keep only the tape's blocks that the objective depends on."""
        before = len(rf.tape.get_blocks())
        rf.tape.optimize_for_functionals([rf.functional])
        print(f"tape trimmed: {before} -> {len(rf.tape.get_blocks())} blocks")

    if args.trim_tape:
        published_init = ReducedFunctional.__init__

        def init(self, *a, **kw):
            published_init(self, *a, **kw)
            trim(self)  # before the script's first evaluation

        ReducedFunctional.__init__ = init
    published_minimize = dolfin_adjoint.minimize

    def minimize(*a, **kw):
        if args.trim_tape:
            trim(a[0])  # again: the reference run was recorded after the objective
        script_cb = kw.get("callback")

        def callback(xk):
            if script_cb is not None:
                script_cb(xk)
            state["iterations"] += 1
            ev, alpha, r, j = state["last"]
            with open(it_log, "a") as f:
                csv.writer(f).writerow(
                    (state["iterations"], ev, alpha, r, j, round(time.time() - t0, 1))
                )

        kw["callback"] = callback
        return published_minimize(*a, **kw)

    dolfin_adjoint.minimize = minimize
    pyadjoint.minimize = minimize

    # the script, unchanged, with the paper's DTI setting
    sys.argv = [
        "optimal_ra.py",
        "--pat",
        "twin",
        "--path_to_files",
        files,
        "--mesh",
        os.path.basename(MESH),
        "--concfolder",
        "FIGURES_CONC",
        "--dti",
        "--iter_k",
        str(args.iter_k),
        "--iters",
        str(args.iters),
        "--alpha_init",
        str(args.alpha_init),
        "--r_d_init",
        str(args.r_init),
        "--exportpath",
        os.path.join(args.out, "export"),
        "--outfolder",
        "fit",
    ]
    if args.forward:
        sys.argv += [
            "--alpha",
            str(args.forward[0]),
            "--reaction_rate",
            str(args.forward[1]),
        ]
    os.chdir(CODE)
    runpy.run_path(os.path.join(CODE, "optimal_ra.py"), run_name="__main__")


if __name__ == "__main__":
    main()

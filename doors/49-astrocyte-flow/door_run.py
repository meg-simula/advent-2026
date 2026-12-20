"""One model scenario of Sætra, Ellingsrud & Rognes (PLoS Comput Biol
2023), run with the authors' own run_model() from the reproduction code
(github.com/martejulie/fluid-flow-in-astrocyte-networks-analysis @ fbc8037,
src/reproduce_main_results.py) and the ffian package
(github.com/martejulie/fluid-flow-in-astrocyte-networks @ 99bfe16).

The input strengths are the reproduction script's (M1 8.0e-7, M2 9.15e-7,
M3 9.05e-7 mol/(m^2 s)); mesh (N = 400 on 300 um), dt = 1 ms, stimulus
10-210 s and Tstop as in the script. Nothing is changed; results are written
by the authors' solver (HDF5, one snapshot per second) to
../results/data/<scenario>/ relative to the working directory.

Usage (env with fenics-dolfin 2019.1 and ffian; PYTHONNOUSERSITE=1):
    cd doors/49-astrocyte-flow/work && python ../door_run.py M2 [Tstop]
"""

import os
import sys
import time

sys.path.insert(
    0,
    os.environ.get(
        "ANALYSIS_SRC",
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "../../external/fluid-flow-in-astrocyte-networks-analysis/src",
        ),
    ),
)
from reproduce_main_results import run_model

J_IN = {"M1": 8.0e-7, "M2": 9.15e-7, "M3": 9.05e-7}


def main():
    model_v = sys.argv[1]
    tstop = int(sys.argv[2]) if len(sys.argv) > 2 else 250
    t0 = time.time()
    run_model(model_v, J_IN[model_v], tstop, 10, 210)
    print(
        f"[door_run] {model_v} to {tstop} s: {time.time() - t0:.0f} s wall", flush=True
    )


if __name__ == "__main__":
    main()

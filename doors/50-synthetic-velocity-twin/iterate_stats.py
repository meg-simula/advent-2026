"""The flow fit's iterates in numbers: for every saved evaluation of the paper's
flow identification (opts/opt_phi_<k>.h5, the flow in mm/h), the volume-mean
speed (the integral of |phi| over the brain by a degree-2 quadrature rule per
cell, as twin.flow_metrics), the median, the 90th percentile and the largest
vertex speed, in um/min, with the accepted iterate it belongs to (iterations.csv). Writes
iterate_stats.csv.

Usage (in the twin's container, or any Python with h5py and NumPy):
    python3 iterate_stats.py --run <flow run dir> --mesh <mesh .h5> --out <dir>
"""

import argparse
import csv
import os
import re
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fields

UM_PER_MIN = 0.06  # 1 um/min in mm/h (the solver's units)
# degree-2 rule on a tetrahedron: 4 points, equal weights (barycentric coordinates)
A, B = 0.5854101966249685, 0.1381966011250105
QUAD = np.array([[A, B, B, B], [B, A, B, B], [B, B, A, B], [B, B, B, A]])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, help="the flow run (opts/, iterations.csv)")
    p.add_argument("--mesh", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    with h5py.File(args.mesh, "r") as f:
        X = f["mesh/coordinates"][:]
        T = f["mesh/topology"][:].astype(np.int64)
    e1, e2, e3 = (X[T[:, i]] - X[T[:, 0]] for i in (1, 2, 3))
    vol = np.abs(np.einsum("ij,ij->i", e1, np.cross(e2, e3))) / 6.0
    accepted = {}
    log = os.path.join(args.run, "iterations.csv")
    if os.path.isfile(log):
        with open(log) as f:
            for r in csv.DictReader(f):
                accepted[int(r["evaluation"])] = (int(r["iteration"]), float(r["j"]))
    opts = os.path.join(args.run, "opts")
    ks = sorted(
        int(m.group(1))
        for m in (re.match(r"opt_phi_(\d+)\.h5$", n) for n in os.listdir(opts))
        if m
    )
    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "iterate_stats.csv")
    with open(out, "w") as f:
        w = csv.writer(f)
        w.writerow(("evaluation", "iteration", "j", "mean", "median", "p90", "max"))
        for k in ks:
            try:
                phi = fields.vertex_values(
                    os.path.join(opts, f"opt_phi_{k}.h5"), T, ncomp=3
                )
            except (OSError, KeyError) as e:  # e.g. a file still being copied
                print(f"evaluation {k}: skipped ({e})")
                continue
            sp = np.linalg.norm(phi, axis=1) / UM_PER_MIN
            pc = phi[T]  # (cells, 4 vertices, 3)
            at_q = np.linalg.norm(np.einsum("qv,cvi->cqi", QUAD, pc), axis=2)
            mean = float(np.sum(vol * at_q.mean(axis=1)) / vol.sum() / UM_PER_MIN)
            it, j = accepted.get(k, ("", ""))
            w.writerow(
                (
                    k,
                    it,
                    j,
                    round(mean, 4),
                    round(float(np.median(sp)), 4),
                    round(float(np.percentile(sp, 90)), 4),
                    round(float(sp.max()), 3),
                )
            )
    print(f"{len(ks)} evaluations -> {out}")


if __name__ == "__main__":
    main()

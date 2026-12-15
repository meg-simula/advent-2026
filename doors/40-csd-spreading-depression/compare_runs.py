"""Compare two extracted runs (extract.py npz files) field by field:
max |difference| and max |difference| relative to the field's range.

Usage: python compare_runs.py <a.npz> <b.npz>
"""

import sys

import numpy as np


def main():
    a, b = (dict(np.load(p)) for p in sys.argv[1:3])
    n = min(len(a["t"]), len(b["t"]))
    print(f"seconds compared: {n} (a has {len(a['t'])}, b has {len(b['t'])})")
    worst = 0.0
    for k in (
        "alpha_N",
        "alpha_G",
        "Na_E",
        "K_E",
        "Cl_E",
        "Glu_E",
        "phi_N",
        "phi_G",
        "phi_E",
    ):
        x, y = a[k][:n].astype(float), b[k][:n].astype(float)
        diff = np.abs(x - y).max()
        rng = max(np.abs(x).max(), 1e-30)
        worst = max(worst, diff / rng)
        print(f"  {k:8s} max |a-b| {diff:.3e}   relative {diff / rng:.3e}")
    same_x = np.allclose(a["x_vertex"], b["x_vertex"]) and np.allclose(
        a["x_cell"], b["x_cell"]
    )
    print(f"same coordinates: {same_x}; worst relative difference {worst:.3e}")


if __name__ == "__main__":
    main()

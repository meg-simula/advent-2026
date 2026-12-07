"""All saved steps of a run, compact, for the particle tracing.

From <results>/<case>/C0075_fine_results_f_10_gradp_<g>_phi_0.00/XDMF/u.h5:
the vertex positions (the moving mesh) and velocities at every saved step,
float32, to <out>/full_<case>.npz (t, x, u). The vertex numbering is the
output's own (the same as mesh.npz; checked against its reference
positions).

Usage: python extract_full.py <results dir> <case> <gradient tag> <mesh.npz> <out dir>
"""

import re
import sys
from pathlib import Path

import h5py
import numpy as np


def main():
    res, case, g, mesh, out = sys.argv[1:6]
    d = Path(res) / case / f"C0075_fine_results_f_10_gradp_{g}_phi_0.00" / "XDMF"
    t = np.array(
        [
            float(v)
            for v in re.findall(r'<Time Value="([^"]+)"', (d / "u.xdmf").read_text())
        ]
    )
    x0 = np.load(mesh)["x0"]
    with h5py.File(d / "u.h5", "r") as f:
        assert np.allclose(f["Mesh/0/mesh/geometry"][:], x0)
        x = np.stack([f[f"Mesh/{i}/mesh/geometry"][:] for i in range(len(t))]).astype(
            np.float32
        )
        u = np.stack([f[f"VisualisationVector/{i}"][:] for i in range(len(t))]).astype(
            np.float32
        )
    np.savez(Path(out) / f"full_{case}.npz", t=t, x=x, u=u)
    print(
        case,
        len(t),
        "steps",
        t[0],
        "-",
        t[-1],
        "s; max |u|",
        float(np.abs(u).max()),
        "mm/s",
    )


if __name__ == "__main__":
    main()

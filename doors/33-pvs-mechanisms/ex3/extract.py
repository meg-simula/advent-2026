"""Compact extracts of the door's runs for the frames (run on eX3).

From each case's XDMF/u.h5 (the moving mesh and the vertex velocities at every
step, as the solver wrote them) the last cardiac cycle (t in [0.4, 0.5) s):
vertex positions and velocities, float32, to <out>/<case>.npz. Once, to
<out>/mesh.npz: the tetrahedra, the reference positions (t = 0) and the
boundary triangles with the authors' tags (30 artery wall, 40 outer wall, 23
inlet, 21/22 outlets), mapped from the repo's marker file onto the output's
vertex numbering by position (the marker mesh scaled as the solver does).

Usage: python extract.py <results dir> <repo 3D dir> <out dir>
"""

import re
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

CASES = {"gradp0": "0.0000", "gradp0.1995": "0.1995"}
COORD_FACTOR = 1.2 / 44e-3  # script_C0075.py: coord_factor = 1.2 / L_PVS
T0, T1 = 0.4, 0.5  # s: the last of the five cycles


def times(xdmf):
    return np.array(
        [float(v) for v in re.findall(r'<Time Value="([^"]+)"', xdmf.read_text())]
    )


def main():
    res, repo, out = (Path(a) for a in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    for case, g in CASES.items():
        d = res / case / f"C0075_fine_results_f_10_gradp_{g}_phi_0.00" / "XDMF"
        t = times(d / "u.xdmf")
        sel = np.where((t >= T0 - 1e-9) & (t < T1 - 1e-9))[0]
        with h5py.File(d / "u.h5", "r") as f:
            tets = f["Mesh/0/mesh/topology"][:]
            x0 = f["Mesh/0/mesh/geometry"][:]
            for i in (sel[0], sel[-1]):
                assert np.array_equal(f[f"Mesh/{i}/mesh/topology"][:], tets)
            x = np.stack([f[f"Mesh/{i}/mesh/geometry"][:] for i in sel]).astype(
                np.float32
            )
            u = np.stack([f[f"VisualisationVector/{i}"][:] for i in sel]).astype(
                np.float32
            )
        np.savez(out / f"{case}.npz", t=t[sel], x=x, u=u)
        sp = np.linalg.norm(u, axis=2)
        disp = np.linalg.norm(x - x0[None].astype(np.float32), axis=2)
        print(
            f"{case}: {len(sel)} steps t {t[sel][0]:.3f}-{t[sel][-1]:.3f} s, "
            f"{x0.shape[0]} vertices; speed max {sp.max() * 1e3:.1f} um/s, "
            f"99th pct {np.percentile(sp, 99) * 1e3:.1f} um/s; "
            f"mesh displacement max {disp.max() * 1e3:.3f} um"
        )
        if case == "gradp0":
            mesh = {"tets": tets, "x0": x0}
    # boundary triangles with the authors' tags, on the output's numbering
    with h5py.File(
        repo / "C0075_fine/C0075_clip2_mesh1_0.95_ratio_PVS_mf.h5", "r"
    ) as f:
        gx = f["MeshFunction/0/mesh/geometry"][:] / COORD_FACTOR
        tri = f["MeshFunction/0/mesh/topology"][:]
        val = f["MeshFunction/0/values"][:, 0]
    dist, idx = cKDTree(mesh["x0"]).query(gx)
    print(f"marker vertices -> output vertices: max distance {dist.max():.2e} mm")
    assert dist.max() < 1e-9
    keep = np.isin(val, (21, 22, 23, 30, 40))
    np.savez(
        out / "mesh.npz",
        tets=mesh["tets"],
        x0=mesh["x0"],
        tri=idx[tri[keep]],
        tag=val[keep],
    )
    print(
        "boundary triangles:",
        {int(k): int((val[keep] == k).sum()) for k in np.unique(val[keep])},
    )


if __name__ == "__main__":
    main()

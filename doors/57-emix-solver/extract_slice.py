"""Every computed field of a run on one cut through the tissue, every
saved step, as one small file for the door's frames.

EMIx writes, per mesh vertex and saved step, the intracellular and
extracellular Na+, K+, Cl- concentrations (mM) and potentials (V)
(intra_ion-k / extra_ion-k, k = 0..3). Here the extracellular space (tag 1)
and the cells (tags 2, 3) are cut separately by the plane z = z0 (the middle of
the block unless given), and each field is sampled on the cut (VTK's linear
interpolation in the cut tetrahedra). Written: the cut's points and triangles
per region, its cell tags, the times and the fields per step (float32;
potentials in mV).

Usage: python extract_slice.py <run dir> <out.npz> [z0 in um]   (h5py, pyvista)
"""

import sys
from pathlib import Path

import h5py
import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_membrane import steps

NAMES = ["Na", "K", "Cl", "phi"]


def main(run, out, z0=None):
    run = Path(run)
    with h5py.File(run / "subdomains.h5", "r") as f:
        tags = f["MeshFunction/0/values"][:].ravel().astype(np.int64)
    with h5py.File(run / "solution.h5", "r") as f:
        tets = f["Mesh/0/mesh/topology"][:].astype(np.int64)
        xyz = f["Mesh/0/mesh/geometry"][:]
    z0 = 0.5 * (xyz[:, 2].min() + xyz[:, 2].max()) if z0 is None else 1e-6 * z0
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, xyz)
    grid.cell_data["tag"] = tags
    region = {
        "extra": grid.extract_cells(np.flatnonzero(tags == 1)),
        "intra": grid.extract_cells(np.flatnonzero(tags != 1)),
    }
    ids = {k: g.point_data["vtkOriginalPointIds"] for k, g in region.items()}
    res = {"z0_um": 1e6 * z0}
    cuts = {}
    for k, g in region.items():
        g.point_data["probe"] = np.zeros(g.n_points)
        cut = g.slice(normal="z", origin=(0, 0, z0)).triangulate()
        cuts[k] = cut
        res[f"{k}_points"] = (1e6 * cut.points).astype(np.float32)  # um
        res[f"{k}_tri"] = cut.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
        res[f"{k}_tag"] = cut.cell_data["tag"].astype(np.int16)
        print(k, cut.n_points, "points,", cut.n_cells, "triangles on the cut")
    times, vals = [], {f"{k}_{n}": [] for k in region for n in NAMES}
    with h5py.File(run / "solution.h5", "r") as f:
        for t, attrs in steps(run / "solution.xdmf"):
            times.append(t)
            for k, g in region.items():  # all four fields, one cut per region
                for j, n in enumerate(NAMES):
                    g.point_data[n] = f[attrs[f"{k}_ion-{j}"]][:].ravel()[ids[k]]
                c = g.slice(normal="z", origin=(0, 0, z0)).triangulate()
                assert c.n_points == cuts[k].n_points
                for n in NAMES:
                    s = c.point_data[n] * (1000.0 if n == "phi" else 1.0)
                    vals[f"{k}_{n}"].append(s.astype(np.float32))
            print(f"\r  t = {1000 * t:.2f} ms", end="", flush=True)
    print()
    res["t"] = np.array(times)
    for key, v in vals.items():
        res[key] = np.array(v)
        print(key, f"{res[key].min():.3f} .. {res[key].max():.3f}")
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else None)

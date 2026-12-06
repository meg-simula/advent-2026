"""The outer surface of the tissue block (the extracellular space's outer
boundary) of a run's mesh, for a wireframe outline in the door's frames: the
tetrahedron faces that belong to one cell only.

Usage: python extract_boundary.py <run dir> <out.npz>   (h5py, numpy)
"""

import sys
from pathlib import Path

import h5py
import numpy as np


def main(run, out):
    run = Path(run)
    with h5py.File(run / "solution.h5", "r") as f:
        tets = f["Mesh/0/mesh/topology"][:].astype(np.int64)
        xyz = f["Mesh/0/mesh/geometry"][:]
    n = len(xyz)
    faces = np.concatenate(
        [tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]
    )
    faces.sort(axis=1)
    key = (faces[:, 0] * n + faces[:, 1]) * n + faces[:, 2]
    _, first, counts = np.unique(key, return_index=True, return_counts=True)
    outer = faces[first[counts == 1]]
    verts, inv = np.unique(outer, return_inverse=True)
    print(f"{len(outer)} outer triangles, {len(verts)} vertices")
    np.savez_compressed(
        out,
        points=(1e6 * xyz[verts]).astype(np.float32),  # um
        tri=inv.reshape(-1, 3).astype(np.int32),
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

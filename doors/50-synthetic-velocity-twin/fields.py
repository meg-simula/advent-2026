"""Read the twin's saved FEniCS functions (HDF5File, /function) as vertex
values on the example mesh, for the frames. CG1 scalars: local dof i of a cell
is its vertex i; CG1 vectors: dofs blocked by component (x of the 4 vertices,
then y, then z)."""

from pathlib import Path

import h5py
import numpy as np

# the repository's copy of the example mesh, for mesh(); where this file is
# used on its own (e.g. iterate_stats.py on eX3) the mesh is passed explicitly
_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
MESH = (
    ROOT
    / "external/braintransport-meshes-zenodo/example_meshes/4/parenchyma32_with_DTI.h5"
)


def mesh():
    with h5py.File(MESH, "r") as f:
        return f["mesh/coordinates"][:], f["mesh/topology"][:].astype(np.int64)


def vertex_values(path, topo, ncomp=1, group="function"):
    with h5py.File(path, "r") as f:
        g = f[group]
        vec = g["vector_0"][:]
        cells = g["cells"][:].astype(np.int64)
        cd = g["cell_dofs"][:].astype(np.int64)
        x = g["x_cell_dofs"][:].astype(np.int64)
    nv = topo.max() + 1
    out = np.zeros((nv, ncomp))
    per = 4 * ncomp
    assert np.all(np.diff(x) == per), "unexpected dofs per cell"
    dofs = cd.reshape(-1, per)
    verts = topo[cells]  # (ncells, 4)
    for c in range(ncomp):
        out[verts.ravel(), c] = vec[dofs[:, 4 * c : 4 * c + 4].ravel()]
    return out[:, 0] if ncomp == 1 else out

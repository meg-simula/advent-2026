"""The membrane potential on the cell surfaces of a run's output, every
saved step, as one small file for the door's frames.

EMIx writes the solution per mesh vertex (solution.xdmf/.h5: intra_ion-k and
extra_ion-k, k = 0..3 for Na, K, Cl and the potential phi). The membranes are
the faces between an intracellular cell (tag != 1) and the extracellular space
(tag 1) in subdomains.h5; on their vertices the membrane potential is
phi_i - phi_e (mV), and the extracellular K+ next to it (mM). Written: the
membrane triangles with their cell tag, the vertex positions, the times, the
potential and the extracellular K+ per saved step (float32).

Usage: python extract_membrane.py <run dir> <out.npz>   (h5py, numpy)
"""

import re
import sys
from pathlib import Path

import h5py
import numpy as np


def steps(xdmf):
    """Per saved step: (time, {attribute name: dataset path})."""
    text = Path(xdmf).read_text()
    out = []
    # the first step's grid is named "mesh"; the later ones are plain <Grid>
    for grid in re.split(r"<Grid(?: Name=\"mesh\"[^>]*)?>", text)[1:]:
        if "<Time Value" not in grid:
            continue
        t = float(re.search(r'<Time Value="([^"]+)"', grid).group(1))
        attrs = dict(
            re.findall(
                r'<Attribute Name="([^"]+)".*?\.h5:(/[^<]+)</DataItem>', grid, re.DOTALL
            )
        )
        out.append((t, attrs))
    return out


def main(run, out):
    run = Path(run)
    with h5py.File(run / "subdomains.h5", "r") as f:
        tags = f["MeshFunction/0/values"][:].ravel().astype(np.int64)
        topo_s = f["MeshFunction/0/mesh/topology"][:1000]
    with h5py.File(run / "solution.h5", "r") as f:
        tets = f["Mesh/0/mesh/topology"][:].astype(np.int64)
        xyz = f["Mesh/0/mesh/geometry"][:]
    assert np.array_equal(tets[:1000], topo_s.astype(np.int64)), "mesh orders differ"
    n = len(xyz)
    faces = np.concatenate(
        [tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]
    )
    face_tag = np.tile(tags, 4)
    faces.sort(axis=1)
    key = (faces[:, 0] * n + faces[:, 1]) * n + faces[:, 2]
    order = np.argsort(key, kind="stable")
    key, faces, face_tag = key[order], faces[order], face_tag[order]
    pair = np.flatnonzero(key[1:] == key[:-1])  # interior faces: two cells
    a, b = face_tag[pair], face_tag[pair + 1]
    memb = (a != b) & ((a == 1) | (b == 1))  # a cell against the ECS
    tri = faces[pair[memb]]
    cell = np.where(a[memb] == 1, b[memb], a[memb])
    verts, inv = np.unique(tri, return_inverse=True)
    tri = inv.reshape(-1, 3).astype(np.int32)
    print(
        f"{len(tri)} membrane triangles, {len(verts)} vertices, tags", np.unique(cell)
    )
    times, vm, ke = [], [], []
    with h5py.File(run / "solution.h5", "r") as f:
        for t, attrs in steps(run / "solution.xdmf"):
            phi_i = f[attrs["intra_ion-3"]][:].ravel()[verts]
            phi_e = f[attrs["extra_ion-3"]][:].ravel()[verts]
            times.append(t)
            vm.append((1000 * (phi_i - phi_e)).astype(np.float32))  # V -> mV
            ke.append(f[attrs["extra_ion-1"]][:].ravel()[verts].astype(np.float32))
    vm = np.array(vm)
    print(
        f"{len(times)} steps, t = {times[0]}..{times[-1]} s; vm {vm.min():.1f}..{vm.max():.1f} mV"
    )
    np.savez_compressed(
        out,
        points=xyz[verts].astype(np.float32),
        tri=tri,
        cell=cell.astype(np.int16),
        t=np.array(times),
        vm=vm,
        ke=np.array(ke),
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

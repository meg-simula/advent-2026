"""EMIx Model B (one astrocyte in a 2 um layer of extracellular space): every
computed field on the astrocyte's membrane, every saved step, and the outer
surface of the extracellular layer, as one file for separate renders.

EMIx writes, per mesh vertex and saved step, the intracellular and
extracellular Na+, K+, Cl- concentrations (mM) and potentials (V)
(intra_ion-k / extra_ion-k, k = 0..3). The membrane is the faces between the
astrocyte (tag != 1) and the extracellular space (tag 1); on its vertices both
sides are defined. The outer surface is the faces that belong to one
tetrahedron only. Written (float32; points in um, potentials in mV): the
membrane points and triangles, the outer points and triangles, the times and,
per step and membrane vertex, na_i, k_i, cl_i, phi_i, na_e, k_e, cl_e, phi_e.

Usage: python extract_astrocyte.py <run dir> <out.npz>   (h5py, numpy)
"""

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_membrane import steps

IONS = ["na", "k", "cl", "phi"]


def surfaces(tets, tags, n):
    """The membrane triangles (astrocyte against the ECS) and the outer
    boundary triangles, as vertex-index triples into the full mesh."""
    faces = np.concatenate(
        [tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]
    )
    face_tag = np.tile(tags, 4)
    faces.sort(axis=1)
    key = (faces[:, 0] * n + faces[:, 1]) * n + faces[:, 2]
    order = np.argsort(key, kind="stable")
    key, faces, face_tag = key[order], faces[order], face_tag[order]
    same = key[1:] == key[:-1]
    pair = np.flatnonzero(same)  # interior faces: two tetrahedra
    a, b = face_tag[pair], face_tag[pair + 1]
    memb = faces[pair[(a != b) & ((a == 1) | (b == 1))]]
    single = np.ones(len(key), bool)  # faces that appear once: the boundary
    single[pair] = False
    single[pair + 1] = False
    return memb, faces[single]


def compact(tri):
    verts, inv = np.unique(tri, return_inverse=True)
    return verts, inv.reshape(-1, 3).astype(np.int32)


def main(run, out):
    run = Path(run)
    with h5py.File(run / "subdomains.h5", "r") as f:
        tags = f["MeshFunction/0/values"][:].ravel().astype(np.int64)
        topo_s = f["MeshFunction/0/mesh/topology"][:1000]
    with h5py.File(run / "solution.h5", "r") as f:
        tets = f["Mesh/0/mesh/topology"][:].astype(np.int64)
        xyz = f["Mesh/0/mesh/geometry"][:]
    assert np.array_equal(tets[:1000], topo_s.astype(np.int64)), "mesh orders differ"
    memb, outer = surfaces(tets, tags, len(xyz))
    verts, tri = compact(memb)
    o_verts, o_tri = compact(outer)
    print(f"membrane: {len(tri)} triangles, {len(verts)} vertices")
    print(f"outer: {len(o_tri)} triangles, {len(o_verts)} vertices")
    times = []
    vals = {f"{ion}_{s}": [] for s in "ie" for ion in IONS}
    with h5py.File(run / "solution.h5", "r") as f:
        for t, attrs in steps(run / "solution.xdmf"):
            times.append(t)
            for s, side in (("i", "intra"), ("e", "extra")):
                for k, ion in enumerate(IONS):
                    v = f[attrs[f"{side}_ion-{k}"]][:].ravel()[verts]
                    v = 1000.0 * v if ion == "phi" else v  # V -> mV
                    vals[f"{ion}_{s}"].append(v.astype(np.float32))
            print(f"\r  t = {1000 * t:.1f} ms", end="", flush=True)
    print()
    res = {key: np.array(v) for key, v in vals.items()}
    for key, v in res.items():
        print(
            f"{key}: {v[0].mean():.3f} -> {v[-1].mean():.3f} ({v.min():.3f}..{v.max():.3f})"
        )
    np.savez_compressed(
        out,
        points=(1e6 * xyz[verts]).astype(np.float32),  # um
        tri=tri,
        outer_points=(1e6 * xyz[o_verts]).astype(np.float32),
        outer_tri=o_tri,
        t=np.array(times),
        **res,
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

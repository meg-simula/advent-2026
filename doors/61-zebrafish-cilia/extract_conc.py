"""The concentration field of a transport run at the mesh vertices, every
snapshot, as one small file for the door's frames.

The solver's VTX output (concentration.bp, DG2 on 10-node tetrahedra, one
block per MPI rank, written at the end of every 10th cardiac cycle) is reduced
to the tetrahedra's corner values; where cells meet, the (discontinuous)
corner values are averaged. Ghost cells are left out of the tetrahedra.

Usage: python extract_conc.py <concentration.bp> <out.npz>
"""

import sys

import adios2
import numpy as np


def main(bp, out):
    with adios2.FileReader(bp) as r:
        nsteps = r.num_steps()
        nblocks = len(r.all_blocks_info("geometry")[0])
        corners, tets, ghost = [], [], []
        offset = 0
        for b in range(nblocks):  # the geometry is the same in every step
            geo = r.read("geometry", step_selection=[0, 1], block_id=b).reshape(-1, 3)
            con = r.read("connectivity", step_selection=[0, 1], block_id=b)
            con = con.astype(np.int64).reshape(-1, 11)[:, 1:5]  # [10, corners...]
            g = np.ravel(r.read("vtkGhostType", step_selection=[0, 1], block_id=b))
            corners.append(con + offset)
            ghost.append(g != 0)
            tets.append(geo)
            offset += len(geo)
        geo = np.concatenate(tets)
        con = np.concatenate(corners)
        ghost = np.concatenate(ghost)
        # vertex ids: corner nodes at the same position are one vertex
        key = np.round(geo[np.unique(con)] * 1e7).astype(np.int64)
        node = np.unique(con)
        _, vid, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        node_to_vertex = np.full(len(geo), -1)
        node_to_vertex[node] = inv.ravel()
        points = geo[node[vid]].astype(np.float32)
        if ghost.size != len(con):  # flags per node (DG: each cell's own nodes)
            ghost = ghost[con[:, 0]]
        cells = node_to_vertex[con[~ghost]].astype(np.int32)
        corner_nodes = con.ravel()
        corner_vertex = node_to_vertex[corner_nodes]
        count = np.bincount(corner_vertex, minlength=len(points))
        times, values = [], []
        for s in range(nsteps):
            f = np.concatenate(
                [
                    np.ravel(r.read("f", step_selection=[s, 1], block_id=b))
                    for b in range(nblocks)
                ]
            )
            v = np.bincount(corner_vertex, f[corner_nodes], minlength=len(points))
            values.append((v / count).astype(np.float32))
            times.append(float(np.ravel(r.read("step", step_selection=[s, 1]))[0]))
            print(f"\r  step {s + 1}/{nsteps}", end="", flush=True)
        print()
    np.savez_compressed(
        out, points=points, tets=cells, t=np.array(times), c=np.array(values)
    )
    print(f"{len(points)} vertices, {len(cells)} tets, {nsteps} steps -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

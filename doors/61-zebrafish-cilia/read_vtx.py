"""Read the published flow solver's VTX output (DOLFINx, ADIOS2 .bp) for the
door on Herlyng et al., Fluids Barriers CNS 2025: the velocity at one step,
stitched from the MPI ranks' blocks into one pyvista grid (point data "u").
Each block holds one rank's cells (one cell type; connectivity in VTK's
[n, i0, ..., i(n-1)] layout) with ghost cells flagged; ghosts are dropped."""

import adios2
import numpy as np
import pyvista as pv


def read(bp, step):
    parts = []
    with adios2.FileReader(bp) as r:
        for b in range(len(r.all_blocks_info("geometry")[step])):  # one per rank
            geo = r.read("geometry", step_selection=[step, 1], block_id=b)
            con = (
                r.read("connectivity", step_selection=[step, 1], block_id=b)
                .astype(np.int64)
                .ravel()
            )
            typ = int(
                np.ravel(r.read("types", step_selection=[step, 1], block_id=b))[0]
            )
            u = r.read("f", step_selection=[step, 1], block_id=b)
            ghost = np.ravel(
                r.read("vtkGhostType", step_selection=[step, 1], block_id=b)
            )
            geo = geo.reshape(-1, 3)
            k = int(con[0])
            ncell = len(con) // (k + 1)
            g = pv.UnstructuredGrid(con, np.full(ncell, typ, np.uint8), geo)
            g.point_data["u"] = u.reshape(len(geo), -1)
            if ghost.size == ncell:
                g = g.extract_cells(np.flatnonzero(ghost == 0))
            parts.append(g)
    grid = pv.merge(parts, merge_points=True)
    return grid

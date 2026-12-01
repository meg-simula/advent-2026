"""3D preview for Ch.11: a cut-away block of the tissue around the stimulus
site, cut perpendicular to the stimulated axon. The axon is white where it
crosses the block's faces (nothing sticks out of the cut); the
extracellular gaps are coloured by the rise in K+ since rest, cells are grey,
glia teal. Faint edges on the block show the tetrahedral mesh. Black
background, DejaVu Sans.

Usage (knp-emi-cgx env, serial):
    python preview_potassium_3d.py <results dir> <out.png> [time steps ...]
"""

import sys

import adios4dolfinx as a4d
import basix.ufl
import dolfinx
import numpy as np
import pyvista as pv
from mpi4py import MPI

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"  # house font
NM = 1e-9  # mesh_conversion_factor used by the run
DT_MS = 0.025
AXON, ECS = 56, 1
GLIA = (71, 90, 95, 100)
CENTRE = np.array([1200.0, 3150.0, 3530.0])  # stimulus site on the axon (nm)
HALF = 1000.0  # nm, half-width of the block (square cut face)
DEPTH = 1400.0  # nm, depth of the block along the axon
AZ, EL, DIST = 40.0, 25.0, 6800.0  # camera: degrees from the face normal, up; nm


def axon_axis(mesh, ct) -> np.ndarray:
    """Local direction of the axon near the stimulus site (principal axis)."""
    c = dolfinx.mesh.compute_midpoints(mesh, 3, ct.find(AXON))
    c = c[np.linalg.norm(c - CENTRE, axis=1) < 1200]
    _, v = np.linalg.eigh(np.cov(c.T))
    n = v[:, -1]
    return n if n[0] < 0 else -n  # point away from the x = 0 face


def frame(n: np.ndarray):
    """Orthonormal frame of the cut face: w is "up" (z projected), u to the side."""
    w = np.array([0, 0, 1.0]) - n[2] * n
    w /= np.linalg.norm(w)
    return np.cross(w, n), w


def block_of(g, n):
    """Tissue block behind the cut face: |u|, |w| <= HALF, 0 <= n <= DEPTH."""
    u, w = frame(n)
    b = g
    for normal, origin in (
        (n, CENTRE),
        (-n, CENTRE + DEPTH * n),
        (u, CENTRE - HALF * u),
        (-u, CENTRE + HALF * u),
        (w, CENTRE - HALF * w),
        (-w, CENTRE + HALF * w),
    ):
        b = b.clip(normal=normal, origin=origin, invert=False)
    return b


def load(results: str):
    fname = f"{results}/checkpoints"
    mesh = a4d.read_mesh(fname, comm=MPI.COMM_WORLD)
    ct = a4d.read_meshtags(fname, mesh, meshtag_name="ct")
    mesh.geometry.x[:] /= NM
    V = dolfinx.fem.functionspace(
        mesh, basix.ufl.element("Lagrange", mesh.basix_cell(), 1)
    )
    K_e = dolfinx.fem.Function(V)
    a4d.read_function(fname, K_e, time=0, name="K_e")
    ecs_dofs = dolfinx.fem.locate_dofs_topological(V, 3, ct.find(ECS))
    K0 = float(np.median(K_e.x.array[ecs_dofs]))

    cells, types, x = dolfinx.plot.vtk_mesh(V)
    grid = pv.UnstructuredGrid(cells, types, x)
    label = np.zeros(grid.n_cells, dtype=np.int32)
    label[ct.indices] = ct.values
    grid.cell_data["label"] = label
    c = grid.cell_centers().points
    near = np.linalg.norm(c - CENTRE, axis=1) < np.sqrt(2 * HALF**2 + DEPTH**2) + 100
    grid = grid.extract_cells(np.flatnonzero(near))  # keeps vtkOriginalPointIds
    return fname, grid, K_e, K0, axon_axis(mesh, ct)


def draw(pl, fname, grid, K_e, K0, n, s: int, font_size: int = 12) -> None:
    a4d.read_function(fname, K_e, time=s, name="K_e")
    g = grid.copy()
    g.point_data["dK"] = 1e3 * (K_e.x.array[g["vtkOriginalPointIds"]] - K0)  # uM
    block = block_of(g, n)
    lab = block.cell_data["label"]
    edges = {
        "show_edges": True,
        "edge_color": "black",
        "edge_opacity": 0.18,
        "line_width": 0.5,
    }
    pl.add_mesh(
        block.extract_cells(lab == ECS),
        scalars="dK",
        cmap="inferno",
        clim=(-5, 150),
        show_scalar_bar=False,
        **edges,
    )
    pl.add_mesh(
        block.extract_cells((lab != ECS) & (lab != AXON) & ~np.isin(lab, GLIA)),
        color="#3a3a3a",
        **edges,
    )
    pl.add_mesh(block.extract_cells(np.isin(lab, GLIA)), color="#2f4a4a", **edges)
    # The firing axon: white where it crosses the block's faces (nothing sticks out)
    pl.add_mesh(block.extract_cells(lab == AXON), color="#e8e8e8", **edges)

    pl.add_text(
        f"{s * DT_MS:.1f} ms", font_size=font_size, color="white", font_file=FONT
    )
    u, w = frame(n)
    az, el = np.radians(AZ), np.radians(EL)
    view = -np.cos(el) * np.cos(az) * n + np.cos(el) * np.sin(az) * u + np.sin(el) * w
    pl.camera.focal_point = CENTRE + 0.2 * DEPTH * n
    pl.camera.position = CENTRE + DIST * view
    pl.camera.up = tuple(w)
    pl.camera.view_angle = 30


def main(results: str, out: str, steps: list[int]) -> None:
    fname, grid, K_e, K0, n = load(results)
    print(f"axon direction near the stimulus site: {n.round(2)}")
    pl = pv.Plotter(
        shape=(1, len(steps)),
        off_screen=True,
        window_size=(960 * len(steps), 900),
        border=False,
    )
    pl.set_background("black")
    for col, s in enumerate(steps):
        pl.subplot(0, col)
        draw(pl, fname, grid, K_e, K0, n, s)
    pl.subplot(0, len(steps) - 1)
    pl.add_text(
        "rise in extracellular K+: 0 to 0.15 mM (black to yellow)",
        position="lower_right",
        font_size=8,
        color="white",
        font_file=FONT,
    )
    pl.screenshot(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]] or [0, 80])

"""Glial potassium in the Ch.11 re-run, on its own colour scale (glial K+
changes by micromolars, the gaps by tenths of a millimolar; the chapter's
Fig. 13 likewise uses separate colour bars).

G1  the block cut along the axon (as in the door's firing shot), with the glial
    cross-sections coloured by the rise in intracellular K+ since rest; gaps
    dark, other cells grey, the axon white where it crosses a face;
G2  the astrocyte next to the axon (cell 100) on its own, coloured the same
    way (compare the chapter's Fig. 13A at 2.5 ms).

Usage (knp-emi-cgx env, serial):
    python preview_glia.py <results dir> <out dir> [time steps ...]
"""

import sys
from pathlib import Path

import adios4dolfinx as a4d
import basix.ufl
import dolfinx
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from mpi4py import MPI
from PIL import Image, ImageDraw, ImageFont

from preview_potassium_3d import AXON, CENTRE, ECS, GLIA, NM, axon_axis, block_of, frame

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
EDGES = {
    "show_edges": True,
    "edge_color": "black",
    "edge_opacity": 0.18,
    "line_width": 0.5,
}
GLIA_CMAP = LinearSegmentedColormap.from_list(
    "glia",
    [
        "#1d3434",
        "#2f8f88",
        "#4fd8c4",
        "#8ffff0",
    ],  # top: bright aqua, not white (the axon is white)
)


def label(path: Path, title: str, sub: str) -> None:
    img = Image.open(path)
    d = ImageDraw.Draw(img)
    d.text((36, 30), title, font=ImageFont.truetype(FONT, 34), fill="white")
    d.text((36, 78), sub, font=ImageFont.truetype(FONT, 26), fill=(200, 200, 200))
    img.save(path)


def load_all(results: str):
    """The whole mesh (no crop, so the astrocyte is complete) and a P1 function."""
    fname = f"{results}/checkpoints"
    mesh = a4d.read_mesh(fname, comm=MPI.COMM_WORLD)
    ct = a4d.read_meshtags(fname, mesh, meshtag_name="ct")
    mesh.geometry.x[:] /= NM
    V = dolfinx.fem.functionspace(
        mesh, basix.ufl.element("Lagrange", mesh.basix_cell(), 1)
    )
    cells, types, x = dolfinx.plot.vtk_mesh(V)
    grid = pv.UnstructuredGrid(cells, types, x)
    label = np.zeros(grid.n_cells, dtype=np.int32)
    label[ct.indices] = ct.values
    grid.cell_data["label"] = label
    grid.point_data["vtkOriginalPointIds"] = np.arange(grid.n_points)
    return fname, grid, dolfinx.fem.Function(V), axon_axis(mesh, ct)


def main(results: str, out_dir: str, steps: list[int]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fname, grid, K, n = load_all(results)
    ids = grid["vtkOriginalPointIds"]
    lab = grid.cell_data["label"]
    glia_pts = np.unique(grid.extract_cells(np.isin(lab, GLIA))["vtkOriginalPointIds"])
    a4d.read_function(fname, K, time=0, name="K_i")
    Ki0 = float(np.median(K.x.array[glia_pts]))
    u, _ = frame(n)
    u4, w4 = frame(u)
    az, el = np.radians(35), np.radians(25)
    view = -np.cos(el) * np.cos(az) * u + np.cos(el) * np.sin(az) * u4 + np.sin(el) * w4
    for s in steps:
        a4d.read_function(fname, K, time=s, name="K_i")
        g = grid.copy()
        g.point_data["dKi"] = 1e3 * (K.x.array[ids] - Ki0)  # uM
        rise = g.point_data["dKi"][np.isin(g["vtkOriginalPointIds"], glia_pts)]
        print(
            f"t = {s * 0.025:.2f} ms: glial K+ rise {rise.min():.2f}..{rise.max():.2f} uM"
        )

        # G1: block along the axon, glia coloured
        b = block_of(g, u)
        bl = b.cell_data["label"]
        gv = b.extract_cells(np.isin(bl, GLIA))["dKi"]
        lo1, hi1 = np.percentile(gv, [2, 98])
        pl = pv.Plotter(off_screen=True, window_size=(1080, 1080), border=False)
        pl.set_background("black")
        pl.add_mesh(b.extract_cells(bl == ECS), color="#0b0b10", **EDGES)
        pl.add_mesh(
            b.extract_cells((bl != ECS) & (bl != AXON) & ~np.isin(bl, GLIA)),
            color="#3a3a3a",
            **EDGES,
        )
        pl.add_mesh(
            b.extract_cells(np.isin(bl, GLIA)),
            scalars="dKi",
            cmap=GLIA_CMAP,
            clim=(lo1, hi1),
            show_scalar_bar=False,
            **EDGES,
        )
        pl.add_mesh(b.extract_cells(bl == AXON), color="#e8e8e8", **EDGES)
        pl.camera.position, pl.camera.focal_point, pl.camera.up = (
            CENTRE + 4600 * view,
            CENTRE + 280 * u,
            tuple(w4),
        )
        pl.camera.view_angle = 30
        pl.camera_set = True
        pl.render()
        p1 = out / f"G1-block-glia-{s:03d}.png"
        pl.screenshot(str(p1))
        pl.close()
        label(
            p1,
            "G1  glial K⁺ in the block",
            f"{s * 0.025:.1f} ms · glial K⁺ rise {lo1:.1f} to {hi1:.1f} µM (dark to white)",
        )

        # G2: the astrocyte next to the axon, on its own
        astro = g.extract_cells(g.cell_data["label"] == 100).extract_surface()
        lo2, hi2 = float(astro["dKi"].min()), float(astro["dKi"].max())
        c2 = np.array(astro.center)
        pl = pv.Plotter(off_screen=True, window_size=(1080, 1080), border=False)
        pl.set_background("black")
        pl.add_mesh(
            astro,
            scalars="dKi",
            cmap=GLIA_CMAP,
            clim=(lo2, hi2),
            show_scalar_bar=False,
            smooth_shading=True,
        )
        pl.camera.position, pl.camera.focal_point, pl.camera.up = (
            c2 + 11000 * view,
            c2,
            tuple(w4),
        )
        pl.camera.view_angle = 30
        pl.camera_set = True
        pl.render()
        p2 = out / f"G2-astrocyte-{s:03d}.png"
        pl.screenshot(str(p2))
        pl.close()
        label(
            p2,
            "G2  the astrocyte next to the axon",
            f"{s * 0.025:.1f} ms · K⁺ rise {lo2:.2f} to {hi2:.2f} µM (dark to white)",
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(a) for a in sys.argv[3:]] or [100, 200])

"""Compare ways of cutting the Ch.11 tissue for the 3D shot (stills, one time step).

V1  block cut across the axon (front face perpendicular to the axon
    at the stimulus site, box turned with the axon);
V2  the whole 5 um cube, axis-aligned, with the corner in front of the
    stimulus site cut away (the three cuts meet at the site);
V3  the whole cube cut once at the stimulus plane x = 1.2 um (the plane of
    the chapter's slice figures);
V4  block cut along the axon (front face contains the axon's direction).

Colours: gaps by the rise in K+ (inferno), cells grey, glia
teal, the firing axon white where it crosses a face; faint mesh edges.
Nothing sticks out of any cut.

Usage (knp-emi-cgx env, serial):
    python cut_variants.py <results dir> <out dir> [time step]
"""

import sys
from pathlib import Path

import adios4dolfinx as a4d
import basix.ufl
import dolfinx
import numpy as np
import pyvista as pv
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


def load_full(results: str, step: int):
    fname = f"{results}/checkpoints"
    mesh = a4d.read_mesh(fname, comm=MPI.COMM_WORLD)
    ct = a4d.read_meshtags(fname, mesh, meshtag_name="ct")
    mesh.geometry.x[:] /= NM
    V = dolfinx.fem.functionspace(
        mesh, basix.ufl.element("Lagrange", mesh.basix_cell(), 1)
    )
    K = dolfinx.fem.Function(V)
    a4d.read_function(fname, K, time=0, name="K_e")
    K0 = float(
        np.median(K.x.array[dolfinx.fem.locate_dofs_topological(V, 3, ct.find(ECS))])
    )
    a4d.read_function(fname, K, time=step, name="K_e")
    cells, types, x = dolfinx.plot.vtk_mesh(V)
    grid = pv.UnstructuredGrid(cells, types, x)
    label = np.zeros(grid.n_cells, dtype=np.int32)
    label[ct.indices] = ct.values
    grid.cell_data["label"] = label
    grid.point_data["dK"] = 1e3 * (K.x.array - K0)
    return grid, axon_axis(mesh, ct), step * 0.025


def draw(pl, part) -> None:
    lab = part.cell_data["label"]
    pl.add_mesh(
        part.extract_cells(lab == ECS),
        scalars="dK",
        cmap="inferno",
        clim=(-5, 150),
        show_scalar_bar=False,
        **EDGES,
    )
    pl.add_mesh(
        part.extract_cells((lab != ECS) & (lab != AXON) & ~np.isin(lab, GLIA)),
        color="#3a3a3a",
        **EDGES,
    )
    pl.add_mesh(part.extract_cells(np.isin(lab, GLIA)), color="#2f4a4a", **EDGES)
    pl.add_mesh(part.extract_cells(lab == AXON), color="#e8e8e8", **EDGES)


def shoot(
    part,
    position,
    focal,
    up,
    out: Path,
    title: str,
    t_ms: float,
    view_angle: float = 30,
) -> None:
    pl = pv.Plotter(off_screen=True, window_size=(1080, 1080), border=False)
    pl.set_background("black")
    draw(pl, part)
    pl.camera.position, pl.camera.focal_point, pl.camera.up = position, focal, up
    pl.camera.view_angle = view_angle
    pl.camera_set = True
    pl.render()
    pl.screenshot(str(out))
    pl.close()
    img = Image.open(out)
    d = ImageDraw.Draw(img)
    d.text((36, 30), title, font=ImageFont.truetype(FONT, 34), fill="white")
    d.text(
        (36, 78),
        f"{t_ms:.1f} ms",
        font=ImageFont.truetype(FONT, 28),
        fill=(200, 200, 200),
    )
    img.save(out)


def main(results: str, out_dir: str, step: int = 80) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    grid, n, t_ms = load_full(results, step)
    lo, hi = np.array(grid.bounds[::2]), np.array(grid.bounds[1::2])
    mid = (lo + hi) / 2
    z = np.array([0, 0, 1.0])

    # V1: block cut across the axon (as in preview_potassium_3d.py)
    near = np.linalg.norm(grid.cell_centers().points - CENTRE, axis=1) < 2000
    v1 = block_of(grid.extract_cells(np.flatnonzero(near)), n)
    u, w = frame(n)
    view = (
        -np.cos(np.radians(25)) * np.cos(np.radians(35)) * n
        + np.cos(np.radians(25)) * np.sin(np.radians(35)) * u
    )
    view += np.sin(np.radians(25)) * w
    shoot(
        v1,
        CENTRE + 5000 * view,
        CENTRE + 280 * n,
        tuple(w),
        out / "V1-block-across-axon.png",
        "V1  block cut across the axon",
        t_ms,
    )

    # V2: whole cube, corner in front of the stimulus site removed
    corner = (lo[0] - 1, CENTRE[0], CENTRE[1], hi[1] + 1, CENTRE[2], hi[2] + 1)
    v2 = grid.clip_box(corner, invert=True)
    d2 = np.array([-1.0, 0.8, 0.7])
    d2 /= np.linalg.norm(d2)
    shoot(
        v2,
        mid + 15500 * d2,
        mid,
        tuple(z),
        out / "V2-cube-corner-cut.png",
        "V2  whole cube, corner cut away",
        t_ms,
    )

    # V3: whole cube cut once at the stimulus plane x = 1.2 um
    v3 = grid.clip(normal="x", origin=CENTRE, invert=False)
    d3 = np.array([-1.0, -0.75, 0.55])
    d3 /= np.linalg.norm(d3)
    f3 = np.array([CENTRE[0], mid[1], mid[2]])
    shoot(
        v3,
        f3 + 14000 * d3,
        f3,
        tuple(z),
        out / "V3-cube-stimulus-plane.png",
        "V3  whole cube, cut at the stimulus plane",
        t_ms,
    )

    # V4: block cut along the axon (front face contains the axon's direction)
    v4 = block_of(grid.extract_cells(np.flatnonzero(near)), u)
    u4, w4 = frame(u)
    view4 = (
        -np.cos(np.radians(25)) * np.cos(np.radians(35)) * u
        + np.cos(np.radians(25)) * np.sin(np.radians(35)) * u4
    )
    view4 += np.sin(np.radians(25)) * w4
    shoot(
        v4,
        CENTRE + 5000 * view4,
        CENTRE + 280 * u,
        tuple(w4),
        out / "V4-block-along-axon.png",
        "V4  block cut along the axon",
        t_ms,
    )

    sheet = Image.new("RGB", (2160, 2160))
    for k, name in enumerate(
        [
            "V1-block-across-axon",
            "V2-cube-corner-cut",
            "V3-cube-stimulus-plane",
            "V4-block-along-axon",
        ]
    ):
        sheet.paste(Image.open(out / f"{name}.png"), ((k % 2) * 1080, (k // 2) * 1080))
    sheet.resize((1600, 1600), Image.LANCZOS).save(out / "variants.png")
    print(f"wrote 4 variants and {out / 'variants.png'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:4]))

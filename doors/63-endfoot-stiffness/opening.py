"""Opening shot (Causemann et al., PNAS 2026): the paper's
EM-derived mesh (artnew: an arteriole, its perivascular space (PVS) and the
astrocyte endfeet around it, in neuropil), cut open across the vessel.

Subdomains (config_files/artnew.yml): 0 PVS, 1 extracellular space (ECS, left
out so that its gaps show), 460-472 the astrocyte endfeet, the rest the
neighbouring cells. Coordinates in the mesh are in metres; drawn in um.

Usage (env with pyvista + meshio):
    python opening.py results/mesh/artnew.xdmf <out.png> [tilt] [turn]
"""

import sys
from pathlib import Path

import meshio
import numpy as np
import pyvista as pv

PVS, ECS = 0, 1
ENDFEET = (460, 465, 467, 470, 471, 472)
COLORS = {
    "pvs": "#4fc0e6",  # teal, a touch bluer to stand apart from the endfeet green
    "endfeet": "#1f7a68",  # dark teal-green, as in the paper's figures (A)
    "cells": [
        "#8a8f93",
        "#9da2a5",
        "#7b8084",
        "#b0b4b6",
        "#6f7377",
    ],  # greys, as in the paper
}


def load(xdmf):
    m = meshio.read(xdmf)
    tets = m.cells_dict["tetra"]
    sub = np.concatenate(m.cell_data["subdomains"]).ravel()
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, 1e6 * m.points)  # um
    grid.cell_data["sub"] = sub
    return grid


def surfaces(grid, keep):
    """Boundary surfaces of each group (PVS, endfeet, every other cell) in the
    part of the grid that the cut keeps (cells whose centre satisfies keep)."""
    c = grid.cell_centers().points
    part = grid.extract_cells(np.flatnonzero(keep(c)))
    sub = part.cell_data["sub"]
    out = {"pvs": part.extract_cells(np.flatnonzero(sub == PVS)).extract_surface()}
    out["endfeet"] = part.extract_cells(
        np.flatnonzero(np.isin(sub, ENDFEET))
    ).extract_surface()
    other = np.flatnonzero(~np.isin(sub, (PVS, ECS) + ENDFEET))
    cells = part.extract_cells(other)
    cells.cell_data["sub"] = sub[other]
    out["cells"] = cells.extract_surface()
    return out


def render(xdmf, png, tilt=35.0, turn=25.0, endfeet=None, pvs=None):
    """The block cut across the vessel at its middle; the camera looks at the
    cut face, tilted by `tilt` degrees from the vessel axis and turned by
    `turn` degrees around it."""
    import yaml

    grid = load(xdmf)
    cl = 1e6 * np.array(
        yaml.safe_load(Path(xdmf).with_name("centerline.yml").read_text())
    )
    axis = cl[-1] - cl[0]
    axis /= np.linalg.norm(axis)
    mid = cl[len(cl) // 2]
    surf = surfaces(grid, lambda c: (c - mid) @ axis < 0)
    pl = pv.Plotter(off_screen=True, window_size=(1080, 1080), border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    cells = surf["cells"]
    rng = np.random.default_rng(1)
    pal = np.array([pv.Color(c).float_rgb for c in COLORS["cells"]])
    ids = np.unique(cells.cell_data["sub"])
    pick = {i: pal[rng.integers(len(pal))] for i in ids}
    cells.cell_data["rgb"] = np.array([pick[i] for i in cells.cell_data["sub"]])
    pl.add_mesh(cells, scalars="rgb", rgb=True)
    pl.add_mesh(
        surf["endfeet"],
        color=endfeet or COLORS["endfeet"],
        show_edges=True,
        edge_color="#0c2f28",
        line_width=1,
    )
    pl.add_mesh(
        surf["pvs"],
        color=pvs or COLORS["pvs"],
        show_edges=True,
        edge_color="#0e3b44",
        line_width=1,
    )
    # camera: on the cut side, tilted from the axis, turned around it
    e1 = np.cross(axis, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    t, u = np.radians(tilt), np.radians(turn)
    view = np.cos(t) * axis + np.sin(t) * (np.cos(u) * e2 + np.sin(u) * e1)
    pl.camera.focal_point = tuple(mid)
    pl.camera.position = tuple(mid + 75.0 * view)
    pl.camera.up = tuple(e2 if abs(e2 @ view) < 0.9 else e1)
    pl.camera.view_angle = 30
    pl.renderer.ResetCameraClippingRange()
    pl.screenshot(png)
    print("vessel axis", np.round(axis, 3), "middle (um)", np.round(mid, 1))


# --- frames for the door: the opening (transverse cut, camera turning) and the
# zoom into the gap (lengthwise cut at the close-up plane, camera moving in) ---
PLANE_X = 14.1  # um: the close-up plane (the paper's Fig. 2H), as in gap_flow.py
GAP = (1.86, 23.40)  # y, z of the gap
WIN = (1.25, 2.0)  # half width and height of the close-up window, um
SECONDS = {"em": 4.5, "open": 1.6, "zoom": 3.0}  # a slow opening
# the paper's archive (Zenodo 15303023): the EM volume (imagedata.zip, raw.vtk:
# uint8, 32 x 32 x 40 nm voxels) and the segmented cell surfaces (surfaces.zip,
# one closed .ply per cell, nm); both in the mesh's frame (nm vs um)
ZENODO = Path(__file__).resolve().parents[2] / "external/endfoot-zenodo-extra"


def em_section(mid, axis, half=3.0, bounds=None):
    """The EM image on the cut plane (through mid, normal to the vessel axis),
    trilinear from a slab of the volume around it, cropped to the modelled
    block (bounds); grey values stretched to the 0.5-99.8 % range."""
    v = pv.read(ZENODO / "img/raw.vtk")
    em = v.cell_data["em"] if "em" in v.cell_data else v.point_data["em"]
    dims = np.array(v.dimensions) - 1
    a = np.asarray(em).reshape(dims[::-1])  # z, y, x
    sp = np.array(v.spacing) * 1e-3  # um
    j0 = max(0, int((mid[1] - half * 3) / sp[1]))
    j1 = min(dims[1], int((mid[1] + half * 3) / sp[1]))
    slab = pv.ImageData(
        dimensions=(dims[0], j1 - j0, dims[2]),
        spacing=tuple(sp),
        origin=(0.5 * sp[0], (j0 + 0.5) * sp[1], 0.5 * sp[2]),  # voxel centres
    )
    slab.point_data["em"] = a[:, j0:j1, :].ravel().astype(np.float32)
    sec = slab.slice(normal=tuple(axis), origin=tuple(mid))
    if bounds is not None:  # the modelled block only
        sec = sec.clip_box(bounds, invert=False)
    g = sec.point_data["em"]
    lo, hi = np.percentile(g[g > 5], [0.5, 99.8])
    sec.point_data["grey"] = np.clip((g - lo) / (hi - lo), 0, 1)
    return sec


def segmented(grid, mid, axis):
    """The segmented cells (the archive's surfaces) in the kept half, capped at
    the cut; each coloured as its subdomain in the mesh (endfeet green, other
    cells grey), found from the nearest mesh cells of that kind."""
    from scipy.spatial import cKDTree

    sub = grid.cell_data["sub"]
    solid = np.flatnonzero(~np.isin(sub, (PVS, ECS)))
    tree = cKDTree(grid.cell_centers().points[solid])
    rng = np.random.default_rng(1)
    pal = np.array([pv.Color(c).float_rgb for c in COLORS["cells"]])
    green = np.array(pv.Color(COLORS["endfeet"]).float_rgb)
    parts = []
    for f in sorted((ZENODO / "surfaces").glob("*.ply")):
        if f.stem == "roi":
            continue
        surf = pv.read(f).scale(1e-3)  # nm -> um
        d, i = tree.query(surf.points[:: max(1, surf.n_points // 40)])
        if np.median(d) > 1.0:  # not a cell of the mesh (e.g. the lumen)
            continue
        label = np.bincount(sub[solid][i]).argmax()
        try:  # keeps the side the normal points to: the kept half is behind
            part = surf.clip_closed_surface(normal=tuple(-axis), origin=tuple(mid))
        except ValueError:  # a few surfaces are not closed: left open at the cut
            part = surf.clip(normal=tuple(axis), origin=tuple(mid))
            if part.n_points and ((part.points - mid) @ axis).mean() > 0:
                part = surf.clip(normal=tuple(axis), origin=tuple(mid), invert=False)
        if part.n_points == 0:
            continue
        rgb = green if label in ENDFEET else pal[rng.integers(len(pal))]
        part.point_data["rgb"] = np.tile(rgb, (part.n_points, 1))
        parts.append(part)
    return pv.merge(parts)


def scene(surf, endfeet=None, pvs=None):
    pl = pv.Plotter(off_screen=True, window_size=(1080, 1080), border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    cells = surf["cells"]
    rng = np.random.default_rng(1)
    pal = np.array([pv.Color(c).float_rgb for c in COLORS["cells"]])
    ids = np.unique(cells.cell_data["sub"])
    pick = {i: pal[rng.integers(len(pal))] for i in ids}
    cells.cell_data["rgb"] = np.array([pick[i] for i in cells.cell_data["sub"]])
    pl.add_mesh(cells, scalars="rgb", rgb=True)
    pl.add_mesh(
        surf["endfeet"],
        color=COLORS["endfeet"],
        show_edges=True,
        edge_color="#0c2f28",
        line_width=1,
    )
    pl.add_mesh(
        surf["pvs"],
        color=COLORS["pvs"],
        show_edges=True,
        edge_color="#0e3b44",
        line_width=1,
    )
    return pl


def frames(xdmf, out):
    import json

    import yaml

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    grid = load(xdmf)
    cl = 1e6 * np.array(
        yaml.safe_load(Path(xdmf).with_name("centerline.yml").read_text())
    )
    axis = cl[-1] - cl[0]
    axis /= np.linalg.norm(axis)
    mid = cl[len(cl) // 2]
    e1 = np.cross(axis, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    info, k = [], 0

    def cam(pl, pos, focal, up):
        pl.camera.position, pl.camera.focal_point, pl.camera.up = (
            tuple(pos),
            tuple(focal),
            tuple(up),
        )
        pl.camera.view_angle = 30
        pl.camera_set = True  # or pyvista resets the camera before the screenshot
        pl.renderer.ResetCameraClippingRange()

    def pose(t_deg, u_deg, dist=72.0):
        t, u = np.radians(t_deg), np.radians(u_deg)
        view = np.cos(t) * axis + np.sin(t) * (np.cos(u) * e2 + np.sin(u) * e1)
        return mid + dist * view, e2 if abs(e2 @ view) < 0.9 else e1

    # em: the EM section at the cut, face on; the segmented cells behind it
    # appear as it fades; then they give way to the mesh (cross-fade) while
    # the camera tilts to the opening's first view
    pl = scene(surfaces(grid, lambda c: (c - mid) @ axis < 0))
    sec = em_section(mid, axis, bounds=grid.bounds)
    seg = segmented(grid, mid, axis)
    pe = pv.Plotter(off_screen=True, window_size=(1080, 1080), border=False)
    pe.set_background("black")
    pe.enable_anti_aliasing("ssaa")
    pe.add_mesh(seg, scalars="rgb", rgb=True, smooth_shading=True)
    em_actor = pe.add_mesh(
        sec,
        scalars="grey",
        cmap="gray",
        clim=(0, 1),
        show_scalar_bar=False,
        lighting=False,
    )
    n = round(30 * SECONDS["em"])
    for i in range(n):
        s = i / (n - 1)
        tilt = 32.0 * (0.5 - 0.5 * np.cos(np.pi * np.clip((s - 0.35) / 0.65, 0, 1)))
        ease = 0.5 - 0.5 * np.cos(np.pi * s)
        pos, up = pose(tilt, 10.0, dist=72.0 + 12.0 * (1 - ease))  # a slow push in
        em_actor.prop.opacity = float(np.clip(1 - (s - 0.28) / 0.22, 0, 1))
        cam(pe, pos, mid, up)
        pe.render()
        img_s = pe.screenshot(None, return_img=True)
        w = float(np.clip((s - 0.62) / 0.3, 0, 1))  # surfaces -> mesh
        if w > 0:
            cam(pl, pos, mid, up)
            pl.render()
            img_m = pl.screenshot(None, return_img=True)
            img_s = ((1 - w) * img_s + w * img_m).astype(np.uint8)
        from PIL import Image

        Image.fromarray(img_s).save(out / f"f{k:04d}.png")
        info.append({"phase": "open"})
        k += 1
    pe.close()
    # opening: cut across the vessel, the camera turns slowly
    n = round(30 * SECONDS["open"])
    for i in range(n):
        s = i / (n - 1)
        t, u = (
            np.radians(32.0),
            np.radians(10.0 + 30.0 * (0.5 - 0.5 * np.cos(np.pi * s))),
        )
        view = np.cos(t) * axis + np.sin(t) * (np.cos(u) * e2 + np.sin(u) * e1)
        cam(pl, mid + 72.0 * view, mid, e2 if abs(e2 @ view) < 0.9 else e1)
        pl.render()  # screenshot alone returns the last rendered image
        pl.screenshot(str(out / f"f{k:04d}.png"))
        info.append({"phase": "open"})
        k += 1
    pl.close()
    # zoom: cut lengthwise at the close-up plane; face it and move in to the gap
    # an exact planar cut (not whole cells), so the face matches the 2D close-up
    flat = grid.clip(normal=(1, 0, 0), origin=(PLANE_X, 0, 0), invert=True)
    pl = scene(surfaces(flat, lambda c: np.ones(len(c), bool)))
    y0, y1, z0, z1 = GAP[0] - WIN[0], GAP[0] + WIN[0], GAP[1] - WIN[1], GAP[1] + WIN[1]
    x = PLANE_X + 0.02
    box = pv.lines_from_points(
        np.array([[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1], [x, y0, z0]])
    )
    rect = pl.add_mesh(box, color="#e8d7ab", line_width=4)
    lo, hi = np.array(grid.bounds[::2]), np.array(grid.bounds[1::2])
    wide_focal = np.array([PLANE_X, 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])])
    tight_focal = np.array([PLANE_X, GAP[0], GAP[1]])
    n = round(30 * SECONDS["zoom"])
    for i in range(n):
        s = 0.5 - 0.5 * np.cos(np.pi * min(1.0, i / (0.85 * (n - 1))))
        focal = (1 - s) * wide_focal + s * tight_focal
        dist = np.exp((1 - s) * np.log(48.0) + s * np.log(9.5))
        side = np.array([1.0, -0.35 * (1 - s), 0.25 * (1 - s)])
        side /= np.linalg.norm(side)
        cam(pl, focal + dist * side, focal, (0, 0, 1))
        rect.prop.opacity = float(min(1.0, i / 15.0))
        pl.render()  # screenshot alone returns the last rendered image
        pl.screenshot(str(out / f"f{k:04d}.png"))
        info.append({"phase": "zoom"})
        k += 1
    pl.close()
    (out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
    print("wrote", k, "frames")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "--frames":  # opening.py --frames <mesh xdmf> <out dir>
        frames(args[1], args[2])
        sys.exit()
    render(args[0], args[1], *(float(a) for a in args[2:4]), *args[4:6])

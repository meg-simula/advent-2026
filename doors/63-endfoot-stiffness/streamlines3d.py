"""The flow in 3D, over one heartbeat, for card 2 (Causemann et al.,
PNAS 2026): the paper's mesh cut away at the plane of its Fig. 2H
close-ups (x = 14.1 um), with streamlines of the computed Darcy flux in the
perivascular space (PVS) and the extracellular space (ECS), coloured by flow
speed (0-1 um/s, as Fig. 2H) and fainter where slow; endfeet green, other
cells grey, the arteriole wall translucent crimson. The camera orbits slowly.
The tissue moves with the computed displacement, magnified 20x as in Fig. 2H
(stated on screen; the true motion is at most 56 nm).

Data: the baseline run's last heartbeat (outputs 60..90): the Darcy flux q on
the PVS and ECS cells, interpolated exactly into discontinuous P1 (q is
Raviart-Thomas 1), in um/s (results/video_flux/cardiac-closed/fluid_flux.vtu,
copied from eX3), and the displacement d on the whole mesh (continuous P1,
displacement_cg1.vtu, um), both linear in time between outputs. The
streamlines start from fixed seeds (the centres of fixed cells: 1500 in the
PVS, 3000 in the ECS, on the kept side), so they change only as the flow and
the tissue do.

Usage: python streamlines3d.py preview <out.png> [frame]
       python streamlines3d.py frames <out dir> [workers]
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path

import meshio
import numpy as np
import pyvista as pv
import seaborn  # noqa: F401  (registers the 'mako' colour map)
from gap_flow import FONT, pulse
from opening import COLORS, surfaces
from PIL import Image, ImageDraw, ImageFont

MESH = "results/mesh/artnew.xdmf"
FACETS = "results/mesh/artnew_facets.xdmf"
FLUX = "results/video_flux/cardiac-closed/fluid_flux.vtu"
DISP = "results/video_flux/cardiac-closed/displacement_cg1.vtu"
TISSUE_SCALE = 20.0  # displacement magnification, as Fig. 2H
BEAT = range(60, 91)  # outputs of the last heartbeat (both ends: the same phase)
CUT_X = 14.1  # um, the Fig. 2H close-up plane
WALL_TAG = 4  # the arterial wall's facet marker
PVS, ECS = 0, 1
SEEDS = {PVS: 1500, ECS: 3000}
CLIM = (0.0, 1.0)  # um/s, as Fig. 2H
CMAP = "mako"
N_FRAMES = 90  # one beat (100 ms) over 3 s at 30 fps
SLOW = "one heartbeat, slowed down 30×; tissue motion ×20"
SIZE = (1080, 1080)
STATE = {}  # built once, shared with forked workers


def cut(grid):
    return grid.clip(normal=(1, 0, 0), origin=(CUT_X, 0, 0), invert=True)


def with_disp(grid, disp, tree):
    """Attach the displacement d_<k> to grid's points (mesh vertices, matched
    exactly by position)."""
    dist, j = tree.query(grid.points)
    assert dist.max() < 1e-4, f"vertex match off by {dist.max()} um"
    for k in BEAT:
        grid.point_data[f"d_{k}"] = disp.point_data[f"d_{k}"][j]
    return grid


def stack(grid, name):
    """The arrays name_<k> over the beat, (31, n points, 3); removed from grid."""
    out = np.stack([grid.point_data[f"{name}_{k}"] for k in BEAT])
    for k in BEAT:
        grid.point_data.remove(f"{name}_{k}")
    return out


def setup():
    from scipy.spatial import cKDTree

    disp = pv.read(DISP)
    tree = cKDTree(disp.points)
    fluid = cut(with_disp(pv.read(FLUX), disp, tree))
    sub = np.asarray(fluid.cell_data["subdomain"], dtype=np.int64)
    q, dq = stack(fluid, "q"), stack(fluid, "d")
    rng = np.random.default_rng(0)
    seed_cells = np.concatenate(
        [
            rng.choice(np.flatnonzero(sub == s), n, replace=False)
            for s, n in SEEDS.items()
        ]
    )
    tissue_grid = disp.copy()
    tissue_grid.cell_data["sub"] = np.asarray(
        tissue_grid.cell_data["subdomain"], dtype=np.int64
    )
    tissue = surfaces(cut(tissue_grid), lambda c: np.ones(len(c), bool))
    tissue = {k: tissue[k] for k in ("endfeet", "cells")}
    f = meshio.read(FACETS)
    tri = f.cells_dict["triangle"]
    tag = np.concatenate(f.cell_data["boundaries"]).astype(np.int64)
    wall = pv.PolyData(
        1e6 * f.points, np.column_stack([np.full(len(tri), 3), tri]).ravel()
    ).extract_cells(np.flatnonzero(tag == WALL_TAG))
    wall = cut(with_disp(wall.extract_surface(), disp, tree))
    moving = {"fluid": (fluid, dq)}
    for name, part in {**tissue, "wall": wall}.items():
        moving[name] = (part, stack(part, "d"))
    STATE.update(
        fluid=fluid,
        q=q,
        seed_cells=seed_cells,
        tissue=tissue,
        wall=wall,
        moving={k: (g, g.points.copy(), d) for k, (g, d) in moving.items()},
    )
    STATE["camera"] = overview_camera(tissue)
    print(
        f"fluid {fluid.n_cells:,} cells (x < {CUT_X} um); seeds {len(seed_cells)}; "
        f"wall {wall.n_cells:,} facets"
    )


def overview_camera(tissue):
    """Framed on the cut-away model from the cut side, as for Fig. 2H."""
    pl = pv.Plotter(off_screen=True, window_size=SIZE)
    for part in tissue.values():
        pl.add_mesh(part)
    pl.camera_position = "yz"
    pl.camera.up = (0, 1, 0)
    pl.camera.azimuth = -30
    pl.camera.elevation = 25
    pl.camera.view_angle = 30
    pl.reset_camera()
    pos, focal = np.array(pl.camera.position), np.array(pl.camera.focal_point)
    pl.close()
    d = (pos - focal) / np.linalg.norm(pos - focal)
    dist = np.linalg.norm(pos - focal) / 0.95  # the whole tall model in the square
    return focal + np.array([0.0, 0.025 * dist, 0.0]), dist, d  # room for the pulse


def rotate_about_y(v, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]])


def at(a, frac):
    """a (31, ...) over the beat, linear in time at phase frac."""
    x = frac * (len(BEAT) - 1)
    k = min(int(np.floor(x)), len(BEAT) - 2)
    w = x - k
    return (1 - w) * a[k] + w * a[k + 1]


def move(frac):
    """Every drawn mesh to its (magnified) displaced position at frac."""
    for grid, base, d in STATE["moving"].values():
        grid.points = base + TISSUE_SCALE * at(d, frac)


def render(i, png):
    st = STATE
    frac = i / N_FRAMES  # frame N_FRAMES would repeat frame 0
    pl = pv.Plotter(off_screen=True, window_size=SIZE, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    move(frac)
    t = st["tissue"]
    pl.add_mesh(t["endfeet"], color=COLORS["endfeet"])
    cells = t["cells"]
    rng = np.random.default_rng(1)
    pal = np.array([pv.Color(c).float_rgb for c in COLORS["cells"]])
    ids = np.unique(cells.cell_data["sub"])
    pick = {k: pal[rng.integers(len(pal))] for k in ids}
    cells.cell_data["rgb"] = np.array([pick[k] for k in cells.cell_data["sub"]])
    pl.add_mesh(cells, scalars="rgb", rgb=True)
    pl.add_mesh(st["wall"], color="crimson", opacity=0.5)
    fluid = st["fluid"]
    fluid.point_data["q"] = at(st["q"], frac)
    seeds = pv.PolyData(fluid.extract_cells(st["seed_cells"]).cell_centers().points)
    lines = fluid.streamlines_from_source(
        seeds,
        vectors="q",
        integration_direction="both",
        interpolator_type="cell",
        max_step_length=0.1,
        max_steps=2000,
    )
    lines.point_data["speed"] = np.linalg.norm(lines.point_data["q"], axis=1)
    pl.add_mesh(
        lines,
        scalars="speed",
        clim=CLIM,
        cmap=CMAP,
        opacity=[0.3, 0.8, 1.0],
        line_width=4.5,
        show_scalar_bar=False,
    )
    focal, dist, d = st["camera"]
    d = rotate_about_y(d, -12.0 * frac)  # slow orbit
    pl.camera_position = [tuple(focal + dist * d), tuple(focal), (0, 1, 0)]
    pl.camera.view_angle = 30
    pl.render()  # screenshot alone returns the last rendered image
    img = Image.fromarray(pl.screenshot(None, return_img=True))
    pl.close()
    dr = ImageDraw.Draw(img)
    pulse(img, 60, 40, 640, 70, frac)  # as on the gap cards
    dr.text((60, 122), SLOW, font=ImageFont.truetype(FONT, 24), fill=(170, 170, 170))
    img.save(png)
    return i


def _job(args):
    return render(*args)


def frames(out, workers=4):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    setup()
    jobs = [(i, out / f"f{i:04d}.png") for i in range(N_FRAMES)]
    with mp.get_context("fork").Pool(workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(_job, jobs), 1):
            print(f"\r  frame {k}/{N_FRAMES}", end="", flush=True)
    print()
    info = [
        {"phase": "flow3d", "t_ms": round(100 * i / N_FRAMES, 2)}
        for i in range(N_FRAMES)
    ]
    (out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        setup()
        render(int(sys.argv[3]) if len(sys.argv) > 3 else 22, sys.argv[2])
    elif sys.argv[1] == "frames":
        frames(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)

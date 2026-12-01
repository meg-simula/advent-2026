"""3D clip frames for Ch.11, written as 1080x1080 PNG frames plus a JSON list
of (phase, time step) per frame for the video template. Two phases, two cuts
(cut_variants.py renders the alternatives):

1. reveal (3 s, the opening card): the whole 5 um cube at rest with the
   corner in front of the stimulus site cut away (variant V2); the camera
   circles the cube and moves in towards the cut corner, mesh edges strong and
   fading to faint;
2. fire (10 s, the firing card; its stills feed the answer card): a block cut
   along the stimulated axon (variant V4), zoomed in, all 200 time steps
   (5 ms) with a slow camera drift.

The firing block is cut once with every time step's K+ carried through the
cut, so each frame only swaps colours and moves the camera. Nothing sticks
out of a cut: the axon is white where it crosses a face.

Usage (knp-emi-cgx env, serial):
    python clip_potassium_3d.py <results dir> <frames dir>
"""

import json
import sys
from pathlib import Path

import adios4dolfinx as a4d
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap

from cut_variants import load_full
from preview_potassium_3d import AXON, CENTRE, ECS, GLIA, HALF, block_of, frame, load
from scalebar import add_scalebar, to_pixels

FPS = 30
N_STEPS = 200
REVEAL, FIRE = 3 * FPS, 10 * FPS
EDGES = {"show_edges": True, "edge_color": "black", "line_width": 0.6}
# reveal: orbit about the vertical axis towards the V2 view, moving in on the site
D2 = np.array([-1.0, 0.8, 0.7]) / np.linalg.norm([-1.0, 0.8, 0.7])
ORBIT_DEG = (-35.0, 0.0)
DIST_REVEAL = (17500.0, 11500.0)
EDGE_REVEAL = (0.55, 0.22)
# fire: V4 view, zoomed in, slow drift
AZ_FIRE, EL_FIRE, DIST_FIRE = (35.0, 28.0), 25.0, 4600.0
EDGE_FIRE = 0.18
# K+ in the extracellular space: lime
K_CMAP = LinearSegmentedColormap.from_list(
    "lime", ["#1a2606", "#3f6a10", "#7fb81f", "#c6ec5a", "#f4ffd0"]
)


def ease(t: float) -> float:
    return 0.5 - 0.5 * np.cos(np.pi * t)


def rot_z(v: np.ndarray, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def add_parts(pl, part, scalars: str = "dK") -> list:
    lab = part.cell_data["label"]
    ecs = part.extract_cells(lab == ECS)
    actors = [
        pl.add_mesh(
            ecs,
            scalars=scalars,
            cmap=K_CMAP,
            clim=(-5, 150),
            show_scalar_bar=False,
            **EDGES,
        ),
        pl.add_mesh(
            part.extract_cells((lab != ECS) & (lab != AXON) & ~np.isin(lab, GLIA)),
            color="#3a3a3a",
            **EDGES,
        ),
        pl.add_mesh(part.extract_cells(np.isin(lab, GLIA)), color="#2f4a4a", **EDGES),
        pl.add_mesh(part.extract_cells(lab == AXON), color="#e8e8e8", **EDGES),
    ]
    return ecs, actors


def snap(pl, path: Path, position, focal, up) -> None:
    pl.camera.position, pl.camera.focal_point, pl.camera.up = position, focal, up
    pl.camera.view_angle = 30
    pl.camera_set = True  # keep our camera (no auto reset on first render)
    pl.render()  # screenshot() alone does not re-render after changes
    pl.screenshot(str(path))


def main(results: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = []

    # 1. reveal: whole cube, corner cut away at the stimulus site (V2), at rest
    full, n, _ = load_full(results, 0)
    lo, hi = np.array(full.bounds[::2]), np.array(full.bounds[1::2])
    mid = (lo + hi) / 2
    cube = full.clip_box(
        (lo[0] - 1, CENTRE[0], CENTRE[1], hi[1] + 1, CENTRE[2], hi[2] + 1), invert=True
    )
    del full
    pl = pv.Plotter(off_screen=True, window_size=(1080, 1080), border=False)
    pl.set_background("black")
    _, actors = add_parts(pl, cube)
    # 1 um scale bar just outside the top edge between the x = min face and the
    # top face (left of the cut corner), label above it: stays in view as the
    # camera moves in on the cut
    label_at = add_scalebar(
        pl, (lo[0] - 60, CENTRE[1] - 1500, hi[2] + 60), (0, 1, 0), (0, 0, -1)
    )
    for k in range(REVEAL):
        t = ease(k / (REVEAL - 1))
        for a in actors:
            a.prop.edge_opacity = EDGE_REVEAL[0] + t * (EDGE_REVEAL[1] - EDGE_REVEAL[0])
        focal = mid + t * (CENTRE - mid) * 0.6  # drift towards the cut corner
        view = rot_z(D2, ORBIT_DEG[0] + t * (ORBIT_DEG[1] - ORBIT_DEG[0]))
        dist = DIST_REVEAL[0] + t * (DIST_REVEAL[1] - DIST_REVEAL[0])
        snap(pl, out / f"f{k:04d}.png", focal + dist * view, focal, (0, 0, 1))
        frames.append(
            {
                "phase": "reveal",
                "step": 0,
                "t_ms": 0.0,
                "scalebar": {"label": "1 µm", "xy": to_pixels(pl, label_at, 1080)},
            }
        )
    pl.close()
    del cube

    # 2. fire: block cut along the axon (V4), every time step carried through the cut
    fname, grid, K_e, K0, n = load(results)
    ids = grid["vtkOriginalPointIds"]
    for s in range(N_STEPS + 1):
        a4d.read_function(fname, K_e, time=s, name="K_e")
        grid.point_data[f"k{s}"] = (1e3 * (K_e.x.array[ids] - K0)).astype(np.float32)
    grid.point_data["dK"] = grid.point_data["k0"].copy()
    u, _ = frame(n)
    block = block_of(grid, u)  # front face contains the axon's direction
    u4, w4 = frame(u)
    pl = pv.Plotter(off_screen=True, window_size=(1080, 1080), border=False)
    pl.set_background("black")
    ecs, actors = add_parts(pl, block)
    for a in actors:
        a.prop.edge_opacity = EDGE_FIRE
    # 1 um scale bar just below the bottom edge of the front face, along it
    bar0 = CENTRE - (HALF + 60) * w4 - 60 * u - 0.9 * HALF * u4
    label_fire = add_scalebar(pl, bar0, u4, w4)
    for j in range(FIRE):
        t = j / (FIRE - 1)
        s = round(t * N_STEPS)
        ecs.point_data["dK"][:] = ecs.point_data[f"k{s}"]
        ecs.Modified()
        az, el = (
            np.radians(AZ_FIRE[0] + ease(t) * (AZ_FIRE[1] - AZ_FIRE[0])),
            np.radians(EL_FIRE),
        )
        view = (
            -np.cos(el) * np.cos(az) * u
            + np.cos(el) * np.sin(az) * u4
            + np.sin(el) * w4
        )
        k = REVEAL + j
        snap(
            pl,
            out / f"f{k:04d}.png",
            CENTRE + DIST_FIRE * view,
            CENTRE + 280 * u,
            tuple(w4),
        )
        frames.append(
            {
                "phase": "fire",
                "step": s,
                "t_ms": round(s * 0.025, 4),
                "scalebar": {"label": "1 µm", "xy": to_pixels(pl, label_fire, 1080)},
            }
        )
    (out / "frames.json").write_text(json.dumps({"fps": FPS, "frames": frames}))
    print(f"wrote {len(frames)} frames to {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

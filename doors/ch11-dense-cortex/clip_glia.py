"""Frames for the Ch.11 glia card: the astrocyte next to the axon (cell 100) at
2.5 ms, with the stimulated axon in white, coloured by the rise in its K+ on its own scale (min..max at that time,
as in the chapter's Fig. 13A), turning slowly. 1080x1080 PNG frames plus a
frames.json (phase "orbit", and the colour-scale range in uM).

Usage (knp-emi-cgx env, serial):
    python clip_glia.py <results dir> <frames dir> [time step]
"""

import json
import sys
from pathlib import Path

import adios4dolfinx as a4d
import numpy as np
import pyvista as pv

from preview_glia import GLIA_CMAP, load_all
from preview_potassium_3d import frame
from scalebar import add_scalebar, to_pixels

FPS, SECONDS, ORBIT_DEG = 30, 3.0, 50.0
ASTRO, AXON = 100, 56


def rotate(v: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.radians(deg)
    axis = axis / np.linalg.norm(axis)
    return (
        v * np.cos(a)
        + np.cross(axis, v) * np.sin(a)
        + axis * (axis @ v) * (1 - np.cos(a))
    )


def main(results: str, out_dir: str, step: int = 100) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fname, grid, K, n = load_all(results)
    astro_cells = grid.extract_cells(grid.cell_data["label"] == ASTRO)
    pts = astro_cells["vtkOriginalPointIds"]
    a4d.read_function(fname, K, time=0, name="K_i")
    k0 = K.x.array[pts].copy()
    a4d.read_function(fname, K, time=step, name="K_i")
    astro_cells.point_data["dKi"] = 1e3 * (K.x.array[pts] - k0)  # uM
    surf = astro_cells.extract_surface()
    lo, hi = float(surf["dKi"].min()), float(surf["dKi"].max())

    u, _ = frame(n)
    u4, w4 = frame(u)
    az, el = np.radians(35), np.radians(25)
    view0 = (
        -np.cos(el) * np.cos(az) * u + np.cos(el) * np.sin(az) * u4 + np.sin(el) * w4
    )
    centre = np.array(surf.center)
    radius = 0.5 * np.linalg.norm(
        np.array(surf.bounds[1::2]) - np.array(surf.bounds[::2])
    )
    dist = (
        0.9 * radius / np.tan(np.radians(15))
    )  # (nearly) the whole cell in a 30 degree view

    pl = pv.Plotter(off_screen=True, window_size=(1080, 1080), border=False)
    pl.set_background("black")
    pl.add_mesh(
        surf,
        scalars="dKi",
        cmap=GLIA_CMAP,
        clim=(lo, hi),
        show_scalar_bar=False,
        smooth_shading=True,
    )
    # The stimulated axon, white as elsewhere in the door, running through the
    # cube (whole, not cut, so nothing sticks out of a face)
    axon = grid.extract_cells(grid.cell_data["label"] == AXON).extract_surface()
    pl.add_mesh(axon, color="#e8e8e8", smooth_shading=True)
    # 1 um scale bar below the cell, across the view at the middle of the orbit:
    # right of centre on screen (0.6 radius; `right` points left in this view)
    # and a little higher, so its label clears the card's key and the
    # player-control strip.
    right = np.cross(view0, w4)
    rhat = right / np.linalg.norm(right)
    label_at = add_scalebar(
        pl, centre - 0.66 * radius * w4 - (0.6 * radius + 500) * rhat, right, w4
    )
    frames = []
    for k in range(int(FPS * SECONDS)):
        t = k / (FPS * SECONDS - 1)
        view = rotate(view0, w4, -ORBIT_DEG / 2 + ORBIT_DEG * t)
        pl.camera.position, pl.camera.focal_point, pl.camera.up = (
            centre + dist * view,
            centre,
            tuple(w4),
        )
        pl.camera.view_angle = 30
        pl.camera_set = True
        pl.render()
        pl.screenshot(str(out / f"f{k:04d}.png"))
        frames.append(
            {
                "phase": "orbit",
                "step": step,
                "t_ms": round(step * 0.025, 4),
                "scalebar": {"label": "1 µm", "xy": to_pixels(pl, label_at, 1080)},
            }
        )
    (out / "frames.json").write_text(
        json.dumps({"fps": FPS, "frames": frames, "range_uM": [lo, hi]})
    )
    print(
        f"wrote {len(frames)} frames to {out}; K+ rise {lo:.2f}..{hi:.2f} uM at {step * 0.025:.2f} ms"
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:4]))

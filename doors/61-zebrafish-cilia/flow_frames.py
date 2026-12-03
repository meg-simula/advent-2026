"""Frames for the door on Herlyng et al., Fluids Barriers CNS 2025: the
cilia-driven flow in the brain ventricles of an embryonic zebrafish, from the
published flow solver's output (model C: cilia and cardiac forces; one cardiac
cycle, outputs 0..20), all cilia vs without the dorsal cilia.

Shown as the paper does (its Fig. 1 e, h-j): streamlines of the computed
velocity, coloured by speed (um/s, one scale for both), inside the ventricle
shell (the paper's mesh, translucent). The ciliated walls are marked with the
solver's own tests (src/utilities/mesh.py: a boundary facet belongs to a
region when all its vertices pass the region's test).

Time: output 0 is the zero initial state; outputs 1..20 are t = dt..T, and the
flow is periodic, so output 20 (t = T) stands for t = 0. Between outputs the
velocity is interpolated linearly. Streamlines start from the same fixed seeds
in every frame and both runs.

Lengths in the mesh and output are in mm, velocities in mm/s.

Usage: python flow_frames.py preview <out.png> [output]
       python flow_frames.py frames <out dir> [n flow frames]
"""

import json
import sys
from pathlib import Path

import meshio
import numpy as np
import pyvista as pv
import seaborn as sns
import vtk
from matplotlib.colors import ListedColormap
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
import read_vtx

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "external/zebrafish-cilia-csf"
sys.path.insert(0, str(REPO / "src"))
from utilities import mesh as zmesh  # the solver's own region tests

OUT = Path(__file__).parent / "results/output/flow"
BP = str(OUT / "velocity_mesh=original_model=C_ciliaScenario={}_dt=0.02252.bp")
PERIOD_MS = 1000 / 2.22  # the solver's cardiac frequency, 2.22 Hz
NOUT = 20  # outputs per cycle
REGIONS = {  # the solver's cilia regions (tags 5-8)
    "dorsal": [zmesh.middle_dorsal_cilia_volume],
    "ventral": [zmesh.middle_ventral_cilia_volume],
    "anterior": [zmesh.anterior_cilia_volume1, zmesh.anterior_cilia_volume2],
}
COLORS = {"dorsal": "#e8d7ab", "ventral": "#1f7a68", "anterior": "#4fc0e6"}
VMAX = 28.0  # um/s, the colour range (the runs' peaks: 27.9 and 7.9)
# mako, the calendar's flow colours, from 0.35: without its dark end, so
# slow lines stay visible on black
SPEED = ListedColormap(
    sns.color_palette("mako", as_cmap=True)(np.linspace(0.35, 1.0, 256))
)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
SIDE = np.array([0.0, -1.0, 0.0])  # the camera looks from -y: anterior left, dorsal up
CASES = [("all_cilia", "all cilia", None), ("rm_dorsal", "no dorsal cilia", "dorsal")]


def shell():
    m = meshio.read(REPO / "geometries/standard/original_ventricles.xdmf")
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: m.cells_dict["tetra"]}, m.points)
    surf = grid.extract_surface()
    tri = surf.faces.reshape(-1, 4)[:, 1:]
    region = np.full(surf.n_cells, "", dtype=object)
    for name, tests in REGIONS.items():
        for test in tests:
            ok = test(surf.points.T)  # per vertex, as dolfinx's marker functions
            region[np.all(ok[tri], axis=1)] = name
    surf.cell_data["region"] = region.astype(str)
    return surf


class Cycle:
    """One run's velocity over the cycle, at the vertices (P1 copy of P2)."""

    def __init__(self, scenario):
        self.grid = read_vtx.read(BP.format(scenario), NOUT).linear_copy()
        self.u = [
            read_vtx.read(BP.format(scenario), k).linear_copy().point_data["u"]
            for k in range(1, NOUT + 1)
        ]
        self.u.insert(0, self.u[-1])  # index 0: t = 0, the same as t = T (output 20)

    def at(self, s):
        """The grid with the velocity at phase s of the cycle (0..1)."""
        x = (s % 1.0) * NOUT
        k, w = int(np.floor(x)), x - np.floor(x)
        self.grid.point_data["u"] = (1 - w) * self.u[k] + w * self.u[min(k + 1, NOUT)]
        return self.grid


def seeds(grid, n=400, seed=3):
    rng = np.random.default_rng(seed)
    lo, hi = np.array(grid.bounds[::2]), np.array(grid.bounds[1::2])
    pts = lo + (hi - lo) * rng.random((6 * n, 3))
    return pv.PolyData(pts[grid.find_containing_cell(pts) >= 0][:n])


def streamlines(grid, src):
    st = grid.streamlines_from_source(  # steps in cell lengths; max_time is a length (mm)
        src,
        vectors="u",
        integration_direction="both",
        initial_step_length=0.3,
        max_step_length=0.5,
        max_steps=3000,
        max_time=1.5,
        terminal_speed=1e-12,
    )
    st.point_data["speed"] = 1000 * np.linalg.norm(st.point_data["u"], axis=1)
    return st


def side_camera(pl, surf, angle=9.2, turn=0.0, lift=0.0):
    """Side view (anterior left, dorsal up), optionally turned about the
    vertical axis by `turn` degrees and raised by `lift` degrees."""
    c = np.array(surf.center)
    a, b = np.radians(turn), np.radians(lift)
    d = np.array([np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), np.sin(b)])
    pl.camera.position = tuple(c + 2.0 * d)
    pl.camera.focal_point = tuple(c)
    pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = (
        angle  # vertical; 9.2: the ventricles fill ~90% of a 2:1 panel
    )
    pl.camera_set = True


def plotter(size):
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    return pl


def add_shell(pl, surf, missing=None, wall=0.10, cilia=0.55, edges=False):
    pl.add_mesh(
        surf,
        color="#9da2a5",
        opacity=wall,
        show_edges=edges,
        edge_color="#5c6166",
        line_width=1,
    )
    for name, color in COLORS.items():
        part = surf.extract_cells(np.flatnonzero(surf.cell_data["region"] == name))
        dim = name == missing
        pl.add_mesh(
            part, color="#555555" if dim else color, opacity=0.25 if dim else cilia
        )


def project(pl, xyz, size):
    """World point -> panel pixel (x right, y down)."""
    co = vtk.vtkCoordinate()
    co.SetCoordinateSystemToWorld()
    co.SetValue(*map(float, xyz))
    x, y = co.GetComputedDoubleDisplayValue(pl.renderer)
    return [round(x, 1), round(size[1] - y, 1)]


def region_anchor(surf, name, nudge=(0.0, 0.0, 0.0)):
    part = surf.extract_cells(np.flatnonzero(surf.cell_data["region"] == name))
    return np.array(part.center) + np.array(nudge)


def opening_frames(surf, out, n_open=90, n_regions=60):
    """Phase open: the shell turns from a raised three-quarter view to the
    side view. Phase regions: the side view, the cilia regions labelled."""
    size = (1080, 1080)
    pl = plotter(size)
    add_shell(pl, surf, wall=0.24, cilia=0.9, edges=True)  # brighter than the defaults
    info = []
    anchors = {  # label positions: a little off each region, in mm
        "dorsal": region_anchor(surf, "dorsal", (0.0, 0.0, 0.035)),
        "ventral": region_anchor(surf, "ventral", (0.0, 0.0, -0.045)),
        "anterior": region_anchor(surf, "anterior", (0.05, 0.0, 0.06)),
    }
    for k in range(n_open + n_regions):
        if k < n_open:
            s = 0.5 - 0.5 * np.cos(np.pi * k / (n_open - 1))  # ease in and out
            side_camera(pl, surf, angle=18, turn=-35 * (1 - s), lift=25 * (1 - s))
            phase, labels = "ventricles", []
        else:
            side_camera(pl, surf, angle=18)
            a = min(1.0, (k - n_open) / 12)
            phase = "ventricles"  # one card with the turning shell
            labels = [
                {
                    "text": f"{name} cilia",
                    "xy": project(pl, anchors[name], size),
                    "size": 34,
                    "alpha": a,
                    "color": tuple(int(COLORS[name][j : j + 2], 16) for j in (1, 3, 5)),
                }
                for name in anchors
            ]
        pl.render()
        pl.screenshot(out / f"f{k:04d}.png")
        info.append({"phase": phase, "labels": labels})
    pl.close()
    return info


def flow_frames(surf, out, n, start):
    """Phase flow: both runs over one cycle, the same moment in both panels."""
    size = (1080, 540)
    runs = [(Cycle(sc), label, missing) for sc, label, missing in CASES]
    src = seeds(runs[0][0].grid)
    pls = []
    for _, _, missing in runs:
        pl = plotter(size)
        add_shell(pl, surf, missing=missing)
        side_camera(pl, surf)
        pls.append(pl)
    f = ImageFont.truetype(FONT, 32)
    info = []
    for j, s in enumerate(np.arange(n) / n):
        img = Image.new("RGB", (1080, 1080))
        peaks = []
        for k, ((cyc, label, _), pl) in enumerate(zip(runs, pls)):
            st = streamlines(cyc.at(s), src)
            peaks.append(
                float(1000 * np.linalg.norm(cyc.grid.point_data["u"], axis=1).max())
            )
            pl.add_mesh(
                st.tube(radius=0.0011),
                scalars="speed",
                cmap=SPEED,
                clim=(0, VMAX),
                show_scalar_bar=False,
                name="st",
            )
            pl.render()
            img.paste(
                Image.fromarray(pl.screenshot(None, return_img=True)), (0, 540 * k)
            )
            d = ImageDraw.Draw(img)
            d.text(
                (1040 - f.getlength(label), 540 * k + 30),
                label,
                font=f,
                fill=(235, 235, 235),
            )
        img.save(out / f"f{start + j:04d}.png")
        t = s * PERIOD_MS
        info.append(
            {
                "phase": "flow",
                "t_ms": round(t, 1),
                "stamp": f"{t:.0f} ms",
                "peak_um_s": [round(p, 2) for p in peaks],
            }
        )
        print(f"\r  flow {j + 1}/{n}", end="", flush=True)
    print()
    for pl in pls:
        pl.close()
    return info


def frames(out, n_flow=180):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    surf = shell()
    info = opening_frames(surf, out)
    info += flow_frames(surf, out, n_flow, len(info))
    (out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
    print("wrote", len(info), "frames to", out)


def preview(png, output=15):
    surf = shell()
    print(
        {k: int((surf.cell_data["region"] == k).sum()) for k in COLORS},
        "facets per region",
    )
    s = output / NOUT
    runs = [(Cycle(sc), label, missing) for sc, label, missing in CASES]
    src = seeds(runs[0][0].grid)
    img = Image.new("RGB", (1080, 1080))
    for k, (cyc, label, missing) in enumerate(runs):
        pl = plotter((1080, 540))
        add_shell(pl, surf, missing=missing)
        st = streamlines(cyc.at(s), src)
        pl.add_mesh(
            st.tube(radius=0.0011),
            scalars="speed",
            cmap=SPEED,
            clim=(0, VMAX),
            show_scalar_bar=False,
        )
        side_camera(pl, surf)
        pl.render()
        img.paste(Image.fromarray(pl.screenshot(None, return_img=True)), (0, 540 * k))
        pl.close()
    img.save(png)


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        preview(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 15)
    elif sys.argv[1] == "frames":
        frames(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 180)

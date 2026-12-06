"""Frames for the door on Benedusi et al., SIAM J Sci Comput 2024: the
re-run of Model D (three neurons and four astrocytes in extracellular space,
the paper's EMIx code as published, eX3) and the solver's iterations.

Phases (panel frames, 1080 x 1080):
  cells  the cells turning, at rest: neurons coloured by their membrane
         potential, astrocytes translucent green
  fire   the computed membrane potential over the run (5 ms, 100 steps of
         0.05 ms; linear in time between steps), the neurons stimulated at
         x > 80 um (the script's own stimulus); a counter of the unknowns and
         of the solver's iterations at each step (from the run's log)
  fields every computed field on the horizontal cut through the middle of the
         block (z = 38 um; extract_slice.py): outside the cells the potential
         (relative to its mean over the cut: with the run's Neumann boundary
         conditions it is fixed only up to a constant, and drifts as a whole)
         and the K+ concentration; inside the cells the Na+ and K+
         concentrations
  chart  iterations per time step against the number of unknowns for every
         model we re-ran (A in 2D and 3D on the workstation; C, D and B on
         eX3): the points appear one by one

Data: results/model_D_video/model_D_membrane.npz (extract_membrane.py on the
run's solution.xdmf) and the run's log (per-step iterations).

Usage: python emix_frames.py frames <out dir> [workers]
       python emix_frames.py preview <phase> <out.png>
"""

import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RUN = HERE / "results/model_D_video"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
# the calendar's colours: membrane potential purple -> orange
# (as the door on 20 Dec), extracellular K+ lime, intracellular K+ teal, Na+ amber
VM_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "vm", ["#3a3f73", "#5b3f8f", "#a23b8f", "#e0607e", "#f6a05a", "#fde08b"]
)
VM_CLIM = (-80.0, 40.0)  # mV: dark purple at rest, pale orange firing
LIME = matplotlib.colors.LinearSegmentedColormap.from_list(
    "lime", ["#1a2606", "#3f6a10", "#7fb81f", "#c6ec5a", "#f4ffd0"]
)
TEAL = matplotlib.colors.LinearSegmentedColormap.from_list(
    "teal", ["#1d3434", "#2f8f88", "#4fd8c4", "#8ffff0"]
)
# Na+ sits near 12 of its 12-15 mM range almost everywhere: amber starts at a
# visible dark tone, not black
AMBER = matplotlib.colors.LinearSegmentedColormap.from_list(
    "amber", ["#5e3c12", "#8c5c18", "#b9821f", "#dfa82e", "#f3cd66", "#fcecbc"]
)
ASTRO = "#3fa88c"  # astrocytes: translucent green
N = {"cells": 120, "fire": 210, "plane": 150, "fields": 228, "chart": 120}
UNKNOWNS_D = 6_667_300  # "System size" in the run's log

# our re-runs (mean iterations per step from the logs; B: the 30-step check); README.md
RUNS = [  # (label, unknowns, iterations, where, label dy, label side)
    ("Model A, 2D", 4_612, 2.3, "workstation", 0.6, "center"),
    ("Model A, 3D", 39_452, 2.35, "workstation", -0.9, "center"),
    ("Model C: dendrite, astrocytes", 1_998_428, 3.73, "eX3", -0.12, "right"),
    ("Model B: one astrocyte", 5_340_924, 4.8, "eX3", 0.6, "center"),
    ("Model D: neurons, astrocytes", 6_667_300, 4.2, "eX3", -0.9, "center"),
]


def iterations():
    (log_file,) = RUN.glob("xmas-57-run-*.out")  # the run's Slurm log
    log = log_file.read_text()
    return [
        int(n) for n in re.findall(r"Linear solve converged.*?iterations (\d+)", log)
    ]


_scene = {}


def scene():
    if _scene:
        return _scene
    r = np.load(RUN / "model_D_membrane.npz")
    pts = 1e6 * r["points"].astype(float)  # m -> um
    tri, cell = r["tri"], r["cell"]
    faces = np.c_[np.full(len(tri), 3), tri].ravel()
    surf = pv.PolyData(pts, faces)
    surf.cell_data["cell"] = cell
    neurons = surf.extract_cells(np.flatnonzero(cell == 3)).extract_surface()
    astro = surf.extract_cells(np.flatnonzero(cell == 2)).extract_surface()
    b = np.load(RUN / "model_D_boundary.npz")  # extract_boundary.py
    box = pv.PolyData(
        b["points"].astype(float), np.c_[np.full(len(b["tri"]), 3), b["tri"]].ravel()
    )
    _scene["box"] = box
    _scene.update(
        neurons=neurons,
        astro=astro,
        nid=neurons.point_data["vtkOriginalPointIds"],
        t=r["t"],
        vm=r["vm"],
        center=np.array(surf.center),
    )
    return _scene


def render(
    vm_points, azimuth, size=(1080, 1080), outline=0.0, top=0.0, cut=None, dist=240.0
):
    """The cells (neurons by membrane potential, astrocytes translucent);
    outline: opacity of the block's outer surface mesh (the extracellular
    space's outer boundary) as a wireframe; top: 0 = the oblique view, 1 =
    straight down; cut: (z0, a) the plane z = z0 drawn with opacity a, and
    the cells above it removed."""
    sc = scene()
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    n = sc["neurons"].copy()
    n.point_data["vm"] = vm_points[sc["nid"]]
    astro = sc["astro"]
    cut_on = cut is not None and cut[1] > 1.0  # the cells above the plane gone
    sl = cut[2] if cut is not None and len(cut) > 2 else 0.0  # the cut itself
    if cut_on:
        n = n.clip(normal="z", origin=(0, 0, cut[0]), invert=True)
        astro = astro.clip(normal="z", origin=(0, 0, cut[0]), invert=True)
    pl.add_mesh(
        n,
        scalars="vm",
        cmap=VM_CMAP,
        clim=VM_CLIM,
        smooth_shading=True,
        show_scalar_bar=False,
        opacity=1.0 - 0.85 * sl,
    )
    pl.add_mesh(astro, color=ASTRO, opacity=0.22 * (1 - sl), smooth_shading=True)
    if sl > 0:  # the cut faces, as in the panels that follow
        sd = slice_data()
        for reg in ("extra", "intra"):
            p = sd[f"{reg}_points"].astype(float)
            m = pv.PolyData(
                p, np.c_[np.full(len(sd[f"{reg}_tri"]), 3), sd[f"{reg}_tri"]].ravel()
            )
            if reg == "extra":
                pl.add_mesh(m, color="#2a2f36", opacity=sl)
            else:
                m.cell_data["tag"] = sd["intra_tag"]
                for tag, col in ((3, "#5b3f8f"), (2, ASTRO)):  # neurons: V_m purple
                    part = m.extract_cells(np.flatnonzero(sd["intra_tag"] == tag))
                    pl.add_mesh(part, color=col, opacity=sl)
    if outline > 0:
        pl.add_mesh(
            sc["box"], style="wireframe", color="#c8cdd0", opacity=outline, line_width=1
        )
    if cut is not None and cut[1] > 0:
        lo, hi = sc["box"].bounds[::2], sc["box"].bounds[1::2]
        plane = pv.Plane(
            center=(0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), cut[0]),
            i_size=hi[0] - lo[0],
            j_size=hi[1] - lo[1],
        )
        pl.add_mesh(plane, color="#e8d7ab", opacity=0.25 * min(cut[1], 1.0) * (1 - sl))
        pl.add_mesh(plane.extract_feature_edges(), color="#e8d7ab", line_width=3)
    c = sc["center"]
    a = np.radians(azimuth)
    d0 = np.array([np.cos(a), np.sin(a), 0.55])
    d0 /= np.linalg.norm(d0)
    d = (1 - top) * d0 + top * np.array([0.0, 0.0, 1.0])
    d /= np.linalg.norm(d)
    up = (1 - top) * np.array([0.0, 0.0, 1.0]) + top * np.array([0.0, 1.0, 0.0])
    pl.camera.focal_point = tuple(c)
    pl.camera.position = tuple(c + dist * d)
    pl.camera.up = tuple(up / np.linalg.norm(up))
    pl.camera.view_angle = 30
    pl.camera_set = True
    pl.renderer.ResetCameraClippingRange()
    pl.render()
    img = Image.fromarray(pl.screenshot(None, return_img=True))
    pl.close()
    return img


def counter(img, its):
    d = ImageDraw.Draw(img)
    f1, f2 = ImageFont.truetype(FONT, 30), ImageFont.truetype(FONT, 26)
    lines = [
        (f"{UNKNOWNS_D / 1e6:.1f} million unknowns", f1, (235, 235, 235)),
        (f"solver iterations this step: {its}", f2, (232, 215, 171)),
    ]
    y = 34
    for text, f, col in lines:
        x = 1040 - f.getlength(text)
        d.text((x + 2, y + 2), text, font=f, fill=(0, 0, 0))
        d.text((x, y), text, font=f, fill=col)
        y += 42


def cells_frame(i):
    sc = scene()
    s = i / (N["cells"] - 1)
    outline = float(np.clip(min(s / 0.3, (1 - s) / 0.25), 0, 1)) * 0.6
    img = render(sc["vm"][0], 20 + 25 * s, outline=outline, dist=300.0)
    return img, {"phase": "cells"}


def fire_frame(i):
    sc = scene()
    t, vm = sc["t"], sc["vm"]
    s = (len(t) - 1) * i / (N["fire"] - 1)
    k = min(int(s), len(t) - 2)
    w = s - k
    img = render((1 - w) * vm[k] + w * vm[k + 1], 45 + 20 * i / (N["fire"] - 1))
    its = iterations()
    counter(img, its[min(max(round(s) - 1, 0), len(its) - 1)])
    tm = (1 - w) * t[k] + w * t[k + 1]
    return img, {
        "phase": "fire",
        "t_ms": round(1000 * tm, 3),
        "stamp": f"{1000 * tm:.2f} ms",
    }


def chart_frame(i):
    shown = min(len(RUNS), 1 + int(len(RUNS) * i / (0.7 * N["chart"])))
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    ax = fig.add_axes([0.14, 0.14, 0.80, 0.70], facecolor="black")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#777777")
    ax.tick_params(colors="#bbbbbb", labelsize=20)
    ax.set_xscale("log")
    ax.set_xlim(1e3, 3e7)
    ax.set_ylim(0, 10)
    ax.set_xlabel("unknowns per time step", color="#bbbbbb", fontsize=22)
    ax.set_ylabel("solver iterations per step", color="#bbbbbb", fontsize=22)
    ax.axhspan(2, 5, color="#e8d7ab", alpha=0.08, lw=0)
    for label, n, its, _, dy, side in RUNS[:shown]:
        ax.plot(n, its, "o", color="#e8d7ab", ms=16)
        x = n / 1.6 if side == "right" else n  # left of the point
        ax.text(x, its + dy, label, color="#e8e8e8", fontsize=17, ha=side)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return img, {"phase": "chart"}


def plane_frame(i):
    """Where the cut is: the plane at mid-height appears, the cells above it
    go, and the camera turns to look straight down (as the panels that
    follow)."""
    sc = scene()
    s = i / (N["plane"] - 1)
    z0 = float(slice_data()["z0_um"])
    a = float(np.clip(s / 0.25, 0, 1)) + float(s > 0.35)  # plane in, then the cut
    top = 0.5 - 0.5 * np.cos(np.pi * float(np.clip((s - 0.3) / 0.5, 0, 1)))
    sl = float(np.clip((s - 0.7) / 0.25, 0, 1))  # the cut faces appear
    img = render(sc["vm"][0], 65.0, top=top, cut=(z0, a, sl), dist=200.0)
    return img, {"phase": "plane"}


_slice = {}


def slice_data():
    if not _slice:
        _slice.update(np.load(RUN / "model_D_slice.npz"))
    return _slice


# (region, field, label, colour map, range, unit scale, centre on the mean)
PANELS = [
    (
        "extra",
        "phi",
        "extracellular potential − mean (µV)",  # relative to its mean over the cut
        "berlin",
        (-60, 60),
        1000.0,
        True,
    ),
    ("extra", "K", "extracellular K⁺ (mM)", LIME, (4.0, 4.12), 1.0, False),
    ("intra", "Na", "intracellular Na⁺ (mM)", AMBER, (12.0, 15.0), 1.0, False),
    ("intra", "K", "intracellular K⁺ (mM)", TEAL, (121.5, 125.0), 1.0, False),
]


# the plain cut, as the plane card: extracellular space, neurons, astrocytes
CUT_CMAP = matplotlib.colors.ListedColormap(
    ["#2a2f36", "#5b3f8f", ASTRO]
)  # neurons: V_m purple
PLANE_HALF = 53.6  # um: half the width the plane card's last frame shows
_plane_end = {}


def plane_end():
    """The plane card's last frame, to cross-fade from."""
    if not _plane_end:
        _plane_end["img"] = plane_frame(N["plane"] - 1)[0]
    return _plane_end["img"]


def panel_rect(j):
    """Panel j's place in the 2 x 2 layout (figure fractions); the lower
    colour bars well above the bottom edge (a player's controls)."""
    x0, y0 = 0.06 + 0.5 * (j % 2), 0.52 - 0.44 * (j // 2)
    return np.array([x0, y0 + 0.06, 0.38, 0.31])


FULL = np.array([0.0, 0.0, 1.0, 1.0])  # the cut as the plane card leaves it
SINGLE = np.array([0.15, 0.19, 0.70, 0.70])  # one large panel, label and bar


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * float(np.clip(x, 0, 1)))


def fields_panels(panels, k=0, w=0.0):
    """Panels [(j, rect, mode)], mode "plain" (cells by type, the
    extracellular space dark) or "field" (panel j's field between saved steps
    k and k + 1, weight w, with its label and colour bar, sized with the
    panel)."""
    sd = slice_data()
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    for j, rect, mode in panels:
        reg, name, label, cmap, clim, scale, centre = PANELS[j]
        ax = fig.add_axes(list(rect), facecolor="#111317")
        if mode == "plain":
            for rg in ("extra", "intra"):
                p, tri = sd[f"{rg}_points"], sd[f"{rg}_tri"]
                if rg == "extra":
                    cat = np.zeros(len(tri))
                else:
                    cat = np.where(sd["intra_tag"] == 3, 1.0, 2.0)
                ax.tripcolor(
                    p[:, 0],
                    p[:, 1],
                    tri,
                    facecolors=cat,
                    cmap=CUT_CMAP,
                    vmin=-0.5,
                    vmax=2.5,
                    edgecolors="none",
                )
        else:
            p = sd[f"{reg}_points"]
            v = (1 - w) * sd[f"{reg}_{name}"][k] + w * sd[f"{reg}_{name}"][k + 1]
            if centre:
                v = v - v.mean()
            im = ax.tripcolor(
                p[:, 0],
                p[:, 1],
                sd[f"{reg}_tri"],
                scale * v,
                shading="gouraud",
                cmap=cmap,
                vmin=clim[0],
                vmax=clim[1],
            )
            g = float(np.clip((rect[2] - 0.38) / (SINGLE[2] - 0.38), 0, 1))
            ax.set_title(label, color="#e8e8e8", fontsize=17 + 7 * g, loc="left", pad=6)
            x, y, wd, _ = rect
            cax = fig.add_axes(
                [x + 0.105 * wd, y - 0.035 - 0.01 * g, 0.79 * wd, 0.015 + 0.004 * g]
            )
            cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            cb.ax.tick_params(colors="#bbbbbb", labelsize=12 + 4 * g, length=0)
            cb.ax.set_xticks([clim[0], clim[1]])
            cb.outline.set_edgecolor("#555555")
        # FULL: the 3D plane view's own framing (fitted: 98 % overlap both
        # ways with the cut in the plane card's last frame)
        h = PLANE_HALF + (50.5 - PLANE_HALF) * min((1 - rect[2]) / 0.3, 1.0)
        ax.set_aspect("equal")
        ax.set_xlim(50.5 - h, 50.5 + h)
        ax.set_ylim(50.5 - h, 50.5 + h)
        ax.set_axis_off()
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return img


# fields frames: the 3D view hands over to the flat cut (to XFADE), which
# settles as one large panel (to SHRINK) and turns into the extracellular
# potential (to TO_ECS); after a pause (to HOLD) that panel moves to its
# corner while the other three fields fade in (to SPLIT); then the run. Until
# the run starts the fields show the first saved step after t = 0 (at t = 0
# the extracellular potential is flat)
XFADE, SHRINK, TO_ECS, HOLD, SPLIT = 12, 36, 60, 69, 108


def fields_frame(i):
    t = slice_data()["t"]
    nrun = N["fields"] - SPLIT
    s = 1 + (len(t) - 2) * max(i - SPLIT, 0) / (nrun - 1)
    k = min(int(s), len(t) - 2)
    w = s - k
    big = (1 - ease((i - XFADE) / (SHRINK - XFADE))) * FULL + ease(
        (i - XFADE) / (SHRINK - XFADE)
    ) * SINGLE
    f = ease((i - SHRINK) / (TO_ECS - SHRINK))  # plain -> the potential
    if i < TO_ECS:
        img = fields_panels([(0, big, "plain")])
        if f > 0:
            img = Image.blend(img, fields_panels([(0, big, "field")], k, w), f)
    elif i < SPLIT:
        mv = ease((i - HOLD) / (SPLIT - HOLD - 6))
        r0 = (1 - mv) * SINGLE + mv * panel_rect(0)
        one = [(0, r0, "field")]
        g = ease((i - HOLD - 15) / (SPLIT - HOLD - 15))  # the other three
        img = fields_panels(one, k, w)
        if g > 0:
            four = one + [(j, panel_rect(j), "field") for j in (1, 2, 3)]
            img = Image.blend(img, fields_panels(four, k, w), g)
    else:
        img = fields_panels([(j, panel_rect(j), "field") for j in range(4)], k, w)
    b = 1 - i / XFADE  # from the plane card's last frame
    if b > 0:
        img = Image.blend(img, plane_end(), b)
    tm = (1 - w) * t[k] + w * t[k + 1]
    if f > 0:
        d = ImageDraw.Draw(img)  # the time, in the frame (clear of the panels)
        f1 = ImageFont.truetype(FONT, 34)
        g = int(255 * f)
        d.text((40, 18), f"{1000 * tm:.2f} ms", font=f1, fill=(g, g, g))
    return img, {
        "phase": "fields",
        "t_ms": round(1000 * tm, 3),
        "stamp": f"{1000 * tm:.2f} ms",
    }


MAKE = {
    "cells": cells_frame,
    "fire": fire_frame,
    "plane": plane_frame,
    "fields": fields_frame,
    "chart": chart_frame,
}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(out, workers=4, only=None):
    """All phases, or only one (re-rendered in place, the rest kept)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, k = [], 0
    for phase in ("cells", "fire", "plane", "fields", "chart"):
        for i in range(N[phase]):
            jobs.append((phase, i, out / f"f{k:04d}.png"))
            k += 1
    meta = out / "frames.json"
    if only:
        info = json.loads(meta.read_text())["frames"]
        todo = [(n, j) for n, j in enumerate(jobs) if j[0] == only]
        with Pool(workers) as pool:
            for (n, _), new in zip(todo, pool.map(job, [j for _, j in todo])):
                info[n] = new
    else:
        with Pool(workers) as pool:
            info = pool.map(job, jobs, chunksize=4)
    meta.write_text(json.dumps({"fps": 30, "frames": info}))
    print("wrote", len(todo) if only else k, "frames to", out)


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        phase = sys.argv[2]
        MAKE[phase](int(0.4 * N[phase]))[0].save(sys.argv[3])
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 4,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

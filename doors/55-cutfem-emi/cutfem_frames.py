"""Frames for Berre et al. (SIAM J Sci Comput 2024, CutFEM for the EMI
model): from our re-runs of the paper's scripts.

Phases (panel frames, 1080 x 1080; frame files in this order;
the video plays neuron, mesh, slide1, slide2, ap, lfp):
  neuron  the reconstructed neuron turning, alone, the EMI equations small
          and faint in the upper right, the reconstruction credit at the
          bottom
  mesh    the same turn inside its plain grid, the cubes the membrane cuts
          in champagne (legend)
  close   (not in the video) the soma close up: the plain grid's cubes
          faint, the cubes the membrane cuts in champagne, the membrane
          translucent (where the membrane ODEs live, on the cut cells, with
          no membrane-fitted mesh)
  slide1  the sliding cell, the "without" curve traced as it slides
  slide2  the same, both curves, the "with" curve traced (room below for
          the ghost penalty formula)
  ap      the action potential, plus the membrane ODE solution at one probe
          point (v, m, h, n; the run's own probe output) in an inset
  lfp     the extracellular potential on four slices

Phase notes:
  slide   the paper's sensitivity study (sensitivity_pde.jl, the multi-
          dimensional formulation, N = 32, M = 500 as in Fig. 6d): the cell
          (the code's level set: centre (delta/N, 0), radius sqrt(r^2 +
          delta/N), r = 0.5) on the 32 x 32 background grid as delta runs
          from 0 to 1; the grid cells the membrane cuts outlined, the cut
          cells whose inside or outside piece is tiny (< 5 % of the cell)
          filled; below, the computed condition numbers without (gamma = 0)
          and with (gamma = GHOST) ghost penalties, a dot at the moment
  neuron  the reconstructed neuron (NeuroMorpho NMO 76781, the paper's STL);
  mesh    inside its plain background grid (the coarsest grid, 54 x 73 x 18
          cubes): the cubes the membrane cuts
  ap      the action potential (EMI_hh_simulate.jl, the published time step,
          0-1.5 ms; AP_RUN: the middle grid 78 x 106 x 26 when its run is
          present, else the coarsest): the computed membrane potential on the
          neuron
  lfp     the computed extracellular potential on four horizontal slices
          through the box, at the moments of the action potential

Usage: python cutfem_frames.py frames <out dir> [workers] [only this phase]
       python cutfem_frames.py preview <phase> <frac> <out.png>
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from vtkmodules.vtkRenderingCore import vtkCoordinate

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
N = {
    "neuron": 150,
    "close": 135,
    "slide1": 100,
    "slide2": 120,
    "ap": 195,
    "lfp": 110,
    "mesh": 120,
}
NGRID, R0 = 32, 0.5  # sensitivity_pde.jl: n = 32, r = 0.5, domain (-1, 1)^2
CELL = "#6f92f3"  # the cell (as the neurons in the door on 6 Dec)
CUT = "#e8d7ab"  # champagne: the cut grid cells
SLIVER = "#e08a5a"  # cut cells with a tiny piece
WITHOUT, WITH = "#e08a5a", "#79d6ae"  # the two condition-number curves
LIGHT, GREY = (205, 205, 205), (150, 150, 150)
SS = 3  # supersampling for drawn lines and swatches


def pil_font(size):
    return ImageFont.truetype(FONT, size)


def legend(img, items, x, y, size=27, gap=44):
    """Swatches and labels drawn into a panel image, supersampled: items are
    (kind, colour, text) with kind "outline" (a cube's edges), "fill" or
    "line"."""
    big = Image.new("RGBA", (img.width * SS, img.height * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    f = pil_font(size * SS)
    wmax = max(f.getlength(t) for _, _, t in items) + (size * 0.9 + 14) * SS
    d.rounded_rectangle(
        (
            (x - 12) * SS,
            (y - 6) * SS,
            x * SS + wmax + 14 * SS,
            (y + len(items) * gap + 2) * SS,
        ),
        radius=10 * SS,
        fill=(0, 0, 0, 175),
    )
    for j, (kind, col, text) in enumerate(items):
        x0, y0 = x * SS, (y + j * gap) * SS
        w = int(size * 0.9 * SS)
        box = (x0, y0 + 4 * SS, x0 + w, y0 + 4 * SS + w)
        if kind == "outline":
            d.rectangle(box, outline=col, width=3 * SS)
        elif kind == "fill":
            d.rectangle(box, fill=col, outline=CUT, width=2 * SS)
        else:
            mid = y0 + 4 * SS + w // 2
            d.line((x0, mid, x0 + w, mid), fill=col, width=4 * SS)
        d.text((x0 + w + 14 * SS, y0), text, font=f, fill=LIGHT + (255,))
    small = big.resize(img.size, Image.LANCZOS)
    out = img.convert("RGBA")
    out.alpha_composite(small)
    return out.convert("RGB")


def note(img, text, x, y, size=22, fill=GREY):
    d = ImageDraw.Draw(img)
    f = pil_font(size)
    d.rectangle((x - 6, y - 2, x + f.getlength(text) + 6, y + size + 6), fill=(0, 0, 0))
    d.text((x, y), text, font=f, fill=fill)
    return img


def to_px(pl, point, size=1080):
    """World point -> panel pixels (origin top left)."""
    c = vtkCoordinate()
    c.SetCoordinateSystemToWorld()
    c.SetValue(*map(float, point))
    x, y = c.GetComputedDoubleDisplayValue(pl.renderer)
    return float(x), float(size - y)


GHOST = "0.1"  # the ghost-penalty weight of the paper's Fig. 6d (README)


def sensitivity():
    """delta and the condition numbers without ghost penalties and with them
    at weight GHOST (the M = 500 re-runs if present, else M = 50)."""
    out = {}
    for g in ("0", GHOST):
        for name in (f"sensitivitymulti{g}csv", f"M50_sensitivitymulti{g}csv"):
            p = RES / name
            if p.exists():
                a = np.loadtxt(p, delimiter=",", skiprows=1)
                out[g] = a
                break
    assert np.allclose(out["0"][:, 0], out[GHOST][:, 0]), "the shifts differ"
    return out["0"][:, 0], out["0"][:, 1], out[GHOST][:, 1]


def cut_cells(delta, sub=24):
    """Per background cell in the window: whether the membrane cuts it, and
    the inside fraction (sampled on a sub x sub lattice)."""
    h = 2.0 / NGRID
    cx, rad = delta / NGRID, np.sqrt(R0**2 + delta / NGRID)
    cells = []
    s = (np.arange(sub) + 0.5) / sub
    for i in range(NGRID):
        for j in range(NGRID):
            x0, y0 = -1 + i * h, -1 + j * h
            qx = min(max(cx, x0), x0 + h)
            qy = min(max(0.0, y0), y0 + h)
            dmin = np.hypot(qx - cx, qy)
            dmax = max(np.hypot(x - cx, y) for x in (x0, x0 + h) for y in (y0, y0 + h))
            if dmin < rad < dmax:
                X, Y = np.meshgrid(x0 + h * s, y0 + h * s)
                frac = np.mean((X - cx) ** 2 + Y**2 < rad**2)
                cells.append((x0, y0, frac))
    return cx, rad, h, cells


def slide_frame(i, step):
    """The cell sliding across the grid; step 1 traces the "without" curve,
    step 2 shows it and traces the "with" curve. The grid in the upper half,
    the curves below, the bottom ~150 px left for the card's formula."""
    d, c0, c1 = sensitivity()
    n = N[f"slide{step}"]
    k = round((len(d) - 1) * i / (n - 1))
    delta = d[k]
    cx, rad, h, cells = cut_cells(delta)
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    ax = fig.add_axes([0.22, 0.46, 0.56, 0.44], facecolor="black")
    lo, hi = -0.68, 0.72
    ticks = -1 + np.arange(NGRID + 1) * h
    for t in ticks:
        if lo - h < t < hi + h:
            ax.plot([t, t], [lo, hi], color="#262c31", lw=1.0, zorder=1)
            ax.plot([lo, hi], [t, t], color="#262c31", lw=1.0, zorder=1)
    th = np.linspace(0, 2 * np.pi, 720)
    ax.fill(
        cx + rad * np.cos(th), rad * np.sin(th), color=CELL, alpha=0.55, lw=0, zorder=2
    )
    ax.plot(cx + rad * np.cos(th), rad * np.sin(th), color="white", lw=2.0, zorder=5)
    for x0, y0, frac in cells:
        tiny = min(frac, 1 - frac) < 0.05
        ax.add_patch(
            plt.Rectangle(
                (x0, y0),
                h,
                h,
                facecolor=SLIVER if tiny else "none",
                alpha=0.85 if tiny else 1.0,
                edgecolor=CUT,
                lw=1.4,
                zorder=4 if not tiny else 3,
            )
        )
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.70, 0.70)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax2 = fig.add_axes([0.14, 0.205, 0.78, 0.165], facecolor="black")
    if step == 1:
        ax2.semilogy(d[: k + 1], c0[: k + 1], color=WITHOUT, lw=2.2)
        ax2.plot([delta], [c0[k]], "o", ms=11, color="white", mec=WITHOUT, mew=2.5)
    else:
        ax2.semilogy(d, c0, color=WITHOUT, lw=2.2, alpha=0.45)
        ax2.semilogy(d[: k + 1], c1[: k + 1], color=WITH, lw=2.6)
        ax2.plot([delta], [c1[k]], "o", ms=11, color="white", mec=WITH, mew=2.5)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(3e2, 1e19)
    ax2.set_yticks([1e3, 1e8, 1e13, 1e18])
    ax2.tick_params(colors="#9a9a9a", labelsize=13, length=0)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax2.spines[side].set_color("#555555")
    ax2.set_xticks([0, 0.5, 1])
    ax2.set_xticklabels(["0", "½", "1 square"])  # Fig. 6 is 2D: N² squares
    ax2.set_ylabel("condition number", color="#bbbbbb", fontsize=15)
    ax2.set_xlabel("shift of the cell", color="#bbbbbb", fontsize=15)
    fig.text(0.14, 0.395, "without ghost penalties", color=WITHOUT, fontsize=16)
    if step == 2:
        fig.text(0.49, 0.395, "with ghost penalties", color=WITH, fontsize=16)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    img = legend(
        img,
        [
            ("outline", CUT, "squares cut by the membrane"),
            ("fill", SLIVER, "slivers, under 5 % of a square"),
        ],
        44,
        14,
        size=21,
        gap=32,
    )
    return img, {"phase": f"slide{step}", "delta": round(float(delta), 4)}


# ---- the neuron (EMI_hh_simulate.jl; extract_neuron.py -> neuron.npz)
NEURON = "#6f92f3"
V_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "v", ["#3a3f73", "#5b3f8f", "#a23b8f", "#e0607e", "#f6a05a", "#fde08b"]
)
V_CLIM = (-70.0, 55.0)  # mV: our run's rest (-67) to its peak (56)
UE_CLIM = 0.015  # mV: the finer-grid run's slices span -0.0147..0.0111 (coarsest
# grid -0.0134..0.0088; the paper's Fig. 7b-c colour bar: -0.035..0.032)
# The action potential and the extracellular potential come from the finer
# grid run on eX3 (78 x 106 x 26, h = 1.45) when it is there; the neuron and
# mesh cards keep the coarsest grid's cut cubes (54 x 73 x 18), where the
# cubes are large enough to see.
AP_RUN = "neuron_h145" if (RES / "neuron_h145/neuron.npz").exists() else "neuron"
_n = {}


def nd(run="neuron"):
    if run not in _n:
        _n[run] = dict(np.load(RES / run / "neuron.npz"))
    return _n[run]


def tri(prefix, d=None):
    d = nd() if d is None else d
    f = d[f"{prefix}_faces"]
    return pv.PolyData(
        d[f"{prefix}_points"].astype(float), np.c_[np.full(len(f), 3), f].ravel()
    )


def plotter(size=(1080, 1080)):
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    return pl


def camera(pl, azimuth, elevation=14.0, dist=312.0, dy=-10.0, focal=None):
    """Around the neuron's long (y) axis, looking at its middle (or focal)."""
    b = nd()["box"]
    if focal is None:
        focal = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2 + dy, (b[4] + b[5]) / 2])
    a, e = np.radians(azimuth), np.radians(elevation)
    view = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    pl.camera.focal_point = tuple(focal)
    pl.camera.position = tuple(focal + dist * view)
    pl.camera.up = (0, 1, 0)
    pl.camera.view_angle = 30
    pl.camera_set = True
    pl.renderer.ResetCameraClippingRange()


def shot(pl):
    pl.render()
    img = Image.fromarray(pl.screenshot(None, return_img=True))
    pl.close()
    return img


def box_lines(b):
    x0, x1, y0, y1, z0, z1 = b
    return pv.Box(bounds=(x0, x1, y0, y1, z0, z1)).extract_all_edges()


def back_grid(b, n=(54, 73, 18)):
    """The background grid's lines on the box's back face (z = min): the plain
    grid, shown where it does not hide the neuron."""
    x0, x1, y0, y1, z0, _ = b
    pts, lines = [], []
    for x in np.linspace(x0, x1, n[0] + 1):
        pts += [(x, y0, z0), (x, y1, z0)]
    for y in np.linspace(y0, y1, n[1] + 1):
        pts += [(x0, y, z0), (x1, y, z0)]
    m = len(pts) // 2
    lines = np.c_[np.full(m, 2), np.arange(0, 2 * m, 2), np.arange(1, 2 * m, 2)].ravel()
    return pv.PolyData(np.array(pts, float), lines=lines)


# The EMI model, (2.1a-f) of the paper, small and faint in the upper right of
# the neuron card, aligned at the equals signs
EMI_TEX = (
    r"\begin{aligned}"
    r"-\nabla\cdot(\sigma_i\nabla u_i) &= 0 &&\text{in } \Omega_i\\"
    r"-\nabla\cdot(\sigma_e\nabla u_e) &= 0 &&\text{in } \Omega_e\\"
    r"\sigma_e\nabla u_e\cdot n_e = -\sigma_i\nabla u_i\cdot n_i &= I_m &&\text{on } \Gamma\\"
    r"v &= u_i - u_e &&\text{on } \Gamma\\"
    r"C_m\,\partial_t v &= I_m - I_{\mathrm{ion}}(v, s) &&\text{on } \Gamma\\"
    r"\partial_t s &= F(s, v) &&\text{on } \Gamma"
    r"\end{aligned}"
)
EQ = {"size": 17, "alpha": 0.5, "right": 1044, "top": 36}
_eq = {}


def emi_layer():
    """The EMI equations, thin grey on transparent (RGBA, cropped to the
    ink), typeset by LaTeX as the card overlays are."""
    if "img" not in _eq:
        plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}\usepackage{arev}"
        fig = plt.figure(figsize=(10.8, 6.0), dpi=100)
        fig.patch.set_alpha(0.0)
        fig.text(
            0.5,
            0.5,
            f"$\\displaystyle {EMI_TEX}$",
            color="white",
            fontsize=EQ["size"],
            ha="center",
            va="center",
            usetex=True,
        )
        fig.canvas.draw()
        a = np.asarray(fig.canvas.buffer_rgba()).copy()
        plt.close(fig)
        ys, xs = np.nonzero(a[..., 3])
        a = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        a[..., 3] = (a[..., 3] * EQ["alpha"]).astype(np.uint8)
        _eq["img"] = Image.fromarray(a, "RGBA")
    return _eq["img"]


def neuron_scene(i, n, mesh):
    """The neuron turning (azimuth -35 to 35 degrees over n frames); with
    mesh, inside its box of cubes: the background grid on the back face and
    the cubes the membrane cuts (the run's own)."""
    d = nd()
    s = i / (n - 1)
    pl = plotter()
    if mesh:
        b = d["box"]
        pl.add_mesh(box_lines(b), color="#4a5258", line_width=1.5)
        pl.add_mesh(back_grid(b), color="#2a3036", line_width=1.0)
        cut = pv.PolyData(
            d["cut_points"].astype(float),
            lines=np.c_[np.full(len(d["cut_lines"]), 2), d["cut_lines"]].ravel(),
        )
        pl.add_mesh(cut, color=CUT, line_width=1.3, opacity=0.85)
    pl.add_mesh(tri("surf"), color=NEURON, smooth_shading=True, specular=0.3)
    camera(
        pl,
        azimuth=-35 + 70 * (0.5 - 0.5 * np.cos(np.pi * s)),
        dist=CAM1["dist"],
        dy=CAM1["dy"],
    )
    return pl


def neuron_frame(i):
    """Card 1: the neuron alone, the EMI equations faintly behind it in the
    upper right, the reconstruction credit at the bottom."""
    pl = neuron_scene(i, N["neuron"], mesh=False)
    pl.render()
    # VTK's transparent screenshot is premultiplied (its RGB is the render on
    # black), so the scene goes over the equations as rgb + (1 - alpha) * eq
    scene = pl.screenshot(None, transparent_background=True, return_img=True)
    pl.close()
    eq = Image.new("RGBA", (scene.shape[1], scene.shape[0]), (0, 0, 0, 255))
    lay = emi_layer()
    eq.alpha_composite(lay, (EQ["right"] - lay.width, EQ["top"]))
    a = scene[..., 3:4] / 255.0
    rgb = scene[..., :3] + (1 - a) * np.asarray(eq.convert("RGB"), float)
    img = Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8))
    img = note(
        img,
        "Neuron reconstruction from Jongbloets et al., 2017 (NeuroMorpho.Org)",
        44,
        1006,  # clear of the card's bottom edge
        size=19,
    )
    return img, {"phase": "neuron"}


def mesh_frame(i):
    """Card 3: the neuron in its plain grid of cubes, the cubes the membrane
    cuts in champagne (legend)."""
    img = shot(neuron_scene(i, N["mesh"], mesh=True))
    img = legend(img, [("outline", CUT, "cubes cut by the membrane")], 44, 14, size=24)
    return img, {"phase": "mesh"}


CAM1 = {"dist": 360.0, "dy": -8.0}


def soma_centre():
    p = nd()["surf_points"]
    low = p[p[:, 1] < p[:, 1].min() + 12.0]
    return low.mean(axis=0)


def grid_lines_near(c, half, b, n=(54, 73, 18)):
    """The plain background grid's lines inside a cube of half-width `half`
    around c (the grid of the run: the box split into n cubes)."""
    edges = [np.linspace(b[2 * a], b[2 * a + 1], n[a] + 1) for a in range(3)]
    sel = [e[(e > c[a] - half) & (e < c[a] + half)] for a, e in enumerate(edges)]
    lo = [max(b[2 * a], c[a] - half) for a in range(3)]
    hi = [min(b[2 * a + 1], c[a] + half) for a in range(3)]
    pts = []
    for a in range(3):
        o1, o2 = [x for x in range(3) if x != a]
        for u in sel[o1]:
            for v in sel[o2]:
                p0, p1 = [0.0] * 3, [0.0] * 3
                p0[a], p1[a] = lo[a], hi[a]
                p0[o1] = p1[o1] = u
                p0[o2] = p1[o2] = v
                pts += [p0, p1]
    m = len(pts) // 2
    lines = np.c_[np.full(m, 2), np.arange(0, 2 * m, 2), np.arange(1, 2 * m, 2)].ravel()
    return pv.PolyData(np.array(pts, float), lines=lines)


def close_frame(i):
    """The soma close up: the plain cubes faint, the cut cubes champagne, the
    membrane translucent, turning slowly."""
    d = nd()
    s = i / (N["close"] - 1)
    c = soma_centre()
    half = 16.0
    pl = plotter()
    pl.add_mesh(grid_lines_near(c, half, d["box"]), color="#2c343a", line_width=1.0)
    pts, ln = d["cut_points"].astype(float), d["cut_lines"]
    keep = np.all(np.abs(pts[ln] - c).max(axis=2) < half, axis=1)
    cut = pv.PolyData(pts, lines=np.c_[np.full(keep.sum(), 2), ln[keep]].ravel())
    pl.add_mesh(cut, color=CUT, line_width=2.4)
    pl.add_mesh(
        tri("surf"), color=NEURON, opacity=0.62, smooth_shading=True, specular=0.3
    )
    az = -25 + 50 * (0.5 - 0.5 * np.cos(np.pi * s))
    camera(pl, azimuth=az, elevation=18.0, dist=74.0, focal=c + np.array([0, 2.0, 0]))
    img = shot(pl)
    img = legend(img, [("outline", CUT, "cubes cut by the membrane")], 44, 14, size=24)
    return img, {"phase": "close"}


def at(t, i, n):
    s = (len(t) - 1) * i / (n - 1)
    k = min(int(s), len(t) - 2)
    return k, s - k, (1 - (s - k)) * t[k] + (s - k) * t[k + 1]


def ap_frame(i):
    """The computed membrane potential on the neuron, 0-1.5 ms (each step)."""
    d = nd(AP_RUN)
    k, w, tm = at(d["t"], i, N["ap"])
    surf = tri("surf", d)
    surf.point_data["v"] = (1 - w) * d["v"][k] + w * d["v"][k + 1]
    pl = plotter()
    pl.add_mesh(box_lines(d["box"]), color="#3a4046", line_width=1.2)
    pl.add_mesh(
        surf,
        scalars="v",
        cmap=V_CMAP,
        clim=V_CLIM,
        smooth_shading=True,
        show_scalar_bar=False,
    )
    camera(pl, azimuth=35.0)
    pl.render()
    ring = to_px(pl, PROBE)
    img = shot(pl)
    img = ode_inset(img, tm, ring)
    return img, {"phase": "ap", "t_ms": round(float(tm), 3), "stamp": f"{tm:.2f} ms"}


PROBE = (-10.118, 72.0, 2.583)  # EMI_hh_simulate.jl's probe point (on the membrane)
GATES = {"m": "#e8c170", "h": "#79d6ae", "n": "#b8a6f0"}
INSET = (600, 420, 440, 400)  # x, y, w, h in panel pixels


def ode_inset(img, tm, ring):
    """The membrane ODE solution at the probe (the run's dataframe.csv: v and
    the gating variables m, h, n), traced up to the current time, with a ring
    on the probe and a leader line to the inset (supersampled)."""
    d = nd(AP_RUN)
    t = d["probe_t"]
    x, y, w, h = INSET
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="black")
    a1 = fig.add_axes([0.2, 0.56, 0.75, 0.34], facecolor="black")
    a2 = fig.add_axes([0.2, 0.12, 0.75, 0.34], facecolor="black")
    now = t <= tm + 1e-9
    a1.plot(t, d["probe_membrane"], color="white", lw=1.0, alpha=0.18)
    a1.plot(t[now], d["probe_membrane"][now], color="white", lw=2.2)
    a1.set_ylim(-80, 60)
    a1.set_yticks([-60, 0, 40])
    for g, col in GATES.items():
        a2.plot(t, d[f"probe_{g}"], color=col, lw=1.0, alpha=0.22)
        a2.plot(t[now], d[f"probe_{g}"][now], color=col, lw=2.2)
    a2.set_ylim(-0.03, 1.03)
    a2.set_yticks([0, 1])
    for a in (a1, a2):
        a.set_xlim(0, float(t[-1]))
        a.tick_params(colors="#9a9a9a", labelsize=11, length=0)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color("#555555")
        a.axvline(tm, color="#777777", lw=1.0)
    a1.set_xticks([])
    a2.set_xticks([0, 0.5, 1.0, 1.5])
    a2.set_xlabel("time (ms)", color="#bbbbbb", fontsize=12)
    a1.set_ylabel("v (mV)", color="#dddddd", fontsize=13)
    fig.text(
        0.2, 0.93, "Hodgkin–Huxley membrane at the ring", color="#dddddd", fontsize=13
    )
    for j, (g, col) in enumerate(GATES.items()):
        fig.text(0.04, 0.38 - j * 0.1, g, color=col, fontsize=14, style="italic")
    fig.canvas.draw()
    ins = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    img = img.copy()
    img.paste(ins, (x, y))
    big = Image.new("RGBA", (img.width * SS, img.height * SS), (0, 0, 0, 0))
    dr = ImageDraw.Draw(big)
    rx, ry = ring[0] * SS, ring[1] * SS
    r = 14 * SS
    dr.ellipse(
        (rx - r, ry - r, rx + r, ry + r), outline=(255, 255, 255, 255), width=3 * SS
    )
    tx, ty = x * SS, (y + 70) * SS  # the inset's upper left, by the v trace
    vx, vy = tx - rx, ty - ry
    L = (vx**2 + vy**2) ** 0.5
    dr.line(
        (rx + r * vx / L, ry + r * vy / L, tx - 6 * SS, ty),
        fill=(200, 200, 200, 255),
        width=3 * SS,
    )
    out = img.convert("RGBA")
    out.alpha_composite(big.resize(img.size, Image.LANCZOS))
    return out.convert("RGB")


def lfp_frame(i):
    """The computed extracellular potential on four horizontal slices through
    the box (as the paper's Fig. 7b-c), the neuron faint inside, 0-1.5 ms."""
    d = nd(AP_RUN)
    k, w, tm = at(d["t_ue"], i, N["lfp"])
    pl = plotter()
    pl.add_mesh(box_lines(d["box"]), color="#4a5258", line_width=1.5)
    pl.add_mesh(tri("surf", d), color="#c9d3e8", opacity=0.55, smooth_shading=True)
    for j in range(4):
        sl = tri(f"slice{j}", d)
        sl.point_data["ue"] = (1 - w) * d[f"slice{j}_ue"][k] + w * d[f"slice{j}_ue"][
            k + 1
        ]
        pl.add_mesh(
            sl,
            scalars="ue",
            cmap="berlin",
            clim=(-UE_CLIM, UE_CLIM),
            opacity=0.92,
            show_scalar_bar=False,
        )
    camera(pl, azimuth=35.0, elevation=22.0)
    img = clear_corners(shot(pl))
    return img, {"phase": "lfp", "t_ms": round(float(tm), 3), "stamp": f"{tm:.2f} ms"}


def clear_corners(img):
    """Fade the box's faint edges where the composer puts the time stamp (upper
    left) and the colour bar (lower left), so neither is crossed by a line."""
    m = Image.new("L", img.size, 255)
    d = ImageDraw.Draw(m)
    for b in ((24, 12, 256, 136), (24, 864, 586, 1010)):
        d.rectangle(b, fill=0)
    m = m.filter(ImageFilter.GaussianBlur(6))
    return Image.composite(img, Image.new("RGB", img.size), m)


MAKE = {
    "neuron": neuron_frame,
    "close": close_frame,
    "slide1": lambda i: slide_frame(i, 1),
    "slide2": lambda i: slide_frame(i, 2),
    "ap": ap_frame,
    "lfp": lfp_frame,
    "mesh": mesh_frame,  # last, so the earlier phases keep their frame numbers
}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(out, workers=3, only=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, k = [], 0
    for phase in MAKE:
        for i in range(N[phase]):
            jobs.append((phase, i, out / f"f{k:04d}.png"))
            k += 1
    meta = out / "frames.json"
    if only:
        info = json.loads(meta.read_text())["frames"]
        info += [None] * (len(jobs) - len(info))  # a phase added since
        todo = [(n, j) for n, j in enumerate(jobs) if j[0] == only]
        with Pool(workers) as pool:
            new = pool.map(job, [j for _, j in todo], chunksize=4)
        for (n, _), f in zip(todo, new):
            info[n] = f
    else:
        for f in out.glob("f*.png"):
            f.unlink()
        with Pool(workers) as pool:
            info = pool.map(job, jobs, chunksize=4)
    meta.write_text(json.dumps({"fps": 30, "frames": info}))
    print("wrote", k, "frames to", out)


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        ph = sys.argv[2]
        MAKE[ph](round(float(sys.argv[3]) * (N[ph] - 1)))[0].save(sys.argv[4])
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

"""Frames for Lee, Piersanti, Mardal, Rognes (SIAM J Sci Comput 2019):
multiple-network poroelasticity, made robust by the total pressure.

Phases (panel frames, 1080 x 1080; the brain run is the total-pressure one,
third heartbeat, extract_brain.py):
  move      two heartbeats, the brain cut open through one hemisphere, as on 4 Dec: the
            tissue in place, coloured by how far it has moved (dark at zero ->
            gold), light arrows (x ARROWS) on a regular grid on the cut face
  problem   the paper's convergence experiment (Example 1.1, nu = 0.49999): the
            displacement error of the primal method as the mesh is refined,
            against the optimal rate (run_conv.sh's output in logs/conv_*.log)
  fixed     the same with the total-pressure method added: optimal
  pressures two heartbeats, the four networks' pressures in 3D on the brain cut
            through one hemisphere, the mesh faintly on it, one after the other,
            each in its own colour on its own range
  compare   the same brain, both formulations, side by side (carousel only)
Usage: python mpet_frames.py frames <out dir> [workers] [only this phase]
       python mpet_frames.py preview <phase> <frac> <out.png>
"""

import json
import os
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
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
N = {
    "move": 120,
    "problem": 2,  # a still
    "fixed": 72,
    "pressures": 132,
    "compare": 60,
}
X_CUT = 89.9  # mm: the midline cut (the x of the authors' point x0)
X_SLICE = 74.0  # mm: a cut through one hemisphere and its ventricle (the midline
# itself runs through the fissure between the hemispheres)
X0 = (89.9, 108.9, 82.3)  # the authors' point x0 (postprocess_results.py)
STD, TOT = "#e0896d", "#8fd6c4"  # primal, total pressure (lines, labels)
# displacement: still tissue in its own colour, moving tissue warmer (as the door on 4 Dec)
DISP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "disp", ["#e3d0c6", "#e9a77f", "#d4592f", "#8a1c17"]
)
# the moving brain, as the door on 4 Dec: dark at zero -> gold -> pale yellow,
# light arrows on a regular grid on the cut face; the tissue is not moved
MOTION_GOLD = matplotlib.colors.LinearSegmentedColormap.from_list(
    "motion_gold", ["#15110a", "#56401a", "#b4872c", "#e6c35c", "#fcf1cb"]
)
D_CLIM = (0.0, 0.04)  # mm (the largest on the cut over the beat: 0.042)
ARROWS = float(os.environ.get("ARROWS", "200"))  # arrow length per displacement
ARROW_GRID = 3.5  # mm between arrows
ARROW_MIN = 0.002  # mm: no arrow for tissue that barely moves
ARROW_COLOR = "#f4efe9"
ARROW_GEOM = pv.Arrow(tip_length=0.35, tip_radius=0.2, shaft_radius=0.08)
PA = 133.322  # Pa per mmHg (the run's pressures are in Pa)
# the networks (extract_brain.py order)
NETWORKS = ["extracellular fluid", "arterial blood", "venous blood", "capillary blood"]
# each network's own colour (light blue, red, dark purple, purple-red); its maps
# run from a dark shade of it through the colour to a light tint
NET_COL = ["#7fd3ff", "#e0323c", "#6b3fa0", "#b0306e"]
NET_TINT = ["#e2f5ff", "#ffb8ad", "#cdb6ee", "#f3a9ca"]


def _mix(a, b, s):
    a, b = np.array(matplotlib.colors.to_rgb(a)), np.array(matplotlib.colors.to_rgb(b))
    return tuple((1 - s) * a + s * b)


NET_MAP = [
    matplotlib.colors.LinearSegmentedColormap.from_list(
        f"net{j}", [(0.0, _mix("#000000", c, 0.22)), (0.7, c), (1.0, t)]
    )
    for j, (c, t) in enumerate(zip(NET_COL, NET_TINT))
]
NET_TEXT = [_mix(c, t, 0.45) for c, t in zip(NET_COL, NET_TINT)]  # labels, legible

_d = {}


def data():
    if not _d:
        _d.update(np.load(os.environ.get("VIEWS", HERE / "results/brain_views.npz")))
        g = pv.UnstructuredGrid(
            {pv.CellType.TETRA: _d["cells"]}, _d["points"].astype(float)
        )
        _d["grid"] = g
    return _d


def plotter(size=(1080, 1080)):
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    return pl


def camera(pl, azimuth, elevation, dist, focal):
    a, e = np.radians(azimuth), np.radians(elevation)
    view = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    f = np.array(focal)
    pl.camera.focal_point = tuple(f)
    pl.camera.position = tuple(f + dist * view)
    pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = 30
    pl.camera_set = True
    pl.renderer.ResetCameraClippingRange()


def shot(pl):
    pl.render()
    img = Image.fromarray(pl.screenshot(None, return_img=True))
    pl.close()
    return img


def at(i, n, times="t"):
    """Saved step k, weight w and time (s) at frame i of n over the third cycle
    (times="move_t": the second and third, the moving brain)."""
    t = data()[times]
    s = (len(t) - 1) * i / (n - 1)
    k = min(int(s), len(t) - 2)
    w = s - k
    return k, w, (1 - w) * t[k] + w * t[k + 1]


def half(values):
    """The brain cut at the midline (x < X_CUT kept), with point values."""
    g = data()["grid"].copy()
    g.point_data["v"] = values
    return g.clip(normal=(1, 0, 0), origin=(X_CUT, 0, 0), invert=True)


FOCAL = (60.0, 108.0, 82.0)


def colour_bar(img, cmap, lo, hi, label, ticks, x, y, w=320, h=16):
    ramp = (255 * cmap(np.linspace(0, 1, w))[:, :3]).astype(np.uint8)
    img.paste(Image.fromarray(np.repeat(ramp[None], h, axis=0)), (x, y))
    d = ImageDraw.Draw(img)
    d.rectangle((x - 1, y - 1, x + w, y + h), outline=(85, 85, 85))
    f, fs = ImageFont.truetype(FONT, 24), ImageFont.truetype(FONT, 20)
    d.text((x, y - 34), label, font=f, fill=(225, 225, 225))
    for v, t in ticks:
        tx = x + w * (v - lo) / (hi - lo) - fs.getlength(t) / 2
        d.text((tx, y + h + 6), t, font=fs, fill=(190, 190, 190))


def move_frame(i):
    """The brain cut open through one hemisphere, as the door on 4 Dec: the tissue
    in place, coloured by how far it has moved, light arrows (x ARROWS) for its
    displacement on a regular grid on the cut face; two heartbeats."""
    d = data()
    k, w, tt = at(i, N["move"], "move_t")
    u = (1 - w) * d["move_u"][k] + w * d["move_u"][k + 1]
    g = d["grid"].copy()
    g.point_data["m"] = np.linalg.norm(u, axis=1)
    h = g.clip(normal=(1, 0, 0), origin=(X_SLICE, 0, 0), invert=True)
    pl = plotter()
    pl.add_mesh(h, scalars="m", cmap=MOTION_GOLD, clim=D_CLIM, show_scalar_bar=False)
    r = raster(ARROW_GRID)
    ug = np.einsum("ij,ijk->ik", r["w"], u[r["tet"]])
    keep = np.linalg.norm(ug, axis=1) > ARROW_MIN
    if keep.any():
        tp = pv.PolyData(r["pts"][keep] + np.array([0.5, 0, 0]))
        tp.point_data["d"] = ug[keep]
        gl = tp.glyph(orient="d", scale="d", factor=ARROWS, geom=ARROW_GEOM)
        pl.add_mesh(gl, color=ARROW_COLOR, smooth_shading=True)
    camera(pl, azimuth=-25, elevation=10, dist=400, focal=FOCAL)
    img = shot(pl)
    s = tt - d["move_t"][0]
    return img, {"phase": "move", "t_ms": round(1000 * s, 1), "stamp": f"{s:.2f} s"}


_r = {}


def raster(h=0.5):
    """A regular (y, z) grid on the cut x = X_SLICE, h mm apart: for each
    grid point inside the brain, its position, tetrahedron and linear weights."""
    if h not in _r:
        d = data()
        pts = d["points"]
        ys = np.arange(pts[:, 1].min(), pts[:, 1].max(), h)
        zs = np.arange(pts[:, 2].max(), pts[:, 2].min(), -h)  # rows top to bottom
        yy, zz = np.meshgrid(ys, zs)
        q = np.c_[np.full(yy.size, X_SLICE), yy.ravel(), zz.ravel()]
        cell = np.asarray(d["grid"].find_containing_cell(q))
        inside = cell >= 0
        tet = d["cells"][cell[inside]]
        xv = pts[tet].astype(float)
        T = (xv[:, 1:] - xv[:, :1]).transpose(0, 2, 1)
        lam = np.linalg.solve(T, (q[inside] - xv[:, 0])[..., None])[..., 0]
        _r[h] = {
            "shape": yy.shape,
            "inside": inside,
            "pts": q[inside],
            "tet": tet,
            "w": np.c_[1 - lam.sum(axis=1), lam],
            "extent": (ys[0], ys[-1], zs[-1], zs[0]),
        }
    return _r[h]


def pressures_at(k, w):
    """The four network pressures (mmHg, vertex values) at step k + w of the
    second and third cycles."""
    p = data()["move_p"]
    return ((1 - w) * p[k] + w * p[k + 1]) / PA


def fig_image(fig):
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return img


REVEAL = 0.13  # the pressures card: one network after the other, this far apart
RAMP_W = 340  # px, each panel's colour ramp


def ramp(img, cmap, lo, hi, at, alpha=1.0, size=19):
    """A colour ramp centred at ``at`` = (x, top y), its end values below,
    faded in by alpha."""
    x0, y0, h = at[0] - RAMP_W // 2, at[1], 12
    rgb = (alpha * 255 * cmap(np.linspace(0, 1, RAMP_W))[:, :3]).astype(np.uint8)
    img.paste(Image.fromarray(np.repeat(rgb[None], h, axis=0)), (x0, y0))
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, size)
    grey = tuple(round(alpha * 185) for _ in range(3))
    d.text((x0, y0 + h + 5), lo, font=f, fill=grey)
    d.text((x0 + RAMP_W - f.getlength(hi), y0 + h + 5), hi, font=f, fill=grey)


_pr = {}


def pressure_ranges():
    """Each network's pressure range in the shown hemisphere (x < X_SLICE) over
    the two heartbeats (mmHg; the 0.5th to 99.5th percentile)."""
    if not _pr:
        p = data()["move_p"] / PA
        side = data()["points"][:, 0] < X_SLICE
        for j in range(4):
            _pr[j] = tuple(np.percentile(p[:, j][:, side], [0.5, 99.5]))
    return _pr


def mmhg(lo, hi):
    dec = int(np.clip(1 - np.floor(np.log10(hi - lo)), 0, 2))
    return f"{lo:.{dec}f}", f"{hi:.{dec}f} mmHg"


CELL = (540, 540)  # the pressures card: one network per cell (2 x 2)
BRAIN = (540, 410)  # px, its 3D view (room for the ramp below and the next row)
P_EDGES = os.environ.get("P_EDGES", "1") == "1"  # the mesh, faintly (0: smooth)


def brain3d(h, j, clim):
    """Network j's pressure on the half brain h (cut through one hemisphere),
    in its own colour, smoothly lit, from the moving brain's angle."""
    pl = plotter(BRAIN)
    pl.add_mesh(
        h,
        scalars=f"p{j}",
        cmap=NET_MAP[j],
        clim=clim,
        show_scalar_bar=False,
        smooth_shading=not P_EDGES,
        show_edges=P_EDGES,
        edge_color=_mix("#000000", NET_COL[j], 0.35),
        line_width=0.4,
        specular=0.35,
        specular_power=18,
    )
    camera(pl, azimuth=-25, elevation=10, dist=295, focal=FOCAL)
    return shot(pl)


def pressures_frame(i):
    """The four networks' pressures in 3D, on the brain cut through one
    hemisphere, one network after the other, each in its own colour on its own
    range (over the hemisphere and the heartbeat)."""
    k, w, tt = at(i, N["pressures"], "move_t")
    s = i / (N["pressures"] - 1)
    p = pressures_at(k, w)
    rng = pressure_ranges()
    alphas = [float(np.clip((s - REVEAL * j) / 0.07, 0, 1)) for j in range(4)]
    g = data()["grid"].copy()
    for j in range(4):
        g.point_data[f"p{j}"] = p[j]
    h = g.clip(normal=(1, 0, 0), origin=(X_SLICE, 0, 0), invert=True)
    img = Image.new("RGB", (1080, 1080), "black")
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 30)
    for j in range(4):
        a = alphas[j]
        if a == 0:
            continue
        x0, y0 = (j % 2) * CELL[0], (j // 2) * CELL[1]
        cx = x0 + CELL[0] // 2
        view = brain3d(h, j, rng[j])
        if a < 1:
            view = Image.eval(view, lambda v, a=a: round(a * v))
        img.paste(view, (cx - BRAIN[0] // 2, y0 + 40))
        name = NETWORKS[j]
        col = tuple(round(a * 255 * c) for c in NET_TEXT[j])
        d.text((cx - f.getlength(name) / 2, y0 + 4), name, font=f, fill=col)
        ramp(img, NET_MAP[j], *mmhg(*rng[j]), (cx, y0 + 468), alpha=a, size=22)
    return img, {
        "phase": "pressures",
        "t_ms": round(1000 * tt, 1),
        "stamp": f"{tt:.2f} s",
    }


def conv_data():
    """The displacement L2 errors of both re-runs (run_conv.sh's output in
    logs/conv_*.log). The primal script prints its errors to three decimals
    only (0.002, 0.001), which would bend the line; its rates are computed from
    the unrounded errors, so its points are rebuilt from the first error and
    those rates."""
    out = {}
    for key, f in (("standard", "conv_standard"), ("total", "conv_totalpressure")):
        text = (HERE / f"logs/{f}.log").read_text()
        m = re.search(r"u_errorsL2 =\s+\[([^\]]*)\]", text)
        e = [float(v.strip(" '")) for v in m.group(1).split(",")]
        if key == "standard":
            r = re.search(r"u_ratesL2 =\s+\[([^\]]*)\]", text)
            rates = [float(v.strip(" '")) for v in r.group(1).split(",")]
            for n, rate in enumerate(rates):
                e[n + 1] = e[n] / 2.0**rate
        out[key] = e
    return out


def conv_plot(n_std, n_tot, std_alpha=1.0, opt_alpha=0.0, slopes=0.0):
    """The displacement error against mesh size (log-log): the primal method's
    first n_std points, the total-pressure method's first n_tot (fractions grow
    the next segment), the optimal rate 3 as a dashed guide and the two slopes."""
    e = conv_data()
    x = np.array([1, 2, 4, 8, 16])
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    ax = fig.add_axes([0.16, 0.2, 0.76, 0.62], facecolor="black")
    if opt_alpha > 0:  # the optimal rate from the primal method's first point
        y0 = e["standard"][0]
        ax.plot(x, y0 * x**-3.0, "--", color="#dddddd", lw=2.5, alpha=opt_alpha)
        ax.text(
            16 * 1.08,
            y0 * 16**-3.0,
            "optimal",
            color="#dddddd",
            fontsize=24,
            alpha=opt_alpha,
            ha="left",
            va="center",
        )
    for key, col, n_pts, alpha in (
        ("standard", STD, n_std, std_alpha),
        ("total", TOT, n_tot, 1.0),
    ):
        if n_pts < 1:
            continue
        y = np.array(e[key])
        m = int(np.floor(n_pts))
        frac = n_pts - m
        xs, ys = list(x[:m]), list(y[:m])
        if m < len(x) and frac > 0:  # the segment growing to the next point
            xs.append(np.exp((1 - frac) * np.log(x[m - 1]) + frac * np.log(x[m])))
            ys.append(np.exp((1 - frac) * np.log(y[m - 1]) + frac * np.log(y[m])))
        ax.plot(xs, ys, color=col, lw=4, solid_capstyle="round", alpha=alpha)
        ax.plot(x[:m], y[:m], "o", color=col, ms=13, alpha=alpha)
    labels = [(STD, "primal", std_alpha)] + (
        [(TOT, "total pressure", 1.0)] if n_tot >= 1 else []
    )
    for k, (col, lab, alpha) in enumerate(labels):
        ax.text(
            0.98,
            0.97 - 0.08 * k,
            lab,
            color=col,
            fontsize=28,
            ha="right",
            va="top",
            transform=ax.transAxes,
            alpha=alpha,
        )
    if slopes > 0:  # rate 2 (primal) and, if shown, 3 (total pressure)
        tri_list = [("standard", STD, 2, False, std_alpha)]
        if n_tot >= 5:
            tri_list.append(("total", TOT, 3, True, 1.0))
        for key, col, r, below, alpha in tri_list:
            y = np.array(e[key])
            x1, x2 = 4.0, 8.0
            y1 = y[2] * (1.6 if not below else 0.55)
            y2 = y1 * (x1 / x2) ** r
            tri = (
                [(x1, y1), (x2, y2), (x2, y1)]
                if not below
                else [(x1, y1), (x2, y2), (x1, y2)]
            )
            tri.append(tri[0])
            ax.plot(*zip(*tri), color=col, lw=2.5, alpha=slopes * alpha)
            tx = (x2 * 1.12) if not below else (x1 / 1.12)
            ax.text(
                tx,
                np.sqrt(y1 * y2),
                str(r),
                color=col,
                fontsize=30,
                alpha=slopes * alpha,
                ha="left" if not below else "right",
                va="center",
                fontweight="bold",
            )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(0.75, 30)
    ax.set_ylim(3e-6, 0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["H", "H/2", "H/4", "H/8", "H/16"])
    ax.minorticks_off()
    ax.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color("#666666")
    ax.tick_params(colors="#bbbbbb", labelsize=22, length=0, pad=10)
    ax.set_xlabel("mesh size", color="#bbbbbb", fontsize=24, labelpad=14)
    ax.set_ylabel("displacement error", color="#bbbbbb", fontsize=24, labelpad=14)
    return fig_image(fig)


def problem_frame(i):
    """The primal method alone, shown at once: its points, the optimal rate it
    should follow and its slope (2 instead of 3). A still."""
    return conv_plot(5, 0, opt_alpha=1.0, slopes=1.0), {"phase": "problem"}


def fixed_frame(i):
    """The total-pressure method added: it follows the optimal rate."""
    s = i / (N["fixed"] - 1)
    n_tot = 1 + 4 * min(s / 0.55, 1.0)
    slopes = float(np.clip((s - 0.6) / 0.15, 0, 1))
    img = conv_plot(5, n_tot, std_alpha=0.45, opt_alpha=0.6, slopes=slopes)
    return img, {"phase": "fixed"}


def curves_inset(img, frac, ys, cols, label, x0=580, y0=40, w=440, h=110):
    """|u(x0, t)| over the third heartbeat for both formulations, a dot at the
    moment; drawn at 4x and scaled down."""
    ss = 4
    big = Image.new("RGBA", ((w + 24) * ss, (h + 24) * ss), (0, 0, 0, 0))
    b = ImageDraw.Draw(big)
    hi = max(max(y) for y in ys)
    for y, c in zip(ys, cols):
        t = np.linspace(0, 1, len(y))
        pts = [((12 + w * tt) * ss, (12 + h - h * v / hi) * ss) for tt, v in zip(t, y)]
        rgb = tuple(int(c[k : k + 2], 16) for k in (1, 3, 5)) + (255,)
        b.line(pts, fill=rgb, width=3 * ss)
        v = np.interp(frac, t, y)
        cx, cy, r = (12 + w * frac) * ss, (12 + h - h * v / hi) * ss, 7 * ss
        b.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255, 255))
    small = big.resize((w + 24, h + 24), Image.LANCZOS)
    img.paste(small, (x0 - 12, y0 - 12), small)
    f = ImageFont.truetype(FONT, 22)
    d = ImageDraw.Draw(img)
    d.text(
        (x0 + w - f.getlength(label), y0 + h + 16), label, font=f, fill=(210, 210, 210)
    )


def ring(img, x, y, r=11, width=3):
    """A white ring at the authors' point x0 (drawn at 4x and scaled down)."""
    ss, R = 4, r + width + 2
    big = Image.new("RGBA", (2 * R * ss, 2 * R * ss), (0, 0, 0, 0))
    ImageDraw.Draw(big).ellipse(
        ((R - r) * ss, (R - r) * ss, (R + r) * ss, (R + r) * ss),
        outline=(255, 255, 255, 255),
        width=width * ss,
    )
    small = big.resize((2 * R, 2 * R), Image.LANCZOS)
    img.paste(small, (round(x) - R, round(y) - R), small)


def compare_frame(i):
    d = data()
    k, w, tt = at(i, N["compare"])
    hi = float(np.percentile(d["total_umag"], 99.5))
    panels = []
    for key in ("total", "standard"):
        u = (1 - w) * d[f"{key}_umag"][k] + w * d[f"{key}_umag"][k + 1]
        pl = plotter((540, 760))
        pl.add_mesh(
            half(u), scalars="v", cmap=DISP, clim=(0, hi), show_scalar_bar=False
        )
        camera(pl, azimuth=-28, elevation=12, dist=470, focal=FOCAL)
        pl.render()
        ren = pl.renderer
        ren.SetWorldPoint(*X0, 1.0)
        ren.WorldToDisplay()
        px, py, _ = ren.GetDisplayPoint()
        panel = shot(pl)
        ring(panel, px, 760 - py)
        panels.append(panel)
    img = Image.new("RGB", (1080, 1080), "black")
    img.paste(panels[0], (0, 170))
    img.paste(panels[1], (540, 170))
    dr = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 30)
    for x, text, col in ((270, "total pressure", TOT), (810, "primal", STD)):
        dr.text((x - f.getlength(text) / 2, 880), text, font=f, fill=col)
    # |u| at x0 over the third heartbeat (as Fig. 4)
    sel = slice(160, 241)
    frac = (tt - d["t"][0]) / (d["t"][-1] - d["t"][0])
    curves_inset(
        img,
        frac,
        [d["total_ux0"][sel], d["standard_ux0"][sel]],
        [TOT, STD],
        "displacement at the ring",
    )
    colour_bar(
        img,
        DISP,
        0,
        hi,
        "displacement (mm)",
        [(0, "0"), (hi, f"{hi:.2f}")],
        380,
        985,
    )
    return img, {
        "phase": "compare",
        "t_ms": round(1000 * tt, 1),
        "stamp": f"{tt:.2f} s",
    }


MAKE = {
    "move": move_frame,
    "problem": problem_frame,
    "fixed": fixed_frame,
    "pressures": pressures_frame,
    "compare": compare_frame,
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
        phase = sys.argv[2]
        MAKE[phase](round(float(sys.argv[3]) * (N[phase] - 1)))[0].save(sys.argv[4])
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

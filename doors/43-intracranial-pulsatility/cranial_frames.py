"""Frames for the door on Causemann et al., Fluids Barriers CNS 2022: the
whole-head model over one heartbeat, from a run reduced by extract_views.py
(views.npz: surfaces and cuts with the fields of the last of three beats, the
paper's analysis), so any mesh renders the same way and stays light.

Phases (panel frames, 1080 x 1080):
  head   the geometry turning: the brain (translucent) with the ventricles
         and the aqueduct inside (the mesh's own labels)
  brain  one heartbeat, the brain tissue on the midline cut: coloured by how
         far it has moved (mm), dark arrows for its displacement (x ARROWS,
         stated on screen); the tissue itself is not moved
  vent   one heartbeat, the ventricles in 3D: an arrow at each narrow passage
         (foramina, aqueduct, median aperture) for the computed flow rate
         through it (the authors' post-processing: length = flow rate, along
         the passage); top right, the flow through the aqueduct over the beat
         with a dot at the moment. With FIELD=1, also the computed fluid speed
         on the ventricles' midline cut (meaningful on fine meshes)

Between the saved steps (12.5 ms at 240 steps) the fields are interpolated
linearly. Also writes results/traces.json (the traces card's data).

Usage: python cranial_frames.py frames <out dir> [workers] [only this phase]
       python cranial_frames.py preview <phase> <frac> <out.png>
Environment: RUN (default results/coarseBrainMesh_standardNt240ooc), FIELD.
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pyvista as pv
import seaborn as sns
import yaml
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RES = HERE / os.environ.get(
    "RUN", "results/fineBrainMesh_standardNt240"
)  # the paper's mesh (eX3)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
N = {"head": 135, "brain": 195, "press": 195, "vent": 195}
D_CLIM = (0.0, 0.22)  # mm, how far the tissue has moved
ARROWS = 60.0  # displacement arrows on screen (dark, x60)
ARROW_GRID = 3.5  # mm between arrows on a regular grid (None: thinned data points)
ARROW_COLOR = "#f4efe9"  # light on the dark-at-zero gold
ARROW_GEOM = pv.Arrow(
    tip_length=0.35, tip_radius=0.2, shaft_radius=0.08
)  # thick when short
FIELD = os.environ.get("FIELD", "0") == "1"  # the speed on the ventricle cut
U_CLIM = (0.0, 12.0)  # mm/s
Q_LEN = 26.0  # mm of arrow for the largest flow rate of the three passages
FLOW = "#79d6ae"  # mako green (the calendar's flow arrows)
CSF = "#4fc0e6"  # the ventricles
SAS = "#7fd3ff"  # the subarachnoid space (the same fluid, lighter)
TISSUE = "#d9c2b8"  # the brain
MAGMA = matplotlib.colors.ListedColormap(  # magma without its black end
    matplotlib.colormaps["magma"](np.linspace(0.25, 1.0, 256))
)
# how far the tissue has moved: still tissue in the brain's own colour,
# moving tissue warmer and darker (lightness falls monotonically)
TISSUE_MOTION = matplotlib.colors.LinearSegmentedColormap.from_list(
    "tissue_motion", ["#e3d0c6", "#e9a77f", "#d4592f", "#8a1c17"]
)
# dark at zero -> gold -> pale yellow,
# so still tissue recedes and stays distinct from the pressure card's berlin
MOTION_GOLD = matplotlib.colors.LinearSegmentedColormap.from_list(
    "motion_gold", ["#15110a", "#56401a", "#b4872c", "#e6c35c", "#fcf1cb"]
)
D_CMAP = MOTION_GOLD  # (TISSUE_MOTION: as the paper's Fig. 6)
MAKO = matplotlib.colors.ListedColormap(  # mako from 0.35 (the calendar's flow colours)
    sns.color_palette("mako", as_cmap=True)(np.linspace(0.35, 1.0, 256))
)
# the passages and the authors' flow series through them (flow_timeseries.yml,
# m^3/s, positive from the first part to the second)
PASSAGES = [
    "lateral_ventricles -> foramina",
    "aqueduct -> fourth_ventricle",
    "fourth_ventricle -> median_aperture",
]
VENT_LABELS = [  # (text, passage index or None for the lateral ventricles, offset)
    ("lateral ventricles", None, (-90, -100)),
    ("aqueduct", 1, (40, -10)),
    ("fourth ventricle", 2, (50, -70)),
]

_v = {}


def views():
    if not _v:
        _v.update(np.load(RES / "views.npz"))
        fl = yaml.safe_load((RES / "flow_timeseries.yml").read_text())
        _v["flow"] = np.array([1e6 * np.array(fl[k]) for k in PASSAGES])  # ml/s
    return _v


def poly(prefix):
    v = views()
    f = v[f"{prefix}_faces"]
    return pv.PolyData(v[f"{prefix}_points"], np.c_[np.full(len(f), 3), f].ravel())


def at(i, n):
    """Saved step k, weight w and the time in the beat (s) at frame i of n."""
    t = views()["t"]
    s = (len(t) - 1) * i / (n - 1)
    k = min(int(s), len(t) - 2)
    w = s - k
    return k, w, (1 - w) * t[k] + w * t[k + 1]


def plotter(size=(1080, 1080)):
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    if not os.environ.get("NO_DEPTH_PEELING"):  # set on eX3 if OSMesa drops
        pl.enable_depth_peeling(number_of_peels=8)  # translucent surfaces in order
    return pl


def camera(pl, azimuth=0.0, elevation=8.0, dist=420.0, focal=(0.0, -5.0, -12.0)):
    a, e = np.radians(azimuth), np.radians(elevation)
    view = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    f = np.array(focal)
    pl.camera.focal_point = tuple(f)
    pl.camera.position = tuple(f + dist * view)
    pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = 30
    pl.camera_set = True
    pl.renderer.ResetCameraClippingRange()


def screen(pl, xyz):
    """Pixel position (x, y from the top) of a 3D point in the plotter's view."""
    from vtkmodules.vtkRenderingCore import vtkCoordinate

    c = vtkCoordinate()
    c.SetCoordinateSystemToWorld()
    c.SetValue(*map(float, xyz))
    x, y = c.GetComputedDoubleDisplayValue(pl.renderer)
    return x, pl.window_size[1] - y


def shot(pl):
    pl.render()
    return Image.fromarray(pl.screenshot(None, return_img=True))


HEAD_LABELS = [  # (text, label anchor, offset px)
    ("cerebrospinal fluid", "sas", (-150, -60)),
    ("brain", "brain", (0, 0)),
    ("ventricles", "vent", (60, -20)),
]
TURN, OPEN = 80, 110  # head frames: turning closed, then the near half fades


def anchors():
    """Points on the midline cut to label: the fluid layer at the top of the
    head, the brain tissue above the ventricles, the ventricles' centre."""
    v = views()
    f = v["hfluid_points"]
    on = f[np.abs(f[:, 0]) < 0.3]
    sas = on[on[:, 2].argmax()]
    b = v["half_points"]
    on = b[np.abs(b[:, 0]) < 0.3]
    brain = on[np.argmin(np.linalg.norm(on[:, 1:] - (25.0, 45.0), axis=1))]
    vent = v["vent_points"].mean(axis=0)
    return {"sas": sas, "brain": brain, "vent": (0.0, vent[1], vent[2])}


def head_frame(i):
    """The head turning, closed: the fluid-filled space around the brain out
    to the skull (the subarachnoid space, translucent), the brain
    (translucent) and the ventricles inside (the mesh's own labels); then the
    near half fades away and the midline cut shows them in section: brain
    tissue, ventricles and the fluid layer around the brain, labelled."""
    az = -60 + 60 * (0.5 - 0.5 * np.cos(np.pi * min(i / TURN, 1.0)))

    def closed():
        pl = plotter()
        pl.add_mesh(
            poly("sas"), color=SAS, opacity=0.16, smooth_shading=True, culling="back"
        )
        pl.add_mesh(
            poly("brain"),
            color=TISSUE,
            opacity=0.45,
            smooth_shading=True,
            culling="back",
        )
        pl.add_mesh(poly("vent"), color=CSF, smooth_shading=True)
        camera(pl, azimuth=az)
        img = shot(pl)
        pl.close()
        return img

    def cut():
        pl = plotter()
        pl.add_mesh(poly("half"), color=TISSUE, smooth_shading=False)
        pl.add_mesh(poly("hfluid"), color=SAS, smooth_shading=False)
        camera(pl, azimuth=az)
        img = shot(pl)
        where = {k: screen(pl, p) for k, p in anchors().items()}
        pl.close()
        return img, where

    o = float(np.clip((i - TURN) / (OPEN - TURN), 0, 1))
    o = 0.5 - 0.5 * np.cos(np.pi * o)
    if o == 0:
        return closed(), {"phase": "head"}
    img, where = cut()
    if o < 1:
        img = Image.blend(closed(), img, o)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 28)
    for text, k, (dx, dy) in HEAD_LABELS:
        x, y = where[k]
        w = f.getlength(text)
        d.text(
            (x + dx - w / 2, y + dy - 14),
            text,
            font=f,
            fill=tuple(int(o * c) for c in (20, 20, 24))
            if k == "brain"
            else tuple(int(o * c) for c in (235, 240, 245)),
        )
    return img, {"phase": "head"}


_grid = {}


def face_grid(h):
    """A regular grid (h mm apart) on the brain's cut face (x = 0): for each
    grid point inside the tissue, the cut-face triangle it lies in and its
    linear (barycentric) weights, from the fine mesh's own triangles."""
    if h not in _grid:
        import matplotlib.tri as mtri

        v = views()
        pts, f = v["half_points"], v["half_faces"]
        on = pts[:, 0] > -1e-6  # exactly on the cut plane
        f = f[on[f].all(axis=1)]
        tri = mtri.Triangulation(pts[:, 1], pts[:, 2], f)
        y0, z0 = pts[on, 1].min(), pts[on, 2].min()
        yy, zz = np.meshgrid(
            np.arange(y0, pts[on, 1].max(), h), np.arange(z0, pts[on, 2].max(), h)
        )
        yy, zz = yy.ravel(), zz.ravel()
        k = tri.get_trifinder()(yy, zz)
        yy, zz, k = yy[k >= 0], zz[k >= 0], k[k >= 0]
        a, b, c = (pts[f[k, j]][:, 1:] for j in range(3))
        det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (
            b[:, 1] - a[:, 1]
        )
        wb = (
            (yy - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (zz - a[:, 1])
        ) / det
        wc = (
            (b[:, 0] - a[:, 0]) * (zz - a[:, 1]) - (yy - a[:, 0]) * (b[:, 1] - a[:, 1])
        ) / det
        w = np.c_[1 - wb - wc, wb, wc]
        _grid[h] = (np.c_[np.zeros_like(yy), yy, zz].astype(np.float32), f[k], w)
    return _grid[h]


def brain_frame(
    i,
    azimuth=-25.0,
    elevation=10.0,
    cmap=None,
    grid=None,
    factor=None,
    color=ARROW_COLOR,
    geom=ARROW_GEOM,
):
    """The half head at x < 0, turned a little: the brain tissue coloured by
    how far it has moved, arrows (x ARROWS) on its cut face; fluid dark. With
    a grid spacing (mm), the arrows sit on a regular grid, the displacement
    interpolated linearly from the fine mesh's cut face."""
    grid = grid or ARROW_GRID
    factor = factor or ARROWS
    v = views()
    k, w, tb = at(i, N["brain"])
    half = poly("half")
    d = (1 - w) * v["half_d"][k] + w * v["half_d"][k + 1]
    half.point_data["d"] = d
    half.point_data["dmag"] = np.linalg.norm(d, axis=1)
    pl = plotter()
    pl.add_mesh(
        half, scalars="dmag", cmap=cmap or D_CMAP, clim=D_CLIM, show_scalar_bar=False
    )
    pl.add_mesh(poly("hfluid"), color="#1d2a33", opacity=0.9)
    if grid:
        gp, gf, gw = face_grid(grid)
        dg = np.einsum("ij,ijk->ik", gw, d[gf])
        keep = np.linalg.norm(dg, axis=1) > 0.01
        tp = pv.PolyData(gp[keep] + np.array([0.5, 0, 0], np.float32))
        tp.point_data["d"] = dg[keep]
        if keep.any():
            gl = tp.glyph(orient="d", scale="d", factor=factor, geom=geom)
            pl.add_mesh(gl, color=color, smooth_shading=True)
    else:
        face = half.points[:, 0] > -0.3  # the cut face (x = 0)
        face &= half.point_data["dmag"] > 0.01
        if face.any():
            tp = pv.PolyData(half.points[face] + np.array([0.5, 0, 0], np.float32))
            tp.point_data["d"] = d[face]
            glyphs = tp.glyph(orient="d", scale="d", factor=factor, tolerance=0.03)
            pl.add_mesh(glyphs, color="white")
    camera(pl, azimuth=azimuth, elevation=elevation, dist=400.0)
    img = shot(pl)
    pl.close()
    ms = 1000 * tb
    return img, {"phase": "brain", "t_ms": round(ms, 1), "stamp": f"{ms:.0f} ms"}


def flow_curve(img, frac, q, label, x0=640, y0=40, w=380, h=90):
    """A flow rate over the beat (ml/s), drawn small with its zero line and a
    dot at the moment; drawn at 4x and scaled down."""
    ss = 4
    t = np.linspace(0, 1, len(q))
    big = Image.new("RGBA", ((w + 24) * ss, (h + 24) * ss), (0, 0, 0, 0))
    b = ImageDraw.Draw(big)
    m = np.abs(q).max()

    def fy(v):
        return (12 + h / 2 - (h / 2) * v / m) * ss

    b.line([(12 * ss, fy(0)), ((12 + w) * ss, fy(0))], fill=(80, 80, 80, 255), width=ss)
    b.line(
        [((12 + w * tt) * ss, fy(v)) for tt, v in zip(t, q)],
        fill=(121, 214, 174, 255),
        width=3 * ss,
    )
    cx, cy, r = (12 + w * frac) * ss, fy(np.interp(frac, t, q)), 8 * ss
    b.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255, 255))
    small = big.resize((w + 24, h + 24), Image.LANCZOS)
    img.paste(small, (x0 - 12, y0 - 12), small)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 22)
    d.text(
        (x0 + w - f.getlength(label), y0 + h + 16), label, font=f, fill=(220, 220, 220)
    )
    fs = ImageFont.truetype(FONT, 18)
    d.text((x0 - 66, y0 + 4), "down", font=fs, fill=(160, 160, 160))
    d.text((x0 - 50, y0 + h - 22), "up", font=fs, fill=(160, 160, 160))


def vent_frame(i, azimuth=-30.0, elevation=12.0, dist=250.0, lift=12.0):
    v = views()
    k, w, tb = at(i, N["vent"])
    vent = poly("vent")
    pl = plotter()
    pl.add_mesh(poly("brain"), color=TISSUE, opacity=0.05)
    pl.add_mesh(vent, color=CSF, opacity=0.22, smooth_shading=True)
    if FIELD:
        cut = poly("vcut")
        u = (1 - w) * v["vcut_u"][k] + w * v["vcut_u"][k + 1]
        cut.point_data["speed"] = np.linalg.norm(u, axis=1)
        pl.add_mesh(cut, scalars="speed", cmap=MAKO, clim=U_CLIM, show_scalar_bar=False)
    q = v["flow"]
    tq = np.linspace(0, 1, q.shape[1])
    qmax = np.abs(q).max()
    for j in range(3):
        qt = float(np.interp(tb, tq, q[j]))
        n = Q_LEN * abs(qt) / qmax
        if n < 0.8:
            continue
        dr = np.sign(qt) * v[f"pass{j}_axis"]
        c = v[f"pass{j}_centre"]
        arrow = pv.Arrow(
            start=c - 0.5 * n * dr,
            direction=dr,
            scale=n,
            tip_length=min(0.35, 7.0 / n),
            tip_radius=min(0.12, 2.6 / n),
            shaft_radius=min(0.05, 1.1 / n),
        )
        pl.add_mesh(arrow, color=FLOW, smooth_shading=True)
    focal = np.array(vent.center) + (0, 0, lift)  # room for the curve above
    camera(pl, azimuth=azimuth, elevation=elevation, dist=dist, focal=tuple(focal))
    img = shot(pl)
    pts = v["vent_points"]
    lat = pts[pts[:, 2] > np.percentile(pts[:, 2], 80)].mean(axis=0)
    where = {
        j: screen(pl, lat if j is None else v[f"pass{j}_centre"])
        for _, j, _ in VENT_LABELS
    }
    pl.close()
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 24)
    for text, j, (dx, dy) in VENT_LABELS:
        d.text((where[j][0] + dx, where[j][1] + dy), text, font=f, fill=(200, 225, 235))
    flow_curve(img, min(tb, 0.999), q[1], "fluid through the aqueduct")
    fn = ImageFont.truetype(FONT, 22)  # bottom right, clear of the arrows
    for n, note in enumerate(
        ("arrows: flow through each passage", "length: flow rate")
    ):
        d.text(
            (1040 - fn.getlength(note), 930 + 30 * n),
            note,
            font=fn,
            fill=(170, 200, 190),
        )
    ms = 1000 * tb
    return img, {"phase": "vent", "t_ms": round(ms, 1), "stamp": f"{ms:.0f} ms"}


P_DEV = matplotlib.colormaps["berlin"]  # pressure differences, dark at zero


def curve_inset(img, frac, y, label, x0=640, y0=40, w=380, h=90, ends=None):
    """A quantity over the beat, drawn small with a dot at the moment (4x
    supersampled); ends: the labels of its lowest and highest value."""
    ss = 4
    t = np.linspace(0, 1, len(y))
    big = Image.new("RGBA", ((w + 24) * ss, (h + 24) * ss), (0, 0, 0, 0))
    b = ImageDraw.Draw(big)
    lo, hi = float(np.min(y)), float(np.max(y))

    def fy(v):
        return (12 + h - h * (v - lo) / (hi - lo)) * ss

    b.line(
        [((12 + w * tt) * ss, fy(v)) for tt, v in zip(t, y)],
        fill=(232, 232, 232, 255),
        width=3 * ss,
    )
    cx, cy, r = (12 + w * frac) * ss, fy(np.interp(frac, t, y)), 8 * ss
    b.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255, 255))
    small = big.resize((w + 24, h + 24), Image.LANCZOS)
    img.paste(small, (x0 - 12, y0 - 12), small)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 22)
    d.text(
        (x0 + w - f.getlength(label), y0 + h + 16), label, font=f, fill=(220, 220, 220)
    )
    if ends:
        fs = ImageFont.truetype(FONT, 18)
        d.text(
            (x0 - 12 - fs.getlength(ends[1]), y0 - 4),
            ends[1],
            font=fs,
            fill=(160, 160, 160),
        )
        d.text(
            (x0 - 12 - fs.getlength(ends[0]), y0 + h - 16),
            ends[0],
            font=fs,
            fill=(160, 160, 160),
        )


def mean_p(i, n):
    """The mean ICP over the ventricles' surface at frame i, and the curve."""
    v = views()
    k, w, tb = at(i, n)
    curve = v["vent_p"].mean(axis=1)
    return (1 - w) * curve[k] + w * curve[k + 1], curve, k, w, tb


def pvent_frame(i, clim=0.03, azimuth=-30.0, elevation=12.0, dist=250.0, lift=12.0):
    """Unused alternative for the pressure card: the ventricles in 3D coloured
    by how much their pressure differs from its mean at that moment (mmHg),
    small arrows for the flow through the passages; top right, the mean
    pressure over the beat."""
    v = views()
    pm, curve, k, w, tb = mean_p(i, N["vent"])
    vent = poly("vent")
    p = (1 - w) * v["vent_p"][k] + w * v["vent_p"][k + 1]
    vent.point_data["dp"] = p - p.mean()
    pl = plotter()
    pl.add_mesh(poly("brain"), color=TISSUE, opacity=0.05)
    pl.add_mesh(
        vent,
        scalars="dp",
        cmap=P_DEV,
        clim=(-clim, clim),
        smooth_shading=True,
        show_scalar_bar=False,
    )
    q = v["flow"]
    tq = np.linspace(0, 1, q.shape[1])
    qmax = np.abs(q).max()
    for j in range(3):
        qt = float(np.interp(tb, tq, q[j]))
        n = 0.6 * Q_LEN * abs(qt) / qmax
        if n < 0.8:
            continue
        dr = np.sign(qt) * v[f"pass{j}_axis"]
        c = v[f"pass{j}_centre"] + np.array([30.0, 0, 0])  # beside the passage
        arrow = pv.Arrow(
            start=c - 0.5 * n * dr,
            direction=dr,
            scale=n,
            tip_length=min(0.35, 6.0 / n),
            tip_radius=min(0.12, 2.0 / n),
            shaft_radius=min(0.05, 0.8 / n),
        )
        pl.add_mesh(arrow, color=FLOW, smooth_shading=True)
    focal = np.array(vent.center) + (0, 0, lift)
    camera(pl, azimuth=azimuth, elevation=elevation, dist=dist, focal=tuple(focal))
    img = shot(pl)
    pl.close()
    curve_inset(
        img,
        min(tb, 0.999),
        curve,
        f"pressure in the ventricles: {pm:.1f} mmHg",
        ends=("4.5", "8.4"),
    )
    ms = 1000 * tb
    return img, {"phase": "vent", "t_ms": round(ms, 1), "stamp": f"{ms:.0f} ms"}


def press_frame(i, clim=0.05, cmap="RdBu_r", azimuth=-25.0, elevation=10.0):
    """One heartbeat, the pressure on the midline cut of the whole head (the
    paper's ICP: fluid pressure in the fluid spaces, total pressure in the
    tissue), as its difference from the mean over the cut at that moment
    (mmHg; white: the mean, as the paper's Fig. 3); a small arrow for the
    computed flow through the aqueduct (length: its flow rate); top right,
    the mean over the beat."""
    v = views()
    k, w, tb = at(i, N["press"])
    half, fl = poly("half"), poly("hfluid")
    pb = (1 - w) * v["half_p"][k] + w * v["half_p"][k + 1]
    pf = (1 - w) * v["hfluid_p"][k] + w * v["hfluid_p"][k + 1]
    allp = np.concatenate([v["half_p"], v["hfluid_p"]], axis=1).mean(axis=1)
    m = (1 - w) * allp[k] + w * allp[k + 1]
    half.point_data["dp"], fl.point_data["dp"] = pb - m, pf - m
    pl = plotter()
    for g in (half, fl):
        pl.add_mesh(
            g, scalars="dp", cmap=cmap, clim=(-clim, clim), show_scalar_bar=False
        )
    q = v["flow"][1]  # the aqueduct
    qt = float(np.interp(tb, np.linspace(0, 1, len(q)), q))
    n = 16.0 * abs(qt) / np.abs(q).max()
    if n > 0.8:
        dr = np.sign(qt) * v["pass1_axis"]
        c = v["pass1_centre"] + np.array([2.0, 0, 0])  # just in front of the cut
        pl.add_mesh(
            pv.Arrow(
                start=c - 0.5 * n * dr,
                direction=dr,
                scale=n,
                tip_length=min(0.35, 5.0 / n),
                tip_radius=min(0.12, 1.8 / n),
                shaft_radius=min(0.05, 0.7 / n),
            ),
            color="#1f8a63",
        )
    camera(pl, azimuth=azimuth, elevation=elevation, dist=400.0)
    img = shot(pl)
    pl.close()
    curve_inset(img, min(tb, 0.999), allp, f"mean pressure: {m:.1f} mmHg")
    d = ImageDraw.Draw(img)  # lower left, clear of the colour bar
    fn = ImageFont.truetype(FONT, 22)
    d.text(
        (40, 990),
        "green arrow: the flow through the aqueduct",
        font=fn,
        fill=(170, 200, 190),
    )
    ms = 1000 * tb
    return img, {"phase": "press", "t_ms": round(ms, 1), "stamp": f"{ms:.0f} ms"}


def pflow_frame(
    i,
    tcmap="RdBu_r",
    tclim=0.03,
    fluid="speed",
    uclim=10.0,
    azimuth=-25.0,
    elevation=10.0,
    dist=400.0,
    focal=None,
    arrow_len=None,
    inset=True,
):
    """One heartbeat on the midline cut: the tissue coloured by how much the
    pressure differs from its mean (mmHg), the fluid spaces by the computed
    flow speed (mm/s; fluid="speed") or dark (fluid="dark"), arrows for the
    computed fluid velocity on a regular grid; top right, the mean pressure."""
    v = views()
    k, w, tb = at(i, N["press"])
    half, fl = poly("half"), poly("hfluid")
    allp = np.concatenate([v["half_p"], v["hfluid_p"]], axis=1).mean(axis=1)
    m = (1 - w) * allp[k] + w * allp[k + 1]
    half.point_data["dp"] = (1 - w) * v["half_p"][k] + w * v["half_p"][k + 1] - m
    uf = (1 - w) * v["hfluid_u"][k] + w * v["hfluid_u"][k + 1]
    fl.point_data["speed"] = np.linalg.norm(uf, axis=1)
    pl = plotter()
    pl.add_mesh(
        half, scalars="dp", cmap=tcmap, clim=(-tclim, tclim), show_scalar_bar=False
    )
    if fluid == "speed":
        pl.add_mesh(
            fl, scalars="speed", cmap=MAKO, clim=(0, uclim), show_scalar_bar=False
        )
    else:
        pl.add_mesh(fl, color="#16232b")
    up = (1 - w) * v["probe_u"][k] + w * v["probe_u"][k + 1]
    sp = np.linalg.norm(up, axis=1)
    on = sp > 0.2
    if on.any():
        pr = pv.PolyData(v["probe_points"][on] + np.array([0.6, 0, 0], np.float32))
        uu = up[on] / sp[on, None] * np.minimum(sp[on], uclim)[:, None]  # capped
        pr.point_data["u"] = uu
        pr.point_data["s"] = np.minimum(sp[on], uclim)
        if arrow_len:  # direction only, all the same length
            gl = pr.glyph(orient="u", scale=False, factor=arrow_len)
        else:
            gl = pr.glyph(orient="u", scale="s", factor=4.0 / uclim)
        if fluid == "speed":
            pl.add_mesh(gl, color="white")
        else:
            pl.add_mesh(
                gl, scalars="s", cmap=MAKO, clim=(0, uclim), show_scalar_bar=False
            )
    camera(
        pl,
        azimuth=azimuth,
        elevation=elevation,
        dist=dist,
        focal=focal or (0.0, -5.0, -12.0),
    )
    img = shot(pl)
    pl.close()
    if inset:
        curve_inset(img, min(tb, 0.999), allp, f"mean pressure: {m:.1f} mmHg")
    ms = 1000 * tb
    return img, {"phase": "press", "t_ms": round(ms, 1), "stamp": f"{ms:.0f} ms"}


def colour_bar(img, cmap, lo, hi, label, ticks, x, y, w=300, h=16):
    """A small horizontal colour bar drawn in the frame, with its label above
    and tick labels below (drawn at 4x and scaled down)."""
    cm = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    ramp = (255 * cm(np.linspace(0, 1, w))[:, :3]).astype(np.uint8)
    bar = Image.fromarray(np.repeat(ramp[None, :, :], h, axis=0))
    img.paste(bar, (x, y))
    d = ImageDraw.Draw(img)
    d.rectangle((x - 1, y - 1, x + w, y + h), outline=(85, 85, 85))
    f, fs = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 18)
    d.text((x, y - 30), label, font=f, fill=(225, 225, 225))
    for v, t in ticks:
        tx = x + w * (v - lo) / (hi - lo) - fs.getlength(t) / 2
        d.text((tx, y + h + 6), t, font=fs, fill=(190, 190, 190))


P_TCLIM, U_CLIM_PF = 0.03, 5.0  # mmHg, mm/s
P_CMAP = matplotlib.colormaps["berlin"]  # the pressure card, dark at the mean
# the pressure card's camera distance and focal height (mm): the foramen
# magnum above the colour bars and the bottom fade
PRESS_DIST, PRESS_DZ = 300.0, -24.0
V_CLIM = (
    2.0  # mm/s, the flow inside the ventricles (fine mesh: p50 0.18, p99 2.3, max 10)
)


def press_flow_frame(i):
    """The pressure-and-flow card: close on the ventricular system on the
    midline cut (pflow_frame) with its two colour bars."""
    v = views()
    vc = v["vent_points"].mean(axis=0)
    img, info = pflow_frame(
        i,
        tclim=P_TCLIM,
        uclim=U_CLIM_PF,
        dist=230.0,
        focal=(0.0, float(vc[1]), float(vc[2]) - 12.0),
        arrow_len=2.6,
        inset=False,
    )
    # a dark band at the bottom, under the two colour bars
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    a = np.clip((np.arange(200) / 60.0), 0, 1) * 215
    ramp = np.zeros((200, img.size[0], 4), np.uint8)
    ramp[..., 3] = a[:, None].astype(np.uint8)
    ov.paste(Image.fromarray(ramp, "RGBA"), (0, img.size[1] - 200))
    top = np.zeros((230, img.size[0], 4), np.uint8)  # and one at the top
    top[..., 3] = (np.clip((229 - np.arange(230)) / 70.0, 0, 1) * 215)[:, None]
    ov.paste(Image.fromarray(top, "RGBA"), (0, 0))
    img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    k, w, tb = at(i, N["press"])  # the mean pressure, over the top band
    allp = np.concatenate([v["half_p"], v["hfluid_p"]], axis=1).mean(axis=1)
    m = (1 - w) * allp[k] + w * allp[k + 1]
    curve_inset(img, min(tb, 0.999), allp, f"mean pressure: {m:.1f} mmHg")
    colour_bar(
        img,
        "RdBu_r",
        -P_TCLIM,
        P_TCLIM,
        "tissue: pressure − mean (mmHg)",
        [(-P_TCLIM, "−0.03"), (0, "0"), (P_TCLIM, "+0.03")],
        60,
        935,
    )
    colour_bar(
        img,
        MAKO,
        0,
        U_CLIM_PF,
        "fluid: speed (mm/s)",
        [(0, "0"), (U_CLIM_PF, "5+")],
        700,
        935,
    )
    return img, info


_vgrid = {}


def vent_volume():
    """The ventricles as a tetrahedral grid, and a regular 3D grid of points
    inside them (in front of the cut, x > 0) for the flow arrows."""
    if not _vgrid:
        v = views()
        c = v["vvol_cells"]
        g = pv.UnstructuredGrid({pv.CellType.TETRA: c}, v["vvol_points"].astype(float))
        b = g.bounds
        h = 2.6  # mm between arrows
        xs = np.arange(0.5, b[1], h)
        ys = np.arange(b[2], b[3], h)
        zs = np.arange(b[4], b[5], h)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = pv.PolyData(np.c_[X.ravel(), Y.ravel(), Z.ravel()])
        ok = pts.sample(g).point_data["vtkValidPointMask"].astype(bool)
        _vgrid.update(grid=g, probe=pv.PolyData(pts.points[ok]))
    return _vgrid


def press3d_frame(
    i, azimuth=-42.0, elevation=16.0, dist=PRESS_DIST, uclim=V_CLIM, dz=PRESS_DZ
):
    """Card 5 in 3D: the half head's cut face coloured by the tissue pressure
    minus its mean (mmHg); the ventricles in 3D (translucent), the part in
    front of the cut standing out of it; inside them, arrows for the computed
    flow (direction, coloured by speed, mm/s); top right, the mean pressure."""
    v = views()
    k, w, tb = at(i, N["press"])
    half, fl = poly("half"), poly("hfluid")
    allp = np.concatenate([v["half_p"], v["hfluid_p"]], axis=1).mean(axis=1)
    m = (1 - w) * allp[k] + w * allp[k + 1]
    half.point_data["dp"] = (1 - w) * v["half_p"][k] + w * v["half_p"][k + 1] - m
    vv = vent_volume()
    g = vv["grid"]
    g.point_data["u"] = (1 - w) * v["vvol_u"][k] + w * v["vvol_u"][k + 1]
    pr = vv["probe"].sample(g)
    u = pr.point_data["u"]
    sp = np.linalg.norm(u, axis=1)
    pl = plotter()
    # plain berlin, dark at the mean
    pl.add_mesh(
        half,
        scalars="dp",
        cmap=P_CMAP,
        clim=(-P_TCLIM, P_TCLIM),
        show_scalar_bar=False,
    )
    pl.add_mesh(fl, color="#16232b")
    front = poly("vent").clip(normal=(1, 0, 0), origin=(0, 0, 0), invert=False)
    pl.add_mesh(front, color=CSF, opacity=0.18, smooth_shading=True)
    on = sp > 0.05
    if on.any():
        a = pv.PolyData(pr.points[on])
        a.point_data["u"] = u[on]
        a.point_data["s"] = np.minimum(sp[on], uclim)
        gl = a.glyph(
            orient="u",
            scale=False,
            factor=2.2,
            geom=pv.Arrow(tip_length=0.35, tip_radius=0.16, shaft_radius=0.05),
        )
        pl.add_mesh(
            gl,
            scalars="s",
            cmap=MAKO,
            clim=(0, uclim),
            show_scalar_bar=False,
            smooth_shading=True,
        )
    vc = v["vent_points"].mean(axis=0)
    camera(
        pl,
        azimuth=azimuth,
        elevation=elevation,
        dist=dist,
        focal=(4.0, float(vc[1]), float(vc[2]) + dz),
    )
    img = shot(pl)
    pl.close()
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ramp = np.zeros((200, img.size[0], 4), np.uint8)
    ramp[..., 3] = (np.clip(np.arange(200) / 60.0, 0, 1) * 215)[:, None]
    ov.paste(Image.fromarray(ramp, "RGBA"), (0, img.size[1] - 200))
    top = np.zeros((230, img.size[0], 4), np.uint8)
    top[..., 3] = (np.clip((229 - np.arange(230)) / 70.0, 0, 1) * 215)[:, None]
    ov.paste(Image.fromarray(top, "RGBA"), (0, 0))
    img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    curve_inset(img, min(tb, 0.999), allp, f"mean pressure: {m:.1f} mmHg")
    colour_bar(
        img,
        P_CMAP,
        -P_TCLIM,
        P_TCLIM,
        "tissue: pressure − mean (mmHg)",
        [(-P_TCLIM, "−0.03"), (0, "0"), (P_TCLIM, "+0.03")],
        60,
        935,
    )
    colour_bar(
        img,
        MAKO,
        0,
        uclim,
        "cerebrospinal fluid flow (mm/s)",
        [(0, "0"), (uclim, f"{uclim:g}+")],
        700,
        935,
    )
    ms = 1000 * tb
    return img, {"phase": "press", "t_ms": round(ms, 1), "stamp": f"{ms:.0f} ms"}


def traces(out):
    """The traces card's data: over the last beat, the blood inflow (ml/s),
    the pressure in the lateral ventricles (mmHg) and the CSF outflow to the
    spinal canal (ml/s), from the authors' post-processing
    (flow_timeseries.yml, pressure_timeseries.yml; m^3/s and Pa)."""
    fl = yaml.safe_load((RES / "flow_timeseries.yml").read_text())
    pr = yaml.safe_load((RES / "pressure_timeseries.yml").read_text())
    n = len(pr["lateral_ventricles"])
    data = {
        "t_ms": [round(1000 * k / (n - 1), 2) for k in range(n)],
        "blood_in": [round(1e6 * v, 4) for v in fl["inflow"][-n:]],
        "pressure": [round(v / 133.322, 4) for v in pr["lateral_ventricles"]],
        "csf_out": [round(1e6 * v, 4) for v in fl["spinal_outflow"]],
    }
    Path(out).write_text(json.dumps(data))


MAKE = {"head": head_frame, "brain": brain_frame, "press": press3d_frame}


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
    traces(HERE / "results/traces.json")
    print("wrote", k, "frames to", out, "and results/traces.json")


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        phase = sys.argv[2]
        MAKE[phase](round(float(sys.argv[3]) * (N[phase] - 1)))[0].save(sys.argv[4])
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 4,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

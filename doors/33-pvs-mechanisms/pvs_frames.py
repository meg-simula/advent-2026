"""Frames for the door on Daversin-Catty et al., PLOS ONE 2020: our eX3
re-run of the authors' 3D model, Stokes flow in the perivascular space (PVS)
around a pulsating artery at a bifurcation (moving mesh, ALE), two cases:
pulsation only, and pulsation plus a static pressure gradient of 1.5 mmHg/m.

Inputs (on eX3; ex3/extract.py -> results/extract/):
  mesh.npz          tetrahedra, reference vertex positions (mm), boundary
                    triangles with the authors' tags (30 artery wall, 40 outer
                    wall, 23 inlet, 21/22 outlets)
  gradp0.npz        the last of the five cycles (t = 0.4-0.5 s, 100 steps):
                    vertex positions (the moving mesh) and velocities (mm/s)
  results/<case>/C0075_fine_results_f_10_gradp_*/position.dat
                    the script's own net displacement Q/A at the inlet (mm)

The geometry is drawn at its reference position: the mesh moves at most
0.18 um, shown as computed in an inset (no magnification).

Phases (panel frames, 1080 x 1080):
  artery    the PVS (translucent, with its mesh) around the artery (red),
            turning; labels and a 100 um scale bar
  flow3d    the last computed heartbeat (pulsation only) once, 60x slower:
            streamlines of the instantaneous computed field from fixed seeds
            inside the translucent PVS, coloured by speed (viridis, FLOWMAP),
            with cones at the seeds for the direction (style "arrows" /
            "dense": 3D arrows); the camera moves to the bifurcation over
            10-35 ms, before the artery swells; the wall-motion inset
  sections  the same heartbeat twice, 60x slower: five cross-sections of the
            PVS (perpendicular to the vessel: parent, near and at the
            bifurcation, each daughter), marked on the 3D geometry above and
            shown face-on below, coloured by the velocity along the vessel
            (+ towards the outlets), each with that velocity across the gap;
            the time in tenths of a second
  particles particle tracers (particles.py): the start and the end of the
            five heartbeats (the carousel); rows the two runs, columns the
            two boluses
  net       the computed net displacement over the five heartbeats, both runs
            drawn together, positive along the artery towards the outlets
            (= -position.dat)

Usage: python pvs_frames.py frames <out dir> [workers] [phase]
       python pvs_frames.py preview <phase> <frac> <out.png> [style]
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import LinearTriInterpolator, Triangulation

HERE = Path(__file__).resolve().parent
EX = HERE / "results/extract"
POS = {
    "gradp0": HERE
    / "results/gradp0/C0075_fine_results_f_10_gradp_0.0000_phi_0.00/position.dat",
    "gradp0.1995": HERE
    / "results/gradp0.1995/C0075_fine_results_f_10_gradp_0.1995_phi_0.00/position.dat",
}
FPS = 30
BEAT = 135  # frames per heartbeat (4.5 s: 45x slower)
ZOOM_IN = (BEAT, BEAT + 40)  # flow3d: the move to the bifurcation, 0-30 ms of beat 2
ZOOM = 2.6  # the camera's zoom at the bifurcation (the full view: 0.80)
PART = 2  # particles (carousel only): the start and the end of the five beats
# card lengths in frames (30 fps): flow3d two beats; net two steps (8.2 s);
# the one-row particle card in the video: PART1_MOVE, then PART1_HOLD; the
# net curves in 2.8 + 3.6 s
PART1_MOVE, PART1_HOLD = 135, 3  # 45 beats in real time (4.5 s)
TRAIL = 0  # saved steps of trail behind each particle (0: none)
PART1_VIEW = 0.21  # mm: the particle card's view width (the wider bolus)
N = {
    "artery": 108,
    "flow3d": 2 * BEAT,
    "sections": BEAT,
    "particles": PART,
    "particles1": PART1_MOVE + PART1_HOLD,
    "net": 192,
}
P = 1080
SS = 2
ARROW_VOX = 0.032  # mm: one 3D arrow per voxel of the reference mesh
ARROW_T = 0.50  # s: arrow length (um) = speed (um/s) x ARROW_T ...
ARROW_MAX = 30.0  # um: ... capped
SPEED_MAX = (
    150.0  # um/s, the flow3d colour scale (saturates above; 99th pct 172, peak ~350)
)
U_SEC = 300.0  # um/s, the sections' colour scale (+-; the peak is ~300)
STREAM_LEN = 0.05  # mm: streamline length each way from its seed
C_BOLUS = ("#e3b955", "#c9a3f2")  # bolus A (parent: gold), B (bifurcation: lavender)
WHITE = (235, 235, 235)
LIGHT = (175, 175, 175)
ARTERY = "#b04a44"
SLEEVE = "#4fc0e6"  # CSF blue, as in the doors on 16 and 23 Dec


def _flow_maps():
    """Streamline colour maps, chosen by FLOWMAP."""
    import seaborn as sns

    mako = sns.color_palette("mako", as_cmap=True)
    cut = matplotlib.colors.LinearSegmentedColormap.from_list(
        "mako20", mako(np.linspace(0.20, 1.0, 256))
    )  # mako from its dark blue (not black), the whole range above it
    return {
        "mako": cut,
        "viridis": matplotlib.colormaps["viridis"],
        "cividis": matplotlib.colormaps["cividis"],
        "teal": matplotlib.colors.LinearSegmentedColormap.from_list(
            "flow",  # the calendar's flow colours (mako from 0.55, as the door on 12 Dec)
            [
                "#3488a6",
                "#359fab",
                "#3eb4ad",
                "#53c9ad",
                "#85d9b1",
                "#b7e6c5",
                "#def5e5",
            ],
        ),
    }


FLOWMAP = os.environ.get("FLOWMAP", "viridis")  # the most readable of the four
FLOW = _flow_maps()[FLOWMAP]
ALONG = matplotlib.colormaps["berlin"]  # diverging, dark at zero
C_SLOSH = "#53c9ad"  # pulsation only
C_DRIFT = "#e3b955"  # with the pressure gradient (the calendar's gold)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
SECTIONS = ("1", "2", "3", "4", "5")

_D = {}


def tri_centroid(x0, tri):
    return x0[tri].mean(axis=(0, 1))


def data():
    if _D:
        return _D
    m = np.load(EX / "mesh.npz")
    x0, tets, tri, tag = m["x0"], m["tets"], m["tri"], m["tag"]
    _D.update(x0=x0, tets=tets)
    _D["art_tri"], _D["out_tri"] = tri[tag == 30], tri[tag == 40]
    z = np.load(EX / "gradp0.npz")
    _D["t"], _D["u"] = z["t"], z["u"]
    # the artery wall's normal displacement (+ = the artery widens): the
    # solver moves it by -d0 n, n the PVS's outward normal (into the artery)
    aw = np.unique(_D["art_tri"])
    nrm = wall_normals(x0, tets, _D["art_tri"])
    disp = (z["x"][:, aw] - x0[aw][None]) * 1e3  # um
    _D["wall_um"] = -(disp * nrm[aw][None]).sum(2).mean(1)
    # view: along the smallest principal axis, centred on the bounding box in
    # the principal frame; the distance fits the larger in-plane extent
    m0 = x0.mean(0)
    _w, v = np.linalg.eigh(np.cov((x0 - m0).T))
    ax = v[:, ::-1]  # largest first
    q = (x0 - m0) @ ax
    lo, hi = q.min(0), q.max(0)
    _D["centre"] = m0 + ax @ ((lo + hi) / 2)
    _D["axes"] = ax
    _D["extent"] = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    # the ends (inlet 23, outlets 21/22) and the bifurcation: where the artery
    # is least tube-like, i.e. the artery-wall vertex whose neighbours within
    # 60 um spread most evenly (the largest ratio of the two largest principal
    # variances; along a tube the cloud is elongated)
    ends = {k: tri_centroid(x0, tri[tag == k]) for k in (23, 21, 22)}
    _D["ends"] = ends
    av = x0[aw]
    best, bif = -1.0, None
    away = np.min([np.linalg.norm(av - e, axis=1) for e in ends.values()], axis=0)
    for q in av[(away > 0.12)][::7]:  # not at the open ends (half tubes)
        nb = av[np.linalg.norm(av - q, axis=1) < 0.06]
        lam = np.linalg.eigvalsh(np.cov((nb - nb.mean(0)).T))
        if lam[1] / lam[2] > best:
            best, bif = lam[1] / lam[2], nb.mean(0)
    _D["bif"] = bif
    # top to bottom, the parent vessel up and the daughters down:
    # the screen's up is the direction bifurcation -> inlet in the view plane;
    # the view is refitted to the geometry's extent in that frame
    view = ax[:, 2]
    up = ends[23] - bif
    up -= np.dot(up, view) * view
    up /= np.linalg.norm(up)
    right = np.cross(up, view)
    fr = np.column_stack([right, up, view])
    q = (x0 - m0) @ fr
    lo, hi = q.min(0), q.max(0)
    _D["up"], _D["right"] = up, right
    _D["centre"] = m0 + fr @ np.array(
        [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, q[:, 2].mean()]
    )
    _D["extent"] = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    _D["extent_xy"] = (float(hi[0] - lo[0]), float(hi[1] - lo[1]))
    wall = np.zeros(len(x0), bool)
    wall[tri.ravel()] = True
    _D["inner"] = np.where(~wall)[0]
    _D["arrows"] = voxel_sample(ARROW_VOX)
    _D["sections"] = section_frames()
    return _D


def voxel_sample(vox):
    """One interior vertex per voxel of size vox (mm), nearest its centre."""
    x0, inner = _D["x0"], _D["inner"]
    key = np.floor(x0[inner] / vox).astype(np.int64)
    dist = np.linalg.norm(x0[inner] - (key + 0.5) * vox, axis=1)
    order = np.lexsort((dist, key[:, 2], key[:, 1], key[:, 0]))
    k = key[order]
    first = np.ones(len(k), bool)
    first[1:] = np.any(k[1:] != k[:-1], axis=1)
    return inner[order[first]]


def wall_normals(x0, tets, tris):
    """Per-vertex normals of the artery wall pointing into the artery (away
    from the PVS tetrahedron each wall triangle belongs to)."""
    faces = np.sort(tets[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]], axis=2)
    lookup = {
        tuple(f): o for f, o in zip(map(tuple, faces.reshape(-1, 3)), tets.ravel())
    }
    n = np.zeros_like(x0)
    for t in tris:
        a, b, c = x0[t]
        nn = np.cross(b - a, c - a)
        o = x0[lookup[tuple(sorted(t))]]
        if np.dot(nn, o - a) > 0:  # points into the PVS: flip
            nn = -nn
        n[t] += nn
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]


def section_frames():
    """Five cross-sections: (centre, unit axis towards the outlets). Centres
    on the artery's local centreline (the centroid of the artery-wall vertices
    within 45 um of a point on the line inlet -> bifurcation -> outlet), axes
    from the principal direction of those vertices; the one at the
    bifurcation goes through it, perpendicular to the parent vessel there."""
    d = _D
    x0 = d["x0"]
    av = x0[np.unique(d["art_tri"])]
    e = d["ends"]
    b = d["bif"]
    targets = [
        (e[23] + 0.18 * (b - e[23]), b - e[23]),  # parent, near the inlet
        (e[23] + 0.86 * (b - e[23]), b - e[23]),  # near the bifurcation
        None,  # at the bifurcation (below)
        (b + 0.5 * (e[21] - b), e[21] - b),  # one daughter
        (b + 0.5 * (e[22] - b), e[22] - b),  # the other
    ]
    secs = []
    for tgt in targets:
        if tgt is None:
            continue
        p, along = tgt
        p = av[np.argmin(np.linalg.norm(av - p, axis=1))]  # onto the artery
        near = av[np.linalg.norm(av - p, axis=1) < 0.045]
        c = near.mean(0)
        _w, v = np.linalg.eigh(np.cov((near - c).T))
        a = v[:, -1]
        a = a if np.dot(a, along) > 0 else -a
        secs.append((c, a))
    secs.insert(2, (b, secs[1][1]))  # at the bifurcation, the parent's axis
    return secs


def plotter(h=P):
    p = pv.Plotter(off_screen=True, window_size=(P * SS, h * SS))
    p.set_background("black")
    # no depth peeling: with VTK's OSMesa build (eX3) it drops translucent
    # surfaces altogether; plain alpha blending draws the PVS wall fine
    return p


def camera(p, az=0.0, zoom=1.0, focal=None, elev=0.0, aspect=1.0, shift=0.0):
    """Top to bottom: the parent vessel up, the daughters down.
    aspect = window width / height: the view fits the geometry's extent;
    shift: the geometry moved up by this fraction of the view height (room
    for a caption, colour bar or inset along the bottom)."""
    d = data()
    c, ax = d["centre"], d["axes"]
    f = c if focal is None else focal
    a, e = np.radians(az), np.radians(elev)
    view = (
        np.cos(e) * (np.cos(a) * ax[:, 2] + np.sin(a) * d["right"])
        + np.sin(e) * d["up"]
    )
    wx, wy = d["extent_xy"]
    half_h = 0.5 * max(wy, wx / aspect)  # the view angle is vertical
    dist = 1.08 * half_h / np.tan(np.radians(15.0)) / zoom
    f = f - d["up"] * shift * 2 * dist * np.tan(np.radians(15.0))
    p.camera.focal_point = f
    p.camera.position = f + dist * view
    p.camera.up = d["up"]
    p.camera.view_angle = 30.0


def project(p, pts, h=P):
    """World points -> pixels (x right, y down) of the downsampled image."""
    import vtk

    co = vtk.vtkCoordinate()
    co.SetCoordinateSystemToWorld()
    out = []
    for q in pts:
        co.SetValue(*map(float, q))
        x, y = co.GetComputedDoubleDisplayValue(p.renderer)
        out.append([x / SS, h - y / SS])
    return np.array(out)


def shot(p, close=True, h=P):
    img = Image.fromarray(p.screenshot(return_img=True))
    if close:
        p.close()
    return img.resize((P, h), Image.LANCZOS)


def surfaces(p, style, wall_opacity=0.14):
    d = data()
    X = d["x0"]
    art = pv.PolyData(X, np.column_stack([np.full(len(d["art_tri"]), 3), d["art_tri"]]))
    out = pv.PolyData(X, np.column_stack([np.full(len(d["out_tri"]), 3), d["out_tri"]]))
    p.add_mesh(art, color=ARTERY, smooth_shading=True, specular=0.2)
    # ambient light: the wall's triangles may face inwards (back-lit)
    if style == "art":  # the PVS: its outer wall, translucent, and its mesh
        p.add_mesh(out, color=SLEEVE, opacity=0.30, ambient=0.45, diffuse=0.5)
        p.add_mesh(
            out,
            style="wireframe",
            color=SLEEVE,
            opacity=0.22,
            ambient=0.8,
            line_width=1,
        )
    else:
        p.add_mesh(out, color=SLEEVE, opacity=wall_opacity, ambient=0.45, diffuse=0.5)


def artery_frame(i):
    d = data()
    f = i / (N["artery"] - 1)
    p = plotter()
    surfaces(p, "art")
    camera(p, zoom=0.84, shift=0.07)  # static; room for the caption
    img = shot(p, close=False)
    # a 100 um scale bar (top right) and labels beside the parent vessel with
    # thin leader lines: the artery on the left, the PVS on the right
    c = d["centre"]
    pts = project(p, [c, c + 0.1 * d["right"]])
    bar_px = float(np.linalg.norm(pts[1] - pts[0]))
    av = np.unique(d["art_tri"])[::7]
    ov = np.unique(d["out_tri"])[::7]
    ap, op = project(p, d["x0"][av]), project(p, d["x0"][ov])
    p.close()
    lf = ImageFont.truetype(FONT, 34)  # the composer's label size
    y0a, ya = ap[:, 1].min(), np.ptp(ap[:, 1])
    band = (ap[:, 1] > y0a + 0.14 * ya) & (ap[:, 1] < y0a + 0.24 * ya)
    ta = ap[band][np.argmin(ap[band, 0])]  # the artery's left edge there
    ow = lf.getlength("artery")
    lab_a = [float(ta[0] - 150 - ow / 2), float(ta[1] - 10)]
    band = (op[:, 1] > y0a + 0.26 * ya) & (op[:, 1] < y0a + 0.36 * ya)
    to = op[band][np.argmax(op[band, 0])]  # the PVS's right edge there
    pw = lf.getlength("perivascular space")
    lab_o = [float(min(to[0] + 70 + pw / 2, P - 12 - pw / 2)), float(to[1] + 40)]
    dr = ImageDraw.Draw(img)
    a = float(np.clip((f - 0.1) / 0.15, 0, 1))
    x0, y0 = P - 70 - bar_px, 110  # top right: clear of the caption below
    dr.line([(x0, y0), (x0 + bar_px, y0)], fill=WHITE, width=4)  # horizontal: crisp
    # the labels and their leader lines drawn here, supersampled, 3 px,
    # straight from the label to its point, in the labels' light grey (as the
    # callouts of the door on 9 Dec), rather than the composer's labels with
    # 1-2 px lines drawn separately
    sz = 34  # the composer's label size
    callouts(
        img,
        [
            (
                "artery",
                (lab_a[0] + ow / 2 + 10, lab_a[1]),
                tuple(ta),
                (lab_a[0] - ow / 2, lab_a[1] - 0.6 * sz),
                WHITE,
                a,
            ),
            (
                "perivascular space",
                (lab_o[0] - pw / 2 - 10, lab_o[1]),
                tuple(to),
                (lab_o[0] - pw / 2, lab_o[1] - 0.6 * sz),
                WHITE,
                a,
            ),
        ],
        size=sz,
    )
    info = {
        "phase": "artery",
        "scalebar": {"xy": [x0 + bar_px / 2, y0 - 26], "label": "100 µm"},
    }
    return img, info


def callouts(img, items, size=34, width=3, ss=3):
    """Labels with leader lines drawn supersampled (ss x) and composited, so
    lines are smooth and straight (as the callouts of the door on 9 Dec).
    items: (text, line start, line end, text top-left, rgb,
    alpha), in pixels of img."""
    w, h = img.size
    layer = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = ImageFont.truetype(FONT, size * ss)
    for text, p0, p1, (tx, ty), c, alpha in items:
        col = (*c, round(255 * alpha))
        d.line(
            [(p0[0] * ss, p0[1] * ss), (p1[0] * ss, p1[1] * ss)],
            fill=col,
            width=width * ss,
        )
        d.text((tx * ss, ty * ss), text, font=f, fill=col)
    layer = layer.resize((w, h), Image.LANCZOS)
    img.paste(layer, (0, 0), layer)


def velocity(s):
    """Vertex velocities (mm/s) at fractional step s of the heartbeat (linear
    in time between the saved steps; the cycle is periodic) and t in ms."""
    d = data()
    n = len(d["t"])
    k0 = int(np.floor(s)) % n
    k1 = (k0 + 1) % n
    w = s - np.floor(s)
    return (1 - w) * d["u"][k0] + w * d["u"][k1], (s / n) * 100.0


def ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


def flow3d_frame(i, style="streamlines"):
    d = data()
    # two beats (the cycle is periodic): the first whole, the second zoomed
    u, t_ms = velocity(i * len(d["t"]) / BEAT)
    focal = d["centre"]
    p = plotter()
    surfaces(p, "flow", wall_opacity=0.12)
    idx = d["arrows"]
    if style == "dense":  # twice the arrows, thinner
        idx = d.get("dense")
        if idx is None:
            idx = d["dense"] = voxel_sample(0.024)
    sp = np.linalg.norm(u[idx], axis=1) * 1e3  # um/s
    if style == "streamlines":
        # streamlines of the instantaneous computed field from fixed seeds
        # (both ways, STREAM_LEN each), coloured by speed; small cones at the
        # seeds give the direction
        grid = pv.UnstructuredGrid(
            {pv.CellType.TETRA: d["tets"]}, d["x0"].astype(float)
        )
        grid["u"] = u
        grid["speed"] = np.linalg.norm(u, axis=1) * 1e3
        sl = grid.streamlines_from_source(
            pv.PolyData(d["x0"][idx]),
            vectors="u",
            integration_direction="both",
            max_time=STREAM_LEN,
            initial_step_length=0.2,
        )
        if sl.n_points:
            p.add_mesh(
                sl.tube(radius=0.0010),
                scalars="speed",
                cmap=FLOW,
                clim=[0, SPEED_MAX],
                show_scalar_bar=False,
                smooth_shading=True,
            )
        cones = pv.PolyData(d["x0"][idx])
        cones["v"] = u[idx] / np.maximum(np.linalg.norm(u[idx], axis=1), 1e-30)[:, None]
        cones["s"] = np.clip(sp / 60.0, 0.0, 1.0) * 0.008  # mm, vanish when still
        gl = cones.glyph(orient="v", scale="s", factor=1.0, geom=pv.Cone(resolution=12))
        p.add_mesh(gl, color="#eef7f2", smooth_shading=True)
    else:
        pts = pv.PolyData(d["x0"][idx])
        pts["v"] = u[idx] / np.maximum(np.linalg.norm(u[idx], axis=1), 1e-30)[:, None]
        pts["len"] = np.minimum(sp * ARROW_T, ARROW_MAX) * 1e-3  # mm
        pts["speed"] = sp
        thin = style == "dense"
        arrow = pv.Arrow(
            tip_length=0.40,
            tip_radius=0.15 if thin else 0.20,
            shaft_radius=0.05 if thin else 0.08,
        )
        gl = pts.glyph(orient="v", scale="len", factor=1.0, geom=arrow)
        p.add_mesh(
            gl,
            scalars="speed",
            cmap=FLOW,
            clim=[0, SPEED_MAX],
            show_scalar_bar=False,
            smooth_shading=True,
        )
    # the first beat in the full view (room below for bar and inset),
    # then the camera moves in to the bifurcation over the first 30 ms of the
    # second beat (before the artery swells) and stays there
    z = ease((i - ZOOM_IN[0]) / (ZOOM_IN[1] - ZOOM_IN[0]))
    camera(
        p,
        0.0,
        zoom=0.80 + (ZOOM - 0.80) * z,
        focal=(1 - z) * focal + z * d["bif"],
        shift=0.10 * (1 - z) + 0.04 * z,
    )
    img = shot(p)
    if z > 0:  # zoomed: darken behind the composer's stamp (top left)
        box = (20, 16, 590, 118)  # wide enough for "two mouse heartbeats" (517 px)
        dark = Image.new("RGB", (box[2] - box[0], box[3] - box[1]))
        img.paste(Image.blend(img.crop(box), dark, 0.65 * z), box[:2])
    inset(img, t_ms % 100.0)  # the second beat's phase, not past the curve's end
    # no clock (a mouse heartbeat is 0.1 s); the inset's dot shows the phase
    return img, {
        "phase": "flow3d",
        "stamp": "two mouse heartbeats",
    }  # "0.2 s": the card's slowdown line


def section_data(u):
    """Each section: its triangles in local 2D coordinates (um) and the
    velocity along the vessel (um/s), plus the 3D slice for the overview."""
    d = data()
    grid = d.get("grid")
    if grid is None:
        grid = pv.UnstructuredGrid(
            {pv.CellType.TETRA: d["tets"]}, d["x0"].astype(float)
        )
        d["grid"] = grid
    grid["u"] = u
    out = []
    for c, a in d["sections"]:
        sl = grid.slice(normal=a, origin=c).triangulate()
        r = np.linalg.norm(sl.points - c, axis=1)
        sl = sl.extract_points(r < 0.11, adjacent_cells=False).extract_surface()
        sl = sl.connectivity("closest", closest_point=c)  # this vessel's ring only
        sl = sl.extract_surface().triangulate()
        e1 = np.cross(a, d["axes"][:, 2])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        q = (sl.points - c) @ np.column_stack([e1, e2]) * 1e3  # um
        tri = sl.faces.reshape(-1, 4)[:, 1:]
        ua = sl["u"] @ a * 1e3  # um/s, + towards the outlets
        sl["ua"] = ua
        out.append((q, tri, ua, sl))
    return out


def sections_frame(i):
    d = data()
    u, _t_ms = velocity(i * len(d["t"]) / BEAT)  # one beat
    secs = section_data(u)
    # left: the geometry top to bottom with the sections in place,
    # coloured and numbered, below the stamp; right: the sections face-on
    LW, top = 380, 150
    lh = P - top
    p = pv.Plotter(off_screen=True, window_size=(LW * SS, lh * SS))
    p.set_background("black")
    surfaces(p, "flow", wall_opacity=0.10)
    for _, _, _, sl in secs:
        p.add_mesh(
            sl, scalars="ua", cmap=ALONG, clim=[-U_SEC, U_SEC], show_scalar_bar=False
        )
    camera(p, aspect=LW / lh)
    left = Image.fromarray(p.screenshot(return_img=True)).resize(
        (LW, lh), Image.LANCZOS
    )
    marks = project(p, [c for c, _ in d["sections"]], h=lh)
    p.close()
    img = Image.new("RGB", (P, P))
    img.paste(left, (0, top))
    dr = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 30)
    for k, (x, y) in enumerate(marks):
        # section 2 sits right above 3 (at the bifurcation): label it on the left
        dx = -48 if k == 1 else 26
        dr.text((x + dx, top + y - 18), SECTIONS[k], font=f, fill=WHITE)
    # right: the sections face-on, 2 x 3 (matplotlib, the same colour scale),
    # each with the velocity across the gap on a line through it
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    RW = P - LW
    fig = plt.figure(figsize=(RW / 100, P / 100), dpi=100 * SS, facecolor="black")
    R = 95.0  # um, half-width of each ring view
    cells = [
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (0, 2),
    ]  # (column, row); last slot: colour bar
    cw, rh = 1 / 2, 1 / 3
    for k, (q, tri, ua, _) in enumerate(secs):
        col, row = cells[k]
        x0, y0 = col * cw, 1 - (row + 1) * rh
        ax = fig.add_axes(
            [x0 + 0.03, y0 + 0.30 * rh, cw - 0.06, 0.66 * rh], facecolor="black"
        )
        tr = Triangulation(q[:, 0], q[:, 1], tri)
        ax.tripcolor(tr, ua, cmap=ALONG, vmin=-U_SEC, vmax=U_SEC, shading="gouraud")
        # the line across the gap: from the ring's centre along +x
        xs = np.linspace(0, R, 200)
        prof = LinearTriInterpolator(tr, ua)(xs, np.zeros_like(xs))
        ax.plot([0, R], [0, 0], color="#888888", lw=0.8, ls=":")
        ax.set_xlim(-R, R)
        ax.set_ylim(-R, R)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(-R, R, SECTIONS[k], color="#eeeeee", fontsize=20, va="top")
        if k == 0:  # a 50 um bar
            ax.plot([-R + 5, -R + 55], [-R + 4, -R + 4], color="#dddddd", lw=2.5)
            ax.text(
                -R + 30, -R + 10, "50 µm", color="#cccccc", fontsize=12, ha="center"
            )
        # the profile under the ring: velocity along the vessel across the gap
        pa = fig.add_axes(
            [x0 + 0.08, y0 + 0.05 * rh, cw - 0.16, 0.20 * rh], facecolor="black"
        )
        ok = ~np.ma.getmaskarray(prof)
        if ok.any():
            gx = xs[ok] - xs[ok][0]  # um from the artery wall
            pa.plot(gx, np.asarray(prof)[ok], color="#dddddd", lw=1.6)
            pa.set_xlim(0, max(gx[-1], 1.0))
        pa.axhline(0, color="#555555", lw=0.8)
        pa.set_ylim(-U_SEC, U_SEC)
        pa.axis("off")
    fig.canvas.draw()
    right = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
    plt.close(fig)
    img.paste(right.resize((RW, P), Image.LANCZOS), (LW, 0))
    # no clock; the stamp names the span
    return img, {"phase": "sections", "stamp": "one heartbeat"}  # fits the left column


def inset(img, t_ms):
    """The artery wall's mean computed displacement over the heartbeat, with
    the current time marked (bottom right of the panel)."""
    d = data()
    wall = d["wall_um"]
    tt = np.arange(len(wall)) * 100.0 / len(wall)
    w, h, x0, y0 = 300, 110, P - 360, P - 200
    box = (x0 - 24, y0 - 52, P - 16, y0 + h + 46)  # darkened behind the inset
    img.paste(
        Image.blend(
            img.crop(box), Image.new("RGB", (box[2] - box[0], box[3] - box[1])), 0.65
        ),
        box[:2],
    )
    lo, hi = wall.min(), wall.max()
    xs = x0 + tt / 100.0 * w
    ys = y0 + h - (wall - lo) / (hi - lo) * h
    k = int(np.clip(round(t_ms / 100.0 * len(wall)), 0, len(wall) - 1))
    # the curve and its dot supersampled (no aliased thin lines)
    ss = 3
    layer = Image.new("RGBA", (P * ss, P * ss), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.line(
        list(zip(xs * ss, ys * ss)),
        fill=(220, 120, 110, 255),
        width=3 * ss,
        joint="curve",
    )
    r = 8 * ss
    ld.ellipse(
        [xs[k] * ss - r, ys[k] * ss - r, xs[k] * ss + r, ys[k] * ss + r],
        fill=(240, 150, 140, 255),
    )
    layer = layer.resize((P, P), Image.LANCZOS)
    img.paste(layer, (0, 0), layer)
    dr = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 26)
    dr.text((x0, y0 - 40), "artery wall, as computed", font=f, fill=LIGHT)
    f2 = ImageFont.truetype(FONT, 22)
    amp = max(abs(lo), abs(hi))
    dr.text((x0, y0 + h + 10), f"±{amp:.2f} µm (wall motion)", font=f2, fill=LIGHT)


def net_curves():
    out = {}
    for case, path in POS.items():
        t, x = np.loadtxt(path).T
        out[case] = (t, -x * 1e3)  # um, + along the artery towards the outlets
    return out


def net_frame(i):
    cur = net_curves()
    f = i / (N["net"] - 1)
    # two steps: the pulsation-only curve drawn over [0, 0.36] and
    # held; the gradient curve added over [0.46, 0.90] (the cards split at 0.44)
    a = float(np.clip(f / 0.36, 0, 1))
    b = float(np.clip((f - 0.46) / 0.44, 0, 1))
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(P / 100, P / 100), dpi=100 * SS, facecolor="black")
    ax = fig.add_axes([0.15, 0.13, 0.66, 0.66], facecolor="black")
    ax.set_xlim(0, 0.5)
    ax.set_ylim(-3, 17)
    ax.axhline(0, color="#555555", lw=1.5, ls="--")
    rows = (
        (a, "gradp0", C_SLOSH, "pulsation only"),
        (b, "gradp0.1995", C_DRIFT, "pulsation + 1.5 mmHg per metre"),
    )
    for k, (frac, case, col, name) in enumerate(rows):
        if frac <= 0:
            continue
        t, y = cur[case]
        sel = t <= frac * t[-1]
        if not sel.any():  # the curve's first sample not reached yet
            continue
        ax.plot(t[sel], y[sel], color=col, lw=4, solid_capstyle="round")
        ax.plot(t[sel][-1], y[sel][-1], "o", color=col, ms=11)
        fig.text(0.15, 0.93 - 0.055 * k, name, color=col, fontsize=24, va="center")
        if frac >= 1:
            val = f"{y[-1]:.1f} µm".replace("-", "−")
            ax.text(
                0.512, y[-1], val, color=col, fontsize=24, va="center", clip_on=False
            )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#777777")
    ax.tick_params(colors="#bbbbbb", labelsize=20)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_yticks([0, 5, 10, 15])
    ax.set_xlabel("time (s): five heartbeats", color="#bbbbbb", fontsize=22)
    ax.set_ylabel(
        "net displacement along the artery (µm)", color="#bbbbbb", fontsize=22
    )
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
    plt.close(fig)
    return img.resize((P, P), Image.LANCZOS), {"phase": "net"}


def particles_data():
    d = data()
    if "part" not in d:
        z = np.load(EX / "particles.npz")
        d["part"] = {k: z[k] for k in z.files}
    return d["part"]


def particles_frame(i):
    """2 x 2: rows the two runs, columns the two boluses (gold: parent vessel,
    lavender: bifurcation), each zoomed on its bolus; the seeds as faint grey
    dots, the particles where the computed flow has carried them."""
    d = data()
    z = particles_data()
    t = z["t"]
    s = i * (len(t) - 1) / (PART - 1)  # fractional saved step, 0..499
    k0 = min(int(np.floor(s)), len(t) - 2)
    w = s - k0
    W, top, bot = P // 2, 60, 70
    H = (P - top - bot) // 2
    img = Image.new("RGB", (P, P))
    dr = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 28)
    for col, name in enumerate(("in the parent vessel", "at the bifurcation")):
        tw = f.getlength(name)
        dr.text((col * W + (W - tw) / 2, 14), name, font=f, fill=C_BOLUS[col])
    rows = (("gradp0", "pulsation only"), ("gradp0.1995", "+ 1.5 mmHg per metre"))
    for row, (case, label) in enumerate(rows):
        pos = (1 - w) * z[f"pos_{case}"][k0] + w * z[f"pos_{case}"][k0 + 1]
        for col in range(2):
            sel = z["bolus"] == col
            seeds = z[f"pos_{case}"][0][sel]
            focal = seeds.mean(0)
            p = pv.Plotter(off_screen=True, window_size=(W * SS, H * SS))
            p.set_background("black")
            surfaces(p, "flow", wall_opacity=0.10)
            p.add_mesh(
                pv.PolyData(seeds.astype(float)),
                color="#6a6a6a",
                point_size=4 * SS,
                render_points_as_spheres=True,
            )
            p.add_mesh(
                pv.PolyData(pos[sel].astype(float)),
                color=C_BOLUS[col],
                point_size=7 * SS,
                render_points_as_spheres=True,
            )
            ax = d["axes"]
            dist = 0.15 / (2 * np.tan(np.radians(15.0)))  # ~0.15 mm high view
            p.camera.focal_point = focal
            p.camera.position = focal + dist * ax[:, 2]
            p.camera.up = d["up"]  # top to bottom, as every 3D card
            p.camera.view_angle = 30.0
            sub = Image.fromarray(p.screenshot(return_img=True)).resize(
                (W, H), Image.LANCZOS
            )
            p.close()
            img.paste(sub, (col * W, top + row * H))
        dr.text((16, top + row * H + 10), label, font=f, fill=WHITE)
    dr.line([(W, top), (W, top + 2 * H)], fill=(60, 60, 60), width=2)
    dr.line([(0, top + H), (P, top + H)], fill=(60, 60, 60), width=2)
    f2 = ImageFont.truetype(FONT, 26)
    # carousel only: the start or the end of the five beats
    secs = round((t[k0] + w * 1e-3) * 10) / 10  # the last saved step is 0.499 s
    txt = f"{secs:.1f} of 0.5 s (five heartbeats)   grey: where they started"
    dr.text(((P - f2.getlength(txt)) / 2, P - bot + 20), txt, font=f2, fill=LIGHT)
    return img, {"phase": "particles"}


def particles1_frame(i):
    """One row: the bolus at the bifurcation, pulsation only (left) and with
    the gradient (right), the same seeds; every saved step in particles.npz
    (the five computed beats, then the fifth repeated) over PART1_MOVE frames,
    then held; the seeds grey, faint trails of the last TRAIL steps of each
    particle's path (TRAIL = 0: none)."""
    d = data()
    z = particles_data()
    t = z["t"]
    m = min(i, PART1_MOVE - 1)
    s = m * (len(t) - 1) / (PART1_MOVE - 1)
    k0 = min(int(np.floor(s)), len(t) - 2)
    w = s - k0
    sel = z["bolus"] == 1
    top, bot = 64, 72
    W, H = P // 2, P - top - bot
    img = Image.new("RGB", (P, P))
    dr = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 30)
    rows = (("gradp0", "pulsation only"), ("gradp0.1995", "+ 1.5 mmHg per metre"))
    for col, (case, label) in enumerate(rows):
        path = z[f"pos_{case}"][:, sel].astype(float)  # T, N, 3
        pos = (1 - w) * path[k0] + w * path[k0 + 1]
        seeds = path[0]
        p = pv.Plotter(off_screen=True, window_size=(W * SS, H * SS))
        p.set_background("black")
        surfaces(p, "flow", wall_opacity=0.10)
        p.add_mesh(  # where they started: small grey dots
            pv.PolyData(seeds),
            color="#8a8a8a",
            point_size=5 * SS,
            render_points_as_spheres=True,
        )
        a = max(0, k0 - TRAIL)  # TRAIL = 0: no trails
        if k0 > a:  # trails: the computed positions since a, and the current one
            tr = np.concatenate([path[a : k0 + 1], pos[None]], axis=0)  # L, N, 3
            L, n = tr.shape[0], tr.shape[1]
            pts = tr.transpose(1, 0, 2).reshape(-1, 3)
            cells = np.hstack([np.r_[L, np.arange(L) + j * L] for j in range(n)])
            p.add_mesh(
                pv.PolyData(pts, lines=cells),
                color=C_BOLUS[1],
                opacity=0.5,
                line_width=2 * SS,
            )
        p.add_mesh(  # the moving particles: gold
            pv.PolyData(pos),
            color=C_BOLUS[0],
            point_size=12 * SS,
            render_points_as_spheres=True,
        )
        ax = d["axes"]
        view_h = PART1_VIEW * H / W  # mm
        dist = 0.5 * view_h / np.tan(np.radians(15.0))
        focal = seeds.mean(0)
        p.camera.focal_point = focal
        p.camera.position = focal + dist * ax[:, 2]
        p.camera.up = d["up"]  # top to bottom, as every 3D card
        p.camera.view_angle = 30.0
        sub = Image.fromarray(p.screenshot(return_img=True)).resize(
            (W, H), Image.LANCZOS
        )
        p.close()
        img.paste(sub, (col * W, top))
        tw = f.getlength(label)
        dr.text((col * W + (W - tw) / 2, 16), label, font=f, fill=WHITE)
    dr.line([(W, top), (W, top + H)], fill=(60, 60, 60), width=2)  # vertical: crisp
    # 45 beats in real time, the last computed one repeated, said on screen:
    # two lines in the bottom band
    f3 = ImageFont.truetype(FONT, 24)
    for row, txt in enumerate(
        (
            "45 mouse heartbeats in real time; beats 6–45 repeat the last computed one",
            "grey: where they started",
        )
    ):
        dr.text(
            ((P - f3.getlength(txt)) / 2, P - bot + 6 + 32 * row),
            txt,
            font=f3,
            fill=LIGHT,
        )
    return img, {"phase": "particles1"}


MAKE = {
    "artery": artery_frame,
    "flow3d": flow3d_frame,
    # "sections": sections_frame,  # unused: in the door on 10 Dec
    # "particles": particles_frame,  # unused: particles1 instead
    "particles1": particles1_frame,
    "net": net_frame,
}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(out, workers=3, only=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data()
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
    meta.write_text(json.dumps({"fps": FPS, "frames": info}))
    print("wrote", k, "frames to", out)


def stats():
    """Numbers behind the colour scales and the cards' text."""
    d = data()
    sp = np.linalg.norm(d["u"], axis=2) * 1e3
    print(
        "speed um/s: 95th {:.0f}, 99th {:.0f}, max {:.0f}".format(
            *tuple(np.percentile(sp, [95, 99, 100]))
        )
    )
    for n in (27, 48, 75):
        secs = section_data(d["u"][n])
        maxes = [round(float(abs(s[2]).max())) for s in secs]
        means = [round(float(s[2].mean())) for s in secs]
        print(f"t {n} ms: section max |u_along| {maxes} um/s, means {means}")
    print(
        "bifurcation", d["bif"], "sections", [np.round(c, 3) for c, _ in d["sections"]]
    )


if __name__ == "__main__":
    pv.OFF_SCREEN = True
    if sys.argv[1] == "preview":
        phase = sys.argv[2]
        i = round(float(sys.argv[3]) * (N[phase] - 1))
        if phase == "flow3d" and len(sys.argv) > 5 and sys.argv[5]:
            img, info = flow3d_frame(i, sys.argv[5])
        else:
            img, info = MAKE[phase](i)
        img.save(sys.argv[4])
        print(sys.argv[4], info.get("stamp", ""))
    elif sys.argv[1] == "stats":
        stats()
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

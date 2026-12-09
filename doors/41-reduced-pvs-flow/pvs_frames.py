"""Daversin-Catty et al., Front Phys 2022: the door's frames. The image-based
bifurcating perivascular space of model C12 (Aneurisk C0075, the same artery
as in the door on 7 Dec), the full 3D Stokes-ALE model and the reduced 1D
model on its centreline, from the re-run (results/results_C12/: 3D and 1D, two
cycles of 0.1 s at 10 Hz, dt = 5 ms; results/results_C12_1D4/: the reduced
model alone for 4 cycles, door_1d.py).

Every 3D card is seen top to bottom (the parent vessel up, the daughters
down) with a static camera, the mesh look of the door on 7 Dec, streamlines in
viridis on 0-150 um/s with cones for the direction, SLOW = 40x slower. The
model cards show the second (periodic) heartbeat of the two computed
(t = 0.1-0.2 s); the sections and network cards show two heartbeats.

Phases (panel frames, 1080 x 1080):
  sections five cross-sections of the PVS (parent, near and at the
           bifurcation, each daughter), marked on the vertical geometry (left)
           and face-on (right), coloured by the 3D model's velocity along the
           vessel (+ towards the outlets; viridis-style diverging, dark at
           zero)
  flow     the full 3D model over the heartbeat: streamlines of the
           instantaneous computed field from fixed seeds, coloured by speed
           (viridis), cones at the seeds for the direction; the artery and the
           PVS labelled, a 100 um scale bar
  line     the reduced model over the heartbeat: the 3D space fades to its
           centreline while its computed cross-section flux colours it (tube
           colour: |flux|, viridis); the artery wall's prescribed motion in an
           inset
  profile  (carousel) one cross-section of the parent vessel at the peak
           inflow of the second heartbeat: the 3D model's velocity along the
           vessel across the gap, against the profile the reduced model
           assumes in every cross-section (the paper's eq. (5): parabolic in
           r with a logarithmic correction for the annulus), scaled to the
           same flux
  cost     the cost of one time step, full vs reduced (the run's timings)

Lengths in mm (the meshes divided by coord_factor = 1.2 / 0.044, as the code
does); speeds in um/s; fluxes in nL/s (the code: mm^3/s = uL/s). The
geometry is drawn at its reference position: the walls move at most 0.35 um,
shown in the inset (no magnification).

Usage: python pvs_frames.py frames <out dir> [workers] [only phase]
       python pvs_frames.py preview <phase> <frac> <out.png>
"""

import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import itertools

import h5py
import meshio
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REL = (
    HERE.parents[1]
    / "external/geometrically-reduced-pvs-flow-zenodo"
    / "cdaversin-geometrically-reduced-PVS-flow-8e1049f"
)
CASE = REL / "src/C0075/C0075_clip2_mesh1_0.95_ratio"
RES = HERE / "results/results_C12"
RES1D = HERE / "results/results_C12_1D4"  # door_1d.py: the reduced model, 4 cycles
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
COORD = 1.2 / 44e-3  # the script's coord_factor (mesh units per mm)
INLET, OUTLETS = 22, (21, 23)  # script_C12.py's markers (this mesh)
FPS = 30
SLOW = 40  # playback slow-down on every model card
BEAT = round(0.1 * SLOW * FPS)  # frames per 0.1 s heartbeat (150)
FADE = 24  # line: frames for the 3D space to fade to its centreline
T0 = 0.1  # s: the heartbeat shown, t = T0 .. T0 + 0.1 (the second, periodic)
BEATS_1D = 2  # heartbeats on the network card
BEATS_SEC = 2  # heartbeats on the sections card (the same beat twice)
N = {
    "flow": BEAT,
    "sections": BEATS_SEC * BEAT,
    "line": BEATS_1D * BEAT,
    "profile": 2,
    "cost": 69,
}
P = 1080
SS = 2  # supersampling: render at 2x, downsample
ARTERY = "#b04a44"  # as in the door on 7 Dec
SLEEVE = "#4fc0e6"  # CSF blue, as in the doors on 7, 16 and 23 Dec
WHITE = (235, 235, 235)
LIGHT = (175, 175, 175)
FLOW = matplotlib.colormaps["viridis"]  # as in the door on 7 Dec
# signed speed along the artery: a viridis-style diverging map, dark at zero,
# viridis teal -> yellow towards the outlets, violet -> lilac back towards the
# inlet
ALONG = matplotlib.colors.LinearSegmentedColormap.from_list(
    "viridis_div",
    [
        (0.0, "#f0e4ff"),
        (0.15, "#c3a2f0"),
        (0.30, "#9573d1"),
        (0.42, "#4c3478"),
        (0.5, "#151515"),
        (0.58, "#1b4f4f"),
        (0.70, "#21918c"),
        (0.85, "#5ec962"),
        (1.0, "#fde725"),
    ],
)
U_CLIM = (
    0.0,
    150.0,
)  # um/s, the 3D speed (as in the door on 7 Dec; the run: p95 95, p99 166)
Q_CLIM = (0.0, 1.6)  # nL/s, |cross-section flux| (peak at the inlet ~1.56)
U_SEC = 250.0  # um/s, the sections' colour scale (+-; set from the run below)
SECTIONS = ("1", "2", "3", "4", "5")
ARROW_VOX = 0.032  # mm: one streamline seed per voxel (as in the door on 7 Dec)
STREAM_LEN = (
    0.05  # mm: streamline length each way from its seed (as in the door on 7 Dec)
)

_d = {}
# the streamline length: pyvista 0.43 calls it max_time, later versions
# max_length (the door's env runs either, depending on how it is started)
_SL = (
    "max_length"
    if "max_length"
    in __import__("inspect").signature(pv.DataSet.streamlines_from_source).parameters
    else "max_time"
)


def geometry():
    """The 3D mesh (mm), its walls (outer 40, artery 30), the ends and the
    bifurcation, and the top-to-bottom view frame (as in the door on 7 Dec)."""
    if "x0" in _d:
        return _d
    m = meshio.read(str(CASE) + "_PVS.xdmf")
    mf = meshio.read(str(CASE) + "_PVS_mf.xdmf")
    x0 = m.points / COORD
    tets = m.cells_dict["tetra"]
    tri = mf.cells_dict["triangle"]
    tag = np.concatenate(mf.cell_data["f"]).ravel().astype(np.int64)
    art_tri, out_tri = tri[tag == 30], tri[tag == 40]
    ends = {k: x0[tri[tag == k]].mean(axis=(0, 1)) for k in (INLET,) + OUTLETS}
    # the bifurcation: the artery-wall point whose neighbourhood (60 um) is
    # least tube-like (as in the door on 7 Dec), away from the open ends
    av = x0[np.unique(art_tri)]
    away = np.min([np.linalg.norm(av - e, axis=1) for e in ends.values()], axis=0)
    best, bif = -1.0, None
    for q in av[away > 0.12][::3]:
        nb = av[np.linalg.norm(av - q, axis=1) < 0.06]
        lam = np.linalg.eigvalsh(np.cov((nb - nb.mean(0)).T))
        if lam[1] / lam[2] > best:
            best, bif = lam[1] / lam[2], nb.mean(0)
    # view along the smallest principal axis; up: bifurcation -> inlet
    m0 = x0.mean(0)
    _w, v = np.linalg.eigh(np.cov((x0 - m0).T))
    view = v[:, 0]
    up = ends[INLET] - bif
    up -= np.dot(up, view) * view
    up /= np.linalg.norm(up)
    right = np.cross(up, view)
    fr = np.column_stack([right, up, view])
    q = (x0 - m0) @ fr
    lo, hi = q.min(0), q.max(0)
    centre = m0 + fr @ np.array(
        [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, q[:, 2].mean()]
    )
    wall = np.zeros(len(x0), bool)
    wall[tri[tag >= 0].ravel()] = True
    _d.update(
        x0=x0,
        tets=tets,
        art_tri=art_tri,
        out_tri=out_tri,
        ends=ends,
        bif=bif,
        view=view,
        up=up,
        right=right,
        centre=centre,
        extent_xy=(float(hi[0] - lo[0]), float(hi[1] - lo[1])),
        inner=np.where(~wall)[0],
    )
    _d["seeds"] = voxel_sample(ARROW_VOX)
    return _d


def voxel_sample(vox):
    """One interior vertex per voxel of size vox (mm), nearest its centre."""
    x0, inner = _d["x0"], _d["inner"]
    key = np.floor(x0[inner] / vox).astype(np.int64)
    dist = np.linalg.norm(x0[inner] - (key + 0.5) * vox, axis=1)
    order = np.lexsort((dist, key[:, 2], key[:, 1], key[:, 0]))
    k = key[order]
    first = np.ones(len(k), bool)
    first[1:] = np.any(k[1:] != k[:-1], axis=1)
    return inner[order[first]]


def wall_normals(x0, tets, tris):
    """Per-vertex normals of the artery wall pointing into the artery (away
    from the PVS tetrahedron each wall triangle belongs to), as in the door on
    7 Dec."""
    faces = np.sort(tets[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]], axis=2)
    lookup = {
        tuple(f): o for f, o in zip(map(tuple, faces.reshape(-1, 3)), tets.ravel())
    }
    n = np.zeros_like(x0)
    for t in tris:
        a, b, c = x0[t]
        nn = np.cross(b - a, c - a)
        o = x0[lookup[tuple(sorted(t))]]
        if np.dot(nn, o - a) > 0:
            nn = -nn
        n[t] += nn
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]


def threed():
    """The full model's saved steps: velocity (mm/s) per step, the times (s),
    and the artery wall's mean normal displacement (um, + = widening) from
    the computed ALE displacement d (d's steps start at t = 0.005)."""
    if "u" in _d:
        return _d
    g = geometry()
    xdmf = (RES / "3D/XDMF/u.xdmf").read_text()
    t = np.array([float(x) for x in re.findall(r'<Time Value="([^"]+)"', xdmf)])
    with h5py.File(RES / "3D/XDMF/u.h5") as h, h5py.File(RES / "3D/XDMF/d.h5") as hd:
        u = np.array([h[f"VisualisationVector/{k}"][:] for k in range(len(t))])
        nd = len(hd["VisualisationVector"])
        d = np.array([hd[f"VisualisationVector/{k}"][:] for k in range(nd)])
    d = np.concatenate([np.zeros((len(t) - nd,) + d.shape[1:]), d])
    aw = np.unique(g["art_tri"])
    nrm = wall_normals(g["x0"], g["tets"], g["art_tri"])
    wall = -(d[:, aw] * nrm[aw][None]).sum(2).mean(1) * 1e3  # um
    # the forcing is periodic (10 Hz): the end of the second heartbeat
    # (t = 0.2, not saved) is the start of the second (t = 0.1)
    k1 = int(np.argmin(np.abs(t - 0.1)))
    t = np.append(t, 0.2)
    u = np.concatenate([u, u[k1 : k1 + 1]])
    wall = np.append(wall, wall[k1])
    _d.update(t3=t, u3=u, wall3=wall)
    return _d


def oned():
    """The reduced model: the centreline per branch (mm), its computed
    cross-section flux per saved step (nL/s), and the times (s)."""
    if "branches" in _d:
        return _d
    br = []
    for b in range(3):
        with h5py.File(RES1D / f"1D/XDMF/q1D{b}.h5") as h:
            pts = h["Mesh/0/mesh/geometry"][:]
            seg = h["Mesh/0/mesh/topology"][:]
            n = len(list(h["VisualisationVector"]))
            q = np.array([h[f"VisualisationVector/{k}"][:].ravel() for k in range(n)])
        br.append((pts, seg, 1e3 * q))  # uL/s -> nL/s
    xdmf = (RES1D / "1D/XDMF/q1D0.xdmf").read_text()
    t = np.array([float(x) for x in re.findall(r'<Time Value="([^"]+)"', xdmf)])
    # periodic (the forcing is): the end of the last cycle is its start
    k = int(np.argmin(np.abs(t - (t[-1] + 0.005 - 0.1))))
    br = [(p_, s_, np.concatenate([q, q[k : k + 1]])) for p_, s_, q in br]
    t = np.append(t, t[-1] + 0.005)
    _d.update(branches=br, t1=t)
    return _d


def plotter():
    p = pv.Plotter(off_screen=True, window_size=(P * SS, P * SS), border=False)
    p.set_background("black")
    return p


def camera(p, zoom=1.0, shift=0.0, aspect=1.0, hshift=0.0):
    """Top to bottom (as in the door on 7 Dec): the parent vessel up, the daughters down;
    shift moves the geometry up by this fraction of the view height; aspect
    = window width / height (the view fits the geometry's extent); hshift
    moves it right by this fraction of the view height."""
    g = geometry()
    wx, wy = g["extent_xy"]
    half_h = 0.5 * max(wy, wx / aspect)
    dist = 1.08 * half_h / np.tan(np.radians(15.0)) / zoom
    span = 2 * dist * np.tan(np.radians(15.0))
    f = g["centre"] - g["up"] * shift * span - g["right"] * hshift * span
    p.camera.focal_point = f
    p.camera.position = f + dist * g["view"]
    p.camera.up = g["up"]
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


def shot(p, close=True):
    img = Image.fromarray(p.screenshot(return_img=True))
    if close:
        p.close()
    return img.resize((P, P), Image.LANCZOS)


def surfaces(p, style, opacity=1.0):
    """The look of the door on 7 Dec: the artery red; the PVS's outer wall translucent, with
    its mesh on the geometry card."""
    g = geometry()
    X = g["x0"]
    art = pv.PolyData(X, np.column_stack([np.full(len(g["art_tri"]), 3), g["art_tri"]]))
    out = pv.PolyData(X, np.column_stack([np.full(len(g["out_tri"]), 3), g["out_tri"]]))
    if opacity <= 0:
        return
    p.add_mesh(art, color=ARTERY, smooth_shading=True, specular=0.2, opacity=opacity)
    if style == "geo":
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
        p.add_mesh(out, color=SLEEVE, opacity=0.12 * opacity, ambient=0.45, diffuse=0.5)


def smooth_lines(img, lines, width=3, ss=3):
    """Straight lines drawn supersampled (ss x) and composited (as callouts()
    in doors/60-smart-spine/smart_frames.py: no thin or aliased leader lines). lines: (start, end,
    rgb, alpha), in pixels of img."""
    w, h = img.size
    layer = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for a, b, c, alpha in lines:
        d.line(
            [(a[0] * ss, a[1] * ss), (b[0] * ss, b[1] * ss)],
            fill=(*c, round(255 * alpha)),
            width=width * ss,
        )
    layer = layer.resize((w, h), Image.LANCZOS)
    img.paste(layer, (0, 0), layer)


def labels_bar(p, img, a):
    """Card 1's labels beside the parent vessel (the artery on the left, the
    PVS on the right) with leader lines, and a 100 um scale bar (top right);
    lines drawn supersampled, 3 px. Returns the composer's label and
    scale-bar info. a: the labels' opacity."""
    g = geometry()
    c = g["centre"]
    pts = project(p, [c, c + 0.1 * g["right"]])
    bar_px = float(np.linalg.norm(pts[1] - pts[0]))
    av = np.unique(g["art_tri"])
    ov = np.unique(g["out_tri"])
    ap, op = project(p, g["x0"][av]), project(p, g["x0"][ov])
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
    x0, y0 = P - 70 - bar_px, 110
    lines = [((x0, y0), (x0 + bar_px, y0), WHITE, 1.0)]
    if a > 0:
        grey = (170, 170, 170)
        lines += [
            ((lab_a[0] + ow / 2 + 10, lab_a[1] + 4), tuple(ta), grey, a),
            ((lab_o[0] - pw / 2 - 10, lab_o[1] + 4), tuple(to), grey, a),
        ]
    smooth_lines(img, lines)
    return {
        "labels": [
            {"text": "artery", "xy": lab_a, "alpha": a},
            {"text": "perivascular space", "xy": lab_o, "alpha": a},
        ],
        "scalebar": {"xy": [x0 + bar_px / 2, y0 - 26], "label": "100 µm"},
    }


def at_time(t, times, values):
    """values (per saved step) at time t, linear between the saved steps."""
    k = int(np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 2))
    w = float(np.clip((t - times[k]) / (times[k + 1] - times[k]), 0, 1))
    return (1 - w) * values[k] + w * values[k + 1]


def inset(img, t):
    """The artery wall's mean prescribed displacement over the heartbeat shown,
    the current time marked (bottom right of the panel), as in the door on
    7 Dec."""
    d = threed()
    sel = (d["t3"] >= T0 - 1e-9) & (d["t3"] <= T0 + 0.1 + 1e-9)
    tt, wall = d["t3"][sel] - T0, d["wall3"][sel]
    t = t - T0
    if t > 0.1:  # later heartbeats: the same (periodic) wall motion
        t -= 0.1 * np.floor(t / 0.1 - 1e-9)
    w, h, x0, y0 = 300, 110, P - 360, P - 200
    box = (x0 - 24, y0 - 52, P - 16, y0 + h + 46)
    img.paste(
        Image.blend(
            img.crop(box), Image.new("RGB", (box[2] - box[0], box[3] - box[1])), 0.65
        ),
        box[:2],
    )
    dr = ImageDraw.Draw(img)
    lo, hi = wall.min(), wall.max()
    xs = x0 + tt / 0.1 * w
    ys = y0 + h - (wall - lo) / (hi - lo) * h
    dr.line(list(zip(xs, ys)), fill=(220, 120, 110), width=3)
    xk = x0 + t / 0.1 * w
    yk = y0 + h - (at_time(t, tt, wall) - lo) / (hi - lo) * h
    dr.ellipse([xk - 8, yk - 8, xk + 8, yk + 8], fill=(240, 150, 140))
    f = ImageFont.truetype(FONT, 26)
    # the wall motion is prescribed (the model's travelling cardiac wave)
    dr.text((x0, y0 - 40), "artery wall, as prescribed", font=f, fill=LIGHT)
    f2 = ImageFont.truetype(FONT, 22)
    amp = max(abs(lo), abs(hi))
    dr.text((x0, y0 + h + 10), f"±{amp:.2f} µm (wall motion)", font=f2, fill=LIGHT)


def section_frames():
    """Five cross-sections (as in the door on 7 Dec): (centre, unit axis towards the outlets),
    on the artery's local centreline (the centroid of the artery-wall
    vertices within 45 um of a point on the line inlet -> bifurcation ->
    outlet), axes from the principal direction of those vertices; the one at
    the bifurcation goes through it, perpendicular to the parent vessel."""
    g = geometry()
    if "sections" in g:
        return g["sections"]
    x0 = g["x0"]
    av = x0[np.unique(g["art_tri"])]
    e, b = g["ends"], g["bif"]
    o1, o2 = OUTLETS
    # the daughters' order on screen: left first (section 4 left, 5 right)
    if np.dot(e[o1] - b, g["right"]) > np.dot(e[o2] - b, g["right"]):
        o1, o2 = o2, o1
    targets = [
        (e[INLET] + 0.18 * (b - e[INLET]), b - e[INLET]),
        (e[INLET] + 0.86 * (b - e[INLET]), b - e[INLET]),
        (b + 0.5 * (e[o1] - b), e[o1] - b),
        (b + 0.5 * (e[o2] - b), e[o2] - b),
    ]
    secs = []
    for pt, along in targets:
        q = av[np.argmin(np.linalg.norm(av - pt, axis=1))]
        near = av[np.linalg.norm(av - q, axis=1) < 0.045]
        c = near.mean(0)
        a = np.linalg.eigh(np.cov((near - c).T))[1][:, -1]
        secs.append((c, a if np.dot(a, along) > 0 else -a))
    secs.insert(2, (b, secs[1][1]))  # at the bifurcation, the parent's axis
    g["sections"] = secs
    return secs


def section_data(u):
    """Each section: its triangles in local 2D coordinates (um) and the
    velocity along the vessel (um/s), plus the 3D slice for the overview."""
    g = geometry()
    grid = g.get("grid")
    if grid is None:
        grid = g["grid"] = pv.UnstructuredGrid(
            {pv.CellType.TETRA: g["tets"]}, g["x0"].astype(float)
        )
    grid["u"] = u
    out = []
    for c, a in section_frames():
        sl = grid.slice(normal=a, origin=c).triangulate()
        r = np.linalg.norm(sl.points - c, axis=1)
        sl = sl.extract_points(r < 0.11, adjacent_cells=False).extract_surface()
        sl = sl.connectivity("closest", closest_point=c)  # this vessel's ring
        sl = sl.extract_surface().triangulate()
        e1 = np.cross(a, g["view"])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(a, e1)
        q = (sl.points - c) @ np.column_stack([e1, e2]) * 1e3  # um
        tri = sl.faces.reshape(-1, 4)[:, 1:]
        ua = sl["u"] @ a * 1e3  # um/s, + towards the outlets
        sl["ua"] = ua
        out.append((q, tri, ua, sl))
    return out


def sections_frame(i):
    """Left: the geometry top to bottom with the sections in place, coloured
    and numbered; right: the sections face-on with the velocity across the
    gap (the layout of the door on 7 Dec)."""
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    d = threed()
    t = T0 + (0.1 * i / BEAT) % 0.1  # the same computed beat, BEATS_SEC times
    secs = section_data(at_time(t, d["t3"], d["u3"]))
    LW, top = 380, 150
    lh = P - top
    p = pv.Plotter(off_screen=True, window_size=(LW * SS, lh * SS), border=False)
    p.set_background("black")
    surfaces(p, "flow", opacity=1.0)
    for _, _, _, sl in secs:
        p.add_mesh(
            sl, scalars="ua", cmap=ALONG, clim=[-U_SEC, U_SEC], show_scalar_bar=False
        )
    camera(p, aspect=LW / lh)
    left = Image.fromarray(p.screenshot(return_img=True)).resize(
        (LW, lh), Image.LANCZOS
    )
    marks = project(p, [c for c, _ in section_frames()], h=lh)
    p.close()
    img = Image.new("RGB", (P, P))
    img.paste(left, (0, top))
    dr = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 30)
    for k, (x, y) in enumerate(marks):
        dx = -48 if k == 1 else 26  # 2 sits right above 3: label it on the left
        dr.text((x + dx, top + y - 18), SECTIONS[k], font=f, fill=WHITE)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    RW = P - LW
    fig = plt.figure(figsize=(RW / 100, P / 100), dpi=100 * SS, facecolor="black")
    R = 95.0  # um, half-width of each ring view
    cells = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)]  # (column, row); last: bar
    cw, rh = 1 / 2, 1 / 3
    for k, (q, tri, ua, _) in enumerate(secs):
        col, row = cells[k]
        x0, y0 = col * cw, 1 - (row + 1) * rh
        # the rings alone, no line across them and no profile plot under
        # them; the rings use the full height
        ax = fig.add_axes(
            [x0 + 0.02, y0 + 0.04 * rh, cw - 0.04, 0.90 * rh], facecolor="black"
        )
        tr = Triangulation(q[:, 0], q[:, 1], tri)
        ax.tripcolor(tr, ua, cmap=ALONG, vmin=-U_SEC, vmax=U_SEC, shading="gouraud")
        ax.set_xlim(-R, R)
        ax.set_ylim(-R, R)
        ax.set_aspect("equal")
        ax.axis("off")
        # the number a little in from the corner: clear of the card's stamp
        ax.text(-R + 22, R, SECTIONS[k], color="#eeeeee", fontsize=20, va="top")
        if k == 0:  # a 50 um bar
            ax.plot([-R + 5, -R + 55], [-R + 4, -R + 4], color="#dddddd", lw=2.5)
            ax.text(
                -R + 30, -R + 10, "50 µm", color="#cccccc", fontsize=12, ha="center"
            )
    fig.canvas.draw()
    right = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
    plt.close(fig)
    img.paste(right.resize((RW, P), Image.LANCZOS), (LW, 0))
    return img, {"phase": "sections", "stamp": "two heartbeats"}


def flow_frame(i):
    """The full model at time t of the heartbeat: streamlines of the
    computed velocity from fixed seeds (both ways, STREAM_LEN each),
    coloured by speed, with small cones at the seeds for the direction."""
    g, d = geometry(), threed()
    t = T0 + 0.1 * i / N["flow"]
    u = at_time(t, d["t3"], d["u3"])  # mm/s at the vertices
    p = plotter()
    surfaces(p, "flow")
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: g["tets"]}, g["x0"].astype(float))
    grid["u"] = u
    grid["speed"] = np.linalg.norm(u, axis=1) * 1e3
    idx = g["seeds"]
    sl = grid.streamlines_from_source(
        pv.PolyData(g["x0"][idx]),
        vectors="u",
        integration_direction="both",
        **{_SL: STREAM_LEN},
        initial_step_length=0.2,
    )
    if sl.n_points:
        p.add_mesh(
            sl.tube(radius=0.0010),
            scalars="speed",
            cmap=FLOW,
            clim=U_CLIM,
            show_scalar_bar=False,
            smooth_shading=True,
        )
    sp = np.linalg.norm(u[idx], axis=1) * 1e3
    cones = pv.PolyData(g["x0"][idx])
    cones["v"] = u[idx] / np.maximum(np.linalg.norm(u[idx], axis=1), 1e-30)[:, None]
    cones["s"] = np.clip(sp / 60.0, 0.0, 1.0) * 0.008  # mm, vanish when still
    gl = cones.glyph(orient="v", scale="s", factor=1.0, geom=pv.Cone(resolution=12))
    p.add_mesh(gl, color="#eef7f2", smooth_shading=True)
    camera(p, zoom=0.80, shift=0.10, hshift=0.06)  # room for stamp and caption
    img = shot(p, close=False)
    info = labels_bar(p, img, float(np.clip((i - 6) / 18, 0, 1)))
    p.close()
    # card 1: no inset (the caption takes the bottom left)
    return img, {"phase": "flow", "stamp": "one heartbeat", **info}


def centrelines(values):
    """The centreline branches, one polyline each, with |flux| as point data."""
    out = []
    for (pts, seg, _), v in zip(oned()["branches"], values):
        nb = {}
        for a, b in seg:
            nb.setdefault(a, []).append(b)
            nb.setdefault(b, []).append(a)
        start = next(k for k, n in nb.items() if len(n) == 1)
        order, prev = [start], None
        while len(order) < len(nb):
            nxt = next(n for n in nb[order[-1]] if n != prev)
            prev = order[-1]
            order.append(nxt)
        # one continuous polyline (the 1D mesh is in mm): a tube without seams
        n = len(order)
        line = pv.PolyData(
            pts[order].astype(float), lines=np.hstack([[n], np.arange(n)])
        )
        line.point_data["q"] = np.abs(np.asarray(v)[order])
        out.append(line)
    return out


def line_frame(i):
    """The reduced model's flux along the centreline over the heartbeat,
    while the 3D space fades away (the first FADE frames)."""
    o = oned()
    a = float(np.clip(1 - i / FADE, 0, 1))
    t = T0 + 0.1 * i / BEAT  # BEATS_1D heartbeats from T0
    t1 = o["t1"]
    vals = [at_time(min(t, t1[-1]), t1, q) for _, _, q in o["branches"]]
    p = plotter()
    surfaces(p, "line", opacity=a)
    for line in centrelines(vals):
        kw = {"scalars": "q", "cmap": FLOW, "clim": Q_CLIM, "opacity": 1 - 0.7 * a}
        p.add_mesh(
            line.tube(radius=0.008),
            smooth_shading=True,
            show_scalar_bar=False,
            **kw,
        )
    camera(p, zoom=0.80, shift=0.10)  # the flow card's framing
    img = shot(p)
    inset(img, t)
    return img, {"phase": "line", "stamp": "two heartbeats"}


def section_profile():
    """A cross-section of the parent vessel (a fifth of the way from the
    inlet to the bifurcation, perpendicular to the artery there) at the
    second heartbeat's peak inflow: the 3D model's velocity along the vessel
    (um/s) on the section, its mean over the angle across the gap, and the
    reduced model's assumed profile (eq. (5), annular Poiseuille) with the
    same mean (the same flux)."""
    g, d = geometry(), threed()
    x0 = g["x0"]
    av = x0[np.unique(g["art_tri"])]
    e, b = g["ends"][INLET], g["bif"]
    c = av[np.argmin(np.linalg.norm(av - (e + 0.2 * (b - e)), axis=1))]
    near = av[np.linalg.norm(av - c, axis=1) < 0.045]
    c = near.mean(0)
    axis = np.linalg.eigh(np.cov((near - c).T))[1][:, -1]
    axis = axis if np.dot(axis, b - e) > 0 else -axis  # towards the outlets
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: g["tets"]}, x0.astype(float))
    t3, u3 = d["t3"], d["u3"]
    second = np.where((t3 >= 0.1) & (t3 < 0.2))[0]
    best = None
    for k in second:
        grid["ua"] = u3[k] @ axis * 1e3
        s = grid.slice(normal=axis, origin=c).connectivity("closest", c)
        m = float(np.mean(s["ua"]))
        if best is None or abs(m) > abs(best[1]):
            best = (k, m)
    k = best[0]
    grid["ua"] = u3[k] @ axis * 1e3
    s = grid.slice(normal=axis, origin=c).connectivity("closest", c)
    # in-plane polar coordinates about the artery's local centre
    e1 = np.cross(axis, g["view"])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    rel = s.points - c
    r = np.hypot(rel @ e1, rel @ e2)
    th = np.arctan2(rel @ e2, rel @ e1)
    bins = np.linspace(-np.pi, np.pi, 25)
    xi, ua = [], []
    for lo_, hi_ in itertools.pairwise(bins):
        sel = (th >= lo_) & (th < hi_)
        if sel.sum() < 5:
            continue
        r0, r1 = r[sel].min(), r[sel].max()
        xi.append((r[sel] - r0) / (r1 - r0))
        ua.append(s["ua"][sel])
    xi, ua = np.concatenate(xi), np.concatenate(ua)
    edges = np.linspace(0, 1, 13)
    xm = 0.5 * (edges[1:] + edges[:-1])
    um = np.array(
        [ua[(xi >= a_) & (xi <= b_)].mean() for a_, b_ in itertools.pairwise(edges)]
    )
    # the assumed profile, eq. (5): annular Poiseuille between the mean inner
    # and outer radii, scaled to the section's mean velocity (the same flux)
    R1 = float(
        np.median(
            [r[(th >= a_) & (th < b_)].min() for a_, b_ in itertools.pairwise(bins)]
        )
    )
    R2 = float(
        np.median(
            [r[(th >= a_) & (th < b_)].max() for a_, b_ in itertools.pairwise(bins)]
        )
    )
    rr = np.linspace(R1, R2, 200)
    shape = (R2**2 - rr**2) - (R2**2 - R1**2) * np.log(R2 / rr) / np.log(R2 / R1)
    mean_shape = np.trapz(shape * rr, rr) / np.trapz(rr, rr)
    area = s.compute_cell_sizes()["Area"]
    cells = s.point_data_to_cell_data()["ua"]
    umean = float(np.sum(area * cells) / np.sum(area))
    assumed = shape / mean_shape * umean
    return {
        "section": s,
        "centre": c,
        "axis": axis,
        "e1": e1,
        "e2": e2,
        "t_ms": float(t3[k] * 1e3),
        "xi": xm,
        "computed": um,
        "xi_assumed": (rr - R1) / (R2 - R1),
        "assumed": assumed,
        "umean": umean,
        "R": (R1 * 1e3, R2 * 1e3),
    }


def profile_frame(i):
    """The carousel card: the section face-on (velocity along the vessel,
    viridis-style diverging, +-300 um/s) above, the profile across the gap
    below."""
    import matplotlib.pyplot as plt

    pr = _d.get("profile") or _d.setdefault("profile", section_profile())
    s = pr["section"]
    p = pv.Plotter(off_screen=True, window_size=(700 * SS, 420 * SS), border=False)
    p.set_background("black")
    p.add_mesh(s, scalars="ua", cmap=ALONG, clim=(-U_SEC, U_SEC), show_scalar_bar=False)
    p.camera.focal_point = pr["centre"]
    p.camera.position = pr["centre"] - 0.5 * pr["axis"]
    p.camera.up = pr["e2"]
    p.enable_parallel_projection()
    p.reset_camera()
    p.camera.parallel_scale *= 1.15
    ring = Image.fromarray(p.screenshot(return_img=True)).resize(
        (700, 420), Image.LANCZOS
    )
    p.close()
    fig = plt.figure(figsize=(10.8, 5.6), dpi=100, facecolor="black")
    ax = fig.add_axes([0.14, 0.2, 0.8, 0.72], facecolor="black")
    ax.plot(
        pr["xi_assumed"],
        pr["assumed"],
        color="#e3b955",
        lw=4,
        ls="--",
        label="assumed by the network of lines",
    )
    ax.plot(
        pr["xi"],
        pr["computed"],
        color="white",
        lw=4,
        marker="o",
        ms=7,
        label="computed in 3D",
    )
    ax.axhline(0, color="#555555", lw=1)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 1], ["artery wall", "outer wall"])
    ax.set_ylabel("along the vessel (µm/s)", color="#cccccc", fontsize=20)
    ax.tick_params(colors="#cccccc", labelsize=18)
    for sp_ in ax.spines.values():
        sp_.set_color("#777777")
    ax.legend(frameon=False, labelcolor="#e8e8e8", fontsize=19, loc="upper center")
    fig.canvas.draw()
    plot = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    img = Image.new("RGB", (P, P))
    img.paste(ring, ((P - 700) // 2, 0))
    img.paste(plot, (0, P - plot.height))
    return img, {"phase": "profile", "t_ms": round(pr["t_ms"], 1)}


def costs():
    """The cost of one time step, full vs reduced, from the run."""
    return json.loads((RES / "costs.json").read_text())


def cost_frame(i):
    """The cost: seconds per time step of each model on ONE linear scale, the
    full 3D model's bar the whole width, the network's a sliver; the numbers
    large, one ratio; what was timed in small type. The re-run
    (results/results_C12/costs.json): the codes' own reports, one processor
    core."""
    c = costs()
    g = float(np.clip(i / 30, 0, 1))
    g = 0.5 - 0.5 * np.cos(np.pi * g)  # the bars grow in
    full, net = c["s_full"], c["s_reduced"]
    img = Image.new("RGB", (P, P))
    d = ImageDraw.Draw(img)
    big = ImageFont.truetype(FONT, 76)
    mid = ImageFont.truetype(FONT, 36)
    small = ImageFont.truetype(FONT, 26)
    x0, w, h = 90, P - 180, 70
    d.text((x0, 150), "seconds per time step", font=mid, fill=WHITE)
    rows = (
        ("full 3D model", full, SLEEVE, 250),
        ("network of lines", net, matplotlib.colors.to_hex(FLOW(0.75)), 520),
    )
    for name, v, col, y in rows:
        d.text((x0, y), name, font=mid, fill=LIGHT)
        bw = max(g * w * v / full, 4.0 * g)
        rgb = tuple(int(255 * q) for q in matplotlib.colors.to_rgb(col))
        d.rectangle([x0, y + 54, x0 + bw, y + 54 + h], fill=rgb)
        if g > 0.98:
            val = f"{v:.0f} s" if v >= 10 else f"{v:.2f} s"
            d.text((x0, y + 54 + h + 14), val, font=big, fill=WHITE)
    if g > 0.98:
        d.text(
            (x0, 840),
            # the run's ratio (~330x) was timed with other jobs on the
            # processor; the paper's Table 3 gives ~170x: a claim that holds
            # for both
            "over 100 times faster",
            font=mid,
            fill=(227, 185, 85),
        )
        d.text(
            (x0, 900),
            f"Our re-run on one processor core, with {c['dofs_full']:,} and "
            f"{c['dofs_reduced']} unknowns.",
            font=small,
            fill=LIGHT,
        )
    return img, {"phase": "cost"}


MAKE = {
    "flow": flow_frame,
    "sections": sections_frame,
    "line": line_frame,
    "profile": profile_frame,
    "cost": cost_frame,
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
    meta.write_text(json.dumps({"fps": FPS, "frames": info}))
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

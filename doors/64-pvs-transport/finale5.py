"""Frames for the model, CSF flow, movie and grid cards, built on finale4.py;
the clip, pvsflow, spread and pair phases are finale4's phase functions,
unchanged.

Frames go to one folder per phase, <root>/<phase>/ with its frames.json, so
that one phase can be rendered again without touching the others
(render/compose_door.py reads the phase folders in name order).

  model    the model's domains one at a time, adding up: the ventricles,
           then the brain, then the arteries in their perivascular spaces
           (at their true radius; TUBE_SCALE for thinner versions), then the
           towards its rim; SAS_STYLE); the whole head framed, turning
           slowly (ZOOM_IN: close on the ventricles first, drawing back as
           the domains are added); each domain named as it appears (NAMING:
           labels in the scene, or a key below)
           added; a key below names each domain as it appears
  csfflow  the CSF production flow (Fig. 3A; 400 mL/day into the lateral
           ventricles, configfiles/sas_flow.yml) as many fine streamlines,
           speed in mako on a log scale, with small cones along them
           pointing downstream, coloured by the same speed. Drawn opaque
           throughout: lines fading in would switch from translucent to
           opaque drawing at full opacity, so the picture would change
           mid-card
  movie    the paper's movie view (finale4.movie_view), baseline (modelA),
           stop-go through the first hours (to 2, 4 and 6 h, holding at
           each): the tracer in the CSF spaces only (no brain tissue: the
           grid shows that) as a volume, and the arteries coloured by the
           periarterial (PVS) concentration (transport_frames.conc_at);
           the 3D extracts are saved every 10 min, the network every 120 s,
           linear in time between them
  grid     the paper's Fig. 2C as a grid, baseline: axial, sagittal and
           coronal slices through the paper's overview origin (rows) at 6,
           12, 18 and 24 h (columns, revealed in time order); each
           compartment in its own colour on one lightness ramp, 0-2 mmol/l
           (compartments.py: the fluid gold, the brain ember orange, around the
           arteries rose), the arterial network within GRID_SLAB of each
           plane drawn on it; grey context (the paper's T1 image is not in
           its public repository)

Usage: python finale5.py frames <root> [--phase all|model,movie,...] [--workers N]
       python finale5.py preview <phase> <frac> <out.png>
       python finale5.py sheet <tubes|arrows|sas|labels|colours> <out.png>
"""

import json
import os
import sys
from pathlib import Path

import finale3 as G3
import finale_frames as F
import h5py
import matplotlib
import numpy as np
import pyvista as pv
import transport_frames as T
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CACHE = HERE / "results/finale_cache"
P = T.P
SS = T.SS
N5 = {"model": 180, "csfflow": 120, "movie": 225, "grid": 150}
DRAFT4 = ("clip", "pvsflow", "spread", "pair")  # finale4.py's phases, unchanged
STOPS = (2.0, 4.0, 6.0)  # h: the first tracer card moves to each, then holds
HOLD = 21  # frames per hold (0.7 s)
# the CSF volume's opacity at 2 mmol/l (the paper's movie: 0.15; with the
# tissue left out and the early CSF above 2 mmol/l, lower keeps the arteries
# visible through it; the colours are the paper's linear 0-2 mmol/l)
MOVIE_VOL_TOP = float(os.environ.get("XMAS64_VOLTOP", "0.02"))
# the movie card's colours: "C" the compartments (compartments.py option C:
# the fluid gold, the arteries rose), "gold" everything gold
MOVIE_COLOURS = os.environ.get("XMAS64_MOVIE_COLOURS", "C")
TUBE_SCALE = float(os.environ.get("XMAS64_TUBE", "1.0"))  # display / true radius
SAS_STYLE = os.environ.get("XMAS64_SAS", "rim")  # card 1: fog, outline, rim
NAMING = os.environ.get("XMAS64_NAMES", "scene")  # card 1: scene labels, or a key
ARROWS = os.environ.get("XMAS64_ARROWS", "light")  # cone colour: speed, light, white
BLUE = G3.SAS_BLUE
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# --- card 1: the domains, one at a time ------------------------------------------

STAGES = (  # name, start (fraction of the card)
    ("ventricles", 0.0),
    ("brain", 0.2),
    ("vasculature", 0.4),  # the arteries in their perivascular spaces
    ("fluid spaces", 0.6),  # the subarachnoid space
)
FADE = 0.1  # fraction of the card over which a domain fades in
LABEL = {  # the names shown (two lines where a "\n" is)
    "ventricles": "fluid-filled\nventricles",
    "vasculature": "vasculature\nperivascular networks",
    "fluid spaces": "surrounding\nfluid spaces",  # two lines: clear of the right edge
}
BRAIN_STYLE = os.environ.get("XMAS64_BRAIN", "front")  # card 1: soft, crisp, rim, front
BRAIN_BASE = float(os.environ.get("XMAS64_BRAIN_BASE", "0.45"))  # crisp: front opacity
BRAIN_RGB = os.environ.get("XMAS64_BRAIN_RGB", "#767c86")
NAME_RGB = {
    "ventricles": (150, 220, 245),
    "brain": (215, 217, 222),
    "vasculature": (238, 145, 135),
    "fluid spaces": (150, 220, 245),
}


def weight(x, start):
    return 1.0 if start <= 0 else F.ease((x - start) / FADE)


_TB = {}


def tubes(kind):
    """The arterial network as tubes at TUBE_SCALE of the artery radius
    ('artery') or of the perivascular space's outer radius ('pvs', twice the
    artery's: configfiles/modelA.yml pvs_ratio_artery)."""
    if kind not in _TB:
        _TB[kind] = T.tubes(TUBE_SCALE * {"artery": 1.0, "pvs": T.PVS_RATIO}[kind])
    return _TB[kind]


def to_panel(pl, pts):
    """Panel pixels (1080 x 1080, y down) of 3D points under pl's camera
    (its projection matrix; a square view)."""
    m = pl.camera.GetCompositeProjectionTransformMatrix(1.0, -1.0, 1.0)
    M = np.array([[m.GetElement(r, c) for c in range(4)] for r in range(4)])
    q = np.c_[np.atleast_2d(pts), np.ones(len(np.atleast_2d(pts)))] @ M.T
    q = q[:, :3] / q[:, 3:4]
    return np.c_[(q[:, 0] + 1) / 2 * P, (1 - q[:, 1]) / 2 * P]


_ANCHOR = {}


def anchors():
    """One 3D point per domain for its name, picked once in the card's last
    view: the ventricles' middle, the brain's upper left, an artery up on the
    right, the fluid spaces' outer boundary low on the right."""
    if _ANCHOR:
        return _ANCHOR
    d = F.data()
    pl = T.plotter(P, P)
    focal, dist, az, el = view(1.0)
    F.camera(pl, focal, dist, az, el)

    def near(pts, fx, fy, box=None):
        pts = np.asarray(pts)[:: max(1, len(pts) // 4000)]
        xy = to_panel(pl, pts)
        b = to_panel(pl, box)[:, :] if box is not None else xy
        x0, y0 = b.min(0)
        x1, y1 = b.max(0)
        target = np.array([x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)])
        return pts[int(np.argmin(np.linalg.norm(xy - target, axis=1)))]

    vent = np.asarray(d["surf"]["vent"].points)
    brain = np.asarray(d["pial3"].points)
    brain_box = brain[:: max(1, len(brain) // 4000)]
    _ANCHOR["ventricles"] = near(vent, 0.5, 0.45)
    _ANCHOR["brain"] = near(brain, 0.2, 0.25, brain_box)
    _ANCHOR["vasculature"] = near(d["pts"], 0.62, 0.2, brain_box)
    _ANCHOR["fluid spaces"] = near(d["surf"]["outer"].points, 0.86, 0.9)
    pl.close()
    return _ANCHOR


def scene_labels(pl, w):
    """The domains' names at their anchors, fading in with them (drawn by the
    composer: projected labels)."""
    a = anchors()
    labels = []
    for name, _ in STAGES:
        # the composer fades a label by darkening it over a black shadow:
        # start it once its domain is mostly in, from a quarter brightness
        alpha = F.ease((w[name] - 0.6) / 0.4)
        if alpha >= 0.25:
            xy = to_panel(pl, a[name])[0]
            labels.append(
                {
                    "text": LABEL.get(name, name),
                    "xy": [float(xy[0]), float(xy[1])],
                    "size": 38,
                    "alpha": float(alpha),
                    "color": NAME_RGB[name],
                }
            )
    return labels


def big_key(img, w):
    """The names in two rows below the scene, large, each in its domain's
    colour, appearing with it."""
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 38)
    for k, (name, _) in enumerate(STAGES):
        a = w[name]
        if a <= 0:
            continue
        x, y = 60 + (k % 2) * 520, P - 118 + (k // 2) * 56
        col = tuple(int(a * c) for c in NAME_RGB[name])
        d.rectangle([x, y + 8, x + 26, y + 34], fill=col)
        d.text((x + 40, y), name, font=f, fill=col)
    return img


VIEW_FROM, VIEW_TO = (45.0, 14.0), (30.0, 11.0)  # card 1: (azimuth, elevation)
ZOOM_IN = os.environ.get("XMAS64_ZOOM_IN", "0") == "1"  # close on the ventricles first


def view(x):
    """Card 1's camera at fraction x: the whole head framed from the start,
    turning slowly (ZOOM_IN: close on the ventricles first and
    drawing back as the brain comes in, turning 55 to 20 degrees)."""
    d = F.data()
    s = F.ease(x)
    full = np.vstack([d["surf"]["outer"].points, d["pts"]])
    if not ZOOM_IN:
        az, el = (
            F.lerp(VIEW_FROM[0], VIEW_TO[0], s),
            F.lerp(VIEW_FROM[1], VIEW_TO[1], s),
        )
        focal, dist = F.fit(full, [VIEW_FROM, VIEW_TO], 960, 860, P, P)
        return focal, dist, az, el
    az, el = F.lerp(55.0, 20.0, s), F.lerp(18.0, 10.0, s)
    f_all, d_all = F.fit(full, [(55.0, 18.0), (20.0, 10.0)], 960, 860, P, P)
    vent = np.asarray(d["surf"]["vent"].points)
    f_v, d_v = F.fit(vent, [(55.0, 18.0), (20.0, 10.0)], 820, 760, P, P)
    z = F.ease((x - 0.04) / 0.26)
    return (1 - z) * f_v + z * f_all, F.lerp(d_v, d_all, z), az, el


_SAS = {}


def sas_surface():
    """The outer boundary of the CSF spaces (the subarachnoid space lies
    between it and the brain), smoothed further for display, with normals."""
    if not _SAS:
        s = F.data()["surf"]["outer"].smooth_taubin(n_iter=80, pass_band=0.05)
        _SAS["s"] = s.compute_normals(auto_orient_normals=True, split_vertices=False)
    return _SAS["s"]


def add_sas(pl, a, view):
    """The subarachnoid space's outer boundary in CSF blue, by SAS_STYLE:
    'fog'      the surface at opacity 0.10
    'outline'  a smoother surface at 0.12 with its silhouette drawn as a line
    'rim'      clear where it faces the camera, denser towards its edge
               (opacity rising with 1 - |n . view|), so it reads as a shell
               around the brain without fogging it"""
    if SAS_STYLE == "fog":
        pl.add_mesh(
            F.data()["surf"]["outer"], color=BLUE, opacity=0.10 * a, smooth_shading=True
        )
        return
    s = sas_surface()
    if SAS_STYLE == "outline":
        pl.add_mesh(
            s,
            color=BLUE,
            opacity=0.12 * a,
            smooth_shading=True,
            specular=0.3,
            silhouette={"color": BLUE, "line_width": 1.6 * SS, "opacity": a},
        )
        return
    n = np.asarray(s.point_data["Normals"])
    edge = (1 - np.abs(n @ view)) ** 2.2
    rgba = np.zeros((s.n_points, 4), np.uint8)
    rgba[:, :3] = (255 * np.array(matplotlib.colors.to_rgb(BLUE))).astype(np.uint8)
    rgba[:, 3] = (255 * a * np.clip(0.03 + 0.6 * edge, 0, 1)).astype(np.uint8)
    s = s.copy()
    s.point_data["rgba"] = rgba
    pl.add_mesh(s, scalars="rgba", rgba=True, smooth_shading=True, specular=0.2)


_BR = {}


def add_brain(pl, a, view_dir):
    """The brain surface.
    'soft'   grey at opacity 0.22, every layer drawn
    'crisp'  only the surface facing the camera (back faces
             culled), more opaque (BRAIN_BASE), stronger highlights, denser
             towards its silhouette (opacity rising with 1 - |n . view|)
    'rim'    the translucent brain of 'soft' (every layer, as light) with a
             denser silhouette, so its outline is clean and the vessels behind
             it show as in 'soft'
    'front'  the front surface only, as light as 'soft' (0.22) with the
             highlights and the denser silhouette of 'crisp'"""
    d = F.data()
    if BRAIN_STYLE == "soft":
        pl.add_mesh(
            d["pial3"],
            color=F.BRAIN,
            opacity=0.22 * a,
            smooth_shading=True,
            specular=0.2,
        )
        return
    if BRAIN_STYLE in ("rim", "front"):
        base, rim, rgb = 0.18, 0.32, F.BRAIN
        cull = "back" if BRAIN_STYLE == "front" else None
    else:
        base, rim, rgb, cull = BRAIN_BASE, 0.3, BRAIN_RGB, "back"
    if not _BR:
        _BR["s"] = d["pial3"].compute_normals(
            auto_orient_normals=True, split_vertices=False
        )
    s = _BR["s"].copy()
    n = np.asarray(s.point_data["Normals"])
    edge = (1 - np.abs(n @ view_dir)) ** 2
    rgba = np.zeros((s.n_points, 4), np.uint8)
    rgba[:, :3] = (255 * np.array(matplotlib.colors.to_rgb(rgb))).astype(np.uint8)
    rgba[:, 3] = (255 * a * np.clip(base + rim * edge, 0, 1)).astype(np.uint8)
    s.point_data["rgba"] = rgba
    pl.add_mesh(
        s,
        scalars="rgba",
        rgba=True,
        smooth_shading=True,
        specular=0.6,
        specular_power=24,
        diffuse=0.9,
        ambient=0.08,
        culling=cull,
    )


def model5(i):
    d = F.data()
    x = i / (N5["model"] - 1)
    focal, dist, az, el = view(x)
    w = {n: weight(x, st) for n, st in STAGES}
    pl = T.plotter(P, P)
    # the ventricles step back as the brain comes in (not in soft): fainter and
    # greyer, still visible
    b = w["brain"] if BRAIN_STYLE != "soft" else 0.0
    vent_rgb = (1 - 0.25 * b) * np.array(
        matplotlib.colors.to_rgb(BLUE)
    ) + 0.25 * b * np.array(matplotlib.colors.to_rgb("#7d8a92"))
    pl.add_mesh(
        d["surf"]["vent"],
        color=tuple(vent_rgb),
        opacity=0.6 * (1 - 0.25 * b),
        smooth_shading=True,
    )
    if w["brain"] > 0:
        add_brain(pl, w["brain"], F.view_dir(az, el))
    if w["vasculature"] > 0:
        a = w["vasculature"]
        pl.add_mesh(
            tubes("artery"),
            color=T.ARTERY,
            opacity=0.97 * a,  # kept below 1: no switch to opaque drawing
            smooth_shading=True,
            specular=0.3,
        )
        pl.add_mesh(tubes("pvs"), color=T.SLEEVE, opacity=0.3 * a, smooth_shading=True)
    if w["fluid spaces"] > 0:
        add_sas(pl, w["fluid spaces"], F.view_dir(az, el))
    F.camera(pl, focal, dist, az, el)
    img = T.shot(pl)
    info = {"phase": "model"}
    if NAMING == "scene":
        info["labels"] = scene_labels(pl, w)
    else:
        img = big_key(img, w)
    pl.close()
    return img, info


# --- csfflow: the CSF production flow (not in the video) ----------------------------

SEEDS = 2400
ARROW_GAP = 0.026  # m between cones along a line
ARROW_EVERY = 5  # cones on every fifth line
ARROW_LEN, ARROW_R = 3.4e-3, 1.25e-3  # m


def csf_lines():
    """Streamlines of the CSF production flow (the P2 velocity at the mesh
    vertices), seeds weighted towards the faster paths; cached."""
    lc = CACHE / "csf_lines_d5.vtk"
    if lc.exists():
        return pv.read(lc)
    with h5py.File(F.FL / "csf_v_production.h5", "r") as h:
        g = h["velocity/velocity_0"]
        pts = g["mesh/geometry"][:]
        topo = g["mesh/topology"][:].astype(np.int64)
        dofs = g["cell_dofs"][:, 0].reshape(len(topo), 30).astype(np.int64)
        vec = g["vector"][:, 0]
    v = np.zeros((len(pts), 3))
    for c in range(3):
        v[topo.ravel(), c] = vec[dofs[:, c * 10 : c * 10 + 4]].ravel()
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: topo}, pts)
    grid.point_data["v"] = v
    grid.point_data["speed"] = np.linalg.norm(v, axis=1)
    rng = np.random.default_rng(5)
    cc = grid.cell_centers().points
    w = np.linalg.norm(v[topo].mean(1), axis=1) ** 0.35
    w /= w.sum()
    seeds = pv.PolyData(cc[rng.choice(len(cc), SEEDS, replace=False, p=w)])
    lines = grid.streamlines_from_source(
        seeds,
        vectors="v",
        integration_direction="both",
        max_steps=8000,
        initial_step_length=0.2,
        step_unit="cl",
        terminal_speed=1e-9,
    )
    for name in list(lines.point_data):
        if name not in ("speed", "v"):
            lines.point_data.remove(name)
    CACHE.mkdir(parents=True, exist_ok=True)
    lines.save(lc)
    print(f"{lines.n_cells} streamlines")
    return lines


def csf_arrows(lines):
    """Cones every ARROW_GAP along every ARROW_EVERY-th streamline, pointing
    downstream (along the computed velocity there); cached."""
    ac = CACHE / f"csf_arrows_d5_{ARROW_EVERY}_{ARROW_GAP}_{ARROW_LEN}.vtk"
    if ac.exists():
        return pv.read(ac)
    rng = np.random.default_rng(6)
    lp = np.asarray(lines.points)
    lv = np.asarray(lines.point_data["v"])
    off = lines.lines
    at, dirs, spd = [], [], []
    k, n = 0, 0
    while k < len(off):
        m = off[k]
        ids = off[k + 1 : k + 1 + m]
        k += m + 1
        n += 1
        if n % ARROW_EVERY or m < 3:
            continue
        q = lp[ids]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        for t in np.arange(rng.uniform(0, ARROW_GAP), s[-1], ARROW_GAP):
            j = min(int(np.searchsorted(s, t)), len(ids) - 1)
            vv = lv[ids[j]]
            sp = float(np.linalg.norm(vv))
            if sp < 1e-9:
                continue
            at.append(q[j])
            dirs.append(vv / sp)
            spd.append(sp)
    cones = pv.PolyData(np.array(at))
    cones.point_data["dir"] = np.array(dirs)
    cones.point_data["speed"] = np.array(spd)
    arrows = cones.glyph(
        orient="dir",
        scale=False,
        factor=1.0,
        geom=pv.Cone(
            center=(0.5 * ARROW_LEN, 0, 0),
            direction=(1, 0, 0),
            height=ARROW_LEN,
            radius=ARROW_R,
            resolution=14,
        ),
    )
    arrows.save(ac)
    print(f"{cones.n_points} cones")
    return arrows


def mako_rgb(speed, lift=0.0):
    s = (np.log10(np.clip(speed, F.V_LO, F.V_HI)) - np.log10(F.V_LO)) / np.log10(
        F.V_HI / F.V_LO
    )
    return (255 * F.MAKO(np.clip(s + lift, 0, 1))[:, :3]).astype(np.uint8)


def csfflow5(i):
    import finale4 as F4

    d = F.data()
    lines = csf_lines()
    arrows = csf_arrows(lines)
    x = i / (N5["csfflow"] - 1)
    az = F.lerp(95.0, 80.0, F.ease(x))
    focal, dist = F.fit(
        np.asarray(d["surf"]["outer"].points),
        [(95.0, 8.0), (80.0, 8.0)],
        940,
        900,
        P,
        P,
    )
    pl = T.plotter(P, P)
    F4.add_points(pl)
    pl.add_mesh(d["pial3"], color=F.BRAIN, opacity=0.12, smooth_shading=True)
    lines = lines.copy()
    lines.point_data["rgb"] = mako_rgb(np.asarray(lines.point_data["speed"]))
    pl.add_mesh(
        lines,
        scalars="rgb",
        rgb=True,
        line_width=1.4 * SS,
        render_lines_as_tubes=True,
    )
    arrows = arrows.copy()
    sp = np.asarray(arrows.point_data["speed"])
    if ARROWS == "white":
        pl.add_mesh(arrows, color="#f2f2f2", smooth_shading=True)
    else:
        lift = 0.3 if ARROWS == "light" else 0.0  # lighter: readable when slow
        arrows.point_data["rgb"] = mako_rgb(sp, lift)
        pl.add_mesh(arrows, scalars="rgb", rgb=True, smooth_shading=True)
    F.camera(pl, focal, dist, az, 8.0)
    return T.shot(pl), {"phase": "csfflow"}


# --- movie: the first hours, in the CSF and along the arteries --------------------


def csf_volume_at(k, t_h):
    """finale4.volume_at with the brain tissue left out: model k's tracer in
    the CSF spaces on the paper's 300^3 image, clipped at 2 mmol/l."""
    import finale4 as F4

    img, idx, vid, w, csf = F4.volume_weights()
    c = G3.field("csf", k, t_h)
    s = (c[vid] * w).sum(1)
    out = np.zeros(img.n_points, np.float32)
    keep = csf & ~F4.low_mask()
    out[idx] = np.where(keep, np.clip(s, 0.0, F4.CLIM[1]), 0.0)
    vol = img.copy()
    vol.point_data["c"] = out
    return vol


def movie_time(i):
    """Stop-go: an eased move to each of STOPS, then HOLD frames on it (the
    stamp reads exactly 2.0, 4.0, 6.0 h while it holds)."""
    seg = N5["movie"] // len(STOPS)
    move = seg - HOLD
    k = min(i // seg, len(STOPS) - 1)
    j = i - k * seg
    t0 = 0.0 if k == 0 else STOPS[k - 1]
    if j >= move:
        return STOPS[k]
    return t0 + (STOPS[k] - t0) * F.ease(j / (move - 1))


def movie5(i):
    """Baseline (modelA), stop-go through the first hours (movie_time);
    turning from the front as the paper's movie, also while it holds."""
    import finale4 as F4

    t_h = movie_time(i)
    az = 120.0 * F.ease(i / (N5["movie"] - 1))
    pl = T.plotter(P, P)
    F4.add_points(pl)
    if MOVIE_COLOURS == "gold":
        F4.add_arteries(pl, 0, t_h)
    else:
        import compartments as CM

        CM.arteries(pl, 0, t_h, CM.MAPS["rose80"])
    vol = csf_volume_at(0, t_h)
    if vol.point_data["c"].max() > 0:  # an all-zero volume renders as a box
        a = pl.add_volume(
            vol,
            scalars="c",
            specular=0.8,
            diffuse=1,
            ambient=0.5,
            cmap=F4.tracer_cmap(),
            opacity=[0, MOVIE_VOL_TOP],
            clim=F4.CLIM,
            shade=False,
            show_scalar_bar=False,
            opacity_unit_distance=0.0002,
            mapper="gpu",
        )
        a.mapper.SetAutoAdjustSampleDistances(True)
    F4.set_camera(pl, P, P, az)
    img = T.shot(pl)
    if MOVIE_COLOURS != "gold":  # the composer's single colour bar is off
        stacked_legend(
            img,
            (("gold", "in the fluid"), ("rose80", "around the arteries")),
            40,
            P - 170,
        )
    return img, {"phase": "movie", "stamp": f"{t_h:.1f} h"}


# --- the grid: slices x times, each compartment in its colour ----------------------

GRID_TIMES = (6.0, 12.0, 18.0, 24.0)
GRID_PLANES = (("sagittal", "x", "yz"), ("coronal", "y", "xz"), ("axial", "z", "xy"))
GRID_TISSUE = os.environ.get("XMAS64_TISSUE", "ember66")  # compartments.MAPS key


# the brain per volume of tissue (compartments.tissue_bulk: the model's
# concentration is in the extracellular space, ECS_SHARE of the tissue), on
# a scale of its own up to this (mmol/l); the fluid and the arteries 0-2
def grid_tissue_top():
    """The tissue scale's top (mmol/l per tissue volume): compartments.TISSUE_TOP,
    shared with the other cards (imported here: the two modules import each
    other), or XMAS64_TISSUE_TOP to override it."""
    import compartments as CM

    return float(os.environ.get("XMAS64_TISSUE_TOP", CM.TISSUE_TOP))


GRID_ORIGIN = np.array([0.0836, 0.092, 0.1])  # the paper's overview_plot.py
GRID_SLAB = 0.0025  # m: arteries within this distance of a plane are drawn on it
CELL, CELL_GAP, GRID_X0, GRID_Y0 = 236, 6, 70, 52  # 4 columns end at 1032 px
_GC = {}


_GS = {}


def grid_setup():
    """The mesh, the arterial network, the plane slices and one scale for
    all planes (cached)."""
    if not _GS:
        G = G3.grid()
        d = T.data()
        _GS["net"] = pv.PolyData(np.asarray(d["pts"], float), lines=d["lines"])
        extent = 0.0
        for name, n, _ in GRID_PLANES:
            for region in ("csf", "par"):
                sl = G3.above(G[region].slice(normal=n, origin=GRID_ORIGIN))
                _GS[(name, region)] = sl
                b = np.array(sl.bounds).reshape(3, 2)
                extent = max(extent, float(np.ptp(b, axis=1).max()))
        _GS["extent"] = extent
    return _GS


def grid_cell(name, t_h, tissue=None, tissue_top=None):
    """One cell: the CSF and tissue slices in their maps over grey, the
    network segments within GRID_SLAB projected onto the plane, a parallel
    view (the paper's T1_clip_plot cameras) at one scale for all planes."""
    import compartments as CM
    import finale4 as F4

    S = grid_setup()
    G = G3.grid()
    n, view = {p[0]: p[1:] for p in GRID_PLANES}[name]
    maps = {
        "csf": CM.MAPS["gold"],
        "par": CM.MAPS[tissue or GRID_TISSUE],
        "pvs": CM.MAPS["rose80"],
    }
    ctx = {"csf": F4.CTX_CSF, "par": F4.CTX_TISSUE}
    nv = np.array({"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[n], float)
    pl = T.plotter(CELL, CELL)
    for region in ("csf", "par"):
        src = G[region].copy()
        c = G3.sub(region, G3.field(region, 0, t_h))
        if region == "par":  # per tissue volume, onto the ramp's 0-2 by its own top
            c = CM.tissue_bulk(c) * F4.CLIM[1] / (tissue_top or grid_tissue_top())
        src.point_data["c"] = c
        sl = G3.above(src.slice(normal=n, origin=GRID_ORIGIN))
        sl.point_data["rgb"] = CM.rgb_over(
            sl.point_data["c"], ctx[region], maps[region]
        )
        pl.add_mesh(sl, scalars="rgb", rgb=True, lighting=False)
    pl.camera_position = view
    pl.enable_parallel_projection()
    c = pl.camera
    c.focal_point = tuple(
        np.array(S[(name, "csf")].center) * (1 - nv) + GRID_ORIGIN * nv
    )
    toward = np.array(c.position) - np.array(c.focal_point)
    toward /= np.linalg.norm(toward)
    c.parallel_scale = 0.52 * S["extent"]
    near = np.abs((np.asarray(S["net"].points) - GRID_ORIGIN) @ nv) < GRID_SLAB
    seg = S["net"].extract_points(near, adjacent_cells=False, include_cells=True)
    if seg.n_points:
        q = np.asarray(seg.points)
        seg.points = q - np.outer((q - GRID_ORIGIN) @ nv, nv) + 0.0008 * toward
        vid = np.asarray(seg.point_data["vtkOriginalPointIds"])
        cc = np.clip(T.conc_at(0, t_h), 0, 2.0)[vid]
        seg.point_data["rgb"] = CM.rgb_over(cc, F4.CTX_TUBE, maps["pvs"])
        pl.add_mesh(
            seg,
            scalars="rgb",
            rgb=True,
            line_width=2.2 * SS,
            render_lines_as_tubes=True,
            lighting=False,
        )
    pl.renderer.ResetCameraClippingRange()
    img = T.shot(pl)
    pl.close()
    return img


def grid_cells():
    """The 12 cells (plane x time), rendered once."""
    if not _GC:
        for name, _, _ in GRID_PLANES:
            for t_h in GRID_TIMES:
                _GC[(name, t_h)] = grid_cell(name, t_h)
    return _GC


PURPLE_SHEET = {
    "violet80": "now: violet, top L* 80",
    "purple66": "1 violet, top L* 66",
    "indigo64": "2 indigo, top L* 64",
    "royal64": "3 royal purple, top L* 64",
}
BRAIN_SHEET = {
    "royal64": "1 royal purple",
    "ember66": "2 ember orange",
    "amber62": "3 deep amber",
    "hotpink60": "4 hot pink",
}
ORANGE_SHEET = {
    "ember66": "ember orange (used)",
    "royal64": "royal purple",
    "orchid58": "deep orchid",
    "azure62": "clear blue",
    "sky72": "sky blue",
    "mako": "the paper's mako",
}
BLUE_SHEET = {
    "royal64": "royal purple",
    "orchid58": "1 deep orchid",
    "azure62": "2 clear blue",
    "sky72": "3 sky blue",
    "mako": "4 the paper's mako",
}


def tissue_scale_sheet(out, tops=(0.1, 0.2, 0.5)):
    """The brain per tissue volume on three scales: the 12 and 24 h
    sagittal and coronal cells for each top."""
    C, gap, head = 400, 10, 50
    sheet = Image.new(
        "RGB", (4 * C + 3 * gap, len(tops) * (C + head + gap)), (90, 90, 90)
    )
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 28)
    for r, top in enumerate(tops):
        y = r * (C + head + gap)
        d.rectangle([0, y, sheet.width, y + head], fill=(0, 0, 0))
        d.text(
            (12, y + 10),
            f"brain 0-{top:g} mmol/l per tissue volume (the fluid and arteries 0-2)",
            font=f,
            fill=(255, 255, 255),
        )
        cells = [(n, t) for t in (12.0, 24.0) for n in ("sagittal", "coronal")]
        for c, (name, t_h) in enumerate(cells):
            im = grid_cell(name, t_h, tissue_top=top).resize((C, C), Image.LANCZOS)
            ImageDraw.Draw(im).text(
                (8, 6), f"{t_h:.0f} h", font=f, fill=(230, 230, 230)
            )
            sheet.paste(im, (c * (C + gap), y + head))
    sheet.save(out)


def purple_sheet(out, names=None):
    """Colours for the brain side by side on the 24 h sagittal and coronal
    cells, with the fluid gold and the arteries rose, the legend, and the
    coronal cell as seen with deuteranopia."""
    import compartments as CM

    names = names or PURPLE_SHEET
    keys = tuple(names)
    C, gap, head, leg = 460, 10, 56, 150
    sheet = Image.new(
        "RGB",
        (len(keys) * C + (len(keys) - 1) * gap, head + 3 * C + leg + 3 * gap),
        (90, 90, 90),
    )
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 30)
    for col, key in enumerate(keys):
        x = col * (C + gap)
        d.rectangle([x, 0, x + C, head], fill=(0, 0, 0))
        d.text((x + 12, 12), names[key], font=f, fill=(255, 255, 255))
        sag = grid_cell("sagittal", 24.0, key).resize((C, C), Image.LANCZOS)
        cor = grid_cell("coronal", 24.0, key).resize((C, C), Image.LANCZOS)
        sheet.paste(sag, (x, head + gap))
        sheet.paste(cor, (x, head + C + 2 * gap))
        dt = CM.deutan(np.asarray(cor))
        ImageDraw.Draw(dt).text((10, 8), "deuteranopia", font=f, fill=(255, 255, 255))
        sheet.paste(dt, (x, head + 2 * C + 3 * gap))
        lg = Image.new("RGB", (C, leg))
        stacked_legend(
            lg,
            (
                ("gold", "in the fluid"),
                ("rose80", "around the arteries"),
                (key, "in the brain"),
            ),
            14,
            24,
            w=170,
        )
        sheet.paste(lg, (x, head + 3 * C + 3 * gap))
    sheet.save(out)


def stacked_legend(img, entries, x0, y, w=300, axis=("0", "1", "2+ mmol/l")):
    """Thin stacked colour bars (compartments.MAPS keys and their names) on
    one axis (default 0-2+ mmol/l); returns the y below it."""
    import compartments as CM

    d = ImageDraw.Draw(img)
    fl = ImageFont.truetype(FONT, 26)
    h, gap = 14, 34
    for key, label in entries:
        cm = CM.MAPS[key]
        for j in range(w):
            c = tuple(int(255 * v) for v in cm(j / (w - 1))[:3])
            d.line([(x0 + j, y), (x0 + j, y + h)], fill=c)
        d.rectangle([x0, y, x0 + w, y + h], outline=(120, 120, 120))
        d.text((x0 + w + 14, y - 8), label, font=fl, fill=(225, 225, 225))
        y += gap
    for t, xx in zip(axis, (x0, x0 + w / 2 - 8, x0 + w - 30)):
        d.text((xx, y - 10), t, font=fl, fill=(190, 190, 190))
    return y + 26


def grid5(i):
    """The grid, its columns revealed in time order, then held; the plane
    names, the times and a compact legend for the three compartments."""
    cells = grid_cells()
    x = i / (N5["grid"] - 1)
    img = Image.new("RGB", (P, P))
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 30)
    for k, t_h in enumerate(GRID_TIMES):
        a = F.ease((x - 0.13 * k) / 0.12)
        if a <= 0:
            continue
        cx = GRID_X0 + k * (CELL + CELL_GAP)
        lab_ = f"{t_h:.0f} h"
        col = tuple(int(a * v) for v in (235, 235, 235))
        d.text(
            (cx + CELL / 2 - f.getlength(lab_) / 2, GRID_Y0 - 44),
            lab_,
            font=f,
            fill=col,
        )
        for r, (name, _, _) in enumerate(GRID_PLANES):
            cell = cells[(name, t_h)]
            if a < 1:
                cell = Image.blend(Image.new("RGB", cell.size), cell, a)
            img.paste(cell, (cx, GRID_Y0 + r * (CELL + CELL_GAP)))
    for r, (name, _, _) in enumerate(GRID_PLANES):  # the plane names, upright
        w = int(f.getlength(name)) + 8
        tag = Image.new("RGB", (w, 40))
        ImageDraw.Draw(tag).text((4, 2), name, font=f, fill=(200, 200, 200))
        tag = tag.rotate(90, expand=True)
        y = GRID_Y0 + r * (CELL + CELL_GAP) + CELL / 2 - tag.height / 2
        img.paste(tag, (GRID_X0 - 48, int(y)))
    y = stacked_legend(  # the fluid and the arteries on 0-2+ mmol/l
        img,
        (("gold", "in the fluid"), ("rose80", "around the arteries")),
        GRID_X0,
        GRID_Y0 + 3 * (CELL + CELL_GAP) + 34,
    )
    top = grid_tissue_top()  # the brain per tissue volume, its own axis
    stacked_legend(
        img,
        ((GRID_TISSUE, "in the brain"),),
        GRID_X0,
        y + 14,
        axis=("0", f"{top / 2:g}", f"{top:g}+ mmol/l per tissue volume"),
    )
    return img, {"phase": "grid"}


MAKE5 = {"model": model5, "csfflow": csfflow5, "movie": movie5, "grid": grid5}


# --- frames ----------------------------------------------------------------------


def phases():
    """Every phase of the video, its frame count and its frame function."""
    import finale4 as F4

    make = {p: getattr(F4, f"{p}4") for p in DRAFT4}
    make.update(MAKE5)
    return make, {**{p: F4.N4[p] for p in DRAFT4}, **N5}


def job5(args):
    phase, i, path = args
    img, info = phases()[0][phase](i)
    img.save(path)
    return info


def frames5(root, only=("all",), workers=3):
    """Render the given phases (or all) into <root>/<phase>/: each folder's
    f*.png cleared and written again, its frames.json rewritten only when it
    changes (the composer's per-card cache watches every phase's
    frames.json); the other phases' folders are left as they are."""
    from multiprocessing import Pool

    import finale4 as F4

    make, n = phases()
    todo = list(make) if "all" in only else list(only)
    unknown = [p for p in todo if p not in make]
    if unknown:
        raise SystemExit(f"no phase {unknown}; phases: {', '.join(make)}")
    F.data()  # loaded once, shared with the workers
    G3.grid()
    if "csfflow" in todo:
        csf_arrows(csf_lines())
    if "grid" in todo:
        grid_cells()  # rendered once, shared with the workers
    if {"movie", "clip"} & set(todo):
        F4.volume_weights()
        F4.surfaces()
    root = Path(root)
    for phase in todo:
        out = root / phase
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("f*.png"):
            f.unlink()
        jobs = [(phase, i, out / f"f{i:04d}.png") for i in range(n[phase])]
        with Pool(workers) as pool:
            info = pool.map(job5, jobs, chunksize=4)
        meta = json.dumps({"fps": 30, "frames": info, "tracer": F4.TRACER})
        old = out / "frames.json"
        if not old.exists() or old.read_text() != meta:
            old.write_text(meta)
        print(f"wrote {len(info)} frames to {out}")


def sheet(kind, out):
    """Versions side by side: the tube radius or the subarachnoid space's look
    on card 1 (its last frame), or the cone colour on the CSF flow card."""
    global TUBE_SCALE, ARROWS, SAS_STYLE
    if kind == "tubes":
        opts = [(1.0, "true radius (draft 4)"), (0.6, "0.6 x"), (0.4, "0.4 x")]
    elif kind == "sas":
        opts = [
            ("fog", "draft 5: translucent"),
            ("outline", "A smooth, with outline"),
            ("rim", "B denser at the rim"),
        ]
    else:
        opts = [
            ("speed", "cones in mako by speed"),
            ("light", "cones in mako, lighter"),
            ("white", "cones in white"),
        ]
    tiles = []
    for val, label in opts:
        if kind == "tubes":
            TUBE_SCALE = val
            _TB.clear()
            img = model5(N5["model"] - 1)[0]
        elif kind == "sas":
            SAS_STYLE = val
            img = model5(N5["model"] - 1)[0]
        else:
            ARROWS = val
            img = csfflow5(N5["csfflow"] // 2)[0]
        d = ImageDraw.Draw(img)
        d.text((30, 24), label, font=ImageFont.truetype(FONT, 40), fill=(255, 255, 255))
        tiles.append(img)
    s = Image.new("RGB", (len(tiles) * P + (len(tiles) - 1) * 12, P), (90, 90, 90))
    for k, im in enumerate(tiles):
        s.paste(im, (k * (P + 12), 0))
    s.save(out)


def draw_labels(img, labels):
    """Projected labels as the composer draws them (for sheets)."""
    d = ImageDraw.Draw(img)
    for lab in labels:
        f = ImageFont.truetype(FONT, lab["size"])
        x = lab["xy"][0] - f.getlength(lab["text"]) / 2
        y = lab["xy"][1] - lab["size"] * 0.6
        col = tuple(int(lab["alpha"] * v) for v in lab["color"])
        d.text((x + 2, y + 2), lab["text"], font=f, fill=(0, 0, 0))
        d.text((x, y), lab["text"], font=f, fill=col)
    return img


def labels_sheet(out):
    """Card 1's naming, both ways, at three moments of the build-up."""
    global NAMING
    rows = []
    for naming, title in (
        ("scene", "A names in the scene, fading in with each domain"),
        ("key", "B large names below, building up"),
    ):
        NAMING = naming
        tiles = []
        for x in (0.3, 0.55, 1.0):
            img, info = model5(round(x * (N5["model"] - 1)))
            tiles.append(draw_labels(img, info.get("labels", [])))
        rows.append((title, tiles))
    S, gap, head = 720, 12, 60
    sheet = Image.new("RGB", (3 * S + 2 * gap, 2 * (S + head) + gap), (90, 90, 90))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 34)
    for r, (title, tiles) in enumerate(rows):
        y = r * (S + head + gap)
        d.rectangle([0, y, sheet.width, y + head], fill=(0, 0, 0))
        d.text((16, y + 12), title, font=f, fill=(255, 255, 255))
        for c, im in enumerate(tiles):
            sheet.paste(im.resize((S, S), Image.LANCZOS), (c * (S + gap), y + head))
    sheet.save(out)


def colour_bar(img, cmap, label):
    """A 0-2 mmol/l bar in the tile's own map, bottom left (as the video's)."""
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 26)
    x0, y0, w, h = 40, P - 110, 420, 26
    for k in range(w):
        c = tuple(int(255 * v) for v in cmap(k / (w - 1))[:3])
        d.line([(x0 + k, y0), (x0 + k, y0 + h)], fill=c)
    d.rectangle([x0, y0, x0 + w, y0 + h], outline=(150, 150, 150))
    d.text((x0, y0 - 36), "tracer (mmol/l)", font=f, fill=(235, 235, 235))
    for t, xx in (("0", x0), ("1", x0 + w / 2 - 8), ("2+", x0 + w - 32)):
        d.text((xx, y0 + h + 6), t, font=f, fill=(200, 200, 200))
    d.text((40, 30), label, font=ImageFont.truetype(FONT, 40), fill=(255, 255, 255))
    return img


def colour_sheet(out):
    """The same frames in each candidate tracer map: the movie card holding at
    2, 4 and 6 h, and the 24 h coronal cut (clip), each map on its own linear
    0-2 mmol/l with its colour bar."""
    import finale4 as F4

    F4.MAPS["rose"] = F4.stops(  # black to magenta-rose to near white
        (0, "#000000"),
        (0.25, "#3b0d2c"),
        (0.5, "#8e1f60"),
        (0.75, "#e2468c"),
        (0.9, "#f7a3c8"),
        (1, "#fde9f2"),
    )
    maps = (
        ("gold", "gadolinium gold (now)"),
        ("paper", "the paper's movie map"),
        ("t1white", "T1 white"),
        ("rose", "rose"),
    )
    seg = N5["movie"] // len(STOPS)
    held = [k * seg + seg - HOLD // 2 for k in range(len(STOPS))]
    S, gap = 640, 10
    sheet = Image.new("RGB", (4 * S + 3 * gap, len(maps) * S + (len(maps) - 1) * gap))
    sheet.paste((90, 90, 90), (0, 0, sheet.width, sheet.height))
    for r, (name, title) in enumerate(maps):
        F4.set_tracer(name)
        tiles = [movie5(i)[0] for i in held] + [F4.clip4(60)[0]]
        stamps = ["2.0 h", "4.0 h", "6.0 h", "24 h, coronal cut"]
        for c, (im, st) in enumerate(zip(tiles, stamps)):
            im = colour_bar(im, F4.tracer_cmap(), f"{title} · {st}")
            sheet.paste(
                im.resize((S, S), Image.LANCZOS), (c * (S + gap), r * (S + gap))
            )
    sheet.save(out)


if __name__ == "__main__":
    pv.OFF_SCREEN = True
    if sys.argv[1] == "frames":
        import argparse

        ap = argparse.ArgumentParser(prog="finale5.py frames")
        ap.add_argument("root")
        ap.add_argument("--phase", default="all", help="comma-separated, or all")
        ap.add_argument("--workers", type=int, default=3)
        a = ap.parse_args(sys.argv[2:])
        frames5(a.root, [p.strip() for p in a.phase.split(",")], a.workers)
    elif sys.argv[1] == "preview":
        make, n = phases()
        ph = sys.argv[2]
        img, info = make[ph](round(float(sys.argv[3]) * (n[ph] - 1)))
        img.save(sys.argv[4])
    elif sys.argv[1] == "sheet":
        {
            "labels": lambda o: labels_sheet(o),
            "colours": lambda o: colour_sheet(o),
            "purples": lambda o: purple_sheet(o),
            "brains": lambda o: purple_sheet(o, BRAIN_SHEET),
            "blues": lambda o: purple_sheet(o, BLUE_SHEET),
            "orange": lambda o: purple_sheet(o, ORANGE_SHEET),
            "tissue": lambda o: tissue_scale_sheet(o),
        }.get(sys.argv[2], lambda o: sheet(sys.argv[2], o))(sys.argv[3])

"""Frames in the style of the paper's own movie
(scripts/make_video.py, Snakefile rule makeVideo).

Its look, as in the script: a black background; the skull
(mesh/standard/surfaces/skull.ply) and the ventricles as silver point clouds;
the arteries as tubes coloured by their perivascular tracer; the tracer in the
whole 3D domain (CSF and brain tissue) as a volume on a 300^3 grid, values
clipped at 2 mmol/l, colour and a linear opacity ramp [0, 0.15] over 0-2
mmol/l, opacity unit distance 0.2 mm, no shading; camera 'xz' with the focal
point 11 mm below the skull centre, zoom 1.4, turning slowly. The cut through
CSF and tissue follows its plotting_utils.clip_plot (both clipped by one
plane, one colour map, the networks as tubes); the time view follows
make_3D_timeview.py (1, 6, 12 and 24 h, white-to-colour maps).

The tracer colour map is one swappable constant, TRACER (XMAS64_TRACER in the
environment, or set_tracer(), swaps it, e.g. for a sheet of the maps), all on the
paper's linear 0-2 mmol/l with opacity ramping up with the value:
  1 "paper"   the paper's movie map, Yellow-Gray-Blue reversed (k3d's
              ParaView maps, paper_cmaps.json), as make_video.py
  2 "t1white" T1 white, the plain clinical look (Gd brightens CSF on T1)
  3 "gold"    gadolinium gold
  4 "lime"    jet mid-band lime, after the jet-coloured tracer overlays of
              clinical gadobutrol MRI studies (Ringstad et al., Brain, 2017;
              JCI Insight, 2018; Valnes et al., Sci Rep, 2020)
  5 "ember"   finale3.py's warm map
On surfaces (cuts, slices, tubes) the map's colour is laid over a grey
context with opacity sqrt(c / 2 mmol/l), so tissue without tracer stays grey.

Inputs as finale3.py: results/extract3/<model>_3d.npz (vertex values in CSF
and tissue, every 10 min to 12 h, hourly to 24 h), results/extract.
"""

import json
import os
from pathlib import Path

import finale3 as G3
import matplotlib
import numpy as np
import pyvista as pv
import transport_frames as T
from PIL import Image

HERE = Path(__file__).resolve().parent
SURF = HERE / "../../external/brain-PVS-SAS-transport/mesh/standard/surfaces"
CACHE = HERE / "results/finale_cache"
P = T.P
SS = T.SS
CLIM = (0.0, 2.0)  # mmol/l, the paper's movie (values above are clipped)
N_VOL = 300  # the paper's grid


def from_k3d(colorlist):
    """As the paper's plot_csf_flow.from_k3d."""
    cm = np.array(colorlist).reshape(-1, 4)[:, 1:]
    return matplotlib.colors.LinearSegmentedColormap.from_list("", cm)


_K3D = json.loads((HERE / "paper_cmaps.json").read_text())


def stops(*cs):
    """A colour map from (position, colour) stops."""
    return matplotlib.colors.LinearSegmentedColormap.from_list("", list(cs))


MAPS = {
    "paper": from_k3d(_K3D["Yellow___Gray___Blue"]).reversed(),
    "t1white": stops(
        (0, "#000000"),
        (0.3, "#3b3833"),
        (0.6, "#a39d90"),
        (0.85, "#e6e1d3"),
        (1, "#ffffff"),
    ),
    "gold": stops(
        (0, "#000000"),
        (0.25, "#3a2e12"),
        (0.5, "#8a6d24"),
        (0.75, "#f1b52f"),
        (0.9, "#f8ea83"),
        (1, "#fbfcda"),
    ),
    "lime": stops(
        (0, "#000000"),
        (0.25, "#14300f"),
        (0.5, "#3f8f2a"),
        (0.75, "#b5d832"),
        (1, "#f6f57a"),
    ),
    "ember": G3.EMBER,
}
NAMES = {
    "paper": "1 paper's movie map",
    "t1white": "2 T1 white",
    "gold": "3 gadolinium gold",
    "lime": "4 jet mid-band lime",
    "ember": "5 ember",
}
VOL_TOP = {"t1white": 0.3}  # volume opacity at 2 mmol/l (the paper: 0.15)
TRACER = os.environ.get("XMAS64_TRACER", "gold")  # the one swappable constant (3: gold)
CTX_TISSUE, CTX_CSF, CTX_TUBE = "#6b7078", "#3c4047", "#5c6169"


def set_tracer(name):
    global TRACER
    TRACER = name


def tracer_cmap():
    return MAPS[TRACER]


def rgb_tracer(c, context):
    """The tracer map over a context colour, opacity sqrt(c / 2 mmol/l)."""
    x = np.clip(np.nan_to_num(np.asarray(c, float)) / CLIM[1], 0, 1)
    a = np.sqrt(x)[:, None]
    col = tracer_cmap()(x)[:, :3]
    base = np.array(matplotlib.colors.to_rgb(context))
    return (255 * ((1 - a) * base + a * col)).astype(np.uint8)


def cb_colors(n=10):
    """Colour bar samples of the tracer map (for video.yml)."""
    cm = tracer_cmap()
    return [matplotlib.colors.to_hex(cm(x)) for x in np.linspace(0, 1, n)]


# --- data --------------------------------------------------------------------------

_V = {}


def volume_weights(n=N_VOL):
    """A regular n^3 image over the whole mesh (as pv.create_grid in the
    script) and, for its points inside the mesh, the containing tetrahedron's
    vertices, barycentric weights and region (CSF or tissue). Cached."""
    if n in _V:
        return _V[n]
    G = G3.grid()
    g = G["grid"]
    img = pv.create_grid(g, dimensions=(n, n, n))
    cache = CACHE / f"vol_full_{n}.npz"
    tet = g.cells.reshape(-1, 5)[:, 1:]
    lab = np.asarray(g.cell_data["label"])
    if cache.exists():
        z = np.load(cache)
        idx, vid, w, csf = z["idx"], z["vid"], z["w"], z["csf"]
    else:
        src = pv.UnstructuredGrid(g.cells, g.celltypes, g.points)
        src.cell_data["cid"] = np.arange(g.n_cells, dtype=np.float64)
        probe = pv.ImageData(
            dimensions=img.dimensions, spacing=img.spacing, origin=img.origin
        ).sample(src, pass_point_data=False, pass_field_data=False)
        ok = np.asarray(probe.point_data["vtkValidPointMask"]).astype(bool)
        cid = np.rint(np.asarray(probe.point_data["cid"])[ok]).astype(np.int64)
        idx = np.flatnonzero(ok).astype(np.int32)
        pts = np.asarray(g.points)
        p = np.asarray(img.points)[idx]
        vid = tet[cid].astype(np.int32)
        w = np.zeros((len(idx), 4), np.float32)
        for a in range(0, len(idx), 1_000_000):
            b = min(a + 1_000_000, len(idx))
            v = pts[vid[a:b]]
            Tm = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], 2)
            lam = np.linalg.solve(Tm, (p[a:b] - v[:, 0])[..., None])[..., 0]
            w[a:b] = np.clip(np.column_stack([1 - lam.sum(1), lam]), 0, 1)
        csf = np.isin(lab[cid], G3.CSF_IDS)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, idx=idx, vid=vid, w=w, csf=csf)
    _V[n] = (img, idx, vid, w, csf)
    return _V[n]


def volume_at(k, t_h, n=N_VOL):
    """Model k's tracer at t_h on the image, clipped at CLIM[1] (as the
    script), zero outside the mesh."""
    img, idx, vid, w, csf = volume_weights(n)
    cc = G3.field("csf", k, t_h)
    cp = G3.field("par", k, t_h)
    s = np.where(csf, (cc[vid] * w).sum(1), (cp[vid] * w).sum(1))
    out = np.zeros(img.n_points, np.float32)
    out[idx] = np.where(low_mask(n), 0.0, np.clip(s, 0.0, CLIM[1]))
    vol = img.copy()
    vol.point_data["c"] = out
    return vol


_LOW = {}


def low_mask(n=N_VOL):
    """Inside voxels below G3.Z_CUT: nothing below the brain (the spinal
    canal trimmed at z = 18 mm, as finale_frames.py and finale3.py)."""
    if n not in _LOW:
        img, idx = volume_weights(n)[:2]
        z = (
            img.origin[2]
            + (idx // (img.dimensions[0] * img.dimensions[1])) * (img.spacing[2])
        )
        _LOW[n] = z < G3.Z_CUT
    return _LOW[n]


_S = {}


def surfaces():
    """The script's skull and ventricle surfaces, the skull trimmed below
    G3.Z_CUT with the canal."""
    if not _S:
        _S["skull"] = G3.above(pv.read(SURF / "skull.ply"))
        _S["vent"] = pv.read(SURF / "ventricles.ply")
    return _S


# --- the paper's movie --------------------------------------------------------------

_CAM = {}


def paper_camera(W, H):
    """The script's camera: 'xz' over the scene's bounds (the volume spans the
    mesh), focal point 11 mm below the skull centre, zoom 1.4."""
    key = (W, H)
    if key not in _CAM:
        img = volume_weights()[0]
        pl = pv.Plotter(off_screen=True, window_size=(W * SS, H * SS))
        pl.add_mesh(pv.Box(img.bounds), opacity=0.0)
        pl.add_mesh(surfaces()["skull"], style="points")
        pl.camera_position = "xz"
        pl.camera.focal_point = np.array(surfaces()["skull"].center) - np.array(
            [0, 0, 0.011]
        )
        pl.camera.zoom(1.4)
        c = pl.camera
        _CAM[key] = (c.position, c.focal_point, c.up, c.view_angle)
        pl.close()
    return _CAM[key]


def set_camera(pl, W, H, az=0.0, el=0.0):
    pos, foc, up, ang = paper_camera(W, H)
    c = pl.camera
    c.position, c.focal_point, c.up, c.view_angle = pos, foc, up, ang
    if az:
        c.Azimuth(az)
    if el:
        c.Elevation(el)
        c.OrthogonalizeViewUp()


def add_points(pl, skull=True, vent=True):
    """The skull and ventricles as silver point clouds (point sizes in
    final-image pixels: ~1 px, as the script at 1200 px)."""
    s = surfaces()
    if skull:
        pl.add_mesh(
            s["skull"],
            style="points",
            point_size=1.0 * SS,
            opacity=0.6,
            color="silver",
            specular=1,
            render_points_as_spheres=True,
        )
    if vent:
        pl.add_mesh(
            s["vent"],
            style="points",
            point_size=1.0 * SS,
            color="silver",
            specular=1,
            render_points_as_spheres=True,
        )


def add_arteries(pl, k, t_h, clip=None, kind="artery"):
    """The arteries as tubes coloured by the periarterial tracer (the
    script: get_tubes(art) with scalars c)."""
    t = G3.above(T.tube(kind))
    if clip is not None:
        t = t.clip(**clip)
    t = t.copy()
    t.point_data["c"] = np.clip(T.conc_at(k, t_h), *CLIM)[
        np.asarray(t.point_data["vid"]).astype(int)
    ]
    if TRACER == "paper":  # the script's own colouring
        pl.add_mesh(
            t, scalars="c", cmap=tracer_cmap(), clim=CLIM, show_scalar_bar=False
        )
    else:  # maps from black: over the grey tube context, as on surfaces
        t.point_data["rgb"] = rgb_tracer(t.point_data["c"], CTX_TUBE)
        pl.add_mesh(t, scalars="rgb", rgb=True, smooth_shading=True)


def add_tracer_volume(pl, k, t_h):
    vol = volume_at(k, t_h)
    if not vol.point_data["c"].max() > 0:  # nothing yet (t = 0): an all-zero
        return None  # volume would render as a filled box (0/0 in pyvista)
    a = pl.add_volume(
        vol,
        scalars="c",
        specular=0.8,
        diffuse=1,
        ambient=0.5,
        cmap=tracer_cmap(),
        opacity=[0, VOL_TOP.get(TRACER, 0.15)],
        clim=CLIM,
        shade=False,
        show_scalar_bar=False,
        opacity_unit_distance=0.0002,
        mapper="gpu",
    )
    a.mapper.SetAutoAdjustSampleDistances(True)
    return a


def movie_view(k, t_h, az=0.0, el=0.0, W=P, H=P, volume=True, arteries=True):
    """One frame of the paper's movie."""
    pl = T.plotter(W, H)
    add_points(pl)
    if arteries:
        add_arteries(pl, k, t_h)
    if volume:
        add_tracer_volume(pl, k, t_h)
    set_camera(pl, W, H, az, el)
    return T.shot(pl)


def clip_view(k, t_h, az=0.0, el=10.0, normal=(0, 1, 0), W=P, H=P, points=True):
    """plotting_utils.clip_plot: CSF and tissue clipped by one plane, one
    colour map, the arteries as tubes (here clipped too), the skull and
    ventricle points behind."""
    G = G3.grid()
    origin = np.array([0.0836, 0.092, 0.1])
    pl = T.plotter(W, H)
    for region, kind, ctx in (("csf", "csf", CTX_CSF), ("par", "par", CTX_TISSUE)):
        s = G[region].copy()
        s.point_data["c"] = np.clip(G3.sub(region, G3.field(kind, k, t_h)), *CLIM)
        cl = G3.above(s.clip(normal=normal, origin=origin, invert=True))
        surf = cl.extract_surface()
        if TRACER == "paper":  # clip_plot's own colouring
            pl.add_mesh(
                surf, scalars="c", cmap=tracer_cmap(), clim=CLIM, show_scalar_bar=False
            )
        else:  # maps from black: over grey, as the other surfaces
            surf.point_data["rgb"] = rgb_tracer(surf.point_data["c"], ctx)
            pl.add_mesh(surf, scalars="rgb", rgb=True)
    add_arteries(pl, k, t_h, clip={"normal": normal, "origin": origin, "invert": True})
    if points:
        add_points(pl, skull=False)
    # a little smaller than the other cuts: clear of the colour bar
    focal, dist = G3.framing([(az, el)], w=int(0.84 * W), h=int(0.84 * H), W=W, H=H)
    G3.cam(pl, focal, dist, az, el)
    return T.shot(pl)


TIMEVIEW = ((1, "#0fa3b1"), (6, "#5fd35f"), (12, "#e59500"), (24, "#d0335a"))


def timeview(k, upto=24.0, az=140.0, W=P, H=P):
    """make_3D_timeview.py on black: the tracer at 1, 6, 12 and 24 h as
    volumes, each in a transparent-to-colour map (the script blends white to
    #002642, #0fa3b1, #e59500, #840032 on white; on black the darkest two
    are lifted), opacity [0, 0.5]."""
    pl = T.plotter(W, H)
    add_points(pl)
    for t_h, col in TIMEVIEW:
        if t_h > upto:
            break
        cm = matplotlib.colors.LinearSegmentedColormap.from_list("", ["black", col])
        pl.add_volume(
            volume_at(k, t_h),
            scalars="c",
            cmap=cm,
            opacity=[0, 0.5],
            clim=CLIM,
            shade=False,
            show_scalar_bar=False,
            opacity_unit_distance=0.005,
            blending="composite",
        )
    set_camera(pl, W, H, az)
    return T.shot(pl)


def tubes_rgb(k, t_h, kind="artery", clip=None):
    t = G3.above(T.tube(kind))
    if clip is not None:
        t = t.clip(**clip)
    t = t.copy()
    c = T.conc_at(k, t_h)[np.asarray(t.point_data["vid"]).astype(int)]
    t.point_data["rgb"] = rgb_tracer(c, CTX_TUBE)
    return t


def halves_paper(t_h, W=P, H=P):
    """Fig. 5: both networks (perivascular tubes), coloured by the
    tracer map, over the skull and ventricle points; finale3.py's framing."""
    import finale_frames as F

    d = T.data()
    pts = np.vstack([d["pts"], np.asarray(surfaces()["skull"].points)])
    focal, dist = F.fit(
        pts,
        [(T.AZ0 - 4, 12.0), (T.AZ0 + 4, 12.0), (T.AZ0, 12.0)],
        960,
        450,
        W,
        H // 2,
    )
    v = F.view_dir(T.AZ0, 12.0)
    right = np.cross(np.array([0.0, 0.0, 1.0]) - v[2] * v, v)
    right /= np.linalg.norm(right)
    tan = np.tan(np.radians(T.VIEW_ANGLE / 2))
    focal = focal - right * T.SHIFT * 2 * tan * dist / (H // 2)
    img = Image.new("RGB", (W, H))
    for k in range(2):
        pl = T.plotter(W, H // 2)
        add_points(pl)
        tb = tubes_rgb(k, t_h, kind="pvs")
        pl.add_mesh(tb, scalars="rgb", rgb=True, smooth_shading=True, specular=0.3)
        F.camera(pl, focal, dist, T.AZ0, 12.0)
        img.paste(T.shot(pl), (0, k * H // 2))
    return img


def cut_view(k, t_h, az=95.0, el=12.0, normal=(1, 0, 0), W=P, H=P, tubes=True):
    """finale3.py's midline cut-away in the tracer map over grey."""
    G = G3.grid()
    origin = np.array([0.0836, 0.092, 0.1])
    pl = T.plotter(W, H)
    for region, kind, ctx in (("csf", "csf", CTX_CSF), ("par", "par", CTX_TISSUE)):
        s = G[region].copy()
        s.point_data["c"] = G3.sub(region, G3.field(kind, k, t_h))
        surf = G3.above(s.clip(normal=normal, origin=origin, invert=True))
        surf = surf.extract_surface()
        surf.point_data["rgb"] = rgb_tracer(surf.point_data["c"], ctx)
        pl.add_mesh(surf, scalars="rgb", rgb=True)
    if tubes:
        clip = {"normal": normal, "origin": origin, "invert": True}
        tb = G3.above(tubes_rgb(k, t_h, kind="pvs", clip=clip))
        pl.add_mesh(tb, scalars="rgb", rgb=True, smooth_shading=True, specular=0.3)
    focal, dist = G3.framing([(az, el)], W=W, H=H)
    G3.cam(pl, focal, dist, az, el)
    return T.shot(pl)


def slice_view(k, t_h, az=92.0, el=16.0, W=P, H=P):
    """finale3.py's last view: the sagittal slice (CSF and tissue) under the
    translucent brain, the perivascular tubes above it."""
    import finale_frames as F

    G = G3.grid()
    origin = np.array([0.0836, 0.092, 0.1])
    nv = (1, 0, 0)
    pl = T.plotter(W, H)
    for region, kind, ctx in (("csf", "csf", CTX_CSF), ("par", "par", CTX_TISSUE)):
        s = G[region].copy()
        s.point_data["c"] = G3.sub(region, G3.field(kind, k, t_h))
        sl = G3.above(s.slice(normal=nv, origin=origin))
        sl.point_data["rgb"] = rgb_tracer(sl.point_data["c"], ctx)
        pl.add_mesh(sl, scalars="rgb", rgb=True, lighting=False)
    upper = F.data()["pial3"].clip(normal=nv, origin=origin, invert=False)
    pl.add_mesh(upper, color="#80858c", opacity=0.12, smooth_shading=True)
    clip = {"normal": nv, "origin": origin, "invert": False}
    tb = G3.above(tubes_rgb(k, t_h, kind="pvs", clip=clip))
    pl.add_mesh(tb, scalars="rgb", rgb=True, smooth_shading=True, specular=0.3)
    focal, dist = G3.framing([(az, el)], W=W, H=H)
    G3.cam(pl, focal, dist, az, el)
    return T.shot(pl)


def csfflow_view(i_frac, W=P, H=P):
    """The CSF production flow as mako streamlines with the faint brain
    (finale_frames.py), the light-blue shell and ventricles replaced by the
    paper's silver skull and ventricle points."""
    import finale_frames as F

    d = F.data()
    sl = F.streamlines()
    az = F.lerp(95.0, 80.0, F.ease(i_frac))
    focal, dist = F.fit(
        np.asarray(d["surf"]["outer"].points),
        [(95.0, 8.0), (80.0, 8.0)],
        940,
        900,
        W,
        H,
    )
    pl = T.plotter(W, H)
    add_points(pl)
    pl.add_mesh(d["pial3"], color=F.BRAIN, opacity=0.12, smooth_shading=True)
    sp = np.asarray(sl.point_data["speed"])
    s = (np.log10(np.clip(sp, F.V_LO, F.V_HI)) - np.log10(F.V_LO)) / np.log10(
        F.V_HI / F.V_LO
    )
    sl.point_data["rgb"] = (255 * F.MAKO(s)[:, :3]).astype(np.uint8)
    a = F.ease(i_frac / 0.4)
    pl.add_mesh(sl, scalars="rgb", rgb=True, smooth_shading=True, opacity=max(a, 0.02))
    F.camera(pl, focal, dist, az, 8.0)
    return T.shot(pl)


def pair_view(t_h, az=60.0, S=720, W=P, H=P):
    """The paper-movie view of both models at t_h on a diagonal
    (baseline top left, faster flow bottom right)."""
    img = Image.new("RGB", (W, H))
    for k, xy in ((0, (0, 0)), (1, (W - S, H - S))):
        v = movie_view(k, t_h, az=az, W=S, H=S)
        m = Image.fromarray(((np.asarray(v).sum(2) > 24) * 255).astype(np.uint8))
        img.paste(v, xy, m)
    return img


# --- phases ---------------------------------------------------------------------

N4 = {
    "model": 120,
    "csfflow": 105,
    "movie": 195,
    "clip": 120,
    "pvsflow": 135,
    "spread": 165,
    "pair": 135,
    "finale": 135,
}
MOVIE_RUN = 165  # frames of the movie's 0-24 h; the rest holds, still turning


def model4(i):
    return G3.model3(i)  # the model card of finale3.py (the light-blue fluid, its key)


def csfflow4(i):
    return csfflow_view(i / (N4["csfflow"] - 1)), {"phase": "csfflow"}


def movie4(i):
    """The paper's movie, baseline, 0-24 h, turning from the front."""
    import finale_frames as F

    x = min(i / (MOVIE_RUN - 1), 1.0)
    t_h = 24.0 * x**1.5
    az = 150.0 * F.ease(i / (N4["movie"] - 1))
    return movie_view(0, t_h, az=az), {"phase": "movie", "stamp": f"{t_h:.1f} h"}


def clip4(i):
    """clip_plot at 24 h: the coronal cut through CSF and tissue."""
    import finale_frames as F

    az = F.lerp(-8.0, 8.0, F.ease(i / (N4["clip"] - 1)))
    return clip_view(0, 24.0, az=az), {"phase": "clip", "stamp": "24 h"}


def pvsflow4(i):
    return G3.pvsflow3(i)


def spread4(i):
    t_h = T.T_SPREAD * min(i / (135 - 1), 1.0)
    info = {"phase": "spread", "stamp": f"{t_h:.1f} h", "labels": T.labels()}
    return halves_paper(t_h), info


def pair4(i):
    import finale_frames as F

    az = F.lerp(50.0, 70.0, F.ease(i / (N4["pair"] - 1)))
    labels = [
        {"text": T.NAMES[0], "xy": [P - 200, P // 5], "alpha": 1.0},
        {"text": T.NAMES[1], "xy": [170, P - 250], "alpha": 1.0},
    ]
    return pair_view(5.0, az=az), {"phase": "pair", "stamp": "5 h", "labels": labels}


def finale4(i):
    """Faster flow at 24 h, still turning (as the paper's hold frames)."""
    import finale_frames as F

    az = F.lerp(140.0, 230.0, F.ease(i / (N4["finale"] - 1)))
    return movie_view(1, 24.0, az=az), {"phase": "finale", "stamp": "24 h"}


MAKE4 = {
    "model": model4,
    "csfflow": csfflow4,
    "movie": movie4,
    "clip": clip4,
    "pvsflow": pvsflow4,
    "spread": spread4,
    "pair": pair4,
    "finale": finale4,
}


def job4(args):
    phase, i, path = args
    img, info = MAKE4[phase](i)
    img.save(path)
    return info


def frames4(out, workers=3, only=None):
    from multiprocessing import Pool

    import finale_frames as F

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    F.data()
    F.streamlines()
    G3.grid()
    volume_weights()
    surfaces()
    jobs, k = [], 0
    for phase in MAKE4:
        for i in range(N4[phase]):
            jobs.append((phase, i, out / f"f{k:04d}.png"))
            k += 1
    meta = out / "frames.json"
    if only:
        info = json.loads(meta.read_text())["frames"]
        todo = [(n, j) for n, j in enumerate(jobs) if j[0] == only]
        with Pool(workers) as pool:
            new = pool.map(job4, [j for _, j in todo], chunksize=4)
        for (n, _), f in zip(todo, new):
            info[n] = f
    else:
        for f in out.glob("f*.png"):
            f.unlink()
        with Pool(workers) as pool:
            info = pool.map(job4, jobs, chunksize=4)
    meta.write_text(json.dumps({"fps": 30, "frames": info, "tracer": TRACER}))
    print("wrote", k, "frames to", out, "tracer map", TRACER)


if __name__ == "__main__":
    import sys

    pv.OFF_SCREEN = True
    if sys.argv[1] == "weights":
        volume_weights()
        print("weights cached")
    elif sys.argv[1] == "preview":  # preview <phase> <0..1> <out.png>
        ph = sys.argv[2]
        img, info = MAKE4[ph](round(float(sys.argv[3]) * (N4[ph] - 1)))
        img.save(sys.argv[4])
        print(info)
    elif sys.argv[1] == "frames":  # frames <out> [workers] [phase]
        frames4(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

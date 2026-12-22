"""Frames of the paper's Results, section by section, and the helpers that
finale3.py to finale5.py build on; from our eX3 re-run (modelA = baseline,
modelA-strongVM = high perivascular flow; 0.5 mmol tracer into the spinal
CSF over 2 h; 24 h).

Inputs:
  results/extract/<model>.npz         from ex3/extract.py: periarterial
      concentration on the network (every 120 s), the pial surface (the
      CSF/parenchyma interface) with the concentration on its CSF side and
      parenchyma side, three slices through the paper's overview origin
      (every 10 min to 12 h, hourly to 24 h)
  results/extract/standard.h5         the volume mesh with its labels
      (1 CSF, 2 parenchyma, 3 lateral ventricles, 4 V3/V4, 5 CSF no flow)
  results/extract/arteries_smooth.vtk the artery network and radii
  results/extract_flow/csf_v_production.h5  the CSF production flow
      (results/csf_flow/sas_flow, P2 velocity on the CSF mesh), copied
  results/extract_flow/pvs_u_{cardiac,vasomotion}.h5  the net periarterial
      velocity per segment (results/pvs_flow_peristaltic), copied

Phases (1080 x 1080 panel frames):
  model     the brain (translucent), its ventricles and the outer CSF
            boundary, the arteries inside their perivascular spaces (Fig. 1)
  csfflow   the CSF production flow as streamlines, speed in mako (Fig. 3A)
  spread3d  0-24 h: the brain surface coloured by the tracer in the CSF next
            to it, camera from the front and below to the side (Fig. 2B)
  tissue    24 h: the left half of the brain surface and the sagittal slice
            through the overview origin, CSF and tissue (Fig. 2C)
  pvsflow   the net periarterial velocity on the network, pulse wave, then
            strong vasomotion, in the calendar's net-flow blues (Fig. 4)
  spread    0-6 h on the network, baseline above, faster flow below (Fig. 5)
  arrival   first arrival on the network, both models (Fig. 5B)
  pvsfirst  5 h: the brain surface and network side by side, both models
            (Fig. 5F-G)
  finale    24 h: the whole brain with its network, a slow turn

Usage: python finale_frames.py frames <out dir> [workers] [phase]
       python finale_frames.py preview <phase> <frac> <out.png>
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pyvista as pv
import seaborn as sns
import transport_frames as T
from PIL import Image

HERE = Path(__file__).resolve().parent
EX = HERE / "results/extract"
FL = HERE / "results/extract_flow"
CACHE = HERE / "results/finale_cache"
FPS = 30
P = T.P
SS = T.SS
N = {
    "model": 120,
    "csfflow": 105,
    "spread3d": 180,
    "tissue": 120,
    "pvsflow": 135,
    "spread": 165,
    "arrival": 120,
    "pvsfirst": 120,
    "finale": 105,
}
SPREAD3D_RUN = 150  # frames of the 0-24 h run; the rest holds 24 h
SPREAD_RUN = 135  # the network spread's 0-6 h; the rest holds
C3_LO, C3_HI = 0.03, 3.0  # mmol/l, log scale for the CSF/brain views
BRAIN = "#6f747d"
VENT = "#4fc0e6"
OUTER = "#9fb6c4"
SLATE = T.SLATE
NET = matplotlib.colors.LinearSegmentedColormap.from_list(  # net mean flow: N1
    "net_ice", ["#1c2a4a", "#1f4c8a", "#2f74c0", "#5aa3e0", "#9fd0f2", "#e6f5ff"]
)
U_LO, U_HI = 0.1e-6, 60e-6  # m/s, log scale of the net periarterial velocity
MAKO = matplotlib.colors.ListedColormap(
    sns.color_palette("mako", as_cmap=True)(np.linspace(0.25, 1.0, 256))
)
V_LO, V_HI = 1e-6, 1e-3  # m/s, log scale of the CSF speed

_D = {}


def view_dir(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def fit(points, views, w_px, h_px, W, H):
    """Focal point and distance so that points fit w_px x h_px of a W x H
    window at every (az, el) in views (the last view centred)."""
    tan = np.tan(np.radians(T.VIEW_ANGLE / 2))
    dist, focal = 0.0, points.mean(0)
    for az, el in views:
        d = view_dir(az, el)
        up = np.array([0.0, 0.0, 1.0]) - d[2] * d
        up /= np.linalg.norm(up)
        right = np.cross(up, d)
        f, D = points.mean(0), 0.5
        for _ in range(6):
            q = points - (f + D * d)
            z = -(q @ d)
            u, v = (q @ right) / z / tan * H / 2, (q @ up) / z / tan * H / 2
            k = max((u.max() - u.min()) / w_px, (v.max() - v.min()) / h_px)
            f = f + right * (u.max() + u.min()) / 2 * 2 * tan * D / H
            f = f + up * (v.max() + v.min()) / 2 * 2 * tan * D / H
            D *= k
        dist = max(dist, D)
        focal = f
    return focal, dist


def camera(pl, focal, dist, az, el):
    pl.camera.focal_point = tuple(focal)
    pl.camera.position = tuple(focal + dist * view_dir(az, el))
    pl.camera.up = (0.0, 0.0, 1.0)
    pl.camera.view_angle = T.VIEW_ANGLE
    pl.renderer.ResetCameraClippingRange()


def ease(x):
    return T.ease(x)


def lerp(a, b, w):
    return a + (b - a) * w


# --- data ---------------------------------------------------------------------


def mesh_surfaces():
    """Ventricle walls and the outer CSF boundary from the volume mesh
    (cached)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / "surfaces.npz"
    if not cache.exists():
        with h5py.File(EX / "standard.h5", "r") as h:
            pts = h["MeshFunction/0/mesh/geometry"][:]
            tets = h["MeshFunction/0/mesh/topology"][:].astype(np.int64)
            lab = h["MeshFunction/0/values"][:, 0]
        local = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
        f = np.sort(tets[:, local].reshape(-1, 3), axis=1)
        cell = np.repeat(np.arange(len(tets)), 4)
        key = np.lexsort(f.T[::-1])
        f, cell = f[key], cell[key]
        same = np.zeros(len(f), bool)
        same[:-1] = np.all(f[1:] == f[:-1], axis=1)
        dup = same.copy()
        dup[1:] |= same[:-1]
        outer = f[~dup]  # faces on one cell only: the domain boundary
        i = np.where(same)[0]
        la, lb = lab[cell[i]], lab[cell[i + 1]]
        vent = np.isin(la, (3, 4)) != np.isin(lb, (3, 4))
        vfaces = f[i[vent]]
        out = {}
        for name, faces in (("outer", outer), ("vent", vfaces)):
            used, inv = np.unique(faces, return_inverse=True)
            out[f"{name}_points"] = pts[used].astype(np.float32)
            out[f"{name}_faces"] = inv.reshape(-1, 3).astype(np.int32)
        np.savez_compressed(cache, **out)
    z = np.load(cache)
    surf = {}
    for name in ("outer", "vent"):
        s = pv.PolyData(
            z[f"{name}_points"],
            np.column_stack([np.full(len(z[f"{name}_faces"]), 3), z[f"{name}_faces"]]),
        )
        surf[name] = s.smooth_taubin(n_iter=20, pass_band=0.1)
    return surf


def pial():
    """The pial surface of the extracts (CSF/parenchyma interface, with
    per-vertex values), smoothed for display without changing its vertices,
    the brainstem below the cerebellum left out."""
    z = np.load(EX / "modelA.npz")
    p = z["pial_points"].astype(float)
    f = z["pial_faces"].astype(np.int64)
    s = pv.PolyData(p, np.column_stack([np.full(len(f), 3), f]))
    s = s.smooth_taubin(n_iter=20, pass_band=0.1)
    q = np.asarray(s.points)
    xm = np.median(q[:, 0])
    low = (q[:, 2] < 0.018) & (np.abs(q[:, 0] - xm) < 0.022)
    keep = ~low[f].all(1)
    return pv.PolyData(q, np.column_stack([np.full(keep.sum(), 3), f[keep]]))


def data():
    if _D:
        return _D
    d = T.data()
    _D.update(d)
    _D["pial3"] = pial()
    _D["xm"] = float(np.median(np.asarray(_D["pial3"].points)[:, 0]))
    _D["surf"] = mesh_surfaces()
    _D["csf"], _D["par"] = [], []
    for m in T.MODELS:
        z = np.load(EX / f"{m}.npz")
        _D["st"] = z["slice_t"] / 3600
        _D["csf"].append(z["c_pial_csf"])
        _D["par"].append(z["c_pial_par"])
        if m == "modelA":
            _D["sag"] = {k: z[f"sagittal_{k}"] for k in ("c", "label", "axes", "u0")}
            _D["origin"] = z["origin"]
            _D["pix"] = float(z["pix"])
    # net periarterial velocity per segment -> per network vertex
    _D["u"] = {}
    for name in ("cardiac", "vasomotion"):
        with h5py.File(FL / f"pvs_u_{name}.h5", "r") as h:
            g = h["u/u_0"]
            pts = g["mesh/geometry"][:]
            lines = g["mesh/topology"][:].astype(np.int64)
            cells = g["cells"][:, 0].astype(np.int64)
            u = np.empty(len(cells))
            u[cells] = g["vector"][:, 0][g["cell_dofs"][:, 0]]
        assert len(pts) == len(_D["pts"])
        s = np.bincount(
            lines.ravel(), weights=np.repeat(np.abs(u), 2), minlength=len(pts)
        )
        n = np.bincount(lines.ravel(), minlength=len(pts))
        _D["u"][name] = s / np.maximum(n, 1)
    return _D


def conc3(kind, k, t_h):
    """CSF-side ('csf') or parenchyma-side ('par') surface concentration of
    model k at t_h, linear between the saved times."""
    d = data()
    st = d["st"]
    j = int(np.clip(np.searchsorted(st, t_h) - 1, 0, len(st) - 2))
    w = float(np.clip((t_h - st[j]) / (st[j + 1] - st[j]), 0, 1))
    a = d[kind][k][j].astype(float)
    b = d[kind][k][j + 1].astype(float)
    return np.nan_to_num((1 - w) * a + w * b, nan=0.0)


def rgb_c3(c):
    s = (np.log10(np.clip(c, C3_LO, C3_HI)) - np.log10(C3_LO)) / np.log10(C3_HI / C3_LO)
    rgb = T.TRACER(s)[:, :3]
    rgb[c <= C3_LO] = matplotlib.colors.to_rgb(BRAIN)
    return (255 * rgb).astype(np.uint8)


def rgb_u(u):
    s = (np.log10(np.clip(u, U_LO, U_HI)) - np.log10(U_LO)) / np.log10(U_HI / U_LO)
    return (255 * NET(s)[:, :3]).astype(np.uint8)


def streamlines():
    """CSF production flow streamlines (cached as a .vtk)."""
    cache = CACHE / "csf_streamlines.vtk"
    if cache.exists():
        return pv.read(cache)
    with h5py.File(FL / "csf_v_production.h5", "r") as h:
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
    rng = np.random.default_rng(1)
    # seeds: cells weighted by speed so that the faster paths are found
    cc = grid.cell_centers().points
    sp = np.linalg.norm(v[topo].mean(1), axis=1)
    w = np.sqrt(sp)
    w /= w.sum()
    seeds = pv.PolyData(cc[rng.choice(len(cc), 700, replace=False, p=w)])
    sl = grid.streamlines_from_source(
        seeds,
        vectors="v",
        integration_direction="both",
        max_steps=4000,
        initial_step_length=0.5,
        step_unit="cl",
        terminal_speed=1e-9,
    )
    sl = sl.tube(radius=2.5e-4, n_sides=8)
    sl.save(cache)
    return sl


# --- shared drawing -------------------------------------------------------------


def plotter(W=P, H=P):
    return T.plotter(W, H)


def shot(pl):
    return T.shot(pl)


VIEW_MODEL = [(35.0, 12.0), (5.0, 12.0)]


def add_network(pl, rgb=None, color=None, opacity=1.0, kind="pvs"):
    t = T.tube(kind)
    if rgb is not None:
        t.point_data["rgb"] = rgb[t.point_data["vid"]]
        pl.add_mesh(
            t,
            scalars="rgb",
            rgb=True,
            smooth_shading=True,
            specular=0.25,
            opacity=opacity,
        )
    else:
        pl.add_mesh(t, color=color, smooth_shading=True, specular=0.3, opacity=opacity)


# --- phases ----------------------------------------------------------------------


def model_frame(i):
    d = data()
    x = ease(i / (N["model"] - 1))
    az, el = lerp(55.0, 20.0, x), lerp(18.0, 10.0, x)
    pts = np.vstack([d["surf"]["outer"].points, d["pts"]])
    focal, dist = fit(pts, [(55.0, 18.0), (20.0, 10.0)], 960, 960, P, P)
    pl = plotter()
    pl.add_mesh(d["surf"]["outer"], color=OUTER, opacity=0.06, smooth_shading=True)
    pl.add_mesh(
        d["pial3"], color=BRAIN, opacity=0.18, smooth_shading=True, specular=0.2
    )
    pl.add_mesh(d["surf"]["vent"], color=VENT, opacity=0.55, smooth_shading=True)
    add_network(pl, color=T.ARTERY, kind="artery")
    add_network(pl, color=T.SLEEVE, opacity=0.3)
    camera(pl, focal, dist, az, el)
    return shot(pl), {"phase": "model"}


def csfflow_frame(i):
    d = data()
    sl = streamlines()
    x = i / (N["csfflow"] - 1)
    az = lerp(95.0, 80.0, ease(x))  # from the side (+x is lateral)
    focal, dist = fit(
        np.asarray(d["surf"]["outer"].points),
        [(95.0, 8.0), (80.0, 8.0)],
        940,
        940,
        P,
        P,
    )
    pl = plotter()
    pl.add_mesh(d["pial3"], color=BRAIN, opacity=0.12, smooth_shading=True)
    pl.add_mesh(d["surf"]["vent"], color="#cfd8dc", opacity=0.12, smooth_shading=True)
    sp = np.asarray(sl.point_data["speed"])
    s = (np.log10(np.clip(sp, V_LO, V_HI)) - np.log10(V_LO)) / np.log10(V_HI / V_LO)
    sl.point_data["rgb"] = (255 * MAKO(s)[:, :3]).astype(np.uint8)
    a = ease(x / 0.4)
    pl.add_mesh(sl, scalars="rgb", rgb=True, smooth_shading=True, opacity=max(a, 0.02))
    camera(pl, focal, dist, az, 8.0)
    return shot(pl), {"phase": "csfflow"}


def spread3d_frame(i):
    d = data()
    x = min(i / (SPREAD3D_RUN - 1), 1.0)
    t_h = 24.0 * x**1.6  # slower early, when the tracer rises
    cam = ease(i / (N["spread3d"] - 1))
    az, el = lerp(15.0, 60.0, cam), lerp(-18.0, 28.0, cam)
    focal, dist = fit(
        np.asarray(d["pial3"].points),
        [(15.0, -18.0), (60.0, 28.0), (40.0, 5.0)],
        900,
        900,
        P,
        P,
    )
    s = d["pial3"].copy()
    s.point_data["rgb"] = rgb_c3(conc3("csf", 0, t_h))
    pl = plotter()
    pl.add_mesh(s, scalars="rgb", rgb=True, smooth_shading=True, specular=0.15)
    camera(pl, focal, dist, az, el)
    return shot(pl), {"phase": "spread3d", "stamp": f"{t_h:.1f} h"}


def sagittal_rgba():
    """The sagittal slice at 24 h as an RGBA image: tracer (log, gold) in
    CSF and tissue, transparent outside the mesh, a thin light pial line."""
    d = data()
    j = int(np.argmin(np.abs(d["st"] - 24.0)))
    c = d["sag"]["c"][j].astype(float)
    lab = d["sag"]["label"]
    rgb = np.zeros(c.shape + (4,), np.uint8)
    inside = lab > 0
    flat = rgb_c3(np.nan_to_num(c.ravel(), nan=0.0)).reshape(c.shape + (3,))
    rgb[..., :3] = flat
    rgb[..., 3] = np.where(inside, 255, 0)
    # tissue darker grey where no tracer, CSF darker still
    none = np.nan_to_num(c) <= C3_LO
    rgb[none & (lab == 2), :3] = (88, 92, 100)
    rgb[none & np.isin(lab, (1, 3, 4, 5)), :3] = (40, 46, 54)
    par = lab == 2
    edge = np.zeros_like(par)
    edge[1:-1, 1:-1] = par[1:-1, 1:-1] & ~(
        par[:-2, 1:-1] & par[2:, 1:-1] & par[1:-1, :-2] & par[1:-1, 2:]
    )
    rgb[edge, :3] = (220, 220, 220)
    # nothing below the brain: drop the slice below z = 18 mm (the spinal
    # canal and lower brainstem, as the brain surface's own trim)
    z0 = d["sag"]["u0"][1]
    zrow = z0 + np.arange(c.shape[0]) * d["pix"]
    rgb[zrow < 0.018, :, 3] = 0
    return np.flipud(rgb)  # rows: z up


def tissue_frame(i):
    d = data()
    x = ease(i / (N["tissue"] - 1))
    az = lerp(112.0, 96.0, x)  # from +x, looking at the cut face of the left half
    xm = float(d["origin"][0])
    s = d["pial3"].copy()
    s.point_data["rgb"] = rgb_c3(conc3("csf", 0, 24.0))
    half = s.clip(normal=(1, 0, 0), origin=(xm, 0, 0), invert=True)  # keep x < xm
    img = sagittal_rgba()
    _a, _b = d["sag"]["axes"]  # the sagittal axes (not needed here)
    u0 = d["sag"]["u0"]
    pix = d["pix"]
    hgt, wid = img.shape[:2]
    y0, z0 = u0[0] - pix / 2, u0[1] - pix / 2
    y1, z1 = y0 + wid * pix, z0 + hgt * pix
    plane = pv.Plane(
        center=(xm + 1e-4, (y0 + y1) / 2, (z0 + z1) / 2),
        direction=(1, 0, 0),
        i_size=y1 - y0,
        j_size=z1 - z0,
        i_resolution=1,
        j_resolution=1,
    )
    pts = np.vstack([np.asarray(half.points)])
    focal, dist = fit(pts, [(112.0, 10.0), (96.0, 10.0)], 920, 920, P, P)
    pl = plotter()
    pl.add_mesh(half, scalars="rgb", rgb=True, smooth_shading=True, specular=0.1)
    tex = pv.Texture(img)
    plane.texture_map_to_plane(inplace=True)
    pl.add_mesh(plane, texture=tex, lighting=False)
    camera(pl, focal, dist, az, 10.0)
    return shot(pl), {"phase": "tissue", "stamp": "24 h"}


def pvsflow_frame(i):
    d = data()
    x = i / (N["pvsflow"] - 1)
    w = ease((x - 0.45) / 0.15)
    u = (1 - w) * np.log10(np.clip(d["u"]["cardiac"], U_LO, U_HI)) + w * np.log10(
        np.clip(d["u"]["vasomotion"], U_LO, U_HI)
    )
    az = T.AZ0 + 6 * np.sin(2 * np.pi * x)
    focal, dist = fit(
        d["pts"], [(T.AZ0 - 6, 12.0), (T.AZ0 + 6, 12.0), (T.AZ0, 12.0)], 940, 900, P, P
    )
    pl = plotter()
    pl.add_mesh(d["pial3"], color=BRAIN, opacity=0.06, smooth_shading=True)
    add_network(pl, rgb=rgb_u(10**u))
    camera(pl, focal, dist, az, 12.0)
    name = (
        "pulse wave, up to 7.5 µm/s" if w < 0.5 else "strong vasomotion, up to 60 µm/s"
    )
    lab = [{"text": name, "xy": [P // 2, P - 60]}]
    return shot(pl), {"phase": "pvsflow", "labels": lab}


def spread_frame(i):
    t_h = T.T_SPREAD * min(i / (SPREAD_RUN - 1), 1.0)
    img = T.halves(lambda k: T.rgb_conc(T.conc_at(k, t_h)), T.AZ0)
    return img, {"phase": "spread", "stamp": f"{t_h:.1f} h", "labels": T.labels()}


def arrival_frame(i):
    d = data()
    az = T.AZ0 + T.WOBBLE * np.sin(2 * np.pi * i / (N["arrival"] - 1) - np.pi / 2) * 0.5
    img = T.halves(lambda k: T.rgb_arrive(d["fta"][k]), az)
    return img, {"phase": "arrival", "labels": T.labels()}


def pvsfirst_frame(i):
    """5 h, both models: the brain surface (tracer in the CSF next to it)
    with the network on it, from the left side (the MCA in the Sylvian
    fissure)."""
    d = data()
    t_h = 5.0
    az = 280.0 + 6 * np.sin(2 * np.pi * i / (N["pvsfirst"] - 1))
    pts = np.asarray(d["pial3"].points)
    focal, dist = fit(
        pts, [(274.0, 12.0), (286.0, 12.0), (280.0, 12.0)], 1000, 520, P, P // 2
    )
    img = Image.new("RGB", (P, P))
    for k in range(2):
        s = d["pial3"].copy()
        s.point_data["rgb"] = rgb_c3(conc3("csf", k, t_h))
        pl = plotter(P, P // 2)
        pl.add_mesh(s, scalars="rgb", rgb=True, smooth_shading=True, specular=0.1)
        add_network(pl, rgb=T.rgb_conc(T.conc_at(k, t_h)), kind="pvs")
        camera(pl, focal, dist, az, 12.0)
        img.paste(shot(pl), (0, k * P // 2))
    return img, {"phase": "pvsfirst", "stamp": "5 h", "labels": T.labels()}


def finale_frame(i):
    d = data()
    x = ease(i / (N["finale"] - 1))
    az, el = lerp(330.0, 390.0, x), lerp(38.0, 26.0, x)
    focal, dist = fit(
        np.asarray(d["pial3"].points),
        [(330.0, 38.0), (360.0, 32.0), (390.0, 26.0)],
        960,
        960,
        P,
        P,
    )
    s = d["pial3"].copy()
    s.point_data["rgb"] = rgb_c3(conc3("csf", 1, 24.0))
    pl = plotter()
    pl.add_mesh(s, scalars="rgb", rgb=True, smooth_shading=True, specular=0.15)
    add_network(pl, rgb=T.rgb_conc(T.conc_at(1, 24.0 - 1e-6)))
    camera(pl, focal, dist * 1.03, az, el)
    return shot(pl), {"phase": "finale"}


MAKE = {
    "model": model_frame,
    "csfflow": csfflow_frame,
    "spread3d": spread3d_frame,
    "tissue": tissue_frame,
    "pvsflow": pvsflow_frame,
    "spread": spread_frame,
    "arrival": arrival_frame,
    "pvsfirst": pvsfirst_frame,
    "finale": finale_frame,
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
    streamlines()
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
    pv.OFF_SCREEN = True
    if sys.argv[1] == "preview":
        phase = sys.argv[2]
        img, info = MAKE[phase](round(float(sys.argv[3]) * (N[phase] - 1)))
        img.save(sys.argv[4])
        print(info)
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

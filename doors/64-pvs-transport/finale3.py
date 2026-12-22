"""Frames with the paper's own visual ideas (scripts/plotting_utils.py
clip_plot, isosurf_plot, detail_plot; make_3D_timeview.py: volume rendering
with an opacity ramp, camera 'xz' + azimuth 140, skull and ventricles as
context) applied to our re-run's fields.

The tracer has one shared warm map everywhere (CSF, brain tissue, the
perivascular tubes): EMBER, log scale C_LO-C_HI mmol/l, low concentrations
fading out. Concentrations are the model's own (in the tissue: the
concentration in its extracellular fluid, as computed).

Inputs: results/extract3/<model>_3d.npz (ex3/extract3d.py: vertex values in
CSF and parenchyma, every 10 min to 12 h, hourly to 24 h), results/extract
(network concentrations, standard.h5 mesh and labels, arteries).
"""

from pathlib import Path

import finale_frames as F
import h5py
import matplotlib
import numpy as np
import pyvista as pv
import transport_frames as T

HERE = Path(__file__).resolve().parent
EX3 = HERE / "results/extract3"
CACHE = HERE / "results/finale_cache"
P = T.P
EMBER = matplotlib.colors.LinearSegmentedColormap.from_list(
    "ember",
    ["#140606", "#5a0f0f", "#a3261a", "#e0661f", "#f2a93b", "#f7d37a", "#fbf0d4"],
)
C_LO, C_HI = 0.03, 5.0  # mmol/l, log
CSF_IDS, PAR_ID = (1, 3, 4, 5), 2
SAS_BLUE = F.VENT  # the subarachnoid space and ventricles: light blue, as cards 1-3
TISSUE = "#6b7078"  # brain tissue without tracer
_G = {}


def lognorm(c):
    return np.clip(
        (np.log10(np.clip(c, C_LO, C_HI)) - np.log10(C_LO)) / np.log10(C_HI / C_LO),
        0,
        1,
    )


Z_CUT = 0.018  # nothing below the brain: the spinal canal is trimmed at z = 18 mm
TUBE_LOW = "#5c6169"  # perivascular tubes without tracer: faint grey context


def above(m):
    """The part of a mesh above Z_CUT."""
    return m.clip(normal=(0, 0, 1), origin=(0, 0, Z_CUT), invert=False)


def rgb_ember(c, below=None):
    rgb = EMBER(lognorm(c))[:, :3]
    if below is not None:
        rgb[c <= C_LO] = matplotlib.colors.to_rgb(below)
    return (255 * rgb).astype(np.uint8)


def grid():
    """The volume mesh (1.29 M tets) with labels, and both models' vertex
    fields (CSF side and parenchyma side)."""
    if _G:
        return _G
    with h5py.File(HERE / "results/extract/standard.h5", "r") as h:
        pts = h["MeshFunction/0/mesh/geometry"][:]
        tets = h["MeshFunction/0/mesh/topology"][:].astype(np.int64)
        lab = h["MeshFunction/0/values"][:, 0].astype(np.int8)
    g = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, pts)
    g.cell_data["label"] = lab
    _G["grid"] = g
    _G["csf"] = g.extract_cells(np.isin(lab, CSF_IDS))
    _G["par"] = g.extract_cells(lab == PAR_ID)
    _G["models"] = []
    for m in T.MODELS:
        z = np.load(EX3 / f"{m}_3d.npz")
        assert np.allclose(z["points"], pts, atol=1e-6)
        _G["t"] = z["t"] / 3600
        _G["models"].append({"csf": z["c_csf"], "par": z["c_par"]})
    return _G


def field(kind, k, t_h):
    """Vertex values of model k, kind 'csf' or 'par', at t_h (linear in
    time between saved outputs)."""
    G = grid()
    st = G["t"]
    j = int(np.clip(np.searchsorted(st, t_h) - 1, 0, len(st) - 2))
    w = float(np.clip((t_h - st[j]) / (st[j + 1] - st[j]), 0, 1))
    a = G["models"][k][kind][j].astype(np.float32)
    b = G["models"][k][kind][j + 1].astype(np.float32)
    return np.nan_to_num((1 - w) * a + w * b, nan=0.0)


def sub(region, values):
    """Values on a sub-grid (extract_cells keeps the original point ids)."""
    G = grid()
    s = G[region]
    return values[np.asarray(s.point_data["vtkOriginalPointIds"])]


_IMG = {}


def volume_image(n=150):
    """Probe weights of a regular n^3 image over the CSF cells (cached)."""
    if n in _IMG:
        return _IMG[n]
    G = grid()
    csf = G["csf"]
    lo, hi = np.asarray(csf.bounds).reshape(3, 2).T
    spacing = (hi - lo) / (n - 1)
    img = pv.ImageData(dimensions=(n, n, n), spacing=spacing, origin=lo)
    p = img.points
    cache = CACHE / f"vol_weights_{n}.npz"
    if cache.exists():
        z = np.load(cache)
        cell, wts = z["cell"], z["w"]
    else:
        cell = csf.find_containing_cell(p)
        inside = cell >= 0
        tet = csf.cells.reshape(-1, 5)[:, 1:]
        v = np.asarray(csf.points)[tet[cell[inside]]]
        Tm = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], axis=2)
        lam = np.linalg.solve(Tm, (p[inside] - v[:, 0])[..., None])[..., 0]
        wts = np.zeros((len(p), 4), np.float32)
        wts[inside] = np.column_stack([1 - lam.sum(1), lam])
        np.savez_compressed(cache, cell=cell, w=wts)
    tet = csf.cells.reshape(-1, 5)[:, 1:]
    ids = np.asarray(csf.point_data["vtkOriginalPointIds"])
    vid = np.full((len(p), 4), 0, np.int64)
    inside = cell >= 0
    vid[inside] = ids[tet[cell[inside]]]
    _IMG[n] = (img, vid, wts, inside)
    return _IMG[n]


def volume_at(k, t_h, n=150):
    img, vid, wts, inside = volume_image(n)
    v = field("csf", k, t_h)
    s = (v[vid] * wts).sum(1)
    s[~inside] = 0.0
    out = img.copy()
    out.point_data["c"] = lognorm(np.maximum(s, 1e-9)).astype(np.float32)
    out.point_data["c"][~inside] = 0.0
    return out


def add_tubes(pl, k, t_h, below=TUBE_LOW, kind="pvs", opacity=1.0):
    t = T.tube(kind)
    c = T.conc_at(k, t_h)
    t.point_data["rgb"] = rgb_ember(c, below=below)[t.point_data["vid"]]
    pl.add_mesh(
        t, scalars="rgb", rgb=True, smooth_shading=True, specular=0.3, opacity=opacity
    )


def context(pl, skull=0.12, vent=0.3, brain=0.0):
    """The fluid spaces in light blue: the outer CSF boundary as a translucent
    shell (the subarachnoid space lies between it and the brain), the
    ventricles; optionally the brain surface in grey."""
    d = F.data()
    if skull > 0:
        pl.add_mesh(
            d["surf"]["outer"], color=SAS_BLUE, opacity=skull, smooth_shading=True
        )
    if vent > 0:
        pl.add_mesh(
            d["surf"]["vent"], color=SAS_BLUE, opacity=vent, smooth_shading=True
        )
    if brain > 0:
        pl.add_mesh(d["pial3"], color="#80858c", opacity=brain, smooth_shading=True)


def cam(pl, focal, dist, az, el):
    F.camera(pl, focal, dist, az, el)


def framing(views, w=None, h=None, W=P, H=P):
    """Fit the outer CSF boundary to ~89 % of a W x H window (~95 % of a
    half-height one)."""
    d = F.data()
    pts = np.asarray(d["surf"]["outer"].points)
    pts = pts[pts[:, 2] >= Z_CUT]  # framed without the spinal canal
    f = 0.95 if H < W else 0.89
    return F.fit(pts, views, w or int(f * W), h or int(f * H), W, H)


# --- views ------------------------------------------------------------------------


def view_volume(
    t_h,
    k=0,
    az=140.0,
    el=10.0,
    opacity_max=0.5,
    tubes=True,
    vent=0.3,
    sas=0.12,
    brain=0.1,
    W=P,
    H=P,
):
    """make_3D_timeview's look: the CSF tracer as a volume with an opacity
    ramp, the perivascular tubes, skull and ventricles faint."""
    focal, dist = framing([(az, el)], W=W, H=H)
    pl = T.plotter(W, H)
    context(pl, skull=sas, vent=vent, brain=brain)
    vol = volume_at(k, t_h)
    pl.add_volume(
        vol,
        scalars="c",
        cmap=EMBER,
        clim=(0, 1),
        opacity=[0.0, 0.0, 0.15 * opacity_max, 0.5 * opacity_max, opacity_max],
        opacity_unit_distance=0.004,
        show_scalar_bar=False,
        shade=False,
    )
    if tubes:
        add_tubes(pl, k, t_h)
    cam(pl, focal, dist, az, el)
    return T.shot(pl)


def view_isosurf(
    t_h, k=0, az=140.0, el=10.0, levels=(0.1, 0.3, 1.0, 3.0), sas=0.12, W=P, H=P
):
    """isosurf_plot's look: tracer isosurfaces in the CSF at opacity 0.75
    with the network."""
    G = grid()
    focal, dist = framing([(az, el)], W=W, H=H)
    pl = T.plotter(W, H)
    context(pl, skull=sas, vent=0.3, brain=0.1)
    csf = G["csf"].copy()
    csf.point_data["c"] = sub("csf", field("csf", k, t_h))
    cont = csf.contour(list(levels), scalars="c")
    if cont.n_points:
        cont.point_data["rgb"] = rgb_ember(np.asarray(cont.point_data["c"]))
        pl.add_mesh(
            cont.smooth(30), scalars="rgb", rgb=True, opacity=0.75, smooth_shading=True
        )
    add_tubes(pl, k, t_h)
    cam(pl, focal, dist, az, el)
    return T.shot(pl)


def view_cutaway(t_h, k=0, az=95.0, el=12.0, normal=(1, 0, 0), W=P, H=P, tubes=True):
    """clip_plot's look: CSF and parenchyma clipped together, their cut faces
    coloured by the tracer, with the perivascular tubes of the kept half."""
    G = grid()
    origin = (
        np.array(F.data()["origin"])
        if "origin" in F.data()
        else np.array([0.0836, 0.092, 0.1])
    )
    pl = T.plotter(W, H)
    for region, kind in (("csf", "csf"), ("par", "par")):
        s = G[region].copy()
        s.point_data["c"] = sub(region, field(kind, k, t_h))
        cl = above(s.clip(normal=normal, origin=origin, invert=True))
        surf = cl.extract_surface()
        surf.point_data["rgb"] = rgb_ember(
            np.asarray(surf.point_data["c"]),
            below=(SAS_BLUE if region == "csf" else TISSUE),
        )
        pl.add_mesh(
            surf,
            scalars="rgb",
            rgb=True,
            smooth_shading=False,
            opacity=1.0 if region == "par" else 0.9,
        )
    if tubes:
        t = above(T.tube("pvs").clip(normal=normal, origin=origin, invert=True))
        c = T.conc_at(k, t_h)
        t.point_data["rgb"] = rgb_ember(c, below=TUBE_LOW)[t.point_data["vid"]]
        pl.add_mesh(t, scalars="rgb", rgb=True, smooth_shading=True, specular=0.3)
    focal, dist = framing([(az, el)], W=W, H=H)
    cam(pl, focal, dist, az, el)
    return T.shot(pl)


def view_slice_brain(t_h, k=0, normal="z", az=140.0, el=35.0, W=P, H=P):
    """A tissue slice (CSF and parenchyma) under the translucent brain, the
    perivascular tubes above it: PVS and brain fields together."""
    G = grid()
    origin = np.array([0.0836, 0.092, 0.1])
    nv = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[normal]
    pl = T.plotter(W, H)
    for region, kind in (("csf", "csf"), ("par", "par")):
        s = G[region].copy()
        s.point_data["c"] = sub(region, field(kind, k, t_h))
        sl = above(s.slice(normal=nv, origin=origin))
        sl.point_data["rgb"] = rgb_ember(
            np.asarray(sl.point_data["c"]),
            below=(SAS_BLUE if region == "csf" else TISSUE),
        )
        pl.add_mesh(sl, scalars="rgb", rgb=True, lighting=False)
    d = F.data()
    upper = d["pial3"].clip(normal=nv, origin=origin, invert=False)
    pl.add_mesh(upper, color="#80858c", opacity=0.12, smooth_shading=True)
    t = above(T.tube("pvs").clip(normal=nv, origin=origin, invert=False))
    c = T.conc_at(k, t_h)
    t.point_data["rgb"] = rgb_ember(c, below=TUBE_LOW)[t.point_data["vid"]]
    pl.add_mesh(t, scalars="rgb", rgb=True, smooth_shading=True, specular=0.3)
    focal, dist = framing([(az, el)], W=W, H=H)
    cam(pl, focal, dist, az, el)
    return T.shot(pl)


# --- phases ---------------------------------------------------------------------

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
N3 = {
    "model": 120,
    "csfflow": 105,
    "cut": 195,
    "tissue": 120,
    "pvsflow": 135,
    "spread": 165,
    "pvsfirst": 135,
    "finale": 135,
}
CUT_RUN = 165  # frames of the cut-away's 0-24 h; the rest holds


def key(
    img,
    text="fluid around and inside the brain (subarachnoid space, ventricles)",
    y=None,
):
    """A small light-blue key, once per card that needs it."""
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 24)
    y = img.height - 46 if y is None else y
    d.rectangle([30, y, 58, y + 24], fill=SAS_BLUE)
    d.text((70, y - 1), text, font=f, fill=(225, 225, 225))
    return img


def model3(i):
    d = F.data()
    x = F.ease(i / (N3["model"] - 1))
    az, el = F.lerp(55.0, 20.0, x), F.lerp(18.0, 10.0, x)
    pts = np.vstack([d["surf"]["outer"].points, d["pts"]])
    focal, dist = F.fit(pts, [(55.0, 18.0), (20.0, 10.0)], 960, 900, P, P)
    pl = T.plotter(P, P)
    pl.add_mesh(d["surf"]["outer"], color=SAS_BLUE, opacity=0.10, smooth_shading=True)
    pl.add_mesh(
        d["pial3"], color=F.BRAIN, opacity=0.22, smooth_shading=True, specular=0.2
    )
    pl.add_mesh(d["surf"]["vent"], color=SAS_BLUE, opacity=0.55, smooth_shading=True)
    F.add_network(pl, color=T.ARTERY, kind="artery")
    F.add_network(pl, color=T.SLEEVE, opacity=0.3)
    F.camera(pl, focal, dist, az, el)
    return key(T.shot(pl)), {"phase": "model"}


def csfflow3(i):
    d = F.data()
    sl = F.streamlines()
    x = i / (N3["csfflow"] - 1)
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
    pl.add_mesh(d["surf"]["outer"], color=SAS_BLUE, opacity=0.07, smooth_shading=True)
    pl.add_mesh(d["pial3"], color=F.BRAIN, opacity=0.12, smooth_shading=True)
    pl.add_mesh(d["surf"]["vent"], color=SAS_BLUE, opacity=0.15, smooth_shading=True)
    sp = np.asarray(sl.point_data["speed"])
    s = (np.log10(np.clip(sp, F.V_LO, F.V_HI)) - np.log10(F.V_LO)) / np.log10(
        F.V_HI / F.V_LO
    )
    sl.point_data["rgb"] = (255 * F.MAKO(s)[:, :3]).astype(np.uint8)
    a = F.ease(x / 0.4)
    pl.add_mesh(sl, scalars="rgb", rgb=True, smooth_shading=True, opacity=max(a, 0.02))
    F.camera(pl, focal, dist, az, 8.0)
    return T.shot(pl), {"phase": "csfflow"}


def cut3(i):
    """The midline cut-away, 0-24 h: the tracer fills the light-blue fluid
    space, then enters the grey tissue."""
    x = min(i / (CUT_RUN - 1), 1.0)
    t_h = 24.0 * x**1.5
    az = F.lerp(100.0, 88.0, F.ease(i / (N3["cut"] - 1)))
    img = view_cutaway(t_h, k=0, az=az, el=12.0)
    if i < 60:
        key(img)
    return img, {"phase": "cut", "stamp": f"{t_h:.1f} h"}


def tissue3(i):
    """24 h, coronal cut-away: tracer in the fluid around the brain and in
    the tissue beneath it."""
    az = F.lerp(-8.0, 8.0, F.ease(i / (N3["tissue"] - 1)))
    img = view_cutaway(24.0, k=0, az=az, el=10.0, normal=(0, 1, 0), tubes=False)
    return img, {"phase": "tissue", "stamp": "24 h"}


def pvsflow3(i):
    img, info = F.pvsflow_frame(i)
    info["phase"] = "pvsflow"
    return img, info


def halves_ember(k_t, az):
    d = F.data()
    focal, dist = F.fit(
        d["pts"],
        [(T.AZ0 - 4, 12.0), (T.AZ0 + 4, 12.0), (T.AZ0, 12.0)],
        960,
        450,
        P,
        P // 2,
    )
    v = F.view_dir(T.AZ0, 12.0)
    right = np.cross(np.array([0.0, 0.0, 1.0]) - v[2] * v, v)
    right /= np.linalg.norm(right)
    tan = np.tan(np.radians(T.VIEW_ANGLE / 2))
    focal = focal - right * T.SHIFT * 2 * tan * dist / (P // 2)
    img = Image.new("RGB", (P, P))
    tb = T.tube("pvs")
    for k in range(2):
        c = k_t(k)
        tb.point_data["rgb"] = rgb_ember(c, below=TUBE_LOW)[tb.point_data["vid"]]
        pl = T.plotter(P, P // 2)
        pl.add_mesh(d["pial3"], color=F.BRAIN, opacity=0.05, smooth_shading=True)
        pl.add_mesh(tb, scalars="rgb", rgb=True, smooth_shading=True, specular=0.25)
        F.camera(pl, focal, dist, az, 12.0)
        img.paste(T.shot(pl), (0, k * P // 2))
    return img


def spread3(i):
    t_h = T.T_SPREAD * min(i / (135 - 1), 1.0)
    img = halves_ember(lambda k: T.conc_at(k, t_h), T.AZ0)
    return img, {"phase": "spread", "stamp": f"{t_h:.1f} h", "labels": T.labels()}


def pvsfirst3(i):
    """5 h, both models: the sagittal slice (CSF and tissue) under the
    translucent brain, the perivascular tubes above: the tracer is ahead
    around the arteries with faster flow. Two larger views on a diagonal
    (baseline top left, faster flow bottom right), overlapping only at their
    empty corners."""
    az = F.lerp(100.0, 88.0, F.ease(i / (N3["pvsfirst"] - 1)))
    S = 720
    img = Image.new("RGB", (P, P))
    for k, xy in ((0, (0, 0)), (1, (P - S, P - S))):
        v = view_slice_brain(5.0, k=k, normal="x", az=az, el=15.0, W=S, H=S)
        mask = Image.fromarray(((np.asarray(v).sum(2) > 24) * 255).astype(np.uint8))
        img.paste(v, xy, mask)
    labels = [
        {"text": T.NAMES[0], "xy": [P - 200, P // 5], "alpha": 1.0},
        {"text": T.NAMES[1], "xy": [170, P - 250], "alpha": 1.0},
    ]
    return img, {"phase": "pvsfirst", "stamp": "5 h", "labels": labels}


def finale3(i):
    """12 h, faster flow: the sagittal slice with the tubes over the
    translucent brain, turning slowly."""
    x = F.ease(i / (N3["finale"] - 1))
    az, el = F.lerp(115.0, 70.0, x), F.lerp(20.0, 12.0, x)
    img = view_slice_brain(12.0, k=1, normal="x", az=az, el=el)
    return img, {"phase": "finale", "stamp": "12 h"}


MAKE3 = {
    "model": model3,
    "csfflow": csfflow3,
    "cut": cut3,
    "tissue": tissue3,
    "pvsflow": pvsflow3,
    "spread": spread3,
    "pvsfirst": pvsfirst3,
    "finale": finale3,
}


def job3(args):
    phase, i, path = args
    img, info = MAKE3[phase](i)
    img.save(path)
    return info


def frames3(out, workers=3, only=None):
    import json
    from multiprocessing import Pool

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    F.data()
    F.streamlines()
    grid()
    jobs, k = [], 0
    for phase in MAKE3:
        for i in range(N3[phase]):
            jobs.append((phase, i, out / f"f{k:04d}.png"))
            k += 1
    meta = out / "frames.json"
    if only:
        info = json.loads(meta.read_text())["frames"]
        todo = [(n, j) for n, j in enumerate(jobs) if j[0] == only]
        with Pool(workers) as pool:
            new = pool.map(job3, [j for _, j in todo], chunksize=4)
        for (n, _), f in zip(todo, new):
            info[n] = f
    else:
        for f in out.glob("f*.png"):
            f.unlink()
        with Pool(workers) as pool:
            info = pool.map(job3, jobs, chunksize=4)
    meta.write_text(json.dumps({"fps": 30, "frames": info}))
    print("wrote", k, "frames to", out)


if __name__ == "__main__":
    import sys

    pv.OFF_SCREEN = True
    if sys.argv[1] == "preview":
        ph = sys.argv[2]
        img, info = MAKE3[ph](round(float(sys.argv[3]) * (N3[ph] - 1)))
        img.save(sys.argv[4])
        print(info)
    elif sys.argv[1] == "frames":
        frames3(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

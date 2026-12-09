"""Francis et al., Nat Comput Sci 2024 (SMART), the door's frames: two of the
paper's examples, re-run with the published example code.

The dendritic spine (Fig. 4b-d): the published coarser mesh at the script's
default time step, 0.2 ms (results/dt0.0002_coarser: 126 saved steps over
25 ms). The mitochondrion (Fig. 5b-e): the published mesh, ATP synthase and
ANTs uniform over the inner membrane or in the cristae only
(results/mito_uniform, results/mito_cristae; ex3/mito.sbatch).

Phases (panel frames, 1080 x 1080):
  spine  the spine from electron microscopy turning: the plasma membrane
         (translucent, with its mesh), the spine apparatus inside, the
         post-synaptic density (the run's NMDAR marker), labels, scale bar
  ca     25 ms in 3D: the cytosol's computed Ca2+ volume-rendered, the spine
         apparatus coloured by its own Ca2+, where calcium enters marked, the
         input V_m(t) top right, two colour bars
  mito   the mitochondrion from electron tomography, cut open: matrix
         (yellow), intermembrane space (blue), cristae (brown), the outer
         membrane faint; mesh edges on the cut; labels, scale bar
  atp    the first 100 ms on the same cut: matrix and IMS ATP (mM), the mean
         IMS ATP over time top right, two colour bars

Also writes results/traces.json: Ca2+ averaged over the spine head
(z > 0.2 um) and the dendritic shaft (z < -0.4 um), in the cytosol and in
the spine apparatus, volume-weighted over the cells whose centres lie in the
box (the boxes of the authors' dendritic-spine-figs notebook, Fig. 4d); and
the mean IMS and matrix ATP over time (as Fig. 5d).

Usage: python smart_frames.py frames <out dir> [workers] [only this phase]
       python smart_frames.py preview <phase> <frac> <out.png>
       python smart_frames.py colourmaps <out.png>
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RES = HERE / "results/dt0.0002_coarser"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
N = {"spine": 90, "ca": 210, "mito": 90, "atp": 195}
HEAD, SHAFT = 0.2, -0.4  # um: the authors' head (z >) and shaft (z <) boxes
CA_CLIM, SA_CLIM = (0.0, 5.0), (60.0, 70.0)  # uM, cytosol and spine apparatus


def part(name, lo, hi):
    """A perceptually uniform colour map, cut to [lo, hi] (no black end on
    black, no clash between the two quantities' ends)."""
    if name in ("rocket", "mako"):
        import seaborn as sns

        cm = sns.color_palette(name, as_cmap=True)
    else:
        cm = matplotlib.colormaps[name]
    return matplotlib.colors.ListedColormap(cm(np.linspace(lo, hi, 256)), name=name)


# colour maps: (cytosolic Ca2+, spine apparatus Ca2+); compared side by side in
# results/colourmaps.png (colourmaps() below)
CMAPS = {
    "A: viridis + blue-red (the paper's Fig. 4c)": (
        part("viridis", 0, 1),
        matplotlib.colors.LinearSegmentedColormap.from_list(
            "sa", ["#3b4cc0", "#8db0fe", "#dddcdc", "#f49a7b", "#b40426"]
        ),
    ),
    "B: viridis + magma": (part("viridis", 0, 1), part("magma", 0.25, 0.85)),
    "C: viridis + rocket": (part("viridis", 0, 1), part("rocket", 0.2, 0.85)),
    "D: inferno + mako": (part("inferno", 0.12, 1.0), part("mako", 0.3, 1.0)),
}
CMAPS["E: green + magenta (calcium imaging)"] = (
    matplotlib.colors.LinearSegmentedColormap.from_list(  # as GCaMP, Fluo-4
        "ca", ["#06120a", "#0f5a2a", "#2fae55", "#9be59a", "#eafbe6"]
    ),
    matplotlib.colors.LinearSegmentedColormap.from_list(
        "sa",
        [
            "#33103c",
            "#5b1460",
            "#b02a9a",
            "#ec7fd4",
            "#fbe3f5",
        ],  # dim, not black, at 60 uM: the store stays visible
    ),
)
CHOICE = "E: green + magenta (calcium imaging)"  # calcium green, as in calcium imaging
CA_CMAP, SA_CMAP = CMAPS[CHOICE]
VOL_UNIT = 0.08  # um: opacity unit distance of the Ca2+ volume rendering
VOL_OPACITY = [0.0, 0.25, 0.5, 0.75, 1.0]  # over CA_CLIM: transparent where low
VSCC = "#f2f2f2"  # the edge of the channel region (head and upper neck)


def vm(t):
    """The model's input, the membrane voltage (mV) at t (s):
    V_m = V_rest + BPAP(t) + EPSP(t), as dendritic_spine.py (its constants;
    (1 + sign t)/2 as there)."""
    t = np.asarray(t, dtype=float)
    h = (1 + np.sign(t)) / 2
    bpap = 38 * (
        0.75 * np.exp(-(t - 0.002) / 0.003) + 0.25 * np.exp(-(t - 0.002) / 0.025)
    )
    epsp = 25 * (np.exp(-t / 0.05) - np.exp(-t / 0.005))
    return -65 + (bpap + epsp) * h


MEMBRANE = "#cfd6dd"
APPARATUS = "#c8963e"  # brown-gold, as the paper's Fig. 4b
PSD = "#e0403a"
# the cut: the plane through the spine and its shaft (spanned by the shaft's
# direction and the line from the shaft's centre to the head's centre, both
# from the mesh: normal (0.024, -0.988, 0.155), through their midpoint)
CUT_N = np.array([0.024, -0.988, 0.155])
CUT_O = np.array([-0.115, -0.024, -0.119])
DIST = 7.4  # camera distance (um)
FOCAL = (-0.12, 0.0, -0.32)  # the spine a little above the middle: room for the bars

_d = {}


def read(name):
    """Mesh (points, cells) and the field per saved step of one output."""
    with h5py.File(RES / f"{name}.h5", "r") as f:
        pts = f["Mesh/0/mesh/geometry"][:]
        cells = f["Mesh/0/mesh/topology"][:].astype(np.int64)
        n = len(f["VisualisationVector"])
        vals = np.array([f[f"VisualisationVector/{k}"][:].ravel() for k in range(n)])
    return pts, cells, vals


def data():
    if _d:
        return _d
    t = np.load(RES / "tvec.npy")
    cp, cc, ca = read("Ca")
    sp, scl, sa = read("CaSA")
    pp, pc, nmdar = read("NMDAR")
    cyto = pv.UnstructuredGrid({pv.CellType.TETRA: cc}, cp)
    apparatus = pv.UnstructuredGrid({pv.CellType.TETRA: scl}, sp)
    pm = pv.PolyData(pp, np.c_[np.full(len(pc), 3), pc].ravel())
    pm.point_data["psd"] = nmdar[0]
    pm.point_data["vscc"] = read("VSCC")[2][0]
    _d.update(t=t, ca=ca, sa=sa, cyto=cyto, apparatus=apparatus, pm=pm)
    return _d


def plotter(size=(1080, 1080)):
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    if not os.environ.get("NO_DEPTH_PEELING"):  # set on eX3 (OSMesa: peeling
        pl.enable_depth_peeling(number_of_peels=8)  # hides translucent parts)
    return pl


def camera(pl, azimuth, elevation=18.0, dist=7.2, focal=(-0.15, 0.1, -0.05)):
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
    return Image.fromarray(pl.screenshot(None, return_img=True))


def spine_frame(i, az0=-110.0, turn=50.0, elevation=18.0):
    """The geometry turning, with labels fading in."""
    d = data()
    s = i / (N["spine"] - 1)
    az = az0 + turn * (0.5 - 0.5 * np.cos(np.pi * s))
    pl = plotter()
    pm = d["pm"]
    pl.add_mesh(pm, color=MEMBRANE, opacity=0.18, smooth_shading=True)
    pl.add_mesh(pm.extract_all_edges(), color="#9aa6b3", opacity=0.4, line_width=1)
    psd = pm.extract_points(pm.point_data["psd"] > 0.5, adjacent_cells=False)
    pl.add_mesh(psd, color=PSD, opacity=0.9, smooth_shading=True)
    pl.add_mesh(d["apparatus"].extract_surface(), color=APPARATUS, smooth_shading=True)
    camera(pl, az, elevation, dist=DIST, focal=FOCAL)
    img = shot(pl)
    where = [(text, screen(pl, p), off, c) for text, p, off, c in labels()]
    scale_bar(img, pl, FOCAL, 1.0, "1 µm")
    pl.close()
    a = float(np.clip((i - 20) / 30, 0, 1))
    if a > 0:
        f = ImageFont.truetype(FONT, 30)
        items = []
        for text, (x, y), (dx, dy), c in where:
            tx = x + dx + 8 if dx > 0 else x + dx - 8 - f.getlength(text)
            items.append((text, (x, y), (x + dx, y + dy), (tx, y + dy - 18), c, a))
        callouts(img, items, 30)
    return img, {"phase": "spine"}


def screen(pl, xyz):
    """Pixel position (x, y from the top) of a 3D point in the plotter's view."""
    from vtkmodules.vtkRenderingCore import vtkCoordinate

    c = vtkCoordinate()
    c.SetCoordinateSystemToWorld()
    c.SetValue(*map(float, xyz))
    x, y = c.GetComputedDoubleDisplayValue(pl.renderer)
    return x, pl.window_size[1] - y


def callouts(img, items, size=30, width=3, ss=3):
    """Labels with leader lines, drawn supersampled (ss x) and composited, so
    that they move smoothly, below a pixel, as the view turns (less
    jiggly lines). items: (text, line start, line end, text top-left, rgb,
    alpha), in pixels of img. A text of two lines is right-aligned."""
    w, h = img.size
    layer = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = ImageFont.truetype(FONT, size * ss)
    for text, a, b, (tx, ty), c, alpha in items:
        col = (*c, round(255 * alpha))
        d.line(
            [(a[0] * ss, a[1] * ss), (b[0] * ss, b[1] * ss)], fill=col, width=width * ss
        )
        if "\n" in text:
            d.multiline_text(
                (tx * ss, ty * ss),
                text,
                font=f,
                fill=col,
                align="right",
                spacing=4 * ss,
            )
        else:
            d.text((tx * ss, ty * ss), text, font=f, fill=col)
    layer = layer.resize((w, h), Image.LANCZOS)
    img.paste(layer, (0, 0), layer)


def labels():
    """(text, 3D anchor, pixel offset of the text, colour): the post-synaptic
    density (the run's NMDAR marker), the spine apparatus in the head, the
    dendritic shaft."""
    d = data()
    pm, sa = d["pm"], d["apparatus"].points
    psd = pm.points[pm.point_data["psd"] > 0.5].mean(axis=0)
    app = sa[sa[:, 2] > HEAD].mean(axis=0)
    shaft = pm.points[pm.points[:, 2] < SHAFT].mean(axis=0)
    return [
        ("post-synaptic density", psd, (70, -80), (255, 140, 128)),
        ("spine apparatus", app, (-150, 40), (232, 194, 122)),
        ("dendritic shaft", shaft, (190, 40), (215, 222, 230)),
    ]


def colour_bar(img, x0, y0, w, cmap, clim, label, ticks):
    """A horizontal colour bar drawn into the frame, label above, ticks below."""
    cm = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    h = 18
    bar = (255 * cm(np.linspace(0, 1, w))[:, :3]).astype(np.uint8)
    img.paste(Image.fromarray(np.repeat(bar[None], h, axis=0)), (x0, y0))
    d = ImageDraw.Draw(img)
    d.rectangle((x0 - 1, y0 - 1, x0 + w, y0 + h), outline=(90, 90, 90))
    f = ImageFont.truetype(FONT, 24)
    fs = ImageFont.truetype(FONT, 20)
    d.text((x0, y0 - 34), label, font=f, fill=(225, 225, 225))
    for v, text in ticks:
        x = x0 + w * (v - clim[0]) / (clim[1] - clim[0])
        d.text(
            (x - fs.getlength(text) / 2, y0 + h + 6),
            text,
            font=fs,
            fill=(190, 190, 190),
        )


def time_at(i):
    """Simulated time (s) at frame i of the ca phase: a short hold at t = 0,
    then slower early on, where Ca2+ rises within a millisecond (the frame's
    own stamp shows the time)."""
    s = float(np.clip((i - 8) / (N["ca"] - 9), 0, 1))
    return data()["t"][-1] * s**1.6


def influx_sites():
    """Where calcium enters, from the run's own markers on the plasma
    membrane: the post-synaptic density (NMDAR) and the edge of the channel
    region (VSCC: the head and the upper neck), as lines."""
    d = data()
    if "sites" not in d:
        pm = d["pm"]
        out = {}
        for k in ("psd", "vscc"):
            patch = pm.extract_points(pm.point_data[k] > 0.5, adjacent_cells=False)
            edges = patch.extract_surface().extract_feature_edges(
                boundary_edges=True,
                feature_edges=False,
                manifold_edges=False,
                non_manifold_edges=False,
            )
            out[k] = edges
        d["sites"] = out
    return d["sites"]


def vm_inset(img, tm, x0=90, y0=380, w=360, h=96):
    """The input over the 25 ms: the membrane voltage V_m(t) (mV), with a dot
    at the moment; drawn at 4x and scaled down."""
    ss = 4
    tt = np.linspace(1e-6, data()["t"][-1], 600)
    v = vm(tt)
    lo, hi = -70.0, 5.0
    big = Image.new("RGBA", ((w + 24) * ss, (h + 24) * ss), (0, 0, 0, 0))
    b = ImageDraw.Draw(big)

    def xy(t, val):
        return (
            (12 + w * t / tt[-1]) * ss,
            (12 + h - h * (val - lo) / (hi - lo)) * ss,
        )

    b.line(
        [xy(t, val) for t, val in zip(tt, v)], fill=(240, 240, 240, 255), width=3 * ss
    )
    cx, cy = xy(tm, vm(max(tm, 1e-6)))
    r = 8 * ss
    b.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255, 255))
    small = big.resize((w + 24, h + 24), Image.LANCZOS)
    img.paste(small, (x0 - 12, y0 - 12), small)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 22)
    fs = ImageFont.truetype(FONT, 18)
    label = "input: membrane voltage"
    d.text(
        (x0 + w - f.getlength(label), y0 + h + 14), label, font=f, fill=(225, 225, 225)
    )
    d.text((x0 - 62, y0 - 4), "0 mV", font=fs, fill=(160, 160, 160))
    d.text((x0 - 78, y0 + h - 18), "−65 mV", font=fs, fill=(160, 160, 160))


def ca_frame(i, azimuth=-95.0, elevation=20.0, cmaps=None, bars=True, inset=True):
    """25 ms in 3D: the cytosol's computed Ca2+ volume-rendered (colour and
    opacity from the same scale: transparent where low), the spine apparatus
    surface coloured by its own Ca2+, the plasma membrane faint, where
    calcium enters marked (post-synaptic density in red; the edge of the
    channel region, head and upper neck, in white); top right, the input
    V_m(t); linear in time between saved steps."""
    d = data()
    ca_cmap, sa_cmap = cmaps or (CA_CMAP, SA_CMAP)
    t = d["t"]
    tm = time_at(i)
    k = min(int(np.searchsorted(t, tm, side="right")) - 1, len(t) - 2)
    w = (tm - t[k]) / (t[k + 1] - t[k])
    cyto, app = d["cyto"].copy(), d["apparatus"].copy()
    cyto.point_data["ca"] = (1 - w) * d["ca"][k] + w * d["ca"][k + 1]
    app.point_data["sa"] = (1 - w) * d["sa"][k] + w * d["sa"][k + 1]
    pl = plotter()
    vol = pl.add_volume(
        cyto,
        scalars="ca",
        cmap=ca_cmap,
        clim=CA_CLIM,
        opacity=VOL_OPACITY,
        show_scalar_bar=False,
    )
    vol.prop.SetScalarOpacityUnitDistance(VOL_UNIT)
    pl.add_mesh(
        app.extract_surface(),
        scalars="sa",
        cmap=sa_cmap,
        clim=SA_CLIM,
        show_scalar_bar=False,
        smooth_shading=True,
    )
    pl.add_mesh(d["pm"], color=MEMBRANE, opacity=0.08, smooth_shading=True)
    sites = influx_sites()
    pl.add_mesh(sites["psd"], color=PSD, line_width=5, render_lines_as_tubes=True)
    pl.add_mesh(sites["vscc"], color=VSCC, line_width=7, render_lines_as_tubes=True)
    camera(pl, azimuth, elevation, dist=DIST, focal=FOCAL)
    img = shot(pl)
    psd_at = screen(pl, np.asarray(sites["psd"].points).mean(axis=0))
    ring_at = screen(
        pl,
        np.asarray(sites["vscc"].points)[
            np.argmin(np.asarray(sites["vscc"].points)[:, 2])
        ],
    )
    pl.close()
    if inset:  # where calcium enters, labelled
        f = ImageFont.truetype(FONT, 24)
        items = []
        for text, (x, y), (tx, ty), c in (
            ("receptors", psd_at, (1040, 300), (255, 140, 128)),
            # the channels cover the head and the upper neck: the white line
            # is the lower edge of that region
            (
                "calcium channels\nabove this line",
                ring_at,
                (1040, 640),
                (235, 235, 235),
            ),
        ):
            x0 = tx - max(f.getlength(line) for line in text.split("\n"))
            items.append((text, (x, y), (x0 - 10, ty), (x0, ty - 14), c, 1.0))
        callouts(img, items, 24)
    if bars:
        colour_bar(
            img,
            70,
            935,
            400,
            ca_cmap,
            CA_CLIM,
            "cytosolic Ca²⁺ (µM)",
            [(0, "0"), (2.5, "2.5"), (5, "5")],
        )
        colour_bar(
            img,
            610,
            935,
            400,
            sa_cmap,
            SA_CLIM,
            "spine apparatus Ca²⁺ (µM)",
            [(60, "60"), (65, "65"), (70, "70")],
        )
    if inset:
        vm_inset(img, tm)
    ms = 1000 * tm
    return img, {"phase": "ca", "t_ms": round(ms, 2), "stamp": f"{ms:.1f} ms"}


def colourmaps(out):
    """The colour-map options side by side, at 0.6 ms and 15 ms."""
    f = ImageFont.truetype(FONT, 26)
    n = len(CMAPS)
    sheet = Image.new("RGB", (540 * n, 1080 + 60))
    for c, (name, cm) in enumerate(CMAPS.items()):
        ImageDraw.Draw(sheet).text(
            (540 * c + 14, 14), name, font=f, fill=(255, 210, 120)
        )
        for r, ms in enumerate((0.6, 15.0)):
            i = int(np.argmin([abs(1000 * time_at(j) - ms) for j in range(N["ca"])]))
            im = ca_frame(i, cmaps=cm, inset=False)[0].resize((540, 540))
            sheet.paste(im, (540 * c, 60 + 540 * r))
    sheet.save(out)


# ---- the mitochondrion (Fig. 5) ----
MITO = HERE / "results/mito_uniform"
# the paper's two arrangements (Fig. 5d,e): ATP synthase and ANTs spread over
# the whole inner membrane, or only in the cristae (same totals); eX3 runs to
# 100 ms (ex3/mito.sbatch)
MITO_RUNS = {"uniform": MITO, "cristae": HERE / "results/mito_cristae"}
MATRIX, IMS_C, CRISTAE, OUTER = "#e8c84a", "#4f7fd9", "#b0703a", "#b9a6e8"  # Fig. 5b
MAT_CLIM, IMS_CLIM = (0.0, 0.75), (0.0, 0.36)  # mM, as Fig. 5c
MAT_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(  # gold
    "mat", ["#1c1408", "#87581c", "#e3b955", "#fbf3dc"]
)
IMS_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(  # ice blue
    "ims", ["#0b1026", "#24508f", "#7db8dc", "#f2fafd"]
)
ATP_END = 0.1  # s: the first 100 ms, as Fig. 5c-e
MITO_DIST = 2.0  # um
_m = {}


def mito_data(case="uniform"):
    """The mesh (volumes: 1 IMS, 2 matrix; facets: 10 outer membrane, 11
    cristae, 12 the inner membrane's periphery, from the preprocessed mesh's
    original markers) and ATP per saved step in the matrix and the IMS, for
    one of the runs (MITO_RUNS)."""
    if case != "uniform":
        if case not in _cases:
            _cases[case] = _load_case(MITO_RUNS[case])
        return _cases[case]
    if _m:
        return _m
    with h5py.File(HERE / "mesh/mito_mesh.h5", "r") as f:
        x = f["mesh/coordinates"][:]
        tets = f["mesh/topology"][:].astype(np.int64)
        vol = f["mf3/values"][:].astype(int)
        tri = f["subdomain0_2/topology"][:].astype(np.int64)
        fm = f["subdomain0_2/values"][:].astype(np.int64)
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, x)
    grid.cell_data["region"] = vol
    surf = {}
    for k, m in (("outer", 10), ("cristae", 11), ("inner", 12)):
        t = tri[fm == m]
        surf[k] = pv.PolyData(x, np.c_[np.full(len(t), 3), t].ravel()).clean()
    run = _load_case(MITO_RUNS["uniform"])
    _m.update({k: run[k] for k in ("T_Mat", "T_IMS", "cyto")})
    t, n, mats, imss = run["t"], len(run["t"]), run["mat"], run["ims"]
    # the cut: through the centre, across the thinnest direction (the widest
    # section along the long axis)
    c = x.mean(axis=0)
    normal = np.linalg.svd(x - c, full_matrices=False)[2][2]
    if normal[1] > 0:
        normal = -normal
    _m.update(
        end=min(ATP_END, float(t[-1])),  # 100 ms, or as far as the run has got
        grid=grid,
        surf=surf,
        t=t[:n],
        mat=np.array(mats),
        ims=np.array(imss),
        centre=c,
        normal=normal,
    )
    return _m


_cases = {}


def _load_case(path):
    """ATP in the matrix and the IMS per saved step of one run, its meshes,
    and the cytosolic ATP over time (the script's T_cyto, mM)."""
    out = {}
    t = np.loadtxt(path / "tvec.txt", ndmin=1)
    n = min(len(t), len(sorted(path.glob("T_IMS_*.h5"))))
    mats, imss = [], []
    for k in range(n):
        for name, store in (("T_Mat", mats), ("T_IMS", imss)):
            with h5py.File(path / f"{name}_{k}.h5", "r") as f:
                store.append(f["VisualisationVector/0"][:].ravel())
                if k == 0:
                    g = f["Mesh/0/mesh/geometry"][:]
                    c = f["Mesh/0/mesh/topology"][:].astype(np.int64)
                    out[name] = pv.UnstructuredGrid({pv.CellType.TETRA: c}, g)
    out.update(
        t=t[:n],
        mat=np.array(mats),
        ims=np.array(imss),
        cyto=np.loadtxt(path / "T_cyto.txt", ndmin=2),
        end=min(ATP_END, float(t[n - 1])),
    )
    return out


def mito_camera(pl, turn=0.0, dist=MITO_DIST):
    """Looking at the cut face (along its normal), turned a little about the
    long axis (z)."""
    m = mito_data()
    nrm = m["normal"]
    az = np.degrees(np.arctan2(nrm[1], nrm[0])) + turn
    el = np.degrees(np.arcsin(np.clip(nrm[2], -1, 1))) + 12
    camera(pl, az, el, dist=dist, focal=tuple(m["centre"] + (0, 0, -0.03)))


def mito_cut(grid):
    m = mito_data()
    return grid.clip(normal=tuple(m["normal"]), origin=tuple(m["centre"]), invert=True)


def mito_frame(i, labels_on=True):
    """The mitochondrion cut open: matrix, IMS, cristae (Fig. 5b colours),
    mesh edges on the cut faces, the outer membrane's far half faint."""
    m = mito_data()
    s_ = i / (N["mito"] - 1)
    pl = plotter()
    half = mito_cut(m["grid"])
    for region, colour in ((2, MATRIX), (1, IMS_C)):
        part_ = half.extract_cells(np.flatnonzero(half.cell_data["region"] == region))
        pl.add_mesh(
            part_.extract_surface(),
            color=colour,
            show_edges=True,
            edge_color="#202020",
            line_width=0.5,
            smooth_shading=False,
        )
    # the cristae membranes where the cut crosses them (the mesh's own crista
    # markers), as lines just in front of the cut faces
    lines = m["surf"]["cristae"].slice(
        normal=tuple(m["normal"]), origin=tuple(m["centre"])
    )
    lines.points = lines.points + 0.002 * m["normal"]
    pl.add_mesh(lines, color=CRISTAE, line_width=5, render_lines_as_tubes=True)
    pl.add_mesh(m["surf"]["outer"], color=OUTER, opacity=0.12, smooth_shading=True)
    mito_camera(pl, turn=-25 + 25 * (0.5 - 0.5 * np.cos(np.pi * s_)))
    img = shot(pl)
    scale_bar(img, pl, m["centre"], 0.2, "0.2 µm")
    where = [(text, screen(pl, p), y, c) for text, p, y, c in mito_labels(half)]
    pl.close()
    a = float(np.clip((i - 15) / 30, 0, 1))
    if labels_on and a > 0:
        f = ImageFont.truetype(FONT, 30)
        tx = 370
        items = [
            (text, (tx + 8, ty), (x, y), (tx - f.getlength(text), ty - 18), c, a)
            for text, (x, y), ty, c in where
        ]
        callouts(img, items, 30)
    return img, {"phase": "mito"}


def cut_plane_regions(step=0.004):
    """The cut plane sampled on a lattice: which compartment each point lies
    in (0 outside, 1 IMS, 2 matrix), the lattice's 3D points and the depth of
    each point inside its compartment (distance to its edge, um)."""
    from scipy.ndimage import distance_transform_edt

    m = mito_data()
    if "lattice" in m:
        return m["lattice"]
    c, n = m["centre"], m["normal"]
    u = np.cross(n, (0, 0, 1.0))
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    r = np.abs((m["grid"].points - c) @ np.c_[u, v]).max(axis=0) * 1.05
    a = np.arange(-r[0], r[0], step)
    b = np.arange(-r[1], r[1], step)
    A, B = np.meshgrid(a, b, indexing="ij")
    pts = c + A[..., None] * u + B[..., None] * v
    cell = m["grid"].find_containing_cell(pts.reshape(-1, 3))
    reg = np.where(cell >= 0, m["grid"].cell_data["region"][np.maximum(cell, 0)], 0)
    reg = reg.reshape(A.shape)
    depth = {k: distance_transform_edt(reg == k) * step for k in (1, 2)}
    m["lattice"] = (reg, pts, depth)
    return m["lattice"]


def mito_labels(half):
    """(text, 3D anchor on the cut, text line y in px, colour): the matrix
    and the intermembrane space each where the cut lies deepest inside it,
    the cristae at a crista membrane on the cut."""
    m = mito_data()
    reg, pts, depth = cut_plane_regions()
    a_mat = pts[np.unravel_index(np.argmax(depth[2]), reg.shape)]
    a_ims = pts[np.unravel_index(np.argmax(depth[1]), reg.shape)]
    lines = m["surf"]["cristae"].slice(
        normal=tuple(m["normal"]), origin=tuple(m["centre"])
    )
    p = np.asarray(lines.points)
    a_cr = p[np.argmax(p[:, 2])] if len(p) else m["centre"]
    return [
        ("cristae", a_cr, 300, (214, 160, 110)),
        ("matrix", a_mat, 470, (240, 214, 120)),
        ("intermembrane space", a_ims, 760, (140, 175, 240)),
    ]


def atp_time(i):
    s_ = float(np.clip((i - 6) / (N["atp"] - 7), 0, 1))
    return mito_data()["end"] * s_**2  # slower early on: IMS ATP dips within ms


def atp_frame(i):
    """ATP in the matrix and the IMS on the cut, the first 100 ms."""
    m = mito_data()
    t = m["t"]
    tm = min(atp_time(i), t[-1])
    k = min(int(np.searchsorted(t, tm, side="right")) - 1, len(t) - 2)
    w = 0.0 if t[k + 1] == t[k] else (tm - t[k]) / (t[k + 1] - t[k])
    pl = plotter()
    for name, vals, cmap, clim in (
        ("T_Mat", m["mat"], MAT_CMAP, MAT_CLIM),
        ("T_IMS", m["ims"], IMS_CMAP, IMS_CLIM),
    ):
        g = m[name].copy()
        g.point_data["atp"] = (1 - w) * vals[k] + w * vals[k + 1]
        pl.add_mesh(
            mito_cut(g).extract_surface(),
            scalars="atp",
            cmap=cmap,
            clim=clim,
            show_scalar_bar=False,
        )
    pl.add_mesh(m["surf"]["outer"], color=OUTER, opacity=0.10, smooth_shading=True)
    mito_camera(pl, turn=-12 + 24 * i / (N["atp"] - 1))  # a slow turn: 3D
    img = shot(pl)
    pl.close()
    colour_bar(
        img,
        70,
        935,
        400,
        MAT_CMAP,
        MAT_CLIM,
        "matrix ATP (mM)",
        [(0, "0"), (0.375, "0.375"), (0.75, "0.75")],
    )
    colour_bar(
        img,
        610,
        935,
        400,
        IMS_CMAP,
        IMS_CLIM,
        "IMS ATP (mM)",
        [(0, "0"), (0.18, "0.18"), (0.36, "0.36")],
    )
    ims_inset(img, tm)
    ms = 1000 * tm
    return img, {"phase": "atp", "t_ms": round(ms, 2), "stamp": f"{ms:.1f} ms"}


CASE_LABELS = {
    "uniform": "spread over the inner membrane",
    "cristae": "only in the cristae",
}
SITES = "#ffffff"  # where ATP synthase and ANTs sit: white, apart from both ATP maps
CYTO = {"uniform": (200, 200, 200), "cristae": (208, 138, 74)}


def compare_end():
    return min(mito_data(c)["end"] for c in MITO_RUNS)


def compare_frame(i, size=(540, 700), top=232):
    """Fig. 5d,e as one card: the same mitochondrion cut open twice, ATP in
    the matrix and the IMS at the same moment, ATP synthase and ANTs either
    spread over the whole inner membrane or only in the cristae (lines where
    the cut crosses the membranes that carry them); above, the cytosolic ATP
    of both runs over the first 100 ms."""
    geo = mito_data()
    end = compare_end()
    s_ = float(np.clip((i - 6) / (N["atp"] - 7), 0, 1))
    tm = end * s_**2  # slower early on: the dip is within the first ms
    img = Image.new("RGB", (1080, 1080), "black")
    for j, case in enumerate(MITO_RUNS):
        m = mito_data(case)
        t = m["t"]
        k = min(int(np.searchsorted(t, tm, side="right")) - 1, len(t) - 2)
        w = 0.0 if t[k + 1] == t[k] else (tm - t[k]) / (t[k + 1] - t[k])
        pl = plotter(size)
        for name, vals, cmap, clim in (
            ("T_Mat", m["mat"], MAT_CMAP, MAT_CLIM),
            ("T_IMS", m["ims"], IMS_CMAP, IMS_CLIM),
        ):
            g = m[name].copy()
            g.point_data["atp"] = (1 - w) * vals[k] + w * vals[k + 1]
            pl.add_mesh(
                mito_cut(g).extract_surface(),
                scalars="atp",
                cmap=cmap,
                clim=clim,
                show_scalar_bar=False,
            )
        sites = ["cristae"] + (["inner"] if case == "uniform" else [])
        for key in sites:
            lines = geo["surf"][key].slice(
                normal=tuple(geo["normal"]), origin=tuple(geo["centre"])
            )
            if lines.n_points:
                lines.points = lines.points + 0.002 * geo["normal"]
                pl.add_mesh(
                    lines, color=SITES, line_width=7, render_lines_as_tubes=True
                )
        pl.add_mesh(
            geo["surf"]["outer"], color=OUTER, opacity=0.10, smooth_shading=True
        )
        mito_camera(pl, turn=-8 + 16 * i / (N["atp"] - 1), dist=1.65)
        panel = shot(pl)
        pl.close()
        img.paste(panel, (j * size[0], top))
        d = ImageDraw.Draw(img)
        f = ImageFont.truetype(FONT, 26)
        text = CASE_LABELS[case]
        d.text(
            (j * size[0] + size[0] / 2 - f.getlength(text) / 2, top - 36),
            text,
            font=f,
            fill=CYTO[case],
        )
    colour_bar(
        img,
        70,
        935,
        400,
        MAT_CMAP,
        MAT_CLIM,
        "matrix ATP (mM)",
        [(0, "0"), (0.375, "0.375"), (0.75, "0.75")],
    )
    colour_bar(
        img,
        610,
        935,
        400,
        IMS_CMAP,
        IMS_CLIM,
        "IMS ATP (mM)",
        [(0, "0"), (0.18, "0.18"), (0.36, "0.36")],
    )
    cyto_inset(img, tm, end)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 20)
    key = "white lines: ATP synthase and ANTs"
    d.text(
        (540 - f.getlength(key) / 2, 1005),
        key,
        font=f,
        fill=(235, 235, 235),
    )
    ms = 1000 * tm
    return img, {"phase": "atp", "t_ms": round(ms, 2), "stamp": f"{ms:.1f} ms"}


def cyto_inset(img, tm, end, x0=440, y0=26, w=580, h=120):  # right of the stamp
    """The cytosolic ATP (the script's T_cyto) of both runs over the first
    100 ms, a dot at the moment shown (Fig. 5e)."""
    curves = {c: mito_data(c)["cyto"] for c in MITO_RUNS}
    lo = min(float(v[v[:, 0] <= end + 1e-9, 1].min()) for v in curves.values())
    hi = max(float(v[v[:, 0] <= end + 1e-9, 1].max()) for v in curves.values())
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    ss = 4
    big = Image.new("RGBA", ((w + 24) * ss, (h + 24) * ss), (0, 0, 0, 0))
    b = ImageDraw.Draw(big)

    def xy(tt, val):
        return ((12 + w * tt / end) * ss, (12 + h - h * (val - lo) / (hi - lo)) * ss)

    for case, v in curves.items():
        sel = v[:, 0] <= end + 1e-9
        col = CYTO[case] + (255,)
        b.line([xy(a, c) for a, c in v[sel]], fill=col, width=3 * ss)
        cx, cy = xy(tm, np.interp(tm, v[sel, 0], v[sel, 1]))
        r = 7 * ss
        b.ellipse((cx - r, cy - r, cx + r, cy + r), fill=col)
    small = big.resize((w + 24, h + 24), Image.LANCZOS)
    img.paste(small, (x0 - 12, y0 - 12), small)
    d = ImageDraw.Draw(img)
    # how far each run's cytosolic ATP dips (µM below its start), at its
    # minimum
    fd = ImageFont.truetype(FONT, 20)
    for case, v in curves.items():
        sel = v[:, 0] <= end + 1e-9
        k = int(np.argmin(v[sel, 1]))
        dip = 1000 * (v[0, 1] - v[sel, 1][k])
        mx, my = xy(v[sel, 0][k], v[sel, 1][k])
        mx, my = mx / ss - 12 + x0, my / ss - 12 + y0
        text = f"−{dip:.1f} µM"
        if case == "cristae":  # above and right of its minimum
            d.text((mx + 14, my - 34), text, font=fd, fill=CYTO[case])
        else:  # below and left, clear of the inset's label
            d.text(
                (mx - 14 - fd.getlength(text), my + 8), text, font=fd, fill=CYTO[case]
            )
    f = ImageFont.truetype(FONT, 22)
    label = "ATP outside the mitochondrion (cytosol)"
    d.text(
        (x0 + w - f.getlength(label), y0 + h + 10), label, font=f, fill=(225, 225, 225)
    )
    fs = ImageFont.truetype(FONT, 18)
    d.text((x0 - 100, y0 - 4), f"{hi:.3f} mM", font=fs, fill=(160, 160, 160))
    d.text((x0 - 100, y0 + h - 18), f"{lo:.3f} mM", font=fs, fill=(160, 160, 160))


def mean_atp():
    """Volume-weighted mean ATP (mM) per saved step in the IMS and matrix."""
    m = mito_data()
    if "mean" not in m:
        out = {}
        for name, vals in (("T_IMS", m["ims"]), ("T_Mat", m["mat"])):
            g = m[name]
            c = g.cells_dict[pv.CellType.TETRA]
            x = g.points[c]
            v = np.abs(
                np.einsum(
                    "ij,ij->i",
                    np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]),
                    x[:, 3] - x[:, 0],
                )
            )
            out[name] = np.array([np.dot(f[c].mean(axis=1), v) / v.sum() for f in vals])
        m["mean"] = out
    return m["mean"]


def ims_inset(img, tm, x0=740, y0=40, w=280, h=96):
    """The mean IMS ATP over the first 100 ms (as Fig. 5d), dot at the moment."""
    m = mito_data()
    t, v = m["t"], mean_atp()["T_IMS"]
    end = m["end"]
    sel = t <= end + 1e-9
    t, v = t[sel], v[sel]
    lo, hi = 0.2, 0.36
    ss = 4
    big = Image.new("RGBA", ((w + 24) * ss, (h + 24) * ss), (0, 0, 0, 0))
    b = ImageDraw.Draw(big)

    def xy(tt, val):
        return (
            (12 + w * tt / end) * ss,
            (12 + h - h * (val - lo) / (hi - lo)) * ss,
        )

    b.line([xy(a, c) for a, c in zip(t, v)], fill=(240, 240, 240, 255), width=3 * ss)
    cx, cy = xy(tm, np.interp(tm, t, v))
    r = 8 * ss
    b.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(125, 184, 220, 255))
    small = big.resize((w + 24, h + 24), Image.LANCZOS)
    img.paste(small, (x0 - 12, y0 - 12), small)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 22)
    label = "mean IMS ATP"
    d.text(
        (x0 + w - f.getlength(label), y0 + h + 14), label, font=f, fill=(225, 225, 225)
    )
    fs = ImageFont.truetype(FONT, 18)
    d.text((x0 - 86, y0 - 4), "0.36 mM", font=fs, fill=(160, 160, 160))
    d.text((x0 - 86, y0 + h - 18), "0.20 mM", font=fs, fill=(160, 160, 160))


def scale_bar(img, pl, at, length, text, corner="right"):
    """A plain scale bar (length in the mesh's units, um), measured in the
    plane through `at` facing the camera, bottom left or right."""
    cam = pl.camera
    view = np.array(cam.focal_point) - np.array(cam.position)
    right = np.cross(view, cam.up)
    right /= np.linalg.norm(right)
    a = screen(pl, np.array(at) - 0.5 * length * right)
    b = screen(pl, np.array(at) + 0.5 * length * right)
    px = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    d = ImageDraw.Draw(img)
    y = 880
    x1 = 1010 if corner == "right" else 70 + px
    d.line([(x1 - px, y), (x1, y)], fill=(230, 230, 230), width=4)
    f = ImageFont.truetype(FONT, 24)
    d.text(
        (x1 - px / 2 - f.getlength(text) / 2, y + 10),
        text,
        font=f,
        fill=(230, 230, 230),
    )


def traces(out):
    d = data()

    def boxed(grid, vals, lo, hi):
        x = grid.points[grid.cells_dict[pv.CellType.TETRA]]
        vol = np.abs(
            np.einsum(
                "ij,ij->i",
                np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]),
                x[:, 3] - x[:, 0],
            )
        )
        z = x.mean(axis=1)[:, 2]
        m = (z > lo) & (z < hi)
        c = grid.cells_dict[pv.CellType.TETRA][m]
        w = vol[m] / vol[m].sum()
        return [float(np.dot(v[c].mean(axis=1), w)) for v in vals]

    res = {
        "t_ms": [round(1000 * t, 3) for t in d["t"]],
        "ca_head": boxed(d["cyto"], d["ca"], HEAD, 1e3),
        "ca_shaft": boxed(d["cyto"], d["ca"], -1e3, SHAFT),
        "sa_head": boxed(d["apparatus"], d["sa"], HEAD, 1e3),
        "sa_shaft": boxed(d["apparatus"], d["sa"], -1e3, SHAFT),
    }
    for k in ("ca_head", "ca_shaft", "sa_head", "sa_shaft"):
        res[k] = [round(v, 4) for v in res[k]]
    if (MITO / "tvec.txt").exists():
        m = mito_data()
        res["atp_t_ms"] = [round(1000 * t, 3) for t in m["t"]]
        res["atp_ims"] = [round(float(v), 4) for v in mean_atp()["T_IMS"]]
        res["atp_mat"] = [round(float(v), 4) for v in mean_atp()["T_Mat"]]
    Path(out).write_text(json.dumps(res))
    return res


MAKE = {
    "spine": spine_frame,
    "ca": ca_frame,
    "mito": mito_frame,
    "atp": compare_frame if (MITO_RUNS["cristae"] / "tvec.txt").exists() else atp_frame,
}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(out, workers=3, only=None):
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
    elif sys.argv[1] == "colourmaps":
        colourmaps(sys.argv[2])
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

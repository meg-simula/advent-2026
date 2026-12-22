"""Frames for Causemann et al. (Nat Commun 2026): the paper's
Fig. 5 comparison, re-run on eX3 with the published code and data:
``modelA`` (baseline: cardiac PVS oscillation) and ``modelA-strongVM`` (high
perivascular flow: plus strong ultraslow vasomotion), 0.5 mmol of tracer
injected into the spinal CSF over the first 2 h, 24 h, dt = 120 s.

Inputs (results/extract/, from ex3/extract.py on eX3, and the repo):
  modelA.npz, modelA-strongVM.npz   periarterial (PVS) concentration on the
                                    artery network at every saved step
  standard.h5                       the refined volume mesh with its labels
                                    (for the brain surface)
  arteries_smooth.vtk               the artery network and its radii (the
                                    same vertex order as the npz)

The periarterial spaces are drawn as the model has them: tubes of outer
radius 2 r around the artery centrelines (pvs_ratio_artery = 2), coloured by
the computed concentration. Concentration on a log scale, 0.1-10 mmol/l;
below 0.1 mmol/l (the paper's threshold for "first-time arrival") the tube is
slate. First arrival per network vertex: the first saved time with
c > 0.1 mmol/l (the paper's definition, there for segment means).

Phases (panel frames, 1080 x 1080):
  brain    the brain surface (the pial surface of the mesh, translucent) and
           the arteries (red) inside their periarterial spaces (translucent
           blue), turning 40 degrees into the view of the next cards
  spread   0-6 h after the injection began, baseline (top) and high
           perivascular flow (bottom): the periarterial concentration
  arrival  first arrival (h) on the network, baseline (top) and high
           perivascular flow (bottom), turning slightly

Usage: python transport_frames.py frames <out dir> [workers] [phase]
       python transport_frames.py preview <phase> <frac> <out.png>
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pyvista as pv
from PIL import Image

HERE = Path(__file__).resolve().parent
EX = HERE / "results/extract"
MODELS = ("modelA", "modelA-strongVM")
NAMES = ("baseline", "faster flow")  # the models' names on the cards
FPS = 30
N = {"brain": 135, "spread": 255, "arrival": 135}
SPREAD_RUN = 225  # frames of the spread's 0-6 h; the rest holds 6 h
P = 1080  # panel size
SS = 2  # supersampling: render at SS x and downsample
T_SPREAD = 6.0  # h shown
C_LO, C_HI = 0.1, 10.0  # mmol/l, log colour scale; C_LO = the paper's FTA threshold
ARRIVE_MAX = 12.0  # h, arrival colour scale (saturates above)
PVS_RATIO = 2.0  # configfiles/modelA.yml: pvs_ratio_artery
AZ0, EL = (
    35.0,
    12.0,
)  # degrees: the view (from the front, +y, towards +x) and its elevation
TURN = 40.0  # degrees turned in the brain phase
WOBBLE = 8.0  # degrees, the arrival phase's turn
VIEW_ANGLE = 25.0
SHIFT = 215  # px, the stacked networks moved right of the text column
WHITE = (235, 235, 235)
ARTERY = "#b04a44"
SLEEVE = "#4fc0e6"  # CSF blue, as the door on 16 Dec
BRAIN = "#8a8f99"
SLATE = "#3a4048"  # no tracer yet (below 0.1 mmol/l) / no arrival within 24 h
# tracer: the calendar's gold (dark bronze -> gold -> champagne)
TRACER = matplotlib.colors.LinearSegmentedColormap.from_list(
    "gold", ["#4a3112", "#87581c", "#c08a2c", "#e3b955", "#f3dc9a", "#fbf3dc"]
)
# arrival: early champagne -> rose -> violet (late), the calendar's dusk, reversed
ARRIVE = matplotlib.colors.LinearSegmentedColormap.from_list(
    "arrive", ["#efe2be", "#f0b49a", "#e2808a", "#b0558f", "#6a3f98", "#3b3580"]
)

_D = {}


def data():
    """Network geometry, both models' concentrations and arrival times, the
    brain surface (cached in results/extract/pial_outer.npz)."""
    if _D:
        return _D
    vtk = pv.read(EX / "arteries_smooth.vtk")
    _D["pts"] = np.asarray(vtk.points, float)
    _D["lines"] = np.asarray(vtk.cells)
    _D["r"] = np.asarray(vtk["radius"], float)
    _D["c"], _D["fta"] = [], []
    for m in MODELS:
        z = np.load(EX / f"{m}.npz")
        assert np.allclose(z["art_points"], _D["pts"], atol=1e-7)  # same vertex order
        c, t = z["c_art"], z["art_t"]
        _D["t"] = t
        _D["c"].append(c)
        above = c > C_LO
        _D["fta"].append(np.where(above.any(0), t[np.argmax(above, 0)] / 3600, np.nan))
    _D["pial"] = trim_brainstem(pial_surface())
    return _D


def pial_surface():
    cache = EX / "pial_outer.npz"
    if cache.exists():
        z = np.load(cache)
        return pv.PolyData(
            z["points"], np.column_stack([np.full(len(z["faces"]), 3), z["faces"]])
        )
    with h5py.File(EX / "standard.h5", "r") as h:
        pts = h["MeshFunction/0/mesh/geometry"][:]
        tets = h["MeshFunction/0/mesh/topology"][:].astype(np.int64)
        lab = h["MeshFunction/0/values"][:, 0]
    local = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    f = np.sort(tets[:, local].reshape(-1, 3), axis=1)
    cell = np.repeat(np.arange(len(tets)), 4)
    key = np.lexsort(f.T[::-1])
    f, cell = f[key], cell[key]
    i = np.where(np.all(f[1:] == f[:-1], axis=1))[0]
    la, lb = lab[cell[i]], lab[cell[i + 1]]
    outer = (1, 5)  # subarachnoid CSF (not the ventricles)
    m = ((la == 2) & np.isin(lb, outer)) | ((lb == 2) & np.isin(la, outer))
    faces = f[i[m]]
    used, inv = np.unique(faces, return_inverse=True)
    surf = pv.PolyData(
        pts[used], np.column_stack([np.full(len(faces), 3), inv.reshape(-1, 3)])
    )
    surf = surf.smooth_taubin(n_iter=20, pass_band=0.1)  # display only: less faceting
    np.savez_compressed(
        cache,
        points=np.asarray(surf.points, np.float32),
        faces=surf.faces.reshape(-1, 4)[:, 1:],
    )
    return surf


def trim_brainstem(surf):
    """Drop the brainstem below the cerebellum (z < 18 mm within 22 mm of
    the midline), so nothing sticks out below the brain."""
    p = np.asarray(surf.points)
    f = surf.faces.reshape(-1, 4)[:, 1:]
    xm = np.median(p[:, 0])
    low = (p[:, 2] < 0.018) & (np.abs(p[:, 0] - xm) < 0.022)
    keep = ~low[f].all(1)
    return pv.PolyData(p, np.column_stack([np.full(keep.sum(), 3), f[keep]])).clean()


def tubes(radius_factor):
    """The network as tubes of radius radius_factor * r, with each tube
    point's network vertex in "vid"."""
    d = data()
    net = pv.PolyData(d["pts"], lines=d["lines"])
    net.point_data["rr"] = radius_factor * d["r"]
    net.point_data["vid"] = np.arange(len(d["pts"]), dtype=float)
    net = net.strip(join=True)
    tube = net.tube(scalars="rr", absolute=True, n_sides=16, capping=False)
    tube.point_data["vid"] = np.rint(tube.point_data["vid"]).astype(int)
    return tube


def conc_at(k, t_h):
    """Model k's periarterial concentration at t_h hours (linear in time
    between the saved steps, 120 s apart)."""
    d = data()
    s = t_h * 3600 / (d["t"][1] - d["t"][0])
    i = min(int(s), len(d["t"]) - 2)
    w = s - i
    return (1 - w) * d["c"][k][i] + w * d["c"][k][i + 1]


def rgb_conc(c):
    s = (np.log10(np.clip(c, C_LO, C_HI)) - np.log10(C_LO)) / np.log10(C_HI / C_LO)
    rgb = TRACER(s)[:, :3]
    rgb[c <= C_LO] = matplotlib.colors.to_rgb(SLATE)
    return (255 * rgb).astype(np.uint8)


def rgb_arrive(fta):
    rgb = ARRIVE(np.clip(np.nan_to_num(fta, nan=0.0) / ARRIVE_MAX, 0, 1))[:, :3]
    rgb[np.isnan(fta)] = matplotlib.colors.to_rgb(SLATE)
    return (255 * rgb).astype(np.uint8)


def view_dir(az):
    a, e = np.radians(az), np.radians(EL)
    return np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def fit(points, azimuths, w_px, h_px, W, H):
    """Focal point and distance so that points fit w_px x h_px (centred) of a
    W x H window at every azimuth, in perspective (the last azimuth's view is
    centred)."""
    tan = np.tan(np.radians(VIEW_ANGLE / 2))
    focal = points.mean(0)
    dist = 0.0
    for az in azimuths:
        d = view_dir(az)
        up = np.array([0.0, 0.0, 1.0]) - d[2] * d
        up /= np.linalg.norm(up)
        right = np.cross(up, d)
        f, D = points.mean(0), 0.5
        for _ in range(6):  # scale and recentre until the box fits
            q = points - (f + D * d)
            z = -(q @ d)
            u, v = (q @ right) / z / tan * H / 2, (q @ up) / z / tan * H / 2  # px
            k = max((u.max() - u.min()) / w_px, (v.max() - v.min()) / h_px)
            f = f + right * (u.max() + u.min()) / 2 * 2 * tan * D / H
            f = f + up * (v.max() + v.min()) / 2 * 2 * tan * D / H
            D *= k
        dist = max(dist, D)
        focal = f  # the last azimuth's centre
    return focal, dist


def plotter(W, H):
    pl = pv.Plotter(off_screen=True, window_size=(W * SS, H * SS), border=False)
    pl.set_background("black")
    return pl


def camera(pl, focal, dist, az):
    pl.camera.focal_point = tuple(focal)
    pl.camera.position = tuple(focal + dist * view_dir(az))
    pl.camera.up = (0.0, 0.0, 1.0)
    pl.camera.view_angle = VIEW_ANGLE
    pl.renderer.ResetCameraClippingRange()


def shot(pl):
    img = Image.fromarray(pl.screenshot(return_img=True))
    pl.close()
    return img.resize((img.width // SS, img.height // SS), Image.LANCZOS)


def ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


_T = {}


def tube(kind):
    if kind not in _T:
        _T[kind] = tubes({"artery": 1.0, "pvs": PVS_RATIO}[kind])
    return _T[kind]


def brain_frame(i):
    d = data()
    az = AZ0 + TURN * (1 - ease(i / (N["brain"] - 1)))
    pts = np.vstack([d["pial"].points, d["pts"]])
    focal, dist = fit(pts, np.linspace(AZ0 + TURN, AZ0, 9), 940, 940, P, P)
    pl = plotter(P, P)
    pl.add_mesh(d["pial"], color=BRAIN, opacity=0.08, smooth_shading=True, specular=0.2)
    pl.add_mesh(tube("artery"), color=ARTERY, smooth_shading=True, specular=0.3)
    pl.add_mesh(tube("pvs"), color=SLEEVE, opacity=0.3, smooth_shading=True)
    camera(pl, focal, dist, az)
    return shot(pl), {"phase": "brain"}


def labels(alpha=1.0):
    """The models' names, left of each half's network (34 px DejaVu Sans;
    the composer centres a label on xy): the left column holds the text (time
    stamp above, labels, colour bar below), the networks sit to the right."""
    out = []
    for k, name in enumerate(NAMES):
        w = 0.6 * 34 * len(name)
        out.append(
            {"text": name, "xy": [44 + w / 2, P // 4 + k * P // 2], "alpha": alpha}
        )
    return out


def halves(colour_k, az):
    """Two stacked views of the network (top: baseline, bottom: high
    perivascular flow), coloured per vertex by colour_k(k)."""
    d = data()
    focal, dist = fit(
        d["pts"], [AZ0 - WOBBLE / 2, AZ0 + WOBBLE / 2, AZ0], 960, 450, P, P // 2
    )
    # the networks to the right (by SHIFT px), clear of the text column
    v = view_dir(AZ0)
    right = np.cross(np.array([0.0, 0.0, 1.0]) - v[2] * v, v)
    right /= np.linalg.norm(right)
    tan = np.tan(np.radians(VIEW_ANGLE / 2))
    focal = focal - right * SHIFT * 2 * tan * dist / (P // 2)
    img = Image.new("RGB", (P, P))
    t = tube("pvs")
    for k in range(2):
        t.point_data["rgb"] = colour_k(k)[t.point_data["vid"]]
        pl = plotter(P, P // 2)
        pl.add_mesh(t, scalars="rgb", rgb=True, smooth_shading=True, specular=0.25)
        camera(pl, focal, dist, az)
        img.paste(shot(pl), (0, k * P // 2))
    return img


def spread_frame(i):
    t_h = T_SPREAD * min(i / (SPREAD_RUN - 1), 1.0)
    img = halves(lambda k: rgb_conc(conc_at(k, t_h)), AZ0)
    return img, {"phase": "spread", "stamp": f"{t_h:.1f} h", "labels": labels()}


def arrival_frame(i):
    d = data()
    az = AZ0 + WOBBLE * np.sin(2 * np.pi * i / (N["arrival"] - 1) - np.pi / 2) * 0.5
    img = halves(lambda k: rgb_arrive(d["fta"][k]), az)
    return img, {"phase": "arrival", "labels": labels()}


MAKE = {"brain": brain_frame, "spread": spread_frame, "arrival": arrival_frame}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(out, workers=3, only=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data()  # builds the pial cache once, before the workers start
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
        MAKE[phase](round(float(sys.argv[3]) * (N[phase] - 1)))[0].save(sys.argv[4])
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

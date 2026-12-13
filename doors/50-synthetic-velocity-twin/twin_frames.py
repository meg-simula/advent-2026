"""Stills and frames: the synthetic tracer snapshots and the flow found
between them, on the paper's public example mesh (Zenodo 8036492), from the
twin run (results/ex3/<case>/) and the data run's hourly tracer
(twin.py --data-only).

The view: a horizontal (axial) cut through the brain at z = 25 mm, seen from
above at a slight tilt; the rest of the brain a faint shell. Tracer in the
calendar's ember orange (the brain tracer); the flow's speed in mako with arrows on a regular 5 mm grid
(direction only, or length proportional to speed); for the stills also the
change between the snapshots and the component into / out of the tissue
(along the gradient of the distance to the brain surface).

Usage:
  python twin_frames.py frames <out_dir> <run_dir> <data_dir>
  python twin_frames.py stills <out_dir> <case_dir> [<case_dir> ...]
  python twin_frames.py opening <out_dir> <data_dir>   (twin.py --data-only --early)
  python twin_frames.py iterations <out_dir> <run_dir> (evals.txt, iterations.csv, opt_phi_*.h5)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fields

pv.OFF_SCREEN = True
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
# the tracer in the brain: ember orange, the calendar's brain tracer (deep
# red to saturated orange, no white); the tracer in the fluid is gold
TRACER = matplotlib.colors.LinearSegmentedColormap.from_list(
    "ember",
    [
        (0.0, "#000000"),
        (0.25, "#4a261f"),
        (0.5, "#ae5941"),
        (0.75, "#ff5802"),
        (0.9, "#ff6e17"),
        (1.0, "#ff7a23"),
    ],
)
CHANGE = matplotlib.colors.LinearSegmentedColormap.from_list(  # loss blue, gain ember
    "change",
    ["#9fd0f2", "#2f74c0", "#1c2a4a", "#151515", "#4a261f", "#ae5941", "#ff7a23"],
)
# signed flow, + into the tissue: the calendar's mako diverging map
# (MAKO_DIV): lilac out, #151515 at zero, mako in
INOUT = matplotlib.colors.LinearSegmentedColormap.from_list(
    "mako_div",
    [
        (0, "#f0e4ff"),
        (0.15, "#c3a2f0"),
        (0.30, "#9573d1"),
        (0.42, "#4c3478"),
        (0.5, "#151515"),
        (0.6, "#2c3e6b"),
        (0.72, "#357ba3"),
        (0.86, "#49c1ad"),
        (1, "#def5e5"),
    ],
)
MAKO = matplotlib.colors.ListedColormap(
    sns.color_palette("mako", as_cmap=True)(np.linspace(0.12, 1.0, 256)), "mako_lift"
)
UM_PER_MIN = 0.06  # 1 um/min in mm/h (the solver's units)
Z_CUT = 25.0  # mm


class Scene:
    def __init__(self):
        X, T = fields.mesh()
        self.T = T
        cells = np.hstack([np.full((len(T), 1), 4), T]).ravel()
        self.g = pv.UnstructuredGrid(cells, np.full(len(T), pv.CellType.TETRA), X)
        F = np.sort(
            np.concatenate(
                [T[:, [0, 1, 2]], T[:, [0, 1, 3]], T[:, [0, 2, 3]], T[:, [1, 2, 3]]]
            ),
            axis=1,
        )
        u, cnt = np.unique(F, axis=0, return_counts=True)
        bv = np.unique(u[cnt == 1])
        self.g["depth"] = cKDTree(X[bv]).query(X)[0]
        gd = self.g.compute_derivative(scalars="depth").point_data["gradient"]
        n = np.linalg.norm(gd, axis=1, keepdims=True)
        self.g["inward"] = gd / np.maximum(n, 1e-9)
        self.shell = self.g.extract_surface().clip(
            normal="z", origin=(0, 0, Z_CUT), invert=True
        )
        b = self.g.bounds
        xs = np.arange(b[0], b[1], 5.0)
        ys = np.arange(b[2], b[3], 5.0)
        P = np.array([[x, y, Z_CUT + 0.3] for x in xs for y in ys])
        self.grid_pts = pv.PolyData(P)

    def load(self, case):
        case = Path(case)
        for key, fn in (("c0", "c0_obs.h5"), ("c1", "c1_obs.h5")):
            self.g[key] = fields.vertex_values(case / fn, self.T)
        self.g["dc"] = self.g["c1"] - self.g["c0"]
        for key, fn in (("true", "phi_true.h5"), ("rec", "phi_recovered.h5")):
            if (case / fn).exists():
                self.set_phi(
                    key, fields.vertex_values(case / fn, self.T, ncomp=3) / UM_PER_MIN
                )

    def set_phi(self, key, phi):
        self.g["phi_" + key] = phi
        self.g["speed_" + key] = np.linalg.norm(phi, axis=1)
        self.g["in_" + key] = np.sum(phi * self.g["inward"], axis=1)

    def arrows(self, key, um_per_mm=0.25, min_speed=0.05, unit=None, spacing=None):
        """Arrows on a regular grid in the cut (5 mm, or spacing mm): length
        proportional to the speed (1 mm per um_per_mm), or all unit mm long
        (direction only; the colour gives the speed)."""
        grid = self.grid_pts
        if spacing:
            b = self.g.bounds
            grid = pv.PolyData(
                np.array(
                    [
                        [x, y, Z_CUT + 0.3]
                        for x in np.arange(b[0], b[1], spacing)
                        for y in np.arange(b[2], b[3], spacing)
                    ]
                )
            )
        s = grid.sample(self.g)
        ok = s["vtkValidPointMask"].astype(bool)
        v = s["phi_" + key][ok]
        sp = np.linalg.norm(v, axis=1)
        keep = sp > min_speed
        pts = pv.PolyData(s.points[ok][keep])
        pts["v"] = v[keep]
        pts["len"] = (
            np.full(keep.sum(), float(unit)) if unit else sp[keep] / um_per_mm
        )  # mm of arrow
        if pts.n_points == 0:
            return None
        fat = unit is not None and unit > 4  # long arrows, drawn thicker
        return pts.glyph(
            orient="v",
            scale="len",
            factor=1.0,
            geom=pv.Arrow(
                tip_length=0.3 if fat else 0.35,
                tip_radius=0.14 if fat else 0.12,
                shaft_radius=0.05 if fat else 0.04,
            ),
        )

    def render(
        self, scalars, cmap, clim, arrows=None, zoom=None, size=1080, mesh=False
    ):
        """The cut; with mesh, the finite element mesh faintly on it."""
        pl = pv.Plotter(off_screen=True, window_size=(size, size))
        pl.set_background("black")
        pl.enable_anti_aliasing("ssaa")
        pl.add_mesh(self.shell, color="#9aa0a6", opacity=0.08, smooth_shading=True)
        cut = self.g.slice(normal="z", origin=(0, 0, Z_CUT))
        pl.add_mesh(cut, scalars=scalars, cmap=cmap, clim=clim, show_scalar_bar=False)
        if mesh:
            pl.add_mesh(
                cut, style="wireframe", color="#ffffff", opacity=0.07, line_width=0.6
            )
        edges = cut.extract_feature_edges(
            boundary_edges=True,
            feature_edges=False,
            manifold_edges=False,
            non_manifold_edges=False,
        )
        pl.add_mesh(edges, color="#d8d8d8", line_width=1.5)
        if arrows is not None:
            pl.add_mesh(arrows, color="white")
        c = np.array(cut.center) if zoom is None else np.array(zoom[0])
        dist = 1.18 if zoom is None else zoom[1]  # the whole cut in the frame
        pl.camera.focal_point = c
        pl.camera.position = c + dist * np.array([0.0, -150.0, 260.0])
        pl.camera.up = (0, 1, 0)
        pl.camera.view_angle = 30
        img = pl.screenshot(return_img=True)
        pl.close()
        return Image.fromarray(img)


def label(img, text, sub=None):
    d = ImageDraw.Draw(img)
    d.text((24, 20), text, fill="#f0f0f0", font=ImageFont.truetype(FONT, 30))
    if sub:
        d.text((24, 60), sub, fill="#bbbbbb", font=ImageFont.truetype(FONT, 22))
    return img


ZOOM = ((-35.0, 30.0, Z_CUT), 0.32)  # left frontal cortex, close up


def stills(out, cases):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sc = Scene()
    for case in cases:
        name = Path(case).name
        title = name
        sc.load(case)
        label(sc.render("c0", TRACER, (0, 1)), f"{title} · tracer, snapshot 1").save(
            out / f"{name}_c0.png"
        )
        label(sc.render("c1", TRACER, (0, 1)), f"{title} · tracer, snapshot 2").save(
            out / f"{name}_c1.png"
        )
        label(
            sc.render("dc", CHANGE, (-0.3, 0.3)),
            f"{title} · change, 2 − 1",
            "blue: less tracer, orange: more",
        ).save(out / f"{name}_dc.png")
        for key in ("true", "rec"):
            if "phi_" + key not in sc.g.point_data:
                continue
            sp = sc.g["speed_" + key]
            if sp.max() == 0:
                continue
            what = "truth" if key == "true" else "recovered"
            label(
                sc.render("speed_" + key, MAKO, (0, 3)),
                f"{title} · V1 speed, {what}",
                "mako, 0–3 µm/min",
            ).save(out / f"{name}_V1_{key}.png")
            label(
                sc.render("in_" + key, INOUT, (-2, 2)),
                f"{title} · V2 into / out of the tissue, {what}",
                "mint: into the tissue, lilac: out, ±2 µm/min",
            ).save(out / f"{name}_V2_{key}.png")
            label(
                sc.render(
                    "speed_" + key,
                    MAKO,
                    (0, 3),
                    arrows=sc.arrows(key, um_per_mm=0.5),
                    zoom=ZOOM,
                ),
                f"{title} · V3 close-up, {what}",
                "arrows on a 5 mm grid, 1 mm per 0.5 µm/min",
            ).save(out / f"{name}_V3_{key}.png")
        print("done", name, flush=True)


def write_phase(out, meta, phase, items, blend=6, info=None):
    """items: [(image, stamp, hold frames)]; cross-fades of `blend` frames
    between; info: extra frames.json entries for every frame (labels)."""
    extra = info or {}
    for j, (img, stamp, hold) in enumerate(items):
        if j > 0 and blend:
            prev = items[j - 1][0]
            for k in range(1, blend + 1):
                w = k / (blend + 1)
                frame = Image.blend(prev, img, w)
                n = len(meta["frames"])
                frame.save(out / f"f{n:04d}.png")
                meta["frames"].append(
                    {
                        "phase": phase,
                        "stamp": stamp if w >= 0.5 else items[j - 1][1],
                        **extra,
                    }
                )
        for _ in range(hold):
            n = len(meta["frames"])
            img.save(out / f"f{n:04d}.png", compress_level=1)
            meta["frames"].append({"phase": phase, "stamp": stamp, **extra})


def side_by_side(left, right, size=530, gap=10):
    """Two renders of the cut side by side in one panel."""
    P = left.size[0]
    img = Image.new("RGB", (P, P))
    y = (P - size) // 2
    x0 = (P - 2 * size - gap) // 2
    img.paste(left.resize((size, size), Image.LANCZOS), (x0, y))
    img.paste(right.resize((size, size), Image.LANCZOS), (x0 + size + gap, y))
    return img, [x0 + size // 2, x0 + size + gap + size // 2], y


def frames(out, R, data):
    """The panel phases: two explanations for the same two snapshots.
    R: the twin's run (c0_obs, c1_obs, opts/, c_recovered); data: the first
    explanation's tracer hour by hour (twin.py --data-only: c_data_<h>.h5)."""
    import csv
    import json

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("f*.png"):
        f.unlink()
    meta = {"fps": 30, "frames": []}
    R, data = Path(R), Path(data)
    sc = Scene()
    sc.load(R)
    c0 = sc.render("c0", TRACER, (0, 1))
    c1 = sc.render("c1", TRACER, (0, 1))
    write_phase(
        out,
        meta,
        "snaps",
        [(c0, "snapshot 1", 12), (c1, "18 hours later", 16)],
        blend=8,
    )
    # the first explanation, hour by hour: diffusion 3.5x, clearance
    items = [(c0, "0 h", 8)]
    for h in range(1, 19):
        sc.g["ch"] = fields.vertex_values(data / f"c_data_{h}.h5", sc.T)
        items.append((sc.render("ch", TRACER, (0, 1)), f"{h} h", 24 if h == 18 else 3))
    write_phase(out, meta, "diffusion", items, blend=2)
    # the second: the optimiser's flow, step by step (opts/opt_phi_<k>.h5)
    with open(R / "opts/optimization_values.csv") as f:
        n = sum(1 for r in csv.reader(f) if r and r[0][0].isdigit())
    ks = sorted(int(q.stem.split("_")[-1]) for q in (R / "opts").glob("opt_phi_*.h5"))
    items = []
    for k in ks:
        phi = fields.vertex_values(R / f"opts/opt_phi_{k}.h5", sc.T, ncomp=3)
        sc.set_phi("k", phi / UM_PER_MIN)
        img = sc.render(
            "speed_k",
            MAKO,
            (0, 4),
            arrows=sc.arrows("k", unit=3.5, min_speed=0.3),
        )
        items.append((img, f"step {k} of {n}", 26 if k == ks[-1] else 6))
    write_phase(out, meta, "flow", items, blend=4)
    # both reproduce snapshot 2: the data beside the flow model's
    sc.g["crec"] = fields.vertex_values(R / "c_recovered.h5", sc.T)
    img, xs, y = side_by_side(c1, sc.render("crec", TRACER, (0, 1)))
    labels = [
        {"text": t, "xy": [x, y - 10], "size": 26, "color": [220, 220, 220]}
        for t, x in zip(("diffusion ×3.5, clearance", "flow, diffusion"), xs)
    ]
    write_phase(out, meta, "both", [(img, "", 1)], info={"labels": labels})
    (out / "frames.json").write_text(json.dumps(meta))
    print(len(meta["frames"]), "frames", flush=True)


GOLD_LINE = "#e3b955"  # the tracer in the fluid around the brain
EMBER_LINE = "#ff7a23"  # the tracer in the brain (the top of TRACER)


def surface(t, rise=4.5, fall=36.0):
    """The tracer at the brain's surface (twin.surface with twin.py's defaults),
    relative to its peak."""
    peak = np.log(fall / rise) * rise * fall / (fall - rise)
    top = np.exp(-peak / fall) - np.exp(-peak / rise)
    return (np.exp(-t / fall) - np.exp(-t / rise)) / top


def curves_image(t_now, ts, means, w=900, h=260, t_end=48.0):
    """The tracer around the brain (gold) and its mean in the brain (ember),
    both relative to the surface peak, drawn from injection up to t_now with a
    dot at the head."""
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="black")
    ax = fig.add_axes([0.04, 0.2, 0.92, 0.75], facecolor="black")
    tt = np.linspace(0, t_now, max(2, int(t_now * 10) + 1))
    ax.plot(tt, surface(tt), color=GOLD_LINE, lw=3, solid_capstyle="round")
    k = ts <= t_now + 1e-9
    ax.plot(ts[k], means[k], color=EMBER_LINE, lw=3, solid_capstyle="round")
    ax.plot(t_now, surface(t_now), "o", color=GOLD_LINE, ms=11)
    ax.plot(t_now, np.interp(t_now, ts, means), "o", color=EMBER_LINE, ms=11)
    ax.text(15, 1.0, "around the brain", color=GOLD_LINE, fontsize=17)
    ax.text(14, 0.5, "in the brain (mean)", color=EMBER_LINE, fontsize=17)
    ax.set_xlim(0, t_end + 1)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([])
    ax.set_xticks([0, 6, 24, 48])
    ax.set_xticklabels(["0", "6", "24", "48 h"])
    ax.tick_params(colors="#bbbbbb", labelsize=16, length=0, pad=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#777777")
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    return img


def opening(out, data, t1=6.0):
    """The opening card: the synthetic data from injection to 48 h on the cut,
    with the mesh faintly on it, and below it the tracer around the brain and
    the mean in the brain up to that time. data: twin.py --data-only --early
    (c_early_<hours after injection>.h5 to snapshot 1, c_data_<hours since
    snapshot 1>.h5 after it)."""
    import json

    out, data = Path(out), Path(data)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("f*.png"):
        f.unlink()
    sc = Scene()
    X = sc.g.points
    T = sc.T
    vol = (
        np.abs(
            np.einsum(
                "ij,ij->i",
                X[T[:, 1]] - X[T[:, 0]],
                np.cross(X[T[:, 2]] - X[T[:, 0]], X[T[:, 3]] - X[T[:, 0]]),
            )
        )
        / 6.0
    )
    states = [(0.0, None)]
    states += sorted(
        (float(p.stem.split("_")[-1]), p) for p in data.glob("c_early_*.h5")
    )
    states += sorted(
        (t1 + float(p.stem.split("_")[-1]), p) for p in data.glob("c_data_*.h5")
    )
    ts, means, fields_ = [], [], []
    for t, p in states:
        c = np.zeros(len(X)) if p is None else fields.vertex_values(p, T)
        # negatives set to zero, as in the snapshots (twin.mri_like ->
        # non_negativize): the raw states dip below zero near the surface
        c = np.maximum(c, 0.0)
        ts.append(t)
        means.append(float(np.sum(vol * c[T].mean(axis=1)) / vol.sum()))
        fields_.append(c)
    ts, means = np.array(ts), np.array(means)
    holds = {6.0: 10, 24.0: 10, 48.0: 24}  # the snapshot times
    meta = {"fps": 30, "frames": []}
    items = []
    for t, c in zip(ts, fields_):
        sc.g["c_now"] = c
        img = Image.new("RGB", (1080, 1080))
        img.paste(sc.render("c_now", TRACER, (0, 1), size=820, mesh=True), (130, -20))
        img.paste(curves_image(t, ts, means), (90, 790))
        items.append((img, f"{t:g} h", holds.get(t, 1)))
    write_phase(out, meta, "opening", items, blend=1)
    (out / "frames.json").write_text(json.dumps(meta))
    print(f"opening: {len(meta['frames'])} frames, {len(items)} states")


def objective_image(it_now, its, js, w=900, h=230):
    """The optimiser's objective on a log scale, drawn up to it_now with a dot
    at the head (champagne)."""
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="black")
    ax = fig.add_axes([0.1, 0.24, 0.86, 0.7], facecolor="black")
    k = its <= it_now
    ax.plot(its[k], js[k], color="#e8d7ab", lw=3, solid_capstyle="round")
    ax.plot(it_now, js[k][-1], "o", color="#e8d7ab", ms=11)
    ax.set_yscale("log")
    ax.set_xlim(0, its.max() * 1.02)
    ax.set_ylim(js.min() * 0.7, js.max() * 1.5)
    ax.set_xlabel("iteration", color="#bbbbbb", fontsize=16, labelpad=4)
    ax.text(
        0.99,
        0.92,
        "objective",
        transform=ax.transAxes,
        ha="right",
        color="#e8d7ab",
        fontsize=17,
    )
    ax.tick_params(colors="#bbbbbb", labelsize=14, length=0, pad=6)
    ax.minorticks_off()
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#777777")
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    return img


def iterations(out, run):
    """The optimiser at work: the flow at the iterations listed in
    <run>/evals.txt (iteration, evaluation per line; opt_phi_<evaluation>.h5
    beside it), speed in mako with direction arrows on the cut, and the
    objective (<run>/iterations.csv) below, up to that iteration."""
    import csv
    import json

    out, run = Path(out), Path(run)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("f*.png"):
        f.unlink()
    with open(run / "iterations.csv") as f:
        rows = list(csv.DictReader(f))
    its = np.array([int(r["iteration"]) for r in rows])
    js = np.array([float(r["j"]) for r in rows])
    with open(run / "evals.txt") as f:
        pick = [tuple(map(int, line.split())) for line in f if line.strip()]
    sc = Scene()
    meta = {"fps": 30, "frames": []}
    items = []
    for n, (it, ev) in enumerate(pick):
        phi = fields.vertex_values(run / f"opt_phi_{ev}.h5", sc.T, ncomp=3)
        sc.set_phi("k", phi / UM_PER_MIN)
        img = Image.new("RGB", (1080, 1080))
        cut = sc.render(
            "speed_k",
            MAKO,
            (0, 4),
            arrows=sc.arrows("k", unit=3.5, min_speed=0.3),
            size=820,
            mesh=True,
        )
        img.paste(cut, (130, -10))
        img.paste(objective_image(it, its, js), (90, 830))
        items.append((img, f"iteration {it}", 24 if n == len(pick) - 1 else 2))
    write_phase(out, meta, "iterations", items, blend=4)
    (out / "frames.json").write_text(json.dumps(meta))
    print(f"iterations: {len(meta['frames'])} frames, {len(items)} iterates")


if __name__ == "__main__":
    if sys.argv[1] == "stills":
        stills(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == "frames":
        frames(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "opening":
        opening(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "iterations":
        iterations(sys.argv[2], sys.argv[3])

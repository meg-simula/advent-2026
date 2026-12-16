"""Frames for Gjerde et al. (J Appl Phys 2023): the paper's
arterial-tree run (Sect. IV.C: a six-generation pial tree, rat scale; cardiac
wave 10 Hz, 1 %, 100 mm; vasomotion wave 0.1 Hz, 10 %, 4 mm; 20 vasomotion
cycles), re-run here with the tree script's artery radius fixed
(patches/perivascular-peristalsis-*.patch; results/tree_20cycles_fixed), and
the paper's sleep estimate
(Sect. IV.B, Eq. 61; analytics/estimate_delta.py re-run for REM sleep and the
baseline, results/sleep_estimate).

The tree is drawn as the model has it: tubes for the artery (radius
r0 (1 + eps_c sin(k_c s - w_c t) + eps_v sin(k_v s - w_v t)), the prescribed
wall motion at true amplitude) inside its perivascular space (PVS; outer
radius 3 r0, beta = 3). The flow fields are the run's own: the cross-section
flux q (DG1, every saved step, sols/q_*.h5), mapped to the tree by
extract_tree.py (inside the code's image), divided by the model's
cross-section area pi ((3 r0)^2 - R1^2) for the mean flow speed.

Phases (panel frames, 1080 x 1080):
  tree   the tree, still (a fixed oblique view), the vasomotion wave running
         along it (sped up 2.5x);
         artery and perivascular space labelled
  beat   three heartbeats (t = 50.00-50.30 s), slowed down 10x: the
         computed flow on the network of lines, coloured by the mean
         speed in each cross-section (viridis; no arrows)
  vaso   one vasomotion cycle (t = 50-60 s), each heartbeat averaged out
         (mean over 0.1 s), sped up 2x: the same, on its own scale
  estimate  the paper's net-flow formula (Eqs. 57-58) against the network
         simulations (run_comparison.py, a single element, L = 1 mm,
         beta = 2, eps = 0.1, 1 Hz; dt = T/100, 10 cycles): the curve
         Eq. 57's wavelength dependence <Q'>(lambda) = C F(2 pi L / lambda),
         F(l) = (1/l) (1/2 - (1 - cos l) / l^2), through Table I's analytic
         value at lambda = 1 (the other three analytic values lie on it), and
         the network simulations at the paper's finest time step as points
  sleep  the sleep estimate: the cross-sections of the baseline and REM sleep
         (Bojarskaite et al., via the paper) to scale, the artery pulsing with
         vasomotion (10 %, sped up 4x), and the estimate's net speeds

Also writes results/net.json (the traces card: the flow at the tree's root,
nL/s, and the net volume pumped into the tree, nL, from t = 10 s).

Usage: python tree_frames.py frames <out dir> [workers] [phase]
       python tree_frames.py preview <phase> <frac> <out.png>
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RUN = (
    HERE / "results/tree_20cycles_fixed"
)  # the tree script with the artery radius fixed
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
N = {"tree": 120, "beat": 90, "vaso": 135, "estimate": 135, "sleep": 150}
DT = 0.01  # s; saved step i is the solution at t = (i + 1) DT
EPS, LAM, FREQ = (0.01, 0.1), (100.0, 4.0), (10.0, 0.1)  # args.txt (cardiac, vaso)
BETA = 3.0  # the script's default: outer radius 3 r0
WALL = 3.0  # card 1 only: the artery's radial wall motion magnified (stated on screen)
BEAT_T0, VASO_T0 = 50.0, 50.0  # s, windows shown (after the first 5 cycles)
U_BEAT, U_VASO = (
    300.0,
    12.0,
)  # um/s, colour scales (saturating above; fixed run: p95 178 and 8.4)
ARTERY = "#b04a44"
CSF = "#4fc0e6"
WHITE = (235, 235, 235)
# the flow's direction along the arteries (no arrows, the translucent
# perivascular sleeve around the red artery kept): violet towards the root,
# teal to mint towards the tips, slate at zero (amber would make the red
# artery inside read orange)
DIRECTION = ["#d9c8ff", "#8f74d6", "#3d4a57", "#3a9fa5", "#c3f0de"]
DIV = matplotlib.colors.LinearSegmentedColormap.from_list("direction", DIRECTION)
MAKO = matplotlib.colors.ListedColormap(  # mako from 0.35 (as the door on 3 Dec)
    sns.color_palette("mako", as_cmap=True)(np.linspace(0.35, 1.0, 256))
)
VIRIDIS = matplotlib.colormaps["viridis"]  # the series' flow colours

_g = {}


def geom():
    """Per edge, its mesh points in order along it (the flux's DG1 values at
    each point averaged), as one polyline set; s and r0 per point."""
    if _g:
        return _g
    d = np.load(RUN / "tree_dofs.npz")
    X, de, s = d["dof_x"], d["dof_edge"], d["dof_s"]
    pos, edges, tang = d["pos"], d["edges"], d["tangent"]
    rows, cols, pts, ps, pr, pe, lines = [], [], [], [], [], [], []
    for e, (u, v) in enumerate(edges):
        dofs = np.flatnonzero(de == e)
        length = np.linalg.norm(pos[v] - pos[u])
        tt = np.round((X[dofs] - pos[u]) @ tang[e] / length, 6)
        first = len(pts)
        for k, t in enumerate(np.unique(tt)):
            here = dofs[tt == t]
            rows += [len(pts)] * len(here)
            cols += list(here)
            pts.append(pos[u] + t * (pos[v] - pos[u]))
            ps.append(s[here].mean())
            pr.append(d["radius"][e])
            pe.append(e)
        lines.append(np.arange(first, len(pts)))
    n = len(pts)
    M = np.zeros((n, len(X)))
    for r, c in zip(rows, cols):
        M[r, c] = 1.0
    M /= M.sum(axis=1, keepdims=True)
    pts = np.array(pts)
    pts = np.c_[pts[:, :2], np.zeros(n)] if pts.shape[1] == 2 else pts
    _g.update(
        M=M,
        pts=pts,
        s=np.array(ps),
        r0=np.array(pr),
        edge=np.array(pe),
        lines=lines,
        pos=np.c_[pos[:, :2], np.zeros(len(pos))],
        edges=edges,
        tangent=np.c_[tang[:, :2], np.zeros(len(tang))],
        length=d["length"],
        h5=RUN / "results/interacting/sols" / str(d["qfile"]),
        n_steps=int(d["n_steps"]),
    )
    return _g


def waves(t, s):
    """The two travelling waves of the run's wall motion at time t."""
    k = [2 * np.pi / lam for lam in LAM]
    w = [2 * np.pi * f for f in FREQ]
    return [EPS[j] * np.sin(k[j] * s - w[j] * t) for j in range(2)]


def speed(q, t):
    """Mean flow speed (um/s) from the flux (mm^3/s) at the points: q / A with
    the model's area, A = pi ((beta r0)^2 - R1^2), R1 = r0 (1 + both waves)
    (run_interaction_simulation.py, fixed)."""
    g = geom()
    c, v = waves(t, g["s"])
    r1 = g["r0"] * (1 + c + v)
    area = np.pi * ((BETA * g["r0"]) ** 2 - r1**2)
    return 1000.0 * (g["M"] @ q) / area


def flux(i):
    with h5py.File(geom()["h5"], "r") as f:
        return f[f"q/vector_{i}"][:].ravel()


def step(t):
    return round(t / DT) - 1


def polylines(radius, scalars=None):
    g = geom()
    p = pv.PolyData(g["pts"])
    p.lines = np.concatenate([np.r_[len(ln), ln] for ln in g["lines"]])
    p.point_data["r"] = radius
    if scalars is not None:
        p.point_data["u"] = scalars
    return p


def plotter():
    pl = pv.Plotter(off_screen=True, window_size=(1080, 1080), border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    return pl


def camera(pl, azimuth=0.0, tilt=38.0, dist=8.6, fy=1.85, fx=0.2):
    """Looking down onto the tree's plane, tilted (the tree grows upwards on
    screen), turned about the vertical by azimuth."""
    focal = np.array([fx, fy, 0.0])
    a, b = np.radians(tilt), np.radians(azimuth)
    view = np.array([np.sin(b) * np.sin(a), -np.cos(b) * np.sin(a), np.cos(a)])
    pl.camera.focal_point = tuple(focal)
    pl.camera.position = tuple(focal + dist * view)
    pl.camera.up = (-np.sin(b) * np.cos(a), np.cos(b) * np.cos(a), np.sin(a))
    pl.camera.view_angle = 30
    pl.renderer.ResetCameraClippingRange()


def screen(pl, xyz):
    from vtkmodules.vtkRenderingCore import vtkCoordinate

    c = vtkCoordinate()
    c.SetCoordinateSystemToWorld()
    c.SetValue(*map(float, xyz))
    x, y = c.GetComputedDoubleDisplayValue(pl.renderer)
    return x, pl.window_size[1] - y


def tree_scene(
    pl, t, u=None, clim=None, pvs_opacity=0.35, cmap=None, flow_opacity=0.6, wall=1.0
):
    """Artery tubes (the prescribed wall motion at time t, red) inside the
    perivascular space, a translucent sleeve: CSF blue, or coloured by the
    flow u when given (cmap, clim), translucent enough that the artery stays
    visible."""
    g = geom()
    c, v = waves(t, g["s"])
    ra = g["r0"] * (1 + wall * (c + v))  # wall: the radial motion magnified (card 1)
    art = polylines(ra).tube(scalars="r", absolute=True, n_sides=24, capping=True)
    pl.add_mesh(art, color=ARTERY, smooth_shading=True)
    pvs = polylines(BETA * g["r0"], u).tube(
        scalars="r", absolute=True, n_sides=24, capping=True
    )
    if u is None:
        pl.add_mesh(pvs, color=CSF, opacity=pvs_opacity, smooth_shading=True)
    else:
        pl.add_mesh(
            pvs,
            scalars="u",
            cmap=cmap if cmap is not None else DIV,
            clim=clim,
            opacity=flow_opacity,
            smooth_shading=True,
            show_scalar_bar=False,
        )


def network(pl, u, cmap, clim, width=16):
    """The model's network of lines (the tree's edges, through the flux's
    mesh points), coloured by u at the points, drawn as tubes of constant
    screen width."""
    pl.add_mesh(
        polylines(geom()["r0"], u),
        scalars="u",
        cmap=cmap,
        clim=clim,
        line_width=width,
        render_lines_as_tubes=True,
        show_scalar_bar=False,
    )


def shot(pl):
    pl.render()
    return Image.fromarray(pl.screenshot(None, return_img=True))


def smooth_text(img, x, y, text, size, fill, align="left"):
    """Text at a sub-pixel position (drawn 4x larger on a small transparent
    patch and scaled down), so labels that follow the turning scene glide
    instead of stepping a pixel at a time."""
    ss, pad = 4, 6
    ft = ImageFont.truetype(FONT, size * ss)
    w = ft.getlength(text) / ss
    if align == "center":
        x -= w / 2
    ix, iy = int(np.floor(x)), int(np.floor(y))
    patch = Image.new(
        "RGBA", ((int(w) + 2 * pad) * ss, (size + 2 * pad) * ss), (0, 0, 0, 0)
    )
    ImageDraw.Draw(patch).text(
        ((x - ix + pad) * ss, (y - iy + pad) * ss), text, font=ft, fill=fill + (255,)
    )
    small = patch.resize((int(w) + 2 * pad, size + 2 * pad), Image.LANCZOS)
    img.paste(small, (ix - pad, iy - pad), small)


def tree_frame(i):
    """The tree, still, from a fixed oblique view, close; the vasomotion wave
    runs along it (2.5x), the artery's wall motion magnified WALL x (the
    sleeve's outer wall fixed, as in the model). Labels without leader
    lines, beside what they name:
    "artery" just below the root vessel's open end, where the artery shows in
    cross-section, and "perivascular space" beside the root's sleeve; both
    follow the scene, drawn at sub-pixel positions."""
    t = VASO_T0 + 2.5 * i / 30.0
    pl = plotter()
    tree_scene(pl, t, wall=WALL)
    # a fixed oblique view, close (the geometry still and near, so the
    # vasomotion shows): the root and a few large branches fill the panel, the
    # root's open end shows the artery
    camera(pl, azimuth=16.0, tilt=50.0, dist=4.6, fy=0.78, fx=0.15)
    img = shot(pl)
    g = geom()
    ln = g["lines"][0]
    end, side = g["pts"][ln[0]], g["pts"][ln[len(ln) // 3]]
    r0 = g["r0"][ln[0]]
    a = screen(pl, end - (0, 1.25 * BETA * r0, 0))  # just below the open end
    b = screen(pl, side + (1.3 * BETA * r0, 0, 0))  # right of the sleeve
    pl.close()
    f = min(1.0, max(0.0, (i - 20) / 25))
    if f > 0:
        col = tuple(int(f * c) for c in WHITE)
        smooth_text(img, a[0], a[1] - 14, "artery", 28, col, align="center")
        smooth_text(img, b[0], b[1] - 16, "perivascular space", 28, col)
    return img, {"phase": "tree"}


def beat_frame(i):
    """Three heartbeats, slowed down 10x: the instantaneous flow speed."""
    t = BEAT_T0 + 0.3 * i / (N["beat"] - 1)
    k = step(t)
    tk = (k + 1) * DT
    u = speed(flux(k), tk)
    pl = plotter()
    network(pl, np.abs(u), VIRIDIS, (0.0, U_BEAT))
    camera(pl)
    img = shot(pl)
    pl.close()
    return img, {"phase": "beat", "t_ms": 1000 * tk, "stamp": f"{tk:.2f} s"}


def vaso_frame(i):
    """One vasomotion cycle: the flow speed with each heartbeat averaged out
    (the mean over the 10 saved steps of one heartbeat around t)."""
    t = VASO_T0 + 10.0 * i / (N["vaso"] - 1)
    k = step(t)
    ks = range(max(k - 5, 0), min(k + 5, geom()["n_steps"]))
    u = np.mean([speed(flux(j), (j + 1) * DT) for j in ks], axis=0)
    pl = plotter()
    network(pl, np.abs(u), VIRIDIS, (0.0, U_VASO))
    camera(pl)
    img = shot(pl)
    pl.close()
    return img, {"phase": "vaso", "t_ms": 1000 * t, "stamp": f"{t:.1f} s"}


def sleep_frame(i):
    """The paper's sleep estimate (Sect. IV.B, Eq. 61), calm:
    awake (the paper's baseline) and REM-sleep cross-sections of mouse
    penetrating arterioles (Bojarskaite et al.: r_o 6 and 7 um, r_e 13 and
    12 um) side by side to one scale, the awake radii faint and dashed on the
    REM one (its outer circle is the smaller: 24 vs 26 um across), the artery
    pulsing with vasomotion (eps = 0.1, sped up 4x), and the two estimated
    net speeds (estimate_delta.py, re-run); the title is the card's."""
    est = {}
    for k in ("baseline", "rem"):
        txt = (HERE / f"results/sleep_estimate/{k}.txt").read_text()
        est[k] = float(txt.split("v_max (microm/s) =")[1].split()[0])
    t = 4.0 * i / 30.0  # s of vasomotion
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="black")
    ax.set_xlim(0, 1080)
    ax.set_ylim(1080, 0)
    ax.set_axis_off()
    um = 15.0  # px per micron, the same for both
    cy = 470
    cases = [
        ("baseline", "Awake", 6.0, 13.0, 270),
        ("rem", "REM sleep", 7.0, 12.0, 810),
    ]
    for key, title, ro, re, cx in cases:
        ra = ro * (1 + 0.1 * np.sin(2 * np.pi * 0.1 * t))
        ax.add_patch(plt.Circle((cx, cy), re * um, color=CSF, alpha=0.85, lw=0))
        ax.add_patch(plt.Circle((cx, cy), ra * um, color=ARTERY, lw=0))
        if key == "rem":  # the awake radii, faint and dashed, for comparison
            for r in (cases[0][3], cases[0][2]):
                ax.add_patch(
                    plt.Circle(
                        (cx, cy),
                        r * um,
                        fill=False,
                        ec="white",
                        lw=1.4,
                        ls=(0, (5, 4)),
                        alpha=0.55,
                    )
                )
        ax.text(cx, 190, title, color="white", fontsize=32, ha="center", va="center")
        ax.text(
            cx,
            790,
            f"{est[key]:.1f} µm/s",
            color="#79d6ae",
            fontsize=46,
            ha="center",
            va="center",
            fontweight="bold",
        )
    # the factor between them (Sect. IV.B: "a factor of 3.2"), and its source
    f = float(np.clip((i - 40) / 25, 0, 1))
    if f > 0:
        ax.annotate(
            "",
            xy=(632, 790),
            xytext=(448, 790),
            arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 2.5},
            alpha=f,
        )
        ax.text(
            540,
            745,
            f"×{est['rem'] / est['baseline']:.1f}",
            color="white",
            fontsize=34,
            ha="center",
            va="center",
            alpha=f,
        )
        ax.text(  # below the numbers (the cross-sections sit up
            540,  # under the headline, aligned with the awake card)
            880,
            "estimated from the measured vessel sizes alone",
            color="#bbbbbb",
            fontsize=24,
            ha="center",
            va="center",
            alpha=f,
        )
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return img, {"phase": "sleep"}


def table(log):
    """The comparison table run_comparison.py prints: per lambda, the network
    simulation's and the formula's net flow (mm^3/s)."""
    rows = {}
    for line in (HERE / log).read_text().splitlines():
        parts = line.replace("\\", "").split("&")
        if len(parts) == 3 and parts[0].strip().replace(".", "").isdigit():
            lam = float(parts[0])
            num = float(parts[1].split("(")[0])
            ana = float(parts[2])
            rows[lam] = (num, ana)
    return rows


def F(ell):
    """Eq. 58: the net flow's dependence on ell = 2 pi L / lambda."""
    return (0.5 - (1 - np.cos(ell)) / ell**2) / ell


def estimate_frame(i):
    """Eq. 57 against the network simulations (Table I (a): one element,
    L = 1 mm, beta = 2, eps = 0.1, 1 Hz; dt = T/100): the formula's curve
    draws in, then the simulations appear as points; net flow in nL/s."""
    rows = table("run_tableIa_ts100.log")
    lam = np.array(sorted(rows))
    num = np.array([rows[x][0] for x in lam]) * 1e3  # nL/s
    ana = np.array([rows[x][1] for x in lam]) * 1e3
    C = ana[lam == 1.0][0] / F(2 * np.pi)
    xs = np.logspace(np.log10(0.05), np.log10(20.0), 400)
    ys = C * F(2 * np.pi / xs)
    grow = float(np.clip(i / 55, 0, 1))
    dots = float(np.clip((i - 62) / 20, 0, 1))
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    # clear of the equation overlay along the panel's bottom (~230 px)
    ax = fig.add_axes([0.15, 0.33, 0.78, 0.48], facecolor="black")
    n = max(2, int(grow * len(xs)))
    ax.plot(xs[:n], ys[:n], color=VIRIDIS(0.62), lw=4.0, label="the formula")
    if grow >= 1:
        k = int(np.argmax(ys))
        ax.plot([xs[k]], [ys[k]], "o", ms=9, color=VIRIDIS(0.62))
        ax.annotate(
            "the best wavelength",
            (xs[k], ys[k]),
            xytext=(14, 18),
            textcoords="offset points",
            color="#cccccc",
            fontsize=18,
        )
    if dots > 0:
        ax.plot(
            lam,
            num,
            "o",
            ms=17,
            mfc=VIRIDIS(0.95),
            mec="black",
            mew=1.5,
            alpha=dots,
            label="the network simulation",
        )
    ax.set_xscale("log")
    ax.set_xlim(0.05, 20)
    ax.set_ylim(0, 1.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#888888")
    ax.tick_params(colors="#bbbbbb", labelsize=18)
    ax.set_xticks([0.1, 1, 10])
    ax.set_xticklabels(["0.1", "1", "10"])
    ax.set_xlabel("wavelength of the wall's wave (mm)", color="#cccccc", fontsize=20)
    ax.set_ylabel("net flow (nL/s)", color="#cccccc", fontsize=20)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=19, labelcolor="#dddddd")
    for h in leg.legend_handles:
        h.set_alpha(1.0)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return img, {"phase": "estimate"}


def net_json(out):
    """The traces card's data, from t = 10 s (the script drops the first
    vasomotion cycle too): the flux at the root (nL/s) every 0.05 s and the
    net volume pumped into the tree (nL)."""
    g = geom()
    root = g["lines"][0][0]
    with h5py.File(g["h5"], "r") as f:
        q = np.array(
            [g["M"][root] @ f[f"q/vector_{i}"][:].ravel() for i in range(g["n_steps"])]
        )
    t = DT * (np.arange(len(q)) + 1)
    sel = t >= 10.0 - 1e-9
    cum = np.cumsum(q[sel]) * DT
    keep = np.arange(0, sel.sum(), 5)
    data = {
        "t_s": [round(float(v), 3) for v in t[sel][keep]],
        "q_root": [round(1e3 * float(v), 3) for v in q[sel][keep]],
        "net_root": [round(1e3 * float(v), 3) for v in cum[keep]],
    }
    Path(out).write_text(json.dumps(data))
    print(
        f"root: flux {1e3 * q.min():.0f}..{1e3 * q.max():.0f} nL/s; net "
        f"{1e3 * cum[-1]:.1f} nL over t = 10-200 s, "
        f"{1e3 * (cum[-1] - cum[np.searchsorted(t[sel], 50.0)]):.1f} nL over 50-200 s; "
        f"mean {1e3 * q[sel].mean():.3f} nL/s"
    )


MAKE = {
    "tree": tree_frame,
    "beat": beat_frame,
    "vaso": vaso_frame,
    "estimate": estimate_frame,
    "sleep": sleep_frame,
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
    meta.write_text(json.dumps({"fps": 30, "frames": info}))
    print("wrote", k, "frames to", out)


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        phase = sys.argv[2]
        MAKE[phase](round(float(sys.argv[3]) * (N[phase] - 1)))[0].save(sys.argv[4])
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )
    elif sys.argv[1] == "net":
        net_json(sys.argv[2])

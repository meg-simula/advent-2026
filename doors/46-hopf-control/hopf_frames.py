"""Frames for the door on Boullé et al., SIAM J Sci Comput 2023: flow past
an obstacle at the onset of vortex shedding (a Hopf bifurcation), and the shape
optimisation that moves that onset from Re 46 to Re 20 (the paper's Figs. 6-8),
from the re-runs in results/ns/ (README.md).

Phases (panel frames, 1080 x 1080):
  modes   the paper's four examples oscillating: the neuron model
          (FitzHugh-Nagumo: the repo's fhn.py time course as published, with
          its last parameter set, c1 = 0.15, c2 = 0.025736, which the file
          calls "far from the Hopf point": a developed oscillation, past the
          Hopf point), pattern formation (Ginzburg-Landau: the Hopf eigenmode
          at nu = 1, eigenvalue -0.00014 +- 1i, gl_mode.py, results/gl/),
          convection (Rayleigh-Benard: the Hopf eigenmode at Ra = 7.35e4,
          eigenvalue -0.0012 +- 87.96i, temperature, results/rb/) and the flow
          past the obstacle (the Hopf eigenmode at Re 46.23, vorticity,
          results/ns/result/). For an eigenpair (phi_r + i phi_i, i omega)
          the tiles show the linear oscillation at onset,
          phi_r cos(theta) - phi_i sin(theta), theta over one cycle (post-
          processing, not a time-dependent run)
  circle  the circle at its onset, Re 46.23 (navier_stokes.py, Fig. 8 left):
          the vorticity (spin) of the computed flow, t = 0..11
  shape   the optimisation (main.py, Fig. 7): the vorticity of the steady flow
          at the onset on each accepted shape, close up with the mesh; the
          stamp is that
          shape's critical Reynolds number. Between computed shapes the mesh
          and the flow are blended over a few frames (marked "between steps")
  shed    both at their onset, the same time in both: the circle at Re 46.23
          (top) and the optimised shape at Re 20 (bottom), vorticity, t = 0..15

Lengths in obstacle diameters, velocities in units of the inflow speed.

Usage: python hopf_frames.py preview <phase> <out.png>
       python hopf_frames.py frames <out dir> [workers] [only this phase]
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pyvista as pv
import seaborn  # noqa: F401  (registers the 'mako' colour map)
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
NS = HERE / "results/ns"
RUNS = {"circle": NS / "fig8_circle_Re46", "shape": NS / "fig8_Re20shape_Re20"}
OPT = NS / "solution/Re_20"
CMAP, CLIM = "mako", (0.0, 1.4)
OBSTACLE = "#4a5056"  # the obstacle is a hole in the mesh: the axes show through
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
N = {"modes": 165, "circle": 135, "shape": 210, "shed": 240}
STEP = {"circle": 4, "shed": 3}  # time steps (dt = 1/48) per frame
SPIN, SPIN_LIM = "icefire", 1.5  # vorticity: blue clockwise, red anticlockwise
SHAPE_LIM = 5.0  # the close-up of the optimisation (card 4)


def read(vtu):
    """Points (x, y), the P2 triangles split into four linear ones, the
    corner triangles (the mesh), the velocity."""
    m = pv.read(vtu)
    # 6-node triangles (VTK 69): corners 0-2, mid-edges 3 (01), 4 (12), 5 (20)
    c = np.asarray(m.cell_connectivity).reshape(-1, 6)
    sub = np.vstack(
        [c[:, [0, 3, 5]], c[:, [3, 1, 4]], c[:, [5, 4, 2]], c[:, [3, 4, 5]]]
    )
    return m.points[:, :2], sub, c[:, :3], np.asarray(m.point_data["u"])[:, :2]


_tri = {}


def triangulation(key, xy, tri):
    if key not in _tri:
        _tri[key] = mtri.Triangulation(xy[:, 0], xy[:, 1], tri)
    return _tri[key]


def seeds(view):
    x0 = view[0] + 0.02
    inlet = [(x0, y) for y in np.linspace(view[2] + 0.4, view[3] - 0.4, 23)]
    return np.array(inlet)


def arrowheads(ax, lines, spacing, color):
    """Small arrowheads along each streamline, every `spacing` (staggered from
    line to line so they do not line up)."""
    from matplotlib.patches import FancyArrowPatch

    paths, cur = [], None  # whole lines, or two-point segments to chain
    for seg in lines.get_segments():
        seg = np.asarray(seg)
        if len(seg) > 2:
            paths.append(seg)
        elif cur is not None and np.allclose(seg[0], cur[-1]):
            cur.append(seg[1])
        else:
            if cur is not None:
                paths.append(np.array(cur))
            cur = [seg[0], seg[1]]
    if cur is not None:
        paths.append(np.array(cur))
    for n, p in enumerate(paths):
        if len(p) < 3:
            continue
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        for s0 in np.arange((0.37 * n % 1) * spacing, arc[-1], spacing):
            i = min(int(np.searchsorted(arc, s0)), len(p) - 2)
            d = p[i + 1] - p[i]
            if np.linalg.norm(d) < 1e-9:
                continue
            ax.add_patch(
                FancyArrowPatch(
                    p[i],
                    p[i] + 1e-3 * d / np.linalg.norm(d),
                    arrowstyle="-|>",
                    mutation_scale=11,
                    color=color,
                    lw=0,
                )
            )


def panel(T, u, view, size, edges=None, lines=True):
    w, h = size
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=OBSTACLE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(OBSTACLE)
    ax.set_axis_off()
    ax.patch.set_visible(True)
    sp = np.linalg.norm(u, axis=1)
    ax.tripcolor(T, sp, shading="gouraud", cmap=CMAP, vmin=CLIM[0], vmax=CLIM[1])
    if edges is not None:
        ax.triplot(edges, color="white", lw=0.35, alpha=0.3)
    if lines:
        gx = np.linspace(view[0], view[1], 400)
        gy = np.linspace(view[2], view[3], round(400 * h / w))
        X, Y = np.meshgrid(gx, gy)
        tf = T.get_trifinder()
        U = mtri.LinearTriInterpolator(T, u[:, 0], trifinder=tf)(X, Y)
        V = mtri.LinearTriInterpolator(T, u[:, 1], trifinder=tf)(X, Y)
        st = ax.streamplot(
            gx,
            gy,
            U,
            V,
            start_points=seeds(view),
            color=(1, 1, 1, 0.55),
            linewidth=0.9,
            arrowstyle="-",
            integration_direction="both",
            broken_streamlines=False,
        )
        arrowheads(ax, st.lines, 0.22 * (view[1] - view[0]), (1, 1, 1, 0.8))
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return Image.fromarray(img)


def label(img, text, xy, size=32, right=None):
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, size)
    right = xy[0] > img.width / 2 if right is None else right
    x = xy[0] - f.getlength(text) if right else xy[0]
    d.text((x + 2, xy[1] + 2), text, font=f, fill=(0, 0, 0))
    d.text((x, xy[1]), text, font=f, fill=(235, 235, 235))


def run_frame(run, k):
    xy, tri, _, u = read(RUNS[run] / f"sol_{k}.vtu")
    return triangulation(run, xy, tri), u


def vorticity(xy, tri, u):
    """dv/dx - du/dy on each linear triangle, averaged to the nodes (area
    weights) for smooth shading."""
    x, y = xy[tri, 0], xy[tri, 1]
    det = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (
        y[:, 1] - y[:, 0]
    )

    def grad(f):
        f = f[tri]
        fx = (
            (f[:, 1] - f[:, 0]) * (y[:, 2] - y[:, 0])
            - (f[:, 2] - f[:, 0]) * (y[:, 1] - y[:, 0])
        ) / det
        fy = (
            (x[:, 1] - x[:, 0]) * (f[:, 2] - f[:, 0])
            - (x[:, 2] - x[:, 0]) * (f[:, 1] - f[:, 0])
        ) / det
        return fx, fy

    w = grad(u[:, 1])[0] - grad(u[:, 0])[1]
    a = np.abs(det)
    acc, wt = np.zeros(len(xy)), np.zeros(len(xy))
    for k in range(3):
        np.add.at(acc, tri[:, k], w * a)
        np.add.at(wt, tri[:, k], a)
    return acc / np.maximum(wt, 1e-30)


def field(T, f, view, size, cmap=SPIN, lim=SPIN_LIM, bg=OBSTACLE, edges=None):
    """A signed field (e.g. vorticity) on a diverging scale, -lim..lim,
    optionally with the mesh on top."""
    w, h = size
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.tripcolor(T, f, shading="gouraud", cmap=cmap, vmin=-lim, vmax=lim)
    if edges is not None:
        ax.triplot(edges, color="white", lw=0.35, alpha=0.25)
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return Image.fromarray(img)


def spin_frame(run, k, view, size):
    xy, tri, _, u = read(RUNS[run] / f"sol_{k}.vtu")
    return field(triangulation(run, xy, tri), vorticity(xy, tri, u), view, size)


def circle_frame(i):
    k = STEP["circle"] * i
    img = spin_frame("circle", k, (-2.0, 7.0, -4.5, 4.5), (1080, 1080))
    label(img, "circle · Re 46", (1040, 30))
    return img, {"phase": "circle", "t_ms": round(1000 * k / 48, 1)}


def shed_frame(i):
    img = Image.new("RGB", (1080, 1080))
    for j, (run, text) in enumerate(
        (("circle", "circle · Re 46"), ("shape", "new shape · Re 20"))
    ):
        tile = spin_frame(run, STEP["shed"] * i, (-3.0, 15.0, -4.5, 4.5), (1080, 540))
        img.paste(tile, (0, 540 * j))
        label(img, text, (1040, 540 * j + 24))
    t = STEP["shed"] * i / 48
    return img, {"phase": "shed", "t_ms": round(1000 * t, 1)}


def optimisation_steps():
    """The computed shapes where the critical Re changed (results.csv: one
    line per optimiser callback; repeats are rejected or tiny steps)."""
    re = np.loadtxt(OPT / "results.csv", delimiter=",")[:, 1]
    keep = [0]
    for k in range(1, len(re)):
        if abs(re[k] - re[keep[-1]]) > 0.005:
            keep.append(k)
    if keep[-1] != len(re) - 1:
        keep.append(len(re) - 1)
    return keep, re


def shape_frame(i):
    keep, re = optimisation_steps()
    per = N["shape"] / len(keep)
    a = min(int(i / per), len(keep) - 1)
    s = (i - a * per) / per  # 0..1 within the step: hold, then blend to the next
    w = float(np.clip((s - 0.55) / 0.45, 0, 1)) if a < len(keep) - 1 else 0.0
    xy0, tri, corners, u0 = read(OPT / f"u_{keep[a]}.vtu")
    if w > 0:
        xy1, _, _, u1 = read(OPT / f"u_{keep[a + 1]}.vtu")
        xy, u = (1 - w) * xy0 + w * xy1, (1 - w) * u0 + w * u1
    else:
        xy, u = xy0, u0
    T = mtri.Triangulation(xy[:, 0], xy[:, 1], tri)
    E = mtri.Triangulation(xy[:, 0], xy[:, 1], corners)
    # the vorticity of the steady flow at the onset, as the shedding cards,
    # on a wider range: near the body it is stronger than in the wake
    img = field(
        T,
        vorticity(xy, tri, u),
        (-1.5, 1.5, -1.5, 1.5),
        (1080, 1080),
        lim=SHAPE_LIM,
        edges=E,
    )
    shown = keep[a + 1] if w > 0.5 else keep[a]
    info = {
        "phase": "shape",
        "stamp": f"wake swings from Re {re[shown]:.1f}",
        "step": int(a + (w > 0.5)),
    }
    label(img, f"optimisation step {info['step']} of {len(keep) - 1}", (1040, 30), 28)
    if 0 < w < 1:
        label(img, "between steps", (1040, 70), 22)
    return img, info


_modes = {}


def modes_data():
    """The four examples' Hopf data (cached per process)."""
    if _modes:
        return _modes
    res = HERE / "results"
    fhn = np.loadtxt(res / "fhn/sol_0.150_0.026.csv", delimiter=",")
    _modes["fhn"] = fhn[:, :2]
    g = pv.read(res / "gl/gl_mode_0.vtu").triangulate()
    tri = np.asarray(g.cells).reshape(-1, 4)[:, 1:]
    T = mtri.Triangulation(g.points[:, 0], g.points[:, 1], tri)
    _modes["gl"] = (T, g.point_data["eig_r"][:, 0], g.point_data["eig_i"][:, 0])
    r1, r2 = (pv.read(res / f"rb/result/sol_{k}.vtu") for k in (1, 2))
    r1t = r1.triangulate()
    tri = np.asarray(r1t.cells).reshape(-1, 4)[:, 1:]
    T = mtri.Triangulation(r1t.points[:, 0], r1t.points[:, 1], tri)
    _modes["rb"] = (T, r1.point_data["Temperature"], r2.point_data["Temperature"])
    xy, tri, _, ur = read(NS / "result/sol_1.vtu")
    _, _, _, ui = read(NS / "result/sol_2.vtu")
    T = mtri.Triangulation(xy[:, 0], xy[:, 1], tri)
    _modes["ns"] = (T, vorticity(xy, tri, ur), vorticity(xy, tri, ui))
    return _modes


def mode_tile(key, theta, size, progress=0.0):
    m = modes_data()
    w, h = size
    if key == "fhn":  # the time course of the voltage, a moving window
        t, v = m["fhn"][:, 0], m["fhn"][:, 1]
        fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="black")
        ax = fig.add_axes([0.06, 0.25, 0.88, 0.5])
        ax.set_axis_off()
        t1 = 600 + 1400 * progress  # scrolls on, about two periods over the card
        sel = (t >= t1 - 600) & (t <= t1)
        ax.plot(t[sel], v[sel], color=FIELD["fhn"][0], lw=2.5)  # a voltage trace
        ax.plot(t[sel][-1], v[sel][-1], "o", color="white", ms=7)
        ax.set_xlim(t1 - 600, t1)
        ax.set_ylim(v.min() - 0.05, v.max() + 0.05)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return Image.fromarray(img)
    T, fr, fi = m[key]
    f = fr * np.cos(theta) - fi * np.sin(theta)
    lim = np.percentile(np.abs(np.r_[fr, fi]), 99)
    view = {
        "gl": (-np.pi, np.pi, -np.pi, np.pi),
        "rb": (-0.25, 1.25, -0.346, 1.154),  # the square between the labels
        "ns": (-1.5, 7.5, -4.5, 4.5),
    }[key]
    cmap = FIELD[key][0]
    return field(
        T, f, view, size, cmap=cmap, lim=lim, bg=OBSTACLE if key == "ns" else "black"
    )


# each field in its usual way, dark at zero so the tiles sit on black
#: a voltage trace; the amplitude's real part (vanimo, pink-green);
# temperature (berlin, blue cold, red warm); vorticity (as the shedding
# cards). (colour map or line colour, field label)
FIELD = {
    "fhn": ("#ffb000", "membrane potential"),
    "gl": ("vanimo", "amplitude (real part)"),
    "rb": ("berlin", "temperature"),
    "ns": (SPIN, "vorticity"),
}

TILES = [  # (key, equations, what they describe)
    ("fhn", "FitzHugh–Nagumo", "excitable cell"),
    ("gl", "Ginzburg–Landau", "pattern formation"),
    ("rb", "Rayleigh–Bénard", "convection"),
    ("ns", "Navier–Stokes", "flow past an obstacle"),
]


def modes_frame(i):
    theta = 2 * np.pi * i / 90  # one cycle per 3 s (half speed)
    img = Image.new("RGB", (1080, 1080))
    focus = float(np.clip((i - (N["modes"] - 36)) / 18, 0, 1))  # the flow tile
    for k, (key, name, what) in enumerate(TILES):
        x, y = 540 * (k % 2), 540 * (k // 2)
        tile = mode_tile(key, theta, (536, 536), i / (N["modes"] - 1))
        if key != "ns" and focus > 0:
            tile = Image.blend(tile, Image.new("RGB", tile.size), 0.65 * focus)
        img.paste(tile, (x + 2, y + 2))
        label(img, name, (x + 24, y + 446), 30, right=False)
        label(img, what, (x + 24, y + 488), 24, right=False)
        label(img, FIELD[key][1], (x + 24, y + 18), 20, right=False)
    if focus > 0:
        d = ImageDraw.Draw(img)
        a = int(255 * focus)
        d.rectangle(
            (542, 542, 1077, 1077),
            outline=(232 * a // 255, 215 * a // 255, 171 * a // 255),
            width=4,
        )
    return img, {"phase": "modes"}


MAKE = {
    "modes": modes_frame,
    "circle": circle_frame,
    "shape": shape_frame,
    "shed": shed_frame,
}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(out, workers=6, only=None):
    """All phases, or only one (re-rendered in place, the rest kept)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, k = [], 0
    for phase in ("modes", "circle", "shape", "shed"):
        for i in range(N[phase]):
            jobs.append((phase, i, out / f"f{k:04d}.png"))
            k += 1
    meta = out / "frames.json"
    if only:
        info = json.loads(meta.read_text())["frames"]
        todo = [(n, j) for n, j in enumerate(jobs) if j[0] == only]
        with Pool(workers) as pool:
            for (n, _), new in zip(todo, pool.map(job, [j for _, j in todo])):
                info[n] = new
    else:
        with Pool(workers) as pool:
            info = pool.map(job, jobs, chunksize=4)
    meta.write_text(json.dumps({"fps": 30, "frames": info}))
    print("wrote", len(jobs) if not only else len(todo), "frames to", out)


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        phase = sys.argv[2]
        MAKE[phase](N[phase] // 2)[0].save(sys.argv[3])
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 6,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

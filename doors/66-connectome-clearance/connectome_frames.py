"""Frames for the door (results/runs.npz from door_run.py).

Phases (1080x1080 panels, frames.json for render/compose_door.py):
  wiring  the connectome: 1049 regions with positions (the 9 hippocampus
          nodes carry none in this graph) and the 2500 strongest connections
  spread  the computed protein concentration (share of the single-node
          capacity) from the entorhinal seeds over 60 model years, two uniform
          clearance levels stacked: 0.283 and 0.566 x lambda_crit (twofold)
  curves  the whole-brain mean concentration over 100 years at all nine
          levels, the two shown levels highlighted, the 15 % threshold dotted

The 3D frames (wiring, spread) already in out_dir are kept; delete out_dir
to redo them. The curves are always redrawn.

Usage: python connectome_frames.py <graphml> <out_dir> [workers]
"""

import json
import os
import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "results", "runs.npz")
EDGES = os.path.join(HERE, "results", "edges.npz")
P = 1080
LOW, HIGH = 0.283, 0.566  # x lambda_crit: a twofold range around 0.40
YEARS = 60.0  # the spread card's span
N_SPREAD = 210  # frames: 7 s at 30 fps, one per video frame
N_CURVES = 114  # 3.8 s
HALF = 430  # each brain on the spread card; the colour bar below them
if os.environ.get("PREVIEW"):  # a quick look: a few frames per phase
    N_SPREAD, N_CURVES = 4, 3
CONC = LinearSegmentedColormap.from_list(
    "conc", ["#2b2f36", "#5b1a2e", "#b83a2b", "#f08a24", "#ffe08a"]
)
LOW_C, HIGH_C = "#f08a24", "#8fc7d9"  # the two levels' label/curve colours
NODE_GREY = "#c3cad6"


def top_edges(graphml, n=2500):
    """The n strongest connections (w = fibres / mean length, the model's
    weighting before normalisation) between nodes with positions."""
    if os.path.exists(EDGES):
        return np.load(EDGES)["e"]
    sys.path.insert(0, HERE)
    import door_run as D

    C = D.C
    path = D.closed_copy(graphml, os.path.join(HERE, "results"))
    nodes, edges = D.normalised_parser(C.parse_graphml)(path)
    idx = {k: i for i, k in enumerate(nodes)}
    rows = []
    for s, t, d in edges:
        if s == t:
            continue
        nf = float(d.get("number_of_fibers") or 0)
        ln = float(d.get("fiber_length_mean") or 0)
        if ln > 0:
            rows.append((nf / ln, idx[s], idx[t]))
    rows.sort(reverse=True)
    e = np.array([(i, j) for _, i, j in rows[:n]])
    np.savez_compressed(EDGES, e=e)
    return e


def scene(coords, ok, e, size, values_view=True):
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    keep = ok[e[:, 0]] & ok[e[:, 1]]
    ee = e[keep]
    lines = np.hstack([np.full((len(ee), 1), 2), ee]).ravel()
    pl.add_mesh(
        pv.PolyData(coords.astype(float), lines=lines),
        color="#c9d1dd",
        opacity=0.07 if values_view else 0.16,
        line_width=1.5,
    )
    centre = np.nanmean(coords[ok], 0)
    # lateral view from the left, a little from below (the temporal lobe)
    pl.camera.focal_point = centre
    pl.camera.position = centre + np.array([-330.0, 0.0, -60.0])
    pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = 30
    return pl


def points(pl, coords, ok, values=None):
    cloud = pv.PolyData(coords[ok].astype(float))
    if values is None:
        return pl.add_mesh(
            cloud, color=NODE_GREY, point_size=13, render_points_as_spheres=True
        )
    cloud["c"] = values[ok]
    return pl.add_mesh(
        cloud,
        scalars="c",
        cmap=CONC,
        clim=(0, 1),
        point_size=11,
        render_points_as_spheres=True,
        show_scalar_bar=False,
    )


def render_wiring(out, coords, ok, e):
    pl = scene(coords, ok, e, (P, P), values_view=False)
    pl.camera.focal_point = np.array(pl.camera.focal_point) + np.array(
        [0.0, 0.0, -14.0]
    )
    pl.camera.position = pl.camera.focal_point + np.array([-360.0, -72.0, 48.0])
    points(pl, coords, ok)
    pl.render()
    img = pl.screenshot(return_img=True)
    pl.close()
    Image.fromarray(img).save(out)


_G = {}


def _init(coords, ok, e, t, PL, PH, cap):
    _G.update(coords=coords, ok=ok, e=e, t=t, PL=PL, PH=PH, cap=cap)


def spread_job(args):
    k, j, out = args
    coords, ok, e, t = _G["coords"], _G["ok"], _G["e"], _G["t"]
    PL, PH, cap = _G["PL"], _G["PH"], _G["cap"]
    year = YEARS * j / (N_SPREAD - 1)
    half = []
    for PP in (PL, PH):
        v = np.array([np.interp(year, t, PP[i]) for i in range(PP.shape[0])]) / cap
        pl = scene(coords, ok, e, (P, HALF))
        points(pl, coords, ok, v)
        pl.camera.zoom(1.25)
        pl.render()
        half.append(pl.screenshot(return_img=True))
        pl.close()
    pad = np.zeros((P - 2 * HALF, P, 3), dtype=np.uint8)
    Image.fromarray(np.vstack(half + [pad])).save(out)
    return k


def render_curves(out_dir, start, t, pbar, levels, cap):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22})
    cross = {}
    thr = 0.15
    for c, y in zip(levels, pbar / cap):
        w = np.flatnonzero(y >= thr)
        if w.size:
            j = w[0]
            cross[round(c, 3)] = t[j - 1] + (thr - y[j - 1]) / (y[j] - y[j - 1]) * (
                t[j] - t[j - 1]
            )
    names = []
    for k in range(N_CURVES):
        frac = min(1.0, k / (0.7 * (N_CURVES - 1)))  # drawn in, then held
        tm = 100.0 * frac
        fig = plt.figure(figsize=(P / 100, P / 100), dpi=100, facecolor="black")
        ax = fig.add_axes([0.14, 0.16, 0.8, 0.72], facecolor="black")
        m = t <= tm
        for c, y in zip(levels, pbar / cap):
            if round(c, 3) in (LOW, HIGH):
                continue
            ax.plot(t[m], y[m], color="#5a6270", lw=1.6)
        for c, col, lab in (
            (LOW, LOW_C, "lower clearance"),
            (HIGH, HIGH_C, "twice the clearance"),
        ):
            y = pbar[list(np.round(levels, 3)).index(c)] / cap
            ax.plot(t[m], y[m], color=col, lw=4)
            if tm >= cross[c]:
                ax.annotate(
                    f"{lab}\n{cross[c]:.1f} years",
                    (cross[c], thr),
                    (64, 0.56 if c == LOW else 0.30),
                    color=col,
                    fontsize=24,
                    va="center",
                    arrowprops={
                        "arrowstyle": "-",
                        "color": col,
                        "lw": 2.2,  # about 3 px at 100 dpi (label lines ~3 px)
                        "relpos": (0.0, 0.5),
                    },
                )
        ax.axhline(thr, color="#cfcfcf", lw=1.5, ls=":")
        ax.text(98, thr + 0.02, "15 %", color="#cfcfcf", ha="right", fontsize=20)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("model years", color="#cfcfcf")
        ax.set_ylabel(
            "whole-brain mean relative protein concentration", color="#cfcfcf"
        )
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#8a8a8a")
        ax.tick_params(colors="#cfcfcf")
        name = f"f{start + k:04d}.png"
        fig.savefig(os.path.join(out_dir, name), facecolor="black")
        plt.close(fig)
        names.append(name)
    return cross


def main():
    graphml, out_dir = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    os.makedirs(out_dir, exist_ok=True)
    d = np.load(RUNS, allow_pickle=True)
    coords, t, cap = d["coords"], d["t"], float(d["capacity"])
    ok = np.isfinite(coords).all(1)
    e = top_edges(graphml)
    frames = []
    k = 0
    for _ in range(2):  # static: two identical frames
        if not os.path.exists(os.path.join(out_dir, f"f{k:04d}.png")):
            render_wiring(os.path.join(out_dir, f"f{k:04d}.png"), coords, ok, e)
        frames.append({"phase": "wiring"})
        k += 1
    PL, PH = d[f"P_{LOW:.3f}"].astype(float), d[f"P_{HIGH:.3f}"].astype(float)
    jobs = [
        (k + j, j, os.path.join(out_dir, f"f{k + j:04d}.png"))
        for j in range(N_SPREAD)
        if not os.path.exists(os.path.join(out_dir, f"f{k + j:04d}.png"))
    ]
    with Pool(
        workers, initializer=_init, initargs=(coords, ok, e, t, PL, PH, cap)
    ) as pool:
        for _ in pool.imap_unordered(spread_job, jobs):
            pass
    for j in range(N_SPREAD):
        year = YEARS * j / (N_SPREAD - 1)
        frames.append(
            {
                "phase": "spread",
                "stamp": f"year {year:.0f}",
                "labels": [
                    {
                        "text": "lower clearance",
                        "xy": [870, 34],
                        "size": 30,
                        "color": [240, 138, 36],
                    },
                    {
                        "text": "twice the clearance",
                        "xy": [850, HALF + 34],
                        "size": 30,
                        "color": [143, 199, 217],
                    },
                ],
            }
        )
    k += N_SPREAD
    cross = render_curves(out_dir, k, t, d["pbar"], d["levels"], cap)
    frames += [{"phase": "curves"}] * N_CURVES
    with open(os.path.join(out_dir, "frames.json"), "w") as f:
        json.dump({"fps": 30, "frames": frames, "cross_years": cross}, f)
    print(f"wrote {len(frames)} frames to {out_dir}; 15 % crossings {cross}")


if __name__ == "__main__":
    main()

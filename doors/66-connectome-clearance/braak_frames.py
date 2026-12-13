"""Frames for the Braak-pattern run (results/runs.npz, door_run.py): the run
with the paper's published Braak-stage clearance averages.

Stills (1080x1080 panels, frames.json for render/compose_door.py), one frame each:
  pattern     the initial clearance lambda_i of the Braak-pattern run on the
              connectome, as computed (per model year), from the left (top)
              and from below (bottom)
  startend    uniform 0.40 lambda_crit vs the Braak pattern at the same mean:
              the entorhinal (stage I) and stage VI means, the 15 % threshold
  curvesplus  the door's curves card with the Braak-pattern whole-brain curve
              added next to its uniform 0.40 curve
  spreadpair  the protein at year 25, uniform 0.40 (top) vs the Braak pattern

`card`: phase pattern, the clearance on the connectome in two columns,
uniform at the mean (left) and the Braak pattern at the same mean (right,
fading in), points coloured and sized by lambda_i, one shared colour bar drawn
into the frame; phase results, the startend curves.
`shufflecard`: the entorhinal mean with the cloud of shuffled patterns.

Usage: python braak_frames.py <out_dir>              (the stills)
       python braak_frames.py card <out_dir>         (the pattern card)
       python braak_frames.py shufflecard <out_dir>  (the shuffle card)
"""

import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import connectome_frames as F

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../render")
)
import compose_door as CD

MU = 0.72
REF = 0.40
CLEAR = LinearSegmentedColormap.from_list(  # clearance: faster = brighter
    "clear", ["#3b4a6b", "#2f6f8f", "#2fa39a", "#8fd6a0", "#f2f7b0"]
)
CLEAR_CLIM = (0.27, 0.41)  # per model year; the run spans 0.274-0.408
PAT_C, UNI_C = "#8fd6a0", "#d8d8d8"  # the pattern run, the uniform run
SPREAD_YEAR = 25.0
# the card: stronger contrast, the slow majority dim, the fast regions bright
CARD_COLORS = ["#2a3554", "#2b5a88", "#1c9a93", "#86de8a", "#fff8b0"]
CARD_CB = {
    "colors": CARD_COLORS,
    "clim": list(CLEAR_CLIM),
    "label": "clearance per model year, mean 0.29",
    "lo": "0.27",
    "mid": "0.34",
    "hi": "0.41",
}
# the pattern card: two columns, uniform (left) then the Braak pattern fading
# in (right), at 30 fps
CARD6_N, CARD6_FADE = 75, (24, 36)  # 2.5 s: uniform 0.8, fade 0.4, hold 1.3
COL_W, TOP, SIDE_H, BELOW_H = 540, 64, 360, 440


def view(pl, which):
    c = np.array(pl.camera.focal_point)
    if which == "below":
        pl.camera.position = c + np.array([0.0, 0.0, -360.0])
        pl.camera.up = (0, 1, 0)
    pl.camera.zoom(1.25)


def brain_half(coords, ok, e, values, cmap, clim, which="left"):
    pl = F.scene(coords, ok, e, (F.P, F.HALF))
    cloud = pv.PolyData(coords[ok].astype(float))
    cloud["v"] = values[ok]
    pl.add_mesh(
        cloud,
        scalars="v",
        cmap=cmap,
        clim=clim,
        point_size=11,
        render_points_as_spheres=True,
        show_scalar_bar=False,
    )
    view(pl, which)
    pl.render()
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def stack(halves, out):
    pad = np.zeros((F.P - 2 * F.HALF, F.P, 3), dtype=np.uint8)
    Image.fromarray(np.vstack(halves + [pad])).save(out)


def crossing(y, t, thr=0.15):
    w = np.flatnonzero(y >= thr)
    j = w[0]
    return t[j - 1] + (thr - y[j - 1]) / (y[j] - y[j - 1]) * (t[j] - t[j - 1])


def axes(rect=(0.14, 0.16, 0.8, 0.72)):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22})
    fig = plt.figure(figsize=(F.P / 100, F.P / 100), dpi=100, facecolor="black")
    ax = fig.add_axes(list(rect), facecolor="black")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#8a8a8a")
    ax.tick_params(colors="#cfcfcf")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("model years", color="#cfcfcf")
    ax.axhline(0.15, color="#cfcfcf", lw=1.5, ls=":")
    return fig, ax


def label(ax, text, xy, xytext, col, size=23):
    ax.annotate(
        text,
        xy,
        xytext,
        color=col,
        fontsize=size,
        va="center",
        arrowprops={"arrowstyle": "-", "color": col, "lw": 2.2, "relpos": (0.0, 0.5)},
    )


SHUFFLES = os.path.join(F.HERE, "results", "braak_shuffle_curves.npz")
GREY_C = "#9aa0a8"
CARD7_N = 114  # 3.8 s: uniform 0.3 s, shuffles 1.6 s, pattern 0.5 s, hold 1.4 s
CARD7_STEPS = (8, 56, 71)


def render_startend(out, d, sh=None, n_grey=None, green=1.0, labels=True):
    """The start and end curves: the entorhinal and last-regions means,
    uniform dashed vs the clinical pattern solid. With sh
    (braak_shuffle_curves.npz), the first n_grey shuffle curves of the
    entorhinal mean as a grey cloud; green is the pattern's opacity (0-1)."""
    t, cap, st = d["t"], float(d["capacity"]), d["stage"]
    PU, PB = d["P_0.400"] / cap, d["P_braak"] / cap
    rect = (0.14, 0.12, 0.8, 0.70) if sh is not None else (0.14, 0.16, 0.8, 0.72)
    fig, ax = axes(rect)  # room above for a third legend row
    ax.set_xlim(0, 60)
    ax.set_ylabel("mean relative protein concentration", color="#cfcfcf")
    ax.text(59, 0.17, "15 %", color="#cfcfcf", ha="right", fontsize=20)
    if sh is not None:
        k = len(sh["c1"]) if n_grey is None else n_grey
        for y in sh["c1"][:k]:
            ax.plot(sh["t"], y, color=GREY_C, lw=1.2, alpha=0.10)
    for s, name, txy in (
        (1, "entorhinal cortex", (20.0, 0.40)),  # between the curves
        (6, "the last regions", (44.0, 0.40)),
    ):
        yu, yb = PU[st == s].mean(0), PB[st == s].mean(0)
        ax.plot(t, yu, color=UNI_C, lw=3, ls=(0, (5, 3)))
        if green > 0:
            ax.plot(t, yb, color=PAT_C, lw=4, alpha=green)
        cu, cb = crossing(yu, t), crossing(yb, t)
        if labels:
            label(
                ax,
                f"{name}\n{cu:.1f} → {cb:.1f} years",
                (cb, 0.15),
                txy,
                PAT_C,
                size=21,
            )
    ax.plot(
        [], [], color=UNI_C, lw=3, ls=(0, (5, 3)), label="same clearance everywhere"
    )
    ax.plot([], [], color=PAT_C, lw=4, label="clinical pattern, same mean")
    if sh is not None:
        ax.plot(
            [],
            [],
            color=GREY_C,
            lw=2,
            label=f"same values, shuffled ({len(sh['c1'])} of {int(sh['n_total']):,})",
        )
    ax.legend(  # above the axes, clear of the curves
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        frameon=False,
        labelcolor="#e0e0e0",
        fontsize=21,
    )
    fig.savefig(out, facecolor="black")
    plt.close(fig)


SHUF_N, SHUF_STEPS = (
    126,
    (9, 60, 75),
)  # 4.2 s: uniform 0.3, cloud 1.7, pattern 0.5, hold 1.7


def render_shufflecard(out, d, sh, n_grey=None, green=1.0, labels=True):
    """The shuffle card: the entorhinal mean only, the shuffle cloud (the first
    n_grey), uniform dashed, the clinical pattern solid at opacity green, 0-30
    model years."""
    t, cap, st = d["t"], float(d["capacity"]), d["stage"]
    fig, ax = axes((0.14, 0.12, 0.8, 0.70))
    ax.set_xlim(0, 30)
    ax.set_ylabel("entorhinal relative protein concentration", color="#cfcfcf")
    ax.text(29.5, 0.17, "15 %", color="#cfcfcf", ha="right", fontsize=20)
    for y in sh["c1"][: len(sh["c1"]) if n_grey is None else n_grey]:
        ax.plot(sh["t"], y, color=GREY_C, lw=1.2, alpha=0.10)
    yu = d["P_0.400"][st == 1].mean(0) / cap
    yb = d["P_braak"][st == 1].mean(0) / cap
    ax.plot(t, yu, color=UNI_C, lw=3, ls=(0, (5, 3)), label="same clearance everywhere")
    ax.plot(t, yb, color=PAT_C, lw=4, alpha=green)
    ax.plot([], [], color=PAT_C, lw=4, label="clinical pattern, same mean")
    ax.plot([], [], color=GREY_C, lw=2, label="same values, shuffled")
    on = sh["on1"]
    yc = crossing(yb, t)
    if labels:
        label(
            ax,
            f"clinical pattern\n{yc:.1f} years",
            (yc, 0.15),
            (17.0, 0.25),
            PAT_C,
            size=21,
        )
        ax.text(  # beside the cloud, its colour tying it to the grey curves
            0.6,
            0.52,
            f"{len(on)} of {int(sh['n_total']):,} shuffles\n{on.min():.1f}–{on.max():.1f} years",
            color="#c8ccd2",
            fontsize=21,
            va="center",
        )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        frameon=False,
        labelcolor="#e0e0e0",
        fontsize=21,
    )
    fig.savefig(out, facecolor="black")
    plt.close(fig)


def card7(out_dir):
    """The start-and-end curves' frames (phase results) after the pattern
    card's: animated with the shuffle cloud when braak_shuffle_curves.npz
    exists, else one still."""
    d = np.load(F.RUNS, allow_pickle=True)
    with open(os.path.join(out_dir, "frames.json")) as f:
        frames = [fr for fr in json.load(f)["frames"] if fr["phase"] != "results"]
    for name in os.listdir(out_dir):
        if re.fullmatch(r"f\d{4}\.png", name) and int(name[1:5]) >= len(frames):
            os.remove(os.path.join(out_dir, name))
    k0 = len(frames)
    if not os.path.exists(SHUFFLES):
        render_startend(os.path.join(out_dir, f"f{k0:04d}.png"), d)
        frames.append({"phase": "results"})
    else:
        sh = np.load(SHUFFLES)
        n = len(sh["c1"])
        a, b, c = CARD7_STEPS
        for k in range(CARD7_N):
            u = min(1.0, max(0.0, (k - a) / (b - a)))
            g = min(1.0, max(0.0, (k - b) / (c - b)))
            render_startend(
                os.path.join(out_dir, f"f{k0 + k:04d}.png"),
                d,
                sh,
                n_grey=round(n * u * u * (3 - 2 * u)),
                green=g * g * (3 - 2 * g),
                labels=k >= c,
            )
            frames.append({"phase": "results"})
    with open(os.path.join(out_dir, "frames.json"), "w") as f:
        json.dump({"fps": 30, "frames": frames}, f)
    print(
        f"card 7: {len(frames) - k0} frames ({'with' if os.path.exists(SHUFFLES) else 'without'} shuffles)"
    )


def render_curvesplus(out, d):
    t, cap, levels = d["t"], float(d["capacity"]), np.round(d["levels"], 3)
    fig, ax = axes()
    ax.set_xlim(0, 100)
    ax.set_ylabel("whole-brain mean relative protein concentration", color="#cfcfcf")
    ax.text(98, 0.17, "15 %", color="#cfcfcf", ha="right", fontsize=20)
    for c, y in zip(levels, d["pbar"] / cap):
        if c in (F.LOW, F.HIGH, REF):
            continue
        ax.plot(t, y, color="#5a6270", lw=1.6)
    for c, col, lab, ty in (
        (F.LOW, F.LOW_C, "lower clearance", 0.56),
        (F.HIGH, F.HIGH_C, "twice the clearance", 0.30),
    ):
        y = d["pbar"][list(levels).index(c)] / cap
        ax.plot(t, y, color=col, lw=4)
        label(
            ax,
            f"{lab}\n{crossing(y, t):.1f} years",
            (crossing(y, t), 0.15),
            (64, ty),
            col,
        )
    yu = d["pbar"][list(levels).index(REF)] / cap
    yb = d["pbar_braak"] / cap
    ax.plot(t, yu, color=UNI_C, lw=3, ls=(0, (5, 3)))
    ax.plot(t, yb, color=PAT_C, lw=4)
    label(
        ax,
        f"measured pattern\n{crossing(yu, t):.1f} → {crossing(yb, t):.1f} years",
        (crossing(yb, t), 0.15),
        (64, 0.80),
        PAT_C,
    )
    fig.savefig(out, facecolor="black")
    plt.close(fig)


def sized_view(coords, ok, e, lam, cmap, clim, which, size, zoom):
    """One view, the points coloured and sized by lambda_i (one mesh per
    value; the size grows with the value, the colour bar gives it)."""
    pl = F.scene(coords, ok, e, size)
    for v in np.unique(lam[ok]):
        m = ok & (lam == v)
        cloud = pv.PolyData(coords[m].astype(float))
        cloud["v"] = lam[m]
        pl.add_mesh(
            cloud,
            scalars="v",
            cmap=cmap,
            clim=clim,
            point_size=8 + 16 * (v - clim[0]) / (clim[1] - clim[0]),
            render_points_as_spheres=True,
            show_scalar_bar=False,
        )
    c = np.nanmean(coords[ok], 0)
    if which == "below":
        pl.camera.position, pl.camera.up = c + np.array([0.0, 0.0, -360.0]), (0, 1, 0)
    else:  # from the left, a little from below
        pl.camera.position, pl.camera.up = c + np.array([-330.0, 0.0, -60.0]), (0, 0, 1)
    pl.camera.focal_point = c
    pl.reset_camera()
    pl.camera.zoom(zoom)
    pl.render()
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def column(coords, ok, e, lam, cmap):
    """Side view over the view from below, COL_W wide."""
    side = sized_view(
        coords, ok, e, lam, cmap, CLEAR_CLIM, "left", (COL_W, SIDE_H), 1.45
    )
    below = sized_view(
        coords, ok, e, lam, cmap, CLEAR_CLIM, "below", (COL_W, BELOW_H), 1.3
    )
    return np.vstack([side, below])


def frame_text(img, text, xy, size, color):
    """A label as the template draws one (centred, with a shadow)."""
    from PIL import ImageDraw

    f = CD.font(size)
    x = xy[0] - f.getlength(text) / 2
    y = xy[1] - size * 0.6
    d = ImageDraw.Draw(img)
    d.text((x + 2, y + 2), text, font=f, fill=(0, 0, 0))
    d.text((x, y), text, font=f, fill=color)


def card(out_dir):
    """The pattern card. Phase pattern: uniform clearance (left column) alone,
    then the Braak pattern at the same mean fading in on the right, one shared
    colour bar; phase results: the start and end curves."""
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):
        os.remove(os.path.join(out_dir, f))
    d = np.load(F.RUNS, allow_pickle=True)
    coords = d["coords"]
    ok = np.isfinite(coords).all(1)
    e = F.top_edges(None)
    lam = d["lam_braak"]
    lam_u = np.full_like(lam, lam.mean())  # the uniform run: every node at the mean
    cmap = LinearSegmentedColormap.from_list("card", CARD_COLORS)
    left = column(coords, ok, e, lam_u, cmap)
    right = column(coords, ok, e, lam, cmap)
    base = Image.new("RGB", (F.P, F.P))
    base.paste(Image.fromarray(left), (0, TOP))
    cb = CD.colorbar(CARD_CB, 28, 560)  # where the template puts a card's bar
    base.paste(cb, (40, F.P - cb.height - 90))
    frame_text(base, "same everywhere", (COL_W // 2, 30), 28, CD.LIGHT)
    both = base.copy()
    both.paste(Image.fromarray(right), (COL_W, TOP))
    frame_text(both, "clinical pattern", (COL_W + COL_W // 2, 30), 28, CD.LIGHT)
    A, B = np.asarray(base).astype(float), np.asarray(both).astype(float)
    a, b = CARD6_FADE
    frames = []
    for k in range(CARD6_N):
        u = min(1.0, max(0.0, (k - a + 1) / (b - a + 1)))
        u = u * u * (3 - 2 * u)
        img = (A + (B - A) * u).round().astype(np.uint8)
        Image.fromarray(img).save(os.path.join(out_dir, f"f{k:04d}.png"))
        frames.append({"phase": "pattern"})
    with open(os.path.join(out_dir, "frames.json"), "w") as f:
        json.dump({"fps": 30, "frames": frames}, f)
    card7(out_dir)
    print(
        f"wrote {len(frames)} frames to {out_dir}: lambda_i {lam.min():.4f}-"
        f"{lam.max():.4f} per year ({len(np.unique(lam))} values), uniform "
        f"{lam_u[0]:.4f}"
    )


def main():
    if sys.argv[1] == "card":
        return card(sys.argv[2])
    if sys.argv[1] == "card7":  # the start and end curves only
        return card7(sys.argv[2])
    if sys.argv[1] == "shufflecard":  # the shuffle card, animated
        d = np.load(F.RUNS, allow_pickle=True)
        sh = np.load(SHUFFLES)
        out_dir = sys.argv[2]
        os.makedirs(out_dir, exist_ok=True)
        for name in os.listdir(out_dir):
            os.remove(os.path.join(out_dir, name))
        n = len(sh["c1"])
        a, b, c = SHUF_STEPS
        for k in range(SHUF_N):
            u = min(1.0, max(0.0, (k - a) / (b - a)))
            g = min(1.0, max(0.0, (k - b) / (c - b)))
            render_shufflecard(
                os.path.join(out_dir, f"f{k:04d}.png"),
                d,
                sh,
                n_grey=round(n * u * u * (3 - 2 * u)),
                green=g * g * (3 - 2 * g),
                labels=k >= c,
            )
        with open(os.path.join(out_dir, "frames.json"), "w") as f:
            json.dump({"fps": 30, "frames": [{"phase": "shuffles"}] * SHUF_N}, f)
        print(f"shuffle card: {SHUF_N} frames")
        return None
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    d = np.load(F.RUNS, allow_pickle=True)
    coords = d["coords"]
    ok = np.isfinite(coords).all(1)
    e = F.top_edges(None)  # cached by connectome_frames.py
    lam = d["lam_braak"]
    print(
        f"lambda_i: {lam.min():.4f}-{lam.max():.4f} per year, mean {lam.mean():.4f} "
        f"({lam.mean() / MU:.3f} lambda_crit); drawn nodes {int(ok.sum())}"
    )
    frames = []
    # pattern: the computed lambda_i, from the left and from below
    stack(
        [
            brain_half(coords, ok, e, lam, CLEAR, CLEAR_CLIM, "left"),
            brain_half(coords, ok, e, lam, CLEAR, CLEAR_CLIM, "below"),
        ],
        os.path.join(out_dir, "f0000.png"),
    )
    frames.append(
        {
            "phase": "pattern",
            "labels": [
                {
                    "text": "from the left",
                    "xy": [900, 34],
                    "size": 28,
                    "color": [200, 200, 200],
                },
                {
                    "text": "from below",
                    "xy": [915, F.HALF + 34],
                    "size": 28,
                    "color": [200, 200, 200],
                },
            ],
        }
    )
    render_startend(os.path.join(out_dir, "f0001.png"), d)
    frames.append({"phase": "startend"})
    render_curvesplus(os.path.join(out_dir, "f0002.png"), d)
    frames.append({"phase": "curvesplus"})
    t, cap = d["t"], float(d["capacity"])
    halves = []
    for key in ("P_0.400", "P_braak"):
        P = d[key].astype(float) / cap
        v = np.array([np.interp(SPREAD_YEAR, t, P[i]) for i in range(P.shape[0])])
        halves.append(brain_half(coords, ok, e, v, F.CONC, (0, 1)))
    stack(halves, os.path.join(out_dir, "f0003.png"))
    frames.append(
        {
            "phase": "spreadpair",
            "stamp": f"year {SPREAD_YEAR:.0f}",
            "labels": [
                {
                    "text": "same clearance everywhere",
                    "xy": [800, 34],
                    "size": 30,
                    "color": [216, 216, 216],
                },
                {
                    "text": "measured pattern, same mean",
                    "xy": [790, F.HALF + 34],
                    "size": 30,
                    "color": [143, 214, 160],
                },
            ],
        }
    )
    with open(os.path.join(out_dir, "frames.json"), "w") as f:
        json.dump({"fps": 30, "frames": frames}, f)
    print(f"wrote {len(frames)} frames to {out_dir}")


if __name__ == "__main__":
    main()

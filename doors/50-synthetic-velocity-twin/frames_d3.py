"""Panel frames for the door's video, each phase in its own folder under
<out> (the cards' headlines sit above the panel; nothing is drawn in the
panel's bottom BOTTOM pixels, where a player's controls may cover it):

  scans      the 6 h scan, then the 24 h scan beside it, 18 hours apart
  diffusion  diffusion alone (forward_d2.py diffusion) from the 6 h scan to
             24 h, beside the 24 h scan
  ra_iters   the alpha/r fit (fit_ra.py) iterate by iterate, the same time
             for each: the prediction at that iterate (forward_d2.py ra)
             beside the 24 h scan, and the mismatch, alpha and r up to it; at
             the end the values found
  flow_iters the flow fit (twin.py, compute_ocd_reduced) from zero, iterate by
             iterate, slowly at first: the flow magnitude (speed) on the cut
             beside the prediction minus the 24 h scan
             (forward_d2.py flow) on one fixed scale, and the mismatch; at the
             end the flow's mean speed

The tracer is drawn as in frames_d2.py (TRACER_D2 on a square-root scale). The
mismatch is the L2 distance of the prediction from the scans relative to the
scans' L2 norm, in per cent (the alpha/r fit's objective is its square).

The scan is always on the right.

Usage:
  python frames_d3.py <out> <phase> [<phase> ...]
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fields
from frames_d2 import CHAMPAGNE, INK, MUTED, bracket, tracer
from twin_frames import FONT, MAKO, UM_PER_MIN, Z_CUT, Scene, pv, write_phase

BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
P = 1080
BOTTOM = 200  # kept clear for the player's controls
R = HERE / "results"
DATA = R / "data_early"
ZOOM_D = 1.12  # the whole cut in frame
TRUE_ALPHA, TRUE_R_MIN = 3.5, 0.186 / 60  # the synthetic data (twin.py)
ORANGE = "#ff7a23"
SKY = "#8fc7d9"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def centred(d, x, y, text, f, fill=INK):
    d.text((x - d.textlength(text, font=f) / 2, y), text, fill=fill, font=f)


def zoom(sc):
    return (np.array(sc.g.slice(normal="z", origin=(0, 0, 25.0)).center), ZOOM_D)


def pair(left, right, size=500, top=110, gap=20):
    """Two renders of the cut side by side; returns the image and the centres."""
    img = Image.new("RGB", (P, P))
    x0 = (P - 2 * size - gap) // 2
    img.paste(left.resize((size, size), Image.LANCZOS), (x0, top))
    img.paste(right.resize((size, size), Image.LANCZOS), (x0 + size + gap, top))
    return img, [x0 + size // 2, x0 + size + gap + size // 2]


def fresh(out, name):
    d = Path(out) / name
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("f*.png"):
        f.unlink()
    return d


def finish(d, meta):
    (d / "frames.json").write_text(json.dumps(meta))
    print(f"{d.name}: {len(meta['frames'])} frames", flush=True)


def to_image(fig):
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    return img


def style(ax):
    ax.tick_params(colors="#bbbbbb", labelsize=14, length=0, pad=5)
    ax.minorticks_off()
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax.spines[s].set_color("#555555")


def scans(out):
    d = fresh(out, "scans")
    sc = Scene()
    z = zoom(sc)
    r = [
        tracer(sc, "d", fields.vertex_values(DATA / f"{n}.h5", sc.T), mesh=True, zoom=z)
        for n in ("c0_obs", "c1_obs")
    ]
    blank = Image.new("RGB", r[0].size)
    f = font(36)
    items = []
    for shown, hold in ((1, 40), (2, 80)):
        img, xs = pair(r[0], r[1] if shown == 2 else blank, top=170)
        dd = ImageDraw.Draw(img)
        for x, lab in list(zip(xs, ("6 h", "24 h")))[:shown]:
            centred(dd, x, 120, lab, f)
        if shown == 2:
            bracket(img, xs[0], xs[1], 710, "18 hours")
        items.append((img, "", hold))
    meta = {"fps": 30, "frames": []}
    write_phase(d, meta, "scans", items, blend=10)
    finish(d, meta)


def diffusion(out):
    """Diffusion alone from the 6 h scan, beside the 24 h scan; the time on
    the left render's label; at the end how much more tracer it leaves than
    the scan shows (the means over the brain)."""
    d = fresh(out, "diffusion")
    sc = Scene()
    z = zoom(sc)
    run = R / "diff_alone"
    with open(run / "forward_diffusion.json") as f:
        m = json.load(f)["6-24"]
    scan = tracer(
        sc, "s", fields.vertex_values(DATA / "c1_obs.h5", sc.T), mesh=True, zoom=z
    )
    hours = [6.0] + [6 + 0.5 * k for k in range(1, 37)]
    f = font(34)
    items = []
    for n, h in enumerate(hours):
        c = (
            fields.vertex_values(DATA / "c0_obs.h5", sc.T)
            if n == 0
            else fields.vertex_values(run / f"diff_6_{h:g}h.h5", sc.T)
        )
        img, xs = pair(tracer(sc, "c", c, mesh=True, zoom=z), scan, top=120)
        dd = ImageDraw.Draw(img)
        centred(dd, xs[0], 40, "diffusion alone", f)
        centred(dd, xs[0], 80, f"{h:g} h", f, fill=MUTED)
        centred(dd, xs[1], 40, "scan", f)
        centred(dd, xs[1], 80, "24 h", f, fill=MUTED)
        last = n == len(hours) - 1
        if last:
            more = 100 * (m["mean_model"] / m["mean_data"] - 1)
            centred(dd, P / 2, 660, "No.", font(64, bold=True))
            # two lines, clear of the card's edges
            centred(dd, P / 2, 742, f"Diffusion alone leaves {more:.0f} % more", f)
            centred(dd, P / 2, 790, "tracer than the scan shows.", f)
        items.append((img, "", 10 if n == 0 else (70 if last else 2)))
    meta = {"fps": 30, "frames": []}
    write_phase(d, meta, "diffusion", items, blend=0)
    finish(d, meta)


def linear_axis(ax, ys, step, fmt, true=None):
    """A plain linear scale from 0 with a tick at every step (0 marked)."""
    hi = max(ys.max(), true or 0.0)
    top = step * np.ceil(hi / step - 1e-9)
    ax.set_ylim(0, top * 1.04)
    ax.set_yticks(np.arange(0, top + step / 2, step))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt))
    ax.grid(axis="y", color="#2a2a2a", lw=0.8)
    ax.set_axisbelow(True)


def ra_curves(k_now, its, js, als, rs, w=600, h=410):
    """The mismatch (%), alpha and r (per minute) up to iteration k_now, each
    on a plain linear scale from 0; dashed: the values the data were made with."""
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="black")
    rows = (
        ("mismatch (%)", 100 * np.sqrt(js), CHAMPAGNE, None, 10, "{:.0f}"),
        ("faster diffusion ×", als, ORANGE, TRUE_ALPHA, 1, "{:.0f}"),
        ("clearance (per minute)", rs, SKY, TRUE_R_MIN, 0.001, "{:.3f}"),
    )
    k = its <= k_now
    for j, (lab, ys, col, true, step, fmt) in enumerate(rows):
        ax = fig.add_axes([0.15, 0.73 - j * 0.3, 0.82, 0.2], facecolor="black")
        ax.plot(its[k], ys[k], color=col, lw=2.6, solid_capstyle="round")
        ax.plot(its[k][-1], ys[k][-1], "o", color=col, ms=8)
        if true is not None:
            ax.axhline(true, color="#777777", lw=1, ls=(0, (4, 4)))
        ax.set_xlim(-0.5, its.max() + 0.5)
        ax.text(0.0, 1.08, lab, transform=ax.transAxes, color=col, fontsize=15)
        style(ax)
        ax.tick_params(axis="y", labelsize=12, pad=4)
        linear_axis(
            ax, ys, step, lambda v, _p, fmt=fmt: "0" if v == 0 else fmt.format(v), true
        )
        if j < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("iteration", color="#bbbbbb", fontsize=14, labelpad=2)
    return to_image(fig)


# the alpha/r card's pace (frames at 30 fps): the same time for every iteration
START_HOLD, STEP, END_HOLD = 15, 3, 54


def ra_iters(out):
    """The prediction at every iterate (forward_d2.py ra) beside the 24 h scan,
    the curves below, one iteration every STEP frames; at the end the values
    found, large, on the right."""
    d = fresh(out, "ra_iters")
    sc = Scene()
    z = zoom(sc)
    with open(R / "ra_final" / "evaluations.csv") as f:
        e0 = next(csv.DictReader(f))
    rows = [(0, float(e0["alpha"]), float(e0["r_per_s"]), float(e0["j"]))]
    with open(R / "ra_final" / "iterations.csv") as f:
        rows += [
            (int(r["iteration"]), float(r["alpha"]), float(r["r_per_s"]), float(r["j"]))
            for r in csv.DictReader(f)
        ]
    its = np.array([r[0] for r in rows])
    als = np.array([r[1] for r in rows])
    rs = np.array([r[2] * 60 for r in rows])  # per minute
    js = np.array([r[3] for r in rows])
    preds = {}
    for p in R.glob("ra_iters*/ra_it*_24h.h5"):
        preds[int(p.name.split("_")[1][2:])] = p
    shown = sorted(preds)
    missing = sorted(set(its) - set(shown))
    assert not missing, f"no prediction for iterations {missing}"
    scan = tracer(
        sc, "s", fields.vertex_values(DATA / "c1_obs.h5", sc.T), mesh=True, zoom=z
    )
    f, fb, fbig = font(32), font(30, bold=True), font(58, bold=True)
    items = []
    for n, k in enumerate(shown):
        c = fields.vertex_values(preds[k], sc.T)
        # the scan on the right, as on every card
        img, xs = pair(tracer(sc, "c", c, mesh=True, zoom=z), scan, size=400, top=52)
        dd = ImageDraw.Draw(img)
        centred(dd, xs[0], 6, "prediction, 24 h", f)
        centred(dd, xs[1], 6, "scan, 24 h", f)
        dd.text((660, 500), f"iteration {k}", fill=INK, font=fb)
        img.paste(ra_curves(k, its, js, als, rs), (20, 462))
        last = n == len(shown) - 1
        if last:
            x = 660
            dd.text((x, 575), f"{als[its == k][0]:.1f}×", fill=ORANGE, font=fbig)
            dd.text((x, 643), "faster diffusion", fill=INK, font=f)
            dd.text(
                (x, 705), f"{rs[its == k][0]:.4f}/min", fill=SKY, font=font(46, True)
            )
            dd.text((x, 763), "clearance", fill=INK, font=f)
            dd.text(
                (x, 820),
                f"(the data: {TRUE_ALPHA:g}×, {TRUE_R_MIN:.4f}/min)",
                fill=MUTED,
                font=font(22),
            )
            prev = items[-1][0]  # the values found fade in
            items += [(Image.blend(prev, img, w), "", 1) for w in (0.25, 0.5, 0.75)]
        hold = END_HOLD if last else (START_HOLD if k == 0 else STEP)
        items.append((img, "", hold))
    meta = {"fps": 30, "frames": []}
    write_phase(d, meta, "ra_iters", items, blend=0)
    finish(d, meta)


# prediction minus scan: muted blue (less tracer than the scan) to dark at
# zero to muted magenta (more); no orange, which means the tracer itself
DIFF = matplotlib.colors.LinearSegmentedColormap.from_list(
    "diff",
    [
        (0.0, "#9bb7dd"),
        (0.25, "#44659c"),
        (0.5, "#121216"),
        (0.75, "#9c4f82"),
        (1.0, "#e0a3cb"),
    ],
)
DIFF_MAX = (
    0.2  # one fixed scale for every iterate (iteration 0: 99 % of the cut within 0.25)
)


def render_flow(sc, key, zoom, size=1080):
    """The flow magnitude (speed) on the cut, mako 0-4 um/min."""
    pl = pv.Plotter(off_screen=True, window_size=(size, size))
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    pl.add_mesh(sc.shell, color="#9aa0a6", opacity=0.08, smooth_shading=True)
    cut = sc.g.slice(normal="z", origin=(0, 0, Z_CUT))
    pl.add_mesh(
        cut, scalars="speed_" + key, cmap=MAKO, clim=(0, 4), show_scalar_bar=False
    )
    pl.add_mesh(cut, style="wireframe", color="#ffffff", opacity=0.07, line_width=0.6)
    edges = cut.extract_feature_edges(
        boundary_edges=True,
        feature_edges=False,
        manifold_edges=False,
        non_manifold_edges=False,
    )
    pl.add_mesh(edges, color="#d8d8d8", line_width=1.5)
    c = np.array(zoom[0])
    pl.camera.focal_point = c
    pl.camera.position = c + zoom[1] * np.array([0.0, -150.0, 260.0])
    pl.camera.up = (0, 1, 0)
    pl.camera.view_angle = 30
    img = pl.screenshot(return_img=True)
    pl.close()
    return Image.fromarray(img)


def cbar(img, cx, y, cmap, labels, w=300, h=14):
    """A small colour bar centred at cx; labels under its ends and middle."""
    bar = (cmap(np.linspace(0, 1, w))[None, :, :3] * 255).astype(np.uint8)
    x0 = cx - w // 2
    img.paste(Image.fromarray(bar.repeat(h, 0)), (x0, y))
    dd = ImageDraw.Draw(img)
    f = font(22)
    n = len(labels) - 1
    for k, t in enumerate(labels):
        x = x0 + k * w / n
        tw = dd.textlength(t, font=f)
        x = x if k == 0 else (x - tw if k == n else x - tw / 2)
        dd.text((x, y + h + 5), t, fill="#bbbbbb", font=f)


def flow_curve(it_now, its, ms, w=600, h=320):
    """The mismatch (%) on a linear scale from 0 against the iteration
    (symlog: 0, 1, 10, 100, 1000)."""
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100, facecolor="black")
    ax = fig.add_axes([0.15, 0.2, 0.78, 0.66], facecolor="black")
    k = its <= it_now
    ax.plot(its[k], ms[k], color=CHAMPAGNE, lw=2.8, solid_capstyle="round")
    ax.plot(it_now, ms[k][-1], "o", color=CHAMPAGNE, ms=9)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, its.max() * 1.1)
    ax.set_xticks([0, 1, 10, 100, 1000])
    ax.set_xticklabels(["0", "1", "10", "100", "1000"])
    ax.set_xlabel("iteration", color="#bbbbbb", fontsize=14, labelpad=2)
    ax.text(
        0.0, 1.06, "mismatch (%)", transform=ax.transAxes, color=CHAMPAGNE, fontsize=15
    )
    style(ax)
    linear_axis(ax, ms, FLOW_STEP, lambda v, _p: f"{v:.0f}")
    return to_image(fig)


FLOW_STEP = 5  # % per tick on the flow card's mismatch scale


def flow_iters(out, run_dir="flow_cal_iterates"):
    """The flow from zero (iteration 0) through the saved iterates (evals.txt),
    slowly at first: the flow magnitude beside the prediction minus the 24 h scan, both
    on fixed scales, and the mismatch below; at the end the mean speed."""
    d = fresh(out, "flow_iters")
    run = R / run_dir
    with open(run / "evals.txt") as f:
        pick = [(0, 0)] + [tuple(map(int, ln.split())) for ln in f if ln.strip()]
    mm = {}
    for p in (R / "flow_preds").glob("forward_flow_*.json"):
        for key, m in json.loads(p.read_text()).items():
            mm[int(key[2:])] = 100 * m["mismatch"]
    its = np.array([it for it, _ev in pick])
    ms = np.array([mm[ev] for _it, ev in pick])
    sc = Scene()
    z = zoom(sc)
    scan = fields.vertex_values(DATA / "c1_obs.h5", sc.T)
    f, fb, fbig = font(32), font(30, bold=True), font(58, bold=True)
    items = []
    for n, (it, ev) in enumerate(pick):
        if ev == 0:
            phi = np.zeros((sc.g.n_points, 3))
        else:
            phi = fields.vertex_values(run / f"opt_phi_{ev}.h5", sc.T, ncomp=3)
        sc.set_phi("k", phi / UM_PER_MIN)
        pred = fields.vertex_values(R / "flow_preds" / f"flow_ev{ev}.h5", sc.T)
        sc.g["diff"] = np.clip(pred - scan, -DIFF_MAX, DIFF_MAX)
        right = sc.render("diff", DIFF, (-DIFF_MAX, DIFF_MAX), mesh=True, zoom=z)
        img, xs = pair(render_flow(sc, "k", z), right, size=430, top=52)
        dd = ImageDraw.Draw(img)
        centred(dd, xs[0], 6, "flow magnitude", f)
        centred(dd, xs[1], 6, "prediction − scan, 24 h", f)
        cbar(img, xs[0], 492, MAKO, ["0", "2 µm/min", "4+"])
        cbar(img, xs[1], 492, DIFF, [f"−{DIFF_MAX:g}", "0", f"+{DIFF_MAX:g}"])
        img.paste(flow_curve(it, its, ms), (20, 560))
        dd.text((660, 580), f"iteration {it}", fill=INK, font=fb)
        last = n == len(pick) - 1
        if last:
            # the volume mean (twin.py --evaluate-only), not a mean over vertices
            ev_json = R / "flow_cal_eval" / f"twin_metrics_iterate{ev}.json"
            speed = json.loads(ev_json.read_text())["mean_speed_um_min"]
            dd.text((660, 640), f"{speed:.1f} µm/min", fill="#a1dfb9", font=fbig)
            dd.text((660, 712), "on average", fill=INK, font=f)
        hold = 100 if last else (14 if it <= 6 else (8 if it <= 30 else 4))
        items.append((img, "", hold))
    meta = {"fps": 30, "frames": []}
    write_phase(d, meta, "flow_iters", items, blend=3)
    finish(d, meta)


PHASES = {
    "scans": scans,
    "diffusion": diffusion,
    "ra_iters": ra_iters,
    "flow_iters": flow_iters,
}

if __name__ == "__main__":
    for name in sys.argv[2:]:
        PHASES[name](sys.argv[1])

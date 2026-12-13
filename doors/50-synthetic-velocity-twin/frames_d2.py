"""Panel frames for the door's cards beyond twin_frames.py's opening and
iterations phases, each phase in its own folder under <out>:

  calibration  the tracer at the brain surface for the calibration runs
               (calibrate.py, results/cal_r<rise>_f<fall>/snap_stats.json) and
               the brain's tracer relative to 24 h against the paper's
               measured amounts (0.93 at 6 h, 0.54 at 48 h); the chosen curve
               (rise 4.5 h, fall 36 h) bold
  ra_fit       the paper's estimation of the enhancement alpha and the
               clearance r (fit_ra.py --trim-tape): the objective, alpha and
               r over the iterations (iterations.csv), the true values dashed
  scans        the opening: the 6 h data, then the 24 h data beside it, with
               the 18 hours between (frames_d2.py scans <out> <data dir>)
  ra_match     the data at 6, 24 and 48 h above the fitted model's tracer
               (export/fit/finalstate.hdf, state0..2), on the cut
  flow_match   the 24 h data beside the flow model's tracer at the final
               iterate (twin.py --evaluate-only: c_model_iterate<k>.h5)
  flow_final   the flow at the final iterate, speed with direction arrows

Usage:
  python frames_d2.py <out> <data dir> <ra dir> <flow eval dir> <evaluation>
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fields
from twin_frames import (
    EMBER_LINE,
    FONT,
    GOLD_LINE,
    MAKO,
    UM_PER_MIN,
    Scene,
    side_by_side,
    surface,
    write_phase,
)

P = 1080
INK = "#ecefe9"
MUTED = "#a0a0a0"
FAINT = "#5a5a5a"
CHAMPAGNE = "#e8d7ab"
TRUE_ALPHA, TRUE_R = 3.5, 0.186  # twin.py's data (per hour)
PAPER = {6.0: 0.93, 48.0: 0.54}  # the paper's measured amounts relative to 24 h
# the tracer in the brain: turbo (jet-like, with smooth lightness steps) on
# a square-root scale (0.25 in the middle), so the low values deep in the
# tissue, where 6 h and 24 h differ, get their own colours
TRACER_D2 = matplotlib.colormaps["turbo"]
TRACER_GAMMA = 0.5


def tracer(sc, name, values, **kw):
    """Render the tracer (relative, 0 to 1) on the cut with TRACER_D2 on its
    square-root scale; negatives (round-off near the surface) set to zero."""
    sc.g[name] = np.maximum(values, 0.0) ** TRACER_GAMMA
    return sc.render(name, TRACER_D2, (0, 1), **kw)


def single(out, name, img, stamp=""):
    d = Path(out) / name
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("f*.png"):
        f.unlink()
    img.save(d / "f0000.png")
    (d / "frames.json").write_text(
        json.dumps({"fps": 30, "frames": [{"phase": name, "stamp": stamp}]})
    )


def style(ax, xlabel=None, ylabel=None):
    ax.set_facecolor("black")
    ax.tick_params(colors=MUTED, labelsize=20, length=0, pad=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#666666")
    ax.grid(axis="y", color="#262626", lw=1)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=21, labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=21, labelpad=10)


def to_image(fig):
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    return img


def calibration(out):
    runs = sorted(Path("results").glob("cal_r*_f*"))
    fig = plt.figure(figsize=(P / 100, P / 100), dpi=100, facecolor="black")
    a1 = fig.add_axes([0.13, 0.58, 0.8, 0.36])
    a2 = fig.add_axes([0.13, 0.1, 0.8, 0.36])
    tt = np.linspace(0, 48, 481)
    for run in runs:
        rise, fall = (float(s[1:]) for s in run.name.split("_")[1:])
        st = json.loads((run / "snap_stats.json").read_text())
        t = np.array([a["t"] for a in st["amounts"]])
        tot = np.array([a["total"] for a in st["amounts"]])
        rel = tot / tot[np.argmin(abs(t - 24))]
        chosen = (rise, fall) == (4.5, 36.0)
        h = t >= 6
        if chosen:
            a1.plot(tt, surface(tt, rise, fall), color=GOLD_LINE, lw=3.5, zorder=3)
            a2.plot(t[h], rel[h], color=EMBER_LINE, lw=3.5, zorder=3)
            a2.plot([0, 6], [0, rel[1]], color=EMBER_LINE, lw=1.5, ls=":", zorder=3)
        else:
            a1.plot(tt, surface(tt, rise, fall), color=FAINT, lw=1.6)
            a2.plot(t[h], rel[h], color=FAINT, lw=1.6)
    for ts, v in PAPER.items():
        a2.plot(ts, v, "o", mfc="none", mec="white", ms=16, mew=2.5, zorder=4)
    a2.annotate(
        "measured\n(paper)",
        (48, 0.54),
        (-14, 26),
        textcoords="offset points",
        ha="right",
        color=INK,
        fontsize=19,
    )
    a1.text(14, 1.05, "chosen: rise 4.5 h, fall 36 h", color=GOLD_LINE, fontsize=20)
    for a in (a1, a2):
        for ts in (6, 24, 48):
            a.axvline(ts, color="#3a3a3a", lw=1.2, ls="--", zorder=0)
        a.set_xlim(0, 49)
        a.set_xticks([0, 6, 24, 48])
    a1.set_ylim(0, 1.2)
    a2.set_ylim(0, 1.6)
    style(a1, ylabel="at the surface")
    style(a2, xlabel="hours after injection", ylabel="in the brain (vs 24 h)")
    single(out, "calibration", to_image(fig))


def ra_fit(out, ra):
    with open(ra / "iterations.csv") as f:
        rows = list(csv.DictReader(f))
    it = np.array([int(r["iteration"]) for r in rows])
    al = np.array([float(r["alpha"]) for r in rows])
    rr = np.array([float(r["r_per_s"]) * 3600 for r in rows])
    jj = np.array([float(r["j"]) for r in rows])
    # with the start (iteration 0: alpha 1, r ~ 0, the first evaluation)
    with open(ra / "evaluations.csv") as f:
        e0 = next(csv.DictReader(f))
    it = np.r_[0, it]
    al = np.r_[float(e0["alpha"]), al]
    rr = np.r_[float(e0["r_per_s"]) * 3600, rr]
    jj = np.r_[float(e0["j"]), jj]
    items = []
    for k in range(len(it)):
        fig = plt.figure(figsize=(P / 100, P / 100), dpi=100, facecolor="black")
        axes = [fig.add_axes([0.16, y, 0.76, 0.2]) for y in (0.63, 0.355, 0.08)]
        for ax, y, col, lab, true in (
            (axes[0], jj, CHAMPAGNE, "objective", None),
            (axes[1], al, EMBER_LINE, "faster diffusion ×", TRUE_ALPHA),
            (axes[2], rr, "#9fd0f2", "clearance (1/h)", TRUE_R),
        ):
            if true is not None:
                ax.axhline(true, color="white", lw=1.5, ls=(0, (6, 5)), alpha=0.8)
                ax.text(
                    it[-1],
                    true,
                    f"true {true:g}",
                    color=INK,
                    fontsize=18,
                    ha="right",
                    va="bottom",
                )
            ax.plot(it[: k + 1], y[: k + 1], color=col, lw=3.2, solid_capstyle="round")
            ax.plot(it[k], y[k], "o", color=col, ms=12, mec="black", mew=2)
            ax.set_xlim(-0.5, it[-1] + 0.5)
            ax.set_title(lab, color=col, fontsize=22, loc="left", pad=6)
            if ax is axes[0]:
                ax.set_yscale("log")
                ax.set_ylim(jj.min() * 0.6, jj.max() * 1.6)
                ax.minorticks_off()
            else:
                lo, hi = min(y.min(), true), max(y.max(), true)
                ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.15 * (hi - lo))
            style(ax, xlabel="iteration" if ax is axes[2] else None)
        items.append(
            (to_image(fig), f"iteration {it[k]}", 30 if k == len(it) - 1 else 2)
        )
    meta = {"fps": 30, "frames": []}
    d = Path(out) / "ra_fit"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("f*.png"):
        f.unlink()
    write_phase(d, meta, "ra_fit", items, blend=2)
    (d / "frames.json").write_text(json.dumps(meta))


def ra_match(out, sc, data, ra):
    s = 350
    img = Image.new("RGB", (P, P))
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 32)
    for j, (h, snap) in enumerate(((6, "c0_obs"), (24, "c1_obs"), (48, "c2_obs"))):
        d_ = fields.vertex_values(data / f"{snap}.h5", sc.T)
        m_ = fields.vertex_values(ra / "finalstate.hdf", sc.T, group=f"state{j}")
        x = 8 + j * (s + 10)
        lab = f"{h} h"
        d.text((x + s / 2 - d.textlength(lab, font=f) / 2, 40), lab, fill=INK, font=f)
        img.paste(tracer(sc, "d", d_, size=s, mesh=True), (x, 110))
        img.paste(tracer(sc, "m", m_, size=s, mesh=True), (x, 560))
    d.text((18, 470), "data", fill=MUTED, font=f)
    d.text((18, 920), "fitted model", fill=MUTED, font=f)
    single(out, "ra_match", img)


def bracket(img, x0, x1, y, label, ss=3):
    """A bracket from x0 to x1 at height y (ends turned up) with its label
    below, drawn supersampled so the lines are smooth."""
    w, h = img.size
    layer = Image.new("L", (w * ss, h * ss), 0)
    d = ImageDraw.Draw(layer)
    lw, up = 3 * ss, 18 * ss
    X0, X1, Y = x0 * ss, x1 * ss, y * ss
    d.line([(X0, Y - up), (X0, Y), (X1, Y), (X1, Y - up)], fill=255, width=lw)
    for x in (X0, X1):  # round the corners and the ends
        for yy in (Y, Y - up):
            d.ellipse([x - lw / 2, yy - lw / 2, x + lw / 2, yy + lw / 2], fill=255)
    mask = layer.resize((w, h), Image.LANCZOS)
    img.paste(Image.new("RGB", (w, h), MUTED), (0, 0), mask)
    dd = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 34)
    dd.text(
        ((x0 + x1) / 2 - dd.textlength(label, font=f) / 2, y + 16),
        label,
        fill=INK,
        font=f,
    )


def scans(out, sc, data):
    """The opening: the two scans the flow estimate uses, the data at 6 h and
    at 24 h after injection (c0_obs, c1_obs), side by side; the 6 h scan
    alone first, then the 24 h scan beside it with the 18 hours between."""
    out = Path(out) / "scans"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("f*.png"):
        f.unlink()
    # a little farther than close up (0.98), so the whole cut is in frame
    zoom = (np.array(sc.g.slice(normal="z", origin=(0, 0, 25.0)).center), 1.08)
    renders = []
    for snap in ("c0_obs", "c1_obs"):
        c = fields.vertex_values(data / f"{snap}.h5", sc.T)
        renders.append(tracer(sc, "d", c, mesh=True, zoom=zoom))
    blank = Image.new("RGB", renders[0].size)
    f = ImageFont.truetype(FONT, 34)
    items = []
    for shown, hold in ((1, 40), (2, 80)):
        img, xs, y = side_by_side(renders[0], renders[1] if shown == 2 else blank)
        d = ImageDraw.Draw(img)
        for x, lab in list(zip(xs, ("6 h", "24 h")))[:shown]:
            d.text((x - d.textlength(lab, font=f) / 2, y - 56), lab, fill=INK, font=f)
        if shown == 2:
            bracket(img, xs[0], xs[1], y + 530 + 40, "18 hours")
        items.append((img, "", hold))
    meta = {"fps": 30, "frames": []}
    write_phase(out, meta, "scans", items, blend=10)
    (out / "frames.json").write_text(json.dumps(meta))


def flow_match(out, sc, ev, k):
    data = fields.vertex_values(ev / "c1_obs.h5", sc.T)
    model = fields.vertex_values(ev / f"c_model_iterate{k}.h5", sc.T)
    zoom = (np.array(sc.g.slice(normal="z", origin=(0, 0, 25.0)).center), 1.08)
    img, xs, y = side_by_side(
        tracer(sc, "data", data, mesh=True, zoom=zoom),
        tracer(sc, "model", model, mesh=True, zoom=zoom),
    )
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 34)
    for x, lab in zip(xs, ("scan, 24 h", "prediction, 24 h")):
        d.text((x - d.textlength(lab, font=f) / 2, y - 56), lab, fill=INK, font=f)
    single(out, "flow_match", img)


def flow_final(out, sc, ev, k):
    phi = fields.vertex_values(ev / "opts" / f"opt_phi_{k}.h5", sc.T, ncomp=3)
    sc.set_phi("k", phi / UM_PER_MIN)
    img = sc.render(
        "speed_k",
        MAKO,
        (0, 4),
        arrows=sc.arrows("k", unit=3.5, min_speed=0.3),
        mesh=True,
    )
    single(out, "flow_final", img)


def main():
    if sys.argv[1] == "scans":  # only the opening: frames_d2.py scans <out> <data>
        scans(Path(sys.argv[2]), Scene(), Path(sys.argv[3]))
        print("frames_d2: scans done")
        return
    out, data, ra, ev = (Path(a) for a in sys.argv[1:5])
    k = int(sys.argv[5])
    calibration(out)
    ra_fit(out, ra)
    sc = Scene()
    ra_match(out, sc, data, ra)
    flow_match(out, sc, ev, k)
    flow_final(out, sc, ev, k)
    print("frames_d2: done")


if __name__ == "__main__":
    main()

"""Panel frames (1080 x 1080) of the video:

  motions  the paper's arterial tree as lines, its prescribed wall motion
           (Eq. 63, one wave at a time), side by side, the wall motion
           exaggerated (stated on the card)
  single   one vessel: the paper's asymptotic estimate F(l) (Eq. 58) and the
           re-run network simulations of Table I(a) on it
  netest   vasomotion: the tree coloured by the estimated net speed (net_ice,
           the N1 for net mean flow), beside a
           larger plot of the network simulation against the asymptotic
           estimate, one dot per vessel
  awake    the paper's single-vessel estimate for an awake mouse (Sect. IV.B,
           Eq. 61, estimate_delta.py with the baseline cross-section): the
           cross-section where the sleep card has it, the wave's numbers, and
           2.0 um/s; variants A (default), A2 (with a side view of the vessel
           and the travelling wave), B (net volume through the tree's root
           over time, vasomotion simulation)
  sleep    the sleep card's frames (tree_frames.py), reused unchanged

Data: results/net_compare.npz (net_compare.py), results/sleep_estimate/,
the tree from results/tree_20cycles_fixed/tree_dofs.npz, Table I(a).
Usage: python d12_frames.py frames <out dir> [workers]
       python d12_frames.py preview <phase> <frac> <png> [variant]
"""

import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import d11_frames as d11
import matplotlib.pyplot as plt
import numpy as np
from d11_frames import ease, fig, label, ps, to_img
from matplotlib.collections import LineCollection

HERE = Path(__file__).resolve().parent
VASO, BEAT, LINE = d11.VASO, d11.BEAT, d11.LINE
ARTERY, CSF = "#b04a44", "#4fc0e6"  # as the sleep card (tree_frames.py)
N = {"motions": 135, "single": 135, "netest": 135, "awake": 135}
VARIANT = {"motions": "A", "awake": "A"}
# net mean flow: the N1 navy-to-ice map;
# instantaneous or peak speed stays viridis
NET_ICE = matplotlib.colors.LinearSegmentedColormap.from_list(
    "net_ice", ["#1c2a4a", "#1f4c8a", "#2f74c0", "#5aa3e0", "#9fd0f2", "#e6f5ff"]
)
GAINS = {"A": (60, 6), "B": (100, 10), "d11": (30, 3)}  # heartbeat, vasomotion
CARD_S = {"motions": 4.2, "awake": 4.5}  # the cards' durations (video.yml)


# --- motions ----------------------------------------------------------------
def motion_panel(f, rect, wave, frac, colour, title, gain):
    w = d11.WAVES[wave]
    segs, s, r0, _ = d11.edge_samples()
    T = w["cycles"] / w["f"]
    t = frac * T
    rel = w["eps"] * np.sin(2 * np.pi / w["lam"] * s - 2 * np.pi * w["f"] * t)
    ax = d11.tree_axes(f, rect)
    px = 11.0 / r0.max()
    lw = np.maximum(px * r0 * (1 + gain * rel), 0.4)
    ax.add_collection(
        LineCollection(segs, colors=colour, linewidths=lw, capstyle="round")
    )
    x = rect[0] + rect[2] / 2
    label(f, x, rect[1] + rect[3] + 0.035, title, colour, 26, "center")
    sub = (
        f"{w['f']:g} per second, amplitude {100 * w['eps']:g} %"
        if w["f"] >= 1
        else f"one per {1 / w['f']:g} s, amplitude {100 * w['eps']:g} %"
    )
    label(f, x, rect[1] + rect[3] + 0.0, sub, "#bbbbbb", 17, "center")
    slow = CARD_S["motions"] / T
    tempo = (
        f"{w['cycles']} heartbeats, slowed down {slow:.0f}×"
        if slow > 1
        else f"one cycle, sped up {1 / slow:.1f}×"
    )
    label(
        f, x, rect[1] - 0.035, f"{tempo}; wall motion ×{gain}", "#9a9a9a", 15, "center"
    )


def motions_frame(i, variant=None, frac=None):
    v = variant or VARIANT["motions"]
    gb, gv = GAINS[v]
    frac = i / (N["motions"] - 1) if frac is None else frac
    f = fig()
    motion_panel(f, [0.02, 0.16, 0.47, 0.66], "heartbeat", frac, BEAT, "heartbeat", gb)
    motion_panel(
        f, [0.51, 0.16, 0.47, 0.66], "vasomotion", frac, VASO, "vasomotion", gv
    )
    label(
        f,
        0.5,
        0.05,
        "the arterial tree of the paper, as lines; wall motion as the model prescribes it",
        "#8a8a8a",
        15,
        "center",
    )
    return to_img(f), {"phase": "motions"}


# --- single -----------------------------------------------------------------
def single_frame(i, variant=None):
    frac = i / (N["single"] - 1)
    f = fig()
    # the estimate is for a single segment: the segment from the side with
    # its travelling wave above the plot
    top = f.add_axes([0, 0, 1, 1], facecolor="none")
    top.set_xlim(0, 1080)
    top.set_ylim(1080, 0)
    top.set_axis_off()
    strip(
        top,
        10.0 * frac,  # one vasomotion period over the card
        125,
        x0=150,
        x1=930,
        caption="a single segment from the side; wall motion ×4",
    )
    ax = f.add_axes([ps.LEFT, 0.31, ps.WIDTH, 0.47])  # above the formula overlay
    ps.style_axes(
        ax,
        "vessel length / wavelength",
        "net flow in one segment (scaled)",
        (0.006, 120),
        (2e-4, 0.2),
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ell = np.logspace(np.log10(0.006), np.log10(120), 400)
    x = ell / (2 * np.pi)
    k = int(ease(frac / 0.35) * len(ell))
    ax.set_xlim(0.006 / (2 * np.pi), 120 / (2 * np.pi))
    ax.plot(x[:k], d11.F(ell[:k]), color=LINE, lw=3)
    if frac > 0.3:
        a = ease((frac - 0.3) / 0.12)
        ax.annotate(
            "asymptotic\nestimate",
            xy=(0.02, d11.F(2 * np.pi * 0.02)),
            xytext=(-8, 34),
            textcoords="offset points",
            ha="right",
            va="bottom",
            color=LINE,
            fontsize=ps.LABEL,
            alpha=a,
            linespacing=1.15,
        )
    C = d11.TABLE_IA[1.0][0] / d11.F(2 * np.pi * 1.0)
    a = ease((frac - 0.45) / 0.15)
    if a > 0:
        lam = np.array(list(d11.TABLE_IA))
        sim = np.array([d11.TABLE_IA[l][1] for l in lam]) / C
        ax.plot(1.0 / lam, sim, "o", ms=11, mfc="white", mec="black", mew=1.5, alpha=a)
        ax.annotate(
            "simulations",  # one vessel, Table I(a) (not "network")
            xy=(1.0 / 0.1, sim[0]),
            xytext=(-16, -34),
            textcoords="offset points",
            ha="right",
            va="center",
            color="#ffffff",
            fontsize=ps.LABEL,
            alpha=a,
        )
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10"])
    ax.set_yticks([1e-3, 1e-2, 1e-1])
    ax.set_yticklabels(["0.001", "0.01", "0.1"])
    return to_img(f), {"phase": "single"}


# --- netest -----------------------------------------------------------------
def netest_frame(i, variant=None):
    frac = i / (N["netest"] - 1)
    d = dict(d11.nc())
    f = fig()
    # the tree, smaller, on the left: estimated net mean speed per vessel
    speed = d11.net_speed(d["est_vasomotion"])
    segs, _s, r0, eid = d11.edge_samples(8)
    ax = d11.tree_axes(f, [0.0, 0.2, 0.47, 0.6], pad=0.15)
    cmap = NET_ICE  # net mean flow (N1)
    clim = (0, np.ceil(speed.max()))
    a = ease(frac / 0.3)
    cols = cmap(np.clip(speed[eid] / clim[1], 0, 1))
    cols[:, 3] = 0.25 + 0.75 * a
    px = 5.5 / r0.max()
    ax.add_collection(
        LineCollection(
            segs, colors=cols, linewidths=np.maximum(px * r0, 1.4), capstyle="round"
        )
    )
    cax = f.add_axes([0.05, 0.87, 0.36, 0.018])
    cb = f.colorbar(
        plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(*clim)),
        cax=cax,
        orientation="horizontal",
    )
    cb.outline.set_edgecolor("#888888")
    cax.tick_params(colors=ps.TICK_COL, labelsize=15)
    label(f, 0.05, 0.905, "estimated net mean speed (µm/s)", "#cccccc", 16)
    label(f, 0.235, 0.15, "vasomotion", VASO, ps.LABEL + 2, "center")
    # the plot, larger, on the right
    rect = [0.6, 0.27, 0.36, 0.45]
    ax2 = f.add_axes(rect)
    nl = 1e3
    est, sim = nl * d["est_vasomotion"], nl * d["sim_vasomotion"]
    lo, hi = 1e-4, 1.0
    ps.style_axes(
        ax2,
        "asymptotic estimate (nL/s)",
        "network simulation (nL/s)",
        (lo, hi),
        (lo, hi),
    )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    b = ease((frac - 0.3) / 0.15)
    ax2.plot([lo, hi], [lo, hi], color="#777777", lw=1.6, alpha=b)
    if b > 0:
        ax2.text(
            2.2e-4,
            5.5e-4,
            "equal",
            color="#9a9a9a",
            fontsize=15,
            rotation=45,
            rotation_mode="anchor",
            alpha=b,
        )
    c = ease((frac - 0.42) / 0.2)
    if c > 0:
        n = max(1, round(c * len(est)))
        order = np.argsort(-est)  # the root first, then down the tree
        ax2.plot(est[order[:n]], sim[order[:n]], "o", ms=8, color=VASO, mec="none")
    ax2.set_xticks([1e-4, 1e-2, 1])
    ax2.set_xticklabels(["0.0001", "0.01", "1"])
    ax2.set_yticks([1e-4, 1e-2, 1])
    ax2.set_yticklabels(["0.0001", "0.01", "1"])
    # the two 0.0001 labels meet at the origin: x to the right of it, y above it
    ax2.get_xticklabels()[0].set_horizontalalignment("left")
    ax2.get_yticklabels()[0].set_verticalalignment("bottom")
    if frac > 0.62:
        e = ease((frac - 0.62) / 0.12)
        f.text(
            rect[0],
            rect[1] + rect[3] + 0.05,
            "one dot per vessel",
            color="#bbbbbb",
            fontsize=17,
            alpha=e,
        )
    return to_img(f), {"phase": "netest"}


# --- awake --------------------------------------------------------------------
def estimate(key):
    txt = (HERE / f"results/sleep_estimate/{key}.txt").read_text()
    return float(txt.split("v_max (microm/s) =")[1].split()[0])


def awake_canvas():
    f = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    ax = f.add_axes([0, 0, 1, 1], facecolor="black")
    ax.set_xlim(0, 1080)
    ax.set_ylim(1080, 0)
    ax.set_axis_off()
    return f, ax


def strip(
    ax,
    t,
    y0,
    x0=90,
    x1=990,
    a=1.0,
    caption="the vessel from the side, 2.55 mm; wall motion ×4",
):
    """Side view of the vessel (2.55 mm, the paper's L_opt) with the travelling
    wave: the artery wall r_o (1 + eps sin(k x - w t)), the outer boundary
    fixed; radii to one scale (3.4 px/um), the wall motion x4."""
    L, lam, eps, fq, ro, re = 2.55, 4.0, 0.1, 0.1, 6.0, 13.0
    s = np.linspace(0, L, 400)
    X = x0 + (x1 - x0) * s / L
    pxum, gain = 3.4, 4
    ra = ro * (1 + gain * eps * np.sin(2 * np.pi * (s / lam - fq * t)))
    ax.fill_between(X, y0 - re * pxum, y0 + re * pxum, color=CSF, alpha=0.85 * a, lw=0)
    ax.fill_between(X, y0 - ra * pxum, y0 + ra * pxum, color=ARTERY, alpha=a, lw=0)
    ax.annotate(
        "",
        xy=(x1, y0 - re * pxum - 22),
        xytext=(x1 - 150, y0 - re * pxum - 22),
        arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 2.2},
        alpha=a,
    )
    ax.text(
        x1 - 162,
        y0 - re * pxum - 22,
        "wave",
        color="white",
        fontsize=18,
        ha="right",
        va="center",
        alpha=a,
    )
    ax.text(
        x0,
        y0 + re * pxum + 24,
        caption,
        color="#9a9a9a",
        fontsize=15,
        va="center",
        alpha=a,
    )


def awake_frame(i, variant=None):
    v = variant or VARIANT["awake"]
    frac = i / (N["awake"] - 1)
    if v == "B":
        return awake_curve(frac)
    t = 4.0 * i / 30.0  # s of vasomotion, sped up 4x as on the sleep card
    f, ax = awake_canvas()
    um, cx, cy = 15.0, 270, 470  # the sleep card's awake cross-section
    ro, re = 6.0, 13.0
    ra = ro * (1 + 0.1 * np.sin(2 * np.pi * 0.1 * t))
    ax.add_patch(plt.Circle((cx, cy), re * um, color=CSF, alpha=0.85, lw=0))
    ax.add_patch(plt.Circle((cx, cy), ra * um, color=ARTERY, lw=0))
    ax.text(cx, 190, "Awake", color="white", fontsize=32, ha="center", va="center")
    # the wave's numbers (Sect. IV.B; Table II), where the sleep card has REM
    a = ease((frac - 0.1) / 0.2)
    rows = [
        ("vasomotion", VASO, 28),
        ("one wave every 10 s", "#dddddd", 22),
        ("wavelength 4 mm", "#dddddd", 22),
        ("amplitude 10 %", "#dddddd", 22),
        ("length that pumps most", "#dddddd", 22),  # L_opt 2.55 mm (Table II)
    ]
    for k, (txt, col, size) in enumerate(rows):
        ax.text(600, 330 + 58 * k, txt, color=col, fontsize=size, va="center", alpha=a)
    ax.text(
        600,
        330 + 58 * len(rows) + 4,
        "arteriole 12 µm across,\nperivascular space 7 µm wide",
        color="#9a9a9a",
        fontsize=17,
        va="top",
        alpha=a,
        linespacing=1.3,
    )
    b = ease((frac - 0.4) / 0.2)
    if b > 0:
        ax.text(
            cx,
            790,
            f"{estimate('baseline'):.1f} µm/s",
            color=VASO,
            fontsize=46,
            ha="center",
            va="center",
            fontweight="bold",
            alpha=b,
        )
        ax.text(
            cx,
            862,
            "net flow, in the\ndirection of the wave",
            color="#bbbbbb",
            fontsize=19,
            ha="center",
            va="center",
            alpha=b,
            linespacing=1.2,
        )
    if v == "A2":
        strip(ax, t, 990, a=ease(frac / 0.2))
    f.canvas.draw()
    return to_img(f), {"phase": "awake"}


def awake_curve(frac):
    """B: the net volume through the tree's root over time, vasomotion
    (network simulation tree_vaso, Sect. IV C values), back and forth faint,
    averaged over each cycle bold."""
    d = dict(d11.nc())
    f = fig()
    ax = f.add_axes([ps.LEFT, 0.17, ps.WIDTH, 0.6])
    span = 30.0
    tv, cv_raw, tvs, cvs = d11.series(d, "vasomotion", 0.1, 1, span)
    ps.style_axes(
        ax,
        "time (s)",
        "net volume into the tree at its root (nL)",
        (0, span),
        (min(cv_raw.min(), 0) * 1.15, 1.15 * max(cv_raw.max(), cvs.max())),
    )
    tcut = ease(frac / 0.75) * span
    m = tv <= tcut
    ax.plot(tv[m], cv_raw[m], color=VASO, lw=1.0, alpha=0.35)
    m2 = tvs <= tcut
    ax.plot(tvs[m2], cvs[m2], color=VASO, lw=3.2)
    if frac > 0.78:
        a = ease((frac - 0.78) / 0.12)
        ps.end_label(ax, tvs[-1], cvs[-1], f"vasomotion\n{cvs[-1]:.1f} nL", VASO, a)
    label(
        f,
        ps.LEFT,
        0.82,
        "network simulation; faint: back and forth, bold: per cycle",
        "#9a9a9a",
        15,
    )
    return to_img(f), {"phase": "awake"}


MAKE = {
    "motions": motions_frame,
    "single": single_frame,
    "netest": netest_frame,
    "awake": awake_frame,
}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(out, workers=2):
    """The phases above, then tree_frames.py's sleep frames copied unchanged."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, k = [], 0
    for phase in MAKE:
        for i in range(N[phase]):
            jobs.append((phase, i, out / f"f{k:04d}.png"))
            k += 1
    with Pool(workers) as pool:
        info = pool.map(job, jobs, chunksize=4)
    old = json.loads((HERE / "results/frames/frames.json").read_text())["frames"]
    for n, inf in enumerate(old):
        if inf["phase"] == "sleep":
            shutil.copy(HERE / f"results/frames/f{n:04d}.png", out / f"f{k:04d}.png")
            info.append(inf)
            k += 1
    (out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
    print("wrote", k, "frames to", out)


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        phase, frac, png = sys.argv[2], float(sys.argv[3]), sys.argv[4]
        var = sys.argv[5] if len(sys.argv) > 5 else None
        MAKE[phase](round(frac * (N[phase] - 1)), var)[0].save(png)
    elif sys.argv[1] == "frames":
        frames(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)

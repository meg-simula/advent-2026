"""Panel frames (1080 x 1080) with the paper's tree as a network of lines, and
the helpers that d12_frames.py builds on:

  motions  the paper's arterial tree as lines, its prescribed wall motion
           (Eq. 63, one wave at a time): heartbeat | vasomotion
  single   one vessel: the paper's net-flow factor F(l) (Eq. 58), the
           re-run network simulations of Table I(a) on it, and the
           wavelength ranges of heartbeat and vasomotion (Fig. 5, Table II)
  netest   the paper's analytical network estimate (Eqs. 34-41) of the net
           flow in every vessel of the tree (vasomotion), and the network
           simulations against it (both waves)
  compare  net volume pumped through the tree's root, vasomotion vs
           heartbeat, from the network simulations
  sleep    the sleep card's frames (tree_frames.py), reused unchanged

Data: results/net_compare.npz (net_compare.py), the tree from
results/tree_20cycles_fixed/tree_dofs.npz, Table I(a) from README.md.
Usage: python d11_frames.py frames <out dir> [workers] [phase]
       python d11_frames.py preview <phase> <frac> <png> [variant]
"""

import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "doors/58-graph-pvs-flow"))
import plotstyle as ps

DOFS = dict(
    np.load(HERE / "results/tree_20cycles_fixed/tree_dofs.npz")
)  # eager: workers fork
NC = HERE / "results/net_compare.npz"
VASO, BEAT = "#79d6ae", "#ef8a6f"  # vasomotion (the series' mint), heartbeat (warm)
LINE = "#d9d9d9"
N = {"motions": 135, "single": 135, "netest": 135, "compare": 150}
W = H = 1080
DPI = 100
VARIANT = {"motions": "A", "netest": "A", "compare": "B"}


def fig():
    f = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="black")
    return f


def to_img(f):
    f.canvas.draw()
    img = np.asarray(f.canvas.buffer_rgba())[..., :3].copy()
    plt.close(f)
    from PIL import Image

    return Image.fromarray(img)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# --- the tree -------------------------------------------------------------
def tree():
    pos = DOFS["pos"][:, :2]
    edges = DOFS["edges"]
    r0, L = DOFS["radius"], DOFS["length"]
    start = np.zeros(len(edges))  # distance from the root to each edge's start
    end_of = {}
    for i, (u, v) in enumerate(edges):
        start[i] = end_of.get(u, 0.0)
        end_of[v] = start[i] + L[i]
    return pos, edges, r0, L, start


def edge_samples(n=24):
    pos, edges, r0, L, start = tree()
    segs, s, rr, eid = [], [], [], []
    for i, (u, v) in enumerate(edges):
        a, b = pos[u], pos[v]
        t = np.linspace(0, 1, n + 1)
        P = a + t[:, None] * (b - a)
        for k in range(n):
            segs.append(P[k : k + 2])
            s.append(start[i] + (t[k] + t[k + 1]) / 2 * L[i])
            rr.append(r0[i])
            eid.append(i)
    return np.array(segs), np.array(s), np.array(rr), np.array(eid)


def tree_axes(f, rect, pad=0.25):
    pos = tree()[0]
    ax = f.add_axes(rect)
    ax.set_facecolor("black")
    ax.set_aspect("equal")
    ax.axis("off")
    x0, x1 = pos[:, 0].min(), pos[:, 0].max()
    y0, y1 = pos[:, 1].min(), pos[:, 1].max()
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    return ax


def label(f, x, y, text, color="#cccccc", size=ps.LABEL, ha="left", weight="normal"):
    f.text(x, y, text, color=color, fontsize=size, ha=ha, va="center", weight=weight)


# --- motions ----------------------------------------------------------------
WAVES = {  # Sect. IV C, Table II
    "heartbeat": {"eps": 0.01, "f": 10.0, "lam": 100.0, "cycles": 3, "gain": 30},
    "vasomotion": {"eps": 0.1, "f": 0.1, "lam": 4.0, "cycles": 1, "gain": 3},
}
CARD_S = 4.5  # the card's duration in the video


def motion_panel(f, rect, wave, frac, colour, title, colour_mode=False):
    w = WAVES[wave]
    segs, s, r0, _ = edge_samples()
    T = w["cycles"] / w["f"]  # real seconds shown over the card
    t = frac * T
    rel = w["eps"] * np.sin(2 * np.pi / w["lam"] * s - 2 * np.pi * w["f"] * t)
    ax = tree_axes(f, rect)
    px = 9.0 / r0.max()  # line width (points) per mm of radius
    if colour_mode:
        cm = plt.get_cmap("RdBu_r")
        cols = cm(0.5 + rel / 0.2)
        ax.add_collection(
            LineCollection(segs, colors=cols, linewidths=px * r0, capstyle="round")
        )
    else:
        lw = px * r0 * (1 + w["gain"] * rel)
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
    slow = CARD_S / T  # video seconds per real second
    tempo = (
        f"{w['cycles']} heartbeats, slowed down {slow:.0f}×"
        if slow > 1
        else f"one cycle, sped up {1 / slow:.1f}×"
    )
    gain = "" if colour_mode else f"; wall motion ×{w['gain']}"
    label(f, x, rect[1] - 0.035, tempo + gain, "#9a9a9a", 15, "center")


def motions_frame(i, variant=None):
    v = variant or VARIANT["motions"]
    frac = i / (N["motions"] - 1)
    f = fig()
    if v == "B":  # stacked
        motion_panel(f, [0.2, 0.58, 0.6, 0.32], "heartbeat", frac, BEAT, "heartbeat")
        motion_panel(f, [0.2, 0.16, 0.6, 0.32], "vasomotion", frac, VASO, "vasomotion")
    else:  # A side by side, C colour instead of width
        cm = v == "C"
        motion_panel(
            f, [0.02, 0.16, 0.47, 0.66], "heartbeat", frac, BEAT, "heartbeat", cm
        )
        motion_panel(
            f, [0.51, 0.16, 0.47, 0.66], "vasomotion", frac, VASO, "vasomotion", cm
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
def F(ell):
    ell = np.asarray(ell, float)
    return (1 / ell) * (0.5 - (1 - np.cos(ell)) / ell**2)


TABLE_IA = {  # README: re-run, beta 2, L 1, dt = T/100: lambda -> (formula, simulation)
    0.1: (8.447e-5, 8.445e-5),
    1.0: (8.447e-4, 8.446e-4),
    2.0: (1.005e-3, 1.005e-3),
    10.0: (2.743e-4, 2.765e-4),
}


def single_frame(i, variant=None):
    frac = i / (N["single"] - 1)
    f = fig()
    ax = f.add_axes([ps.LEFT, 0.31, ps.WIDTH, 0.6])  # above the formula overlay
    ps.style_axes(
        ax,
        "vessel length / wavelength",
        "net flow in one vessel (scaled)",
        (0.006, 120),
        (2e-4, 0.2),
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(0, alpha=0)
    ell = np.logspace(np.log10(0.006), np.log10(120), 400)
    x = ell / (2 * np.pi)  # L / lambda
    k = int(ease(frac / 0.35) * len(ell))
    ax.set_xlim(0.006 / (2 * np.pi), 120 / (2 * np.pi))
    ax.plot(x[:k], F(ell[:k]), color=LINE, lw=3)
    # the four re-run simulations on the curve (one constant: Q / F)
    C = TABLE_IA[1.0][0] / F(2 * np.pi * 1.0)
    a = ease((frac - 0.35) / 0.15)
    if a > 0:
        lam = np.array(list(TABLE_IA))
        sim = np.array([TABLE_IA[l][1] for l in lam]) / C
        ax.plot(1.0 / lam, sim, "o", ms=11, mfc="white", mec="black", mew=1.5, alpha=a)
        ax.annotate(
            "network simulations",
            xy=(1.0 / 0.1, sim[0]),
            xytext=(-16, -34),
            textcoords="offset points",
            ha="right",
            va="center",
            color="#ffffff",
            fontsize=ps.LABEL,
            alpha=a,
        )
    # the physiological ranges, vessel lengths 0.2-2 mm (Fig. 5)
    b = ease((frac - 0.55) / 0.2)
    if b > 0:
        for lam, col, name in ((100.0, BEAT, "heartbeat"), (4.0, VASO, "vasomotion")):
            lo, hi = 0.2 / lam, 2.0 / lam
            ax.axvspan(lo, hi, color=col, alpha=0.22 * b, lw=0)
            xm = np.sqrt(lo * hi)
            ax.text(xm, 0.13, name, color=col, fontsize=ps.LABEL, ha="center", alpha=b)
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1", "10"])
    ax.set_yticks([1e-3, 1e-2, 1e-1])
    ax.set_yticklabels(["0.001", "0.01", "0.1"])
    return to_img(f), {"phase": "single"}


# --- netest -----------------------------------------------------------------
def nc():
    return np.load(NC)


def net_speed(Q):
    """Net mean speed (um/s) from net flux (mm^3/s) and the PVS area."""
    r0, r2 = DOFS["radius"], DOFS["radius2"]
    return 1e3 * Q / (np.pi * (r2**2 - r0**2))


def scatter(ax, d, a_beat, a_vaso, size=40):
    """Estimate vs simulation per vessel (a_beat 0: vasomotion only)."""
    nl = 1e3
    for key, col, a in (("heartbeat", BEAT, a_beat), ("vasomotion", VASO, a_vaso)):
        sim = d.get(f"sim_{key}")
        if sim is None or a <= 0:
            continue
        est = d[f"est_{key}"]
        ax.loglog(nl * est, nl * sim, "o", ms=size / 6, color=col, alpha=a, mec="none")


def netest_frame(i, variant=None):
    v = variant or VARIANT["netest"]
    frac = i / (N["netest"] - 1)
    d = dict(nc())
    f = fig()
    if v in ("A", "C"):
        speed = net_speed(d["est_vasomotion"])
        segs, _s, r0, eid = edge_samples(8)
        ax = tree_axes(
            f, [0.0, 0.3 if v == "A" else 0.12, 1.0, 0.62 if v == "A" else 0.78]
        )
        cmap = plt.get_cmap("viridis")
        clim = (0, np.ceil(speed.max()))
        a = ease(frac / 0.4)
        cols = cmap(np.clip(speed[eid] / clim[1], 0, 1))
        cols[:, 3] = 0.25 + 0.75 * a
        px = 7.0 / r0.max()
        ax.add_collection(
            LineCollection(
                segs, colors=cols, linewidths=np.maximum(px * r0, 1.6), capstyle="round"
            )
        )
        cax = f.add_axes([0.07, 0.94, 0.3, 0.018])
        cb = f.colorbar(
            plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(*clim)),
            cax=cax,
            orientation="horizontal",
        )
        cb.outline.set_edgecolor("#888888")
        cax.tick_params(colors=ps.TICK_COL, labelsize=15)
        label(
            f, 0.07, 0.975, "estimated net mean speed, vasomotion (µm/s)", "#cccccc", 16
        )
    if v in ("A", "B"):
        rect = [0.2, 0.06, 0.32, 0.24] if v == "A" else [ps.LEFT, 0.17, 0.62, 0.62]
        ax2 = f.add_axes(rect)
        nl = 1e3
        allv = np.r_[nl * d["est_vasomotion"], nl * d["est_heartbeat"]]
        lo, hi = (
            10 ** np.floor(np.log10(allv.min())),
            10 ** np.ceil(np.log10(allv.max())),
        )
        ps.style_axes(ax2, "estimate (nL/s)", "simulation (nL/s)", (lo, hi), (lo, hi))
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.plot([lo, hi], [lo, hi], color="#666666", lw=1.5)
        both = v == "B"
        scatter(
            ax2,
            d,
            ease((frac - 0.4) / 0.2) if both else 0.0,
            ease((frac - 0.45) / 0.2),
            40 if v == "A" else 60,
        )
        fs = 14 if v == "A" else ps.TICK
        ax2.tick_params(labelsize=fs)
        ax2.xaxis.label.set_size(fs + 1)
        ax2.yaxis.label.set_size(fs + 1)
        if frac > 0.6:
            f.text(
                rect[0] + rect[2] + 0.03,
                rect[1] + rect[3] * 0.75,
                "vasomotion",
                color=VASO,
                fontsize=ps.LABEL,
            )
            if both:
                f.text(
                    rect[0] + rect[2] + 0.03,
                    rect[1] + rect[3] * 0.3,
                    "heartbeat",
                    color=BEAT,
                    fontsize=ps.LABEL,
                )
            f.text(
                rect[0] + rect[2] + 0.03,
                rect[1] + rect[3] * 0.52,
                "each dot one vessel",
                color="#9a9a9a",
                fontsize=15,
            )
    return to_img(f), {"phase": "netest"}


# --- compare ----------------------------------------------------------------
def series(d, name, f0, skip_periods, span):
    t = d[f"t_{name}"]
    cum = d[f"cumroot_{name}"]
    t0 = skip_periods / f0
    sel = (t >= t0) & (t <= t0 + span)
    tt = t[sel] - t0
    cc = cum[sel] - np.interp(t0, t, cum)
    # the per-period mean of the cumulative volume (one period centred)
    per = 1 / f0
    dt = np.median(np.diff(tt))
    w = max(1, round(per / dt))
    smooth = np.convolve(cc, np.ones(w) / w, mode="same")
    ok = (tt >= per / 2) & (tt <= tt[-1] - per / 2)
    return tt, 1e3 * cc, tt[ok], 1e3 * smooth[ok]


def compare_frame(i, variant=None):
    v = variant or VARIANT["compare"]
    frac = i / (N["compare"] - 1)
    d = dict(nc())
    if v == "A" and "t_heartbeat_long" not in d:
        v = "B"  # without the 31 s heartbeat run (eX3)
    f = fig()
    if v == "B":  # the root's net flow: simulations as bars, the estimate marked
        ax = f.add_axes([ps.LEFT + 0.04, 0.17, ps.WIDTH - 0.08, 0.6])
        nl = 1e3
        sim = [nl * d["sim_heartbeat"][0], nl * d["sim_vasomotion"][0]]
        est = [nl * d["est_heartbeat"][0], nl * d["est_vasomotion"][0]]
        ps.style_axes(ax, "", "net flow out of the root (nL/s)", (-0.6, 1.6), (0, 0.26))
        g = ease(frac / 0.5)
        for k, (val, c) in enumerate(zip(sim, (BEAT, VASO))):
            ax.bar(k, g * val, color=c, width=0.62)
            if frac > 0.5:
                a = ease((frac - 0.5) / 0.15)
                ax.text(
                    k,
                    val + 0.008,
                    f"{val:.2f}",
                    color=c,
                    fontsize=ps.LABEL + 2,
                    ha="center",
                    alpha=a,
                )
        if frac > 0.68:
            a = ease((frac - 0.68) / 0.15)
            for k, e in enumerate(est):
                ax.plot([k - 0.36, k + 0.36], [e, e], color="white", lw=2.2, alpha=a)
            ps.end_label(ax, 1.36, est[1], "analytical\nestimate", "#ffffff", a)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["heartbeat", "vasomotion"], fontsize=ps.LABEL + 2)
        for t, c in zip(ax.get_xticklabels(), (BEAT, VASO)):
            t.set_color(c)
        label(
            f, ps.LEFT, 0.82, "network simulations, one rhythm at a time", "#9a9a9a", 15
        )
        return to_img(f), {"phase": "compare"}
    ax = f.add_axes([ps.LEFT, 0.17, ps.WIDTH, 0.6])
    span = 29.0
    tb, cb_raw, tbs, cbs = series(d, "heartbeat_long", 10.0, 1, span)
    tv, cv_raw, tvs, cvs = series(d, "vasomotion", 0.1, 1, span)
    ymax = 1.15 * max(cv_raw.max(), cvs.max())
    ymin = min(cv_raw.min(), cb_raw.min(), 0) * 1.15
    ps.style_axes(
        ax,
        "time (s)",
        "net volume pumped out of the root (nL)",
        (0, span),
        (ymin, ymax),
    )
    tcut = ease(frac / 0.75) * span
    for t_raw, c_raw, ts, cs, col in (
        (tv, cv_raw, tvs, cvs, VASO),
        (tb, cb_raw, tbs, cbs, BEAT),
    ):
        m = t_raw <= tcut
        ax.plot(t_raw[m], c_raw[m], color=col, lw=1.0, alpha=0.35)
        m2 = ts <= tcut
        ax.plot(ts[m2], cs[m2], color=col, lw=3.2)
    if frac > 0.78:
        a = ease((frac - 0.78) / 0.12)
        ps.end_label(ax, tvs[-1], cvs[-1], f"vasomotion\n{cvs[-1]:.1f} nL", VASO, a)
        ps.end_label(ax, tbs[-1], cbs[-1], f"heartbeat\n{cbs[-1]:.1f} nL", BEAT, a)
    label(
        f,
        ps.LEFT,
        0.82,
        "faint: back and forth; bold: averaged over each cycle",
        "#9a9a9a",
        15,
    )
    return to_img(f), {"phase": "compare"}


MAKE = {
    "motions": motions_frame,
    "single": single_frame,
    "netest": netest_frame,
    "compare": compare_frame,
}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(out, workers=2, only=None):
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

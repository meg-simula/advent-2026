"""Frames for the mechanism cards (Gjerde et al., J Math Biol 2024): the
paper's Table 3 experiment (table3_run.py -> results/table3/*.npz; the
artery-capillary-vein network rebuilt from the paper's description) and the
Fig. 3 open tree (results/flux/flux.npz).

Everything plotted is computed: the networks as lines (arteries, capillaries,
veins; top view, inlet at the top, as the door's tree cards), or coloured by
the computed net mean speed over the last heartbeat (<q> / A), and the net
volume in through the inlet, Q(t), since the end of the first heartbeat,
integrated over the forcing time (graphnics advances it by (T - dt)/(n - 2)
per step; cortex_net.py).

Video phases (card_frame, imported by tree_frames.py): b1, b2, b3, layout B
below as frames.
Stills (panels 1080 x 1080, written to <out dir>):
  A  three capillary widths side by side, each network above its Q(t)
  B  one network per capillary width, coloured by the net mean speed, with
     its Q(t) (three panels, card by card)
  C  Q(t) for the open tree and the three widths on one axis

Usage: python table3_frames.py <out dir>
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from plotstyle import (
    LABEL,
    LABEL_COL,
    LEADER_PT,
    LEFT,
    TICK,
    TICK_COL,
    WIDTH,
    end_label,
    style_axes,
)

HERE = Path(__file__).resolve().parent
SCALINGS = (1.0, 0.1, 0.01)
ART, VEN, CAP = "#d0605a", "#5b86e0", "#6fd3c0"
TREE = "#e8e8e8"
WIDTH_COL = {1.0: "#fde725", 0.1: "#35b779", 0.01: "#8fd3e8"}
# net mean flow in blues (navy -> ice); speeds in viridis
NET_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "net_ice", ["#1c2a4a", "#1f4c8a", "#2f74c0", "#5aa3e0", "#9fd0f2", "#e6f5ff"]
)
NET_LINE = "#9fd0f2"  # the per-heartbeat net volume line and its label
BEATS = 15
plt.rcParams.update({"font.family": "DejaVu Sans"})


def forcing_times(n, T):
    dt = T / n
    s = (T - dt) / (n - 2)
    return np.r_[0.0, dt, 2 * dt + s * np.arange(n - 2)], dt / s


def Q_of(qrow, n_cycles, freq=1.0):
    """Net volume in (uL) since the end of the first heartbeat, on a fine
    grid of forcing time 0 .. BEATS heartbeats."""
    tf, w = forcing_times(len(qrow), n_cycles / freq)
    g = np.r_[0.0, np.cumsum(0.5 * (qrow[1:] + qrow[:-1]) * np.diff(tf))] * w
    t = np.linspace(1.0, 1.0 + BEATS, 1500)
    return t - 1.0, np.interp(t, tf, g) - np.interp(1.0, tf, g)


def per_beat(qrow, n_cycles):
    """Net and in-going volume over the last exact forcing period (uL)."""
    tf, w = forcing_times(len(qrow), n_cycles)

    def cum(r):
        return np.r_[0.0, np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(tf))] * w

    t1, t0 = tf[-1], tf[-1] - 1.0
    net = np.interp(t1, tf, cum(qrow)) - np.interp(t0, tf, cum(qrow))
    c = cum(np.clip(qrow, 0, None))
    return net, np.interp(t1, tf, c) - np.interp(t0, tf, c)


def load(s):
    return np.load(HERE / f"results/table3/table3_N5_g0.8_s{s:g}.npz")


def tree_q():
    d = np.load(HERE / "results/flux/flux.npz")
    mid = d["mesh_x"][d["mesh_cells"]].mean(axis=1)
    c = int(np.argmin(np.linalg.norm(mid - d["pos"][0], axis=1)))
    return d["q"][:, c].astype(float), 50


def segments(d):
    P = d["pos"][:, :2] * np.array([-1.0, -1.0])  # top view: inlet at the top
    E, et = d["edges"], d["etype"]
    return P, E, et


def draw_network(ax, d, colours=None, cmap=None, clim=None, values=None, lw=3.2):
    P, E, et = segments(d)
    segs = P[E]
    if values is None:
        col = [{3: ART, 2: VEN, 0: CAP}[t] for t in et]
        cw = {1.0: 3.2 * lw, 0.1: 1.3 * lw, 0.01: 0.45 * lw}[float(d["scaling"])]
        widths = [cw if t == 0 else lw for t in et]
        ax.add_collection(
            LineCollection(segs, colors=col, linewidths=widths, capstyle="round")
        )
    else:
        lc = LineCollection(segs, cmap=cmap, linewidths=lw, capstyle="round")
        lc.set_array(values)
        lc.set_clim(*clim)
        ax.add_collection(lc)
    ax.scatter(*P[0], s=90, color="white", zorder=3)
    ax.set_xlim(P[:, 0].min() - 2, P[:, 0].max() + 2)
    ax.set_ylim(P[:, 1].min() - 2, P[:, 1].max() + 2)
    ax.set_aspect("equal")
    ax.axis("off")


def net_speed(d):
    """<q> / A over the last forcing period, per graph edge (um/s)."""
    q = d["q"].astype(float)
    steps = int(d["steps"])
    tf, _w = forcing_times(q.shape[0], steps / float(d["freq"]))
    m = tf >= tf[-1] - 1.0
    qa = q[m].mean(axis=0)  # cells; near-uniform sampling over one period
    ce = d["cell_edge"]
    qe = np.bincount(ce, weights=qa, minlength=len(d["edges"])) / np.bincount(
        ce, minlength=len(d["edges"])
    )
    r1 = d["r1"]
    return 1e3 * np.abs(qe) / (np.pi * ((3 * r1) ** 2 - r1**2))


def fmt_net(v):
    return "0.0" if abs(v) < 0.05 else f"{v:+.1f}"


def style(ax, ylim, xlabel=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#888888")
    ax.set_facecolor("black")
    ax.tick_params(colors="#bbbbbb", labelsize=15)
    ax.set_xlim(0, BEATS)
    ax.set_ylim(*ylim)
    ax.axhline(0, color="#555555", lw=1)
    if xlabel:
        ax.set_xlabel("heartbeats", color="#cccccc", fontsize=17)


def label_width(s):
    return {
        1.0: "capillaries as wide as the smallest artery",
        0.1: "capillaries 10× narrower",
        0.01: "capillaries 100× narrower",
    }[s]


def short_width(s):
    return {
        1.0: "as wide as the smallest artery",
        0.1: "10× narrower",
        0.01: "100× narrower",
    }[s]


def beat_mean(t, Q):
    """Q averaged over one heartbeat (t in heartbeats, uniform grid)."""
    k = round(1.0 / (t[1] - t[0]))
    m = np.convolve(Q, np.ones(k) / k, mode="valid")
    return t[k // 2 : k // 2 + len(m)], m


def option_A(out):
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    ylim = (-30, 30)
    for k, s in enumerate(SCALINGS):
        d = load(s)
        x0 = 0.03 + k * 0.325
        ax = fig.add_axes([x0, 0.47, 0.30, 0.5], facecolor="black")
        draw_network(ax, d, lw=2.4)
        fig.text(
            x0 + 0.15, 0.44, short_width(s), color="#dddddd", fontsize=16, ha="center"
        )
        ax2 = fig.add_axes([x0 + 0.045, 0.1, 0.25, 0.28], facecolor="black")
        t, Q = Q_of(d["q_in"].astype(float), int(d["steps"]))
        ax2.plot(t, Q, color=TREE, lw=1.6)
        net, _vin = per_beat(d["q_in"].astype(float), int(d["steps"]))
        ax2.plot([0, BEATS], [0, BEATS * net], color=WIDTH_COL[s], lw=2.6, ls="--")
        style(ax2, ylim)
        if k == 0:
            ax2.set_ylabel("net volume in (µL)", color="#cccccc", fontsize=17)
        else:
            ax2.set_yticklabels([])
        ax2.text(
            0.3,
            ylim[1] * 0.95,
            f"{fmt_net(net)} µL per heartbeat",
            color=WIDTH_COL[s],
            fontsize=15,
        )
    # the legend of the line colours
    for j, (txt, c) in enumerate(
        (("arteries", ART), ("capillaries", CAP), ("veins", VEN))
    ):
        fig.text(0.05 + 0.16 * j, 0.975, txt, color=c, fontsize=16, va="top")
    fig.savefig(out / "A.png", facecolor="black")
    plt.close(fig)


def option_B(out):
    for s in SCALINGS:
        d = load(s)
        fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
        ax = fig.add_axes([0.08, 0.40, 0.84, 0.56], facecolor="black")
        draw_network(ax, d, cmap=NET_CMAP, clim=(0, 40), values=net_speed(d), lw=5)
        cax = fig.add_axes([0.62, 0.9, 0.32, 0.022])
        cb = fig.colorbar(
            plt.cm.ScalarMappable(norm=plt.Normalize(0, 40), cmap=NET_CMAP),
            cax=cax,
            orientation="horizontal",
            ticks=[0, 20, 40],
        )
        cb.outline.set_edgecolor("#888888")
        cax.tick_params(colors="#cccccc", labelsize=15)
        cax.set_title("net mean speed (µm/s)", color="#dddddd", fontsize=16, loc="left")
        fig.text(0.14, 0.375, label_width(s), color="#dddddd", fontsize=20, va="center")
        ax2 = fig.add_axes([0.14, 0.09, 0.8, 0.25], facecolor="black")
        t, Q = Q_of(d["q_in"].astype(float), int(d["steps"]))
        ax2.plot(t, Q, color=TREE, lw=2.2)
        net, _vin = per_beat(d["q_in"].astype(float), int(d["steps"]))
        ax2.plot([0, BEATS], [0, BEATS * net], color=WIDTH_COL[s], lw=3, ls="--")
        style(ax2, (-30, 30))
        ax2.set_ylabel("net volume in (µL)", color="#cccccc", fontsize=17)
        ax2.text(
            0.3, 25, f"{fmt_net(net)} µL per heartbeat", color=WIDTH_COL[s], fontsize=17
        )
        fig.savefig(out / f"B_{s:g}.png", facecolor="black")
        plt.close(fig)


def option_C(out):
    """Q(t) for the open tree and the three widths on one axis: the raw
    back-and-forth faint, the heartbeat means bold."""
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    ax = fig.add_axes([0.12, 0.12, 0.62, 0.78], facecolor="black")
    cases = [("open tree (Fig. 3)", TREE, *tree_q())]
    for s in SCALINGS:
        d = load(s)
        name = {1.0: "wide capillaries", 0.1: "10× narrower", 0.01: "100× narrower"}[s]
        cases.append((name, WIDTH_COL[s], d["q_in"].astype(float), int(d["steps"])))
    ends = []
    for name, col, q, n in cases:
        t, Q = Q_of(q, n)
        ax.plot(t, Q, color=col, lw=1.0, alpha=0.35)
        tm, Qm = beat_mean(t, Q)
        ax.plot(tm, Qm, color=col, lw=3.4)
        ends.append([Qm[-1], name, col])
    ends.sort(key=lambda e: e[0])  # labels at the right, at least 2.6 uL apart
    y = [e[0] for e in ends]
    for k in range(1, len(y)):
        y[k] = max(y[k], y[k - 1] + 2.6)
    for (_v, name, col), yy in zip(ends, y):
        ax.text(BEATS + 0.3, yy, name, color=col, fontsize=16, va="center")
    style(ax, (-30, 30))
    ax.set_ylabel("net volume in through the inlet (µL)", color="#cccccc", fontsize=18)
    fig.text(
        0.12,
        0.93,
        "faint: back and forth; bold: averaged over each heartbeat",
        color="#bbbbbb",
        fontsize=15,
    )
    fig.savefig(out / "C.png", facecolor="black")
    plt.close(fig)


# --- the door's mechanism cards: layout B as video phases -----------------
CAPTION = "Network rebuilt from the paper's description"
N = {"b1": 90, "b2": 72, "b3": 84}  # 30 fps: 3.0, 2.4, 2.8 s cards
DRAW = {"b1": 70, "b2": 50}  # frames over which Q(t) is drawn
U_CLIM = (0.0, 2.5)  # mm/s, as the door's flow card
# framing: the network right under the caption band, the curve right
# under the network (figure fractions: left, bottom, width, height)
NET_BOX = [0.03, 0.43, 0.94, 0.55]
PLOT_BOX = [LEFT, 0.085, WIDTH, 0.30]  # plotstyle: one left edge, a label margin


def peak_speed(d):
    """Peak |q| / A over the last forcing period, per graph edge (mm/s)."""
    q = d["q"].astype(float)
    tf, _w = forcing_times(q.shape[0], int(d["steps"]) / float(d["freq"]))
    m = tf >= tf[-1] - 1.0
    ce, r1 = d["cell_edge"], d["r1"]
    cnt = np.bincount(ce, minlength=len(r1))
    qe = np.stack(
        [np.bincount(ce, weights=row, minlength=len(r1)) / cnt for row in q[m]]
    )
    return (np.abs(qe) / (np.pi * ((3 * r1) ** 2 - r1**2))).max(axis=0)


def colourbar(fig, cmap, clim, ticks, label, extend="neither", alpha=1.0):
    cax = fig.add_axes([0.04, 0.845, 0.30, 0.02])  # header block, top left
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=plt.Normalize(*clim), cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=ticks,
        extend=extend,
    )
    cb.outline.set_edgecolor("#888888")
    cax.tick_params(colors=TICK_COL, labelsize=TICK)
    cax.set_title(label, color=LABEL_COL, fontsize=TICK, loc="left")
    if alpha < 1:
        for a in (cax,):
            a.patch.set_alpha(alpha)
    return cax


def sides(ax, d):
    """ "arterial" and "venous" on the two root vessels (the venous copy is
    shifted 1 mm, to the left in this view), with ~3 px straight leaders."""
    P = d["pos"][:, :2] * np.array([-1.0, -1.0])
    n = int(d["n_art"])
    y = -7.0  # 7 mm down the 10 mm root vessels
    kw = {
        "textcoords": "offset points",
        "va": "center",
        "color": "#e6e6e6",
        "fontsize": TICK,
        "arrowprops": {
            "arrowstyle": "-",
            "lw": LEADER_PT,
            "color": "#e6e6e6",
            "shrinkA": 0,
            "shrinkB": 4,
        },
    }
    ax.annotate("arterial", xy=(P[0, 0], y), xytext=(34, 0), ha="left", **kw)
    ax.annotate("venous", xy=(P[n, 0], y), xytext=(-34, 0), ha="right", **kw)


def card_frame(phase, i):
    """One frame of the mechanism cards: b1 (wide capillaries) and b2 (10x
    narrower) the network coloured by the net mean speed per heartbeat, the
    net volume Q(t) drawn as the card plays; b3 (100x narrower) the same
    network going from its net speed to its peak speed over a heartbeat."""
    s = {"b1": 1.0, "b2": 0.1, "b3": 0.01}[phase]
    d = load(s)
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    ax = fig.add_axes(NET_BOX, facecolor="black")
    a = 0.0
    if phase == "b3":
        a = float(np.clip(i / 20, 0, 1))
        a = 0.5 - 0.5 * np.cos(np.pi * a)
        if a < 1:
            draw_network(ax, d, cmap=NET_CMAP, clim=(0, 40), values=net_speed(d), lw=5)
        if a > 0:
            ax2 = fig.add_axes(NET_BOX, facecolor="none")
            draw_network(
                ax2, d, cmap="viridis", clim=U_CLIM, values=peak_speed(d), lw=5
            )
            for c in ax2.collections:
                c.set_alpha(a)
        if a < 0.5:
            colourbar(fig, NET_CMAP, (0, 40), [0, 20, 40], "net mean speed (µm/s)")
        else:
            colourbar(
                fig,
                "viridis",
                U_CLIM,
                [0, 1.25, 2.5],
                "peak speed in a heartbeat (mm/s)",
                extend="max",
            )
    else:
        draw_network(ax, d, cmap=NET_CMAP, clim=(0, 40), values=net_speed(d), lw=5)
        colourbar(fig, NET_CMAP, (0, 40), [0, 20, 40], "net mean speed (µm/s)")
    # the network's header block, top left: caption, condition, colour bar
    fig.text(0.04, 0.978, CAPTION, color="#9a9a9a", fontsize=TICK, va="top")
    fig.text(0.04, 0.932, label_width(s), color="#e6e6e6", fontsize=LABEL, va="center")
    sides(ax2 if phase == "b3" and a > 0 else ax, d)  # the axes with the network
    ax3 = fig.add_axes(PLOT_BOX, facecolor="black")
    t, Q = Q_of(d["q_in"].astype(float), int(d["steps"]))
    grow = 1.0 if phase == "b3" else min(1.0, i / DRAW[phase])
    n = max(int(grow * (len(t) - 1)), 1)
    ax3.plot(t[: n + 1], Q[: n + 1], color=TREE, lw=2.2)
    net, _vin = per_beat(d["q_in"].astype(float), int(d["steps"]))
    if grow >= 1.0:
        ax3.plot([0, BEATS], [0, BEATS * net], color=NET_LINE, lw=3, ls="--")
        end_label(
            ax3, BEATS, BEATS * net, f"{fmt_net(net)} µL\nper heartbeat", NET_LINE
        )
    style_axes(ax3, "heartbeats", "net volume in (µL)", (0, BEATS), (-30, 30))
    fig.canvas.draw()
    from PIL import Image

    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return img, {"phase": phase}


def b1_frame(i):
    return card_frame("b1", i)


def b2_frame(i):
    return card_frame("b2", i)


def b3_frame(i):
    return card_frame("b3", i)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    option_A(out)
    option_B(out)
    option_C(out)
    print("wrote", sorted(p.name for p in out.glob("*.png")))

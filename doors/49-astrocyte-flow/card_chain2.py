"""The chain card: one square, field after field.

A side view of a vertical slice of cortex between a venule (left) and an
arteriole (right), 300 um across (the model's line; nothing varies along the
vessels). The square shows one computed field at a time and cross-fades to
the next, in the order of the coupling:

  K   extracellular K+ (mM)
  V   astrocyte membrane potential, phi_i - phi_e (mV)
  O   osmolarity difference across the astrocyte membrane, O_i - O_e, change
      from rest (mM); O_i = Na_i + K_i + Cl_i + a_i / alpha_i,
      O_e = Na_e + K_e + Cl_e + a_e / alpha_e (alpha_e = 0.6 - alpha_i)
  P   (version "pull") the net pull of water into the astrocytes,
      RT (O_i - O_e) - (p_i - p_e) (kPa): the membrane water flux is
      w_m = eta_m [(p_i - p_e) + RT (O_e - O_i)], positive out
  S   astrocyte volume change, alpha_i / 0.4 - 1 (%)
  F   water flow along the astrocyte network, |ui_tot| (um/min), with arrows
      for it (lilac) and for the return flow in the extracellular space (ue_tot, white)

Each field has its own tight colour range: its range over the time it is
shown; a signed field (osmolarity difference, net pull) on one linear scale
symmetric about zero, dark at zero, so its small negative part stays dim. Version "profile" also draws the field along x as a white line across
the square (its own small axis on the right). A small trace upper right
shows the field at the centre (150 um; the flow where it is fastest,
116 um), model time 0-40 s, with a dot at the current time.

Timing follows the physics: model time 9.8-12 s in slow motion (4.0 s of
video), then 12-40 s fast (2.2 s), a hold at 40 s (steady state); the fades
are timed so each field appears once it has started to respond (times after
the 10 s onset to 10 % of the change: potential 0.02 s, K+ 0.03 s,
osmolarity difference 0.07 s, flow 0.27 s, volume 0.67 s).

Data: results/M2_fine_10ms.npz (0-25 s every 10 ms) and results/M2.npz
(whole seconds, used after 25 s); identical at whole seconds.

Usage: python card_chain2.py <results dir> <out dir> [stills] [plain|profile|pull ...]
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrow, Polygon, Rectangle
from PIL import Image, ImageDraw, ImageFont

plt.rcParams.update({"font.family": "DejaVu Sans"})
P, SS, FPS = 1080, 2, 30
FG, MUTED = "#ecefe9", "#9aa69f"
ART_COL, VEN_COL = "#b0525a", "#6f8fb0"  # card1_vessels.py
ICS_ARROW, ECS_ARROW = "#c9a7ff", "#ffffff"  # view A
ICS_DARK = "#111111"  # on map B (light at both ends), the astrocyte arrows dark
AI, AE = 73.46753995812178, 4.686433350782383  # mol/m3 of tissue
RT = 8.314 * 310.15
ZONE, INPUT, L_UM = (135.0, 165.0), (10.0, 210.0), 300.0
X0, X1, Y0, Y1, VW = 270.0, 810.0, 300.0, 840.0, 30.0
PX = (X1 - X0) / L_UM
VBAR_Y = (Y0 + 40.0, Y1 - 40.0)  # the vertical colour bar, top and bottom
cm = LinearSegmentedColormap.from_list
DIVERGING = cm(  # viridis-style diverging map ("B", the door on 10 Dec), dark at zero
    "viridis_div",
    [
        (0.0, "#f0e4ff"),
        (0.15, "#c3a2f0"),
        (0.30, "#9573d1"),
        (0.42, "#4c3478"),
        (0.5, "#151515"),
        (0.58, "#1b4f4f"),
        (0.70, "#21918c"),
        (0.85, "#5ec962"),
        (1.0, "#fde725"),
    ],
)
FIELDS = {  # name, colour-bar label, colour map, signed?, probe (um), trace colour
    "K": (
        "extracellular K⁺",
        "mM",
        cm("lime", ["#1a2606", "#3f6a10", "#7fb81f", "#c6ec5a", "#f4ffd0"]),
        False,
        150.0,
        "#c6ec5a",
    ),
    "V": (
        "astrocyte membrane potential",
        "mV",
        cm("vm", ["#3a3f73", "#5b3f8f", "#a23b8f", "#e0607e", "#f6a05a", "#fde08b"]),
        False,
        150.0,
        "#f6a05a",
    ),
    "O": (
        "osmolarity difference, astrocyte − outside (change from rest)",
        "mM",
        DIVERGING,
        True,
        150.0,
        "#5ec962",
    ),
    "P": (
        "net pull of water into the astrocytes",
        "kPa",
        DIVERGING,
        True,
        150.0,
        "#5ec962",
    ),
    "S": (
        "astrocyte volume",
        "change (%)",
        cm("teal", ["#0d1716", "#1d3434", "#2f8f88", "#4fd8c4", "#8ffff0"]),
        False,
        150.0,
        "#4fd8c4",
    ),
    "F": (
        "water flow along the astrocyte network",
        "µm/min",
        plt.get_cmap("viridis"),
        False,
        116.25,
        "#b5de2b",
    ),
}
# chain3's own fields: diverging maps wherever zero (rest, or no flow) is
# involved
FIELDS["KI"] = (
    "astrocyte K⁺",
    "mM",
    cm(
        "astro_k", ["#1d3434", "#2f8f88", "#4fd8c4", "#8ffff0"]
    ),  # the calendar's astrocyte K+
    False,
    150.0,
    "#4fd8c4",
)
FIELDS["SD"] = (
    "astrocyte volume",
    "change from rest (%)",
    DIVERGING,
    True,
    150.0,
    "#4fd8c4",
)
MAKO_DIV = cm(  # a mako-based diverging map: map B's lilac side, dark at zero, mako's blue, teal and mint
    "mako_div",
    [
        (0.0, "#f0e4ff"),
        (0.15, "#c3a2f0"),
        (0.30, "#9573d1"),
        (0.42, "#4c3478"),
        (0.5, "#151515"),
        (0.6, "#2c3e6b"),
        (0.72, "#357ba3"),
        (0.86, "#49c1ad"),
        (1.0, "#def5e5"),
    ],
)
FLOW_CMAP = DIVERGING if os.environ.get("FLOW_CMAP") == "viridis" else MAKO_DIV  # mako
FIELDS[
    "U"
] = (  # superficial flow (volume per tissue area); the numbers card gives speeds within each space
    "water flow per tissue area",
    "µm/min, + away from the firing neurons",
    FLOW_CMAP,
    True,
    116.25,
    "#c9a7ff",
)
VERSIONS = {  # field order with the video second each fades in; profile line?
    "plain": ([("K", 0.0), ("V", 0.9), ("O", 1.7), ("S", 2.5), ("F", 3.7)], False),
    "profile": ([("K", 0.0), ("V", 0.9), ("O", 1.7), ("S", 2.5), ("F", 3.7)], True),
    "pull": (
        [("K", 0.0), ("V", 0.8), ("O", 1.5), ("P", 2.2), ("S", 2.9), ("F", 3.7)],
        True,
    ),
}
FADE = 0.3  # s
KNOTS = [(0.0, 9.8), (4.0, 12.0), (6.2, 40.0), (7.0, 40.0)]  # video s -> model s


def model_time(s):
    xs, ys = zip(*KNOTS)
    return float(np.interp(s, xs, ys))


def speed_note(s):
    if s < KNOTS[1][0]:
        return (
            f"slowed {(KNOTS[1][0] - KNOTS[0][0]) / (KNOTS[1][1] - KNOTS[0][1]):.1f}×"
        )
    if s < KNOTS[2][0]:
        return (
            f"sped up {(KNOTS[2][1] - KNOTS[1][1]) / (KNOTS[2][0] - KNOTS[1][0]):.0f}×"
        )
    return "steady state"


class Data:
    def __init__(self, res, fine="M2_fine_10ms.npz", coarse="M2.npz"):
        self.fine = self._derive(np.load(Path(res) / fine))
        self.coarse = self._derive(np.load(Path(res) / coarse))
        self.x = self.fine["x"]
        self.t_fine_end = float(self.fine["t"][-1])

    @staticmethod
    def _derive(z):
        d = {k: z[k] for k in z.files}
        ai = d["alpha_i"]
        oi = d["Na_i"] + d["K_i"] + d["Cl_i"] + AI / ai
        oe = d["Na_e"] + d["K_e"] + d["Cl_e"] + AE / (0.6 - ai)
        dO = oi - oe
        d["K"] = d["K_e"]
        d["V"] = (d["phi_i"] - d["phi_e"]) * 1e3
        d["O"] = dO - dO[0]
        d["P"] = (RT * dO - (d["p_i"] - d["p_e"])) / 1e3
        # water across the astrocyte membrane, um/min, + into the astrocytes:
        # eta_m (8.14e-14 m/(Pa s), the model's membrane water permeability)
        # times the net pull, as the solver's w_m (sign flipped)
        d["W"] = 8.14e-14 * (RT * dO - (d["p_i"] - d["p_e"])) * 6e7
        d["S"] = (ai / 0.4 - 1.0) * 100.0
        d["F"] = np.abs(d["ui_tot"])
        d["KI"] = d["K_i"]
        d["SD"] = d["S"]
        d["U"] = d["ui_tot"] * np.sign(d["x"] - 150.0)  # + away from the firing zone
        return d

    def _src(self, t):
        return self.fine if t <= self.t_fine_end else self.coarse

    def profile(self, key, t):
        d = self._src(t)
        tt = d["t"]
        i = int(np.clip(np.searchsorted(tt, t) - 1, 0, len(tt) - 2))
        w = float(np.clip((t - tt[i]) / (tt[i + 1] - tt[i]), 0, 1))
        return (1 - w) * d[key][i] + w * d[key][i + 1]

    def series(self, key, probe):
        j = int(np.argmin(np.abs(self.x - probe)))
        f, c = self.fine, self.coarse
        k = c["t"] > self.t_fine_end
        return (
            np.concatenate([f["t"], c["t"][k]]),
            np.concatenate([f[key][:, j], c[key][k, j]]),
        )


def windows(order):
    """Video seconds each field is on screen (fading in to fully faded out)."""
    out = {}
    for n, (key, s0) in enumerate(order):
        s1 = order[n + 1][1] + FADE if n + 1 < len(order) else KNOTS[-1][0]
        out[key] = (s0, s1)
    return out


def tight_ranges(data, order):
    """Each field's range over x and the model times it is shown."""
    rng = {}
    for key, (s0, s1) in windows(order).items():
        vals = [data.profile(key, model_time(s)) for s in np.linspace(s0, s1, 40)]
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if FIELDS[key][3]:  # signed: keep zero inside, dark at zero
            lo, hi = min(lo, -0.05 * hi), max(hi, 0.05 * abs(lo))
        elif 0.0 <= lo < 0.05 * hi:  # a speed or a change that starts at zero
            lo = 0.0
        rng[key] = (lo, hi)
    return rng


def colour_range(key, rng):
    """The colour scale: tight for unsigned fields; for signed ones one linear
    scale symmetric about zero (dark at zero), so a small negative part stays
    dim. The profile line keeps the tight range on its own labelled axis."""
    lo, hi = rng[key]
    if FIELDS[key][3]:
        m = max(abs(lo), abs(hi))
        return -m, m
    return lo, hi


def norm_for(key, rng):
    return Normalize(*colour_range(key, rng))


def canvas():
    f = plt.figure(figsize=(P / 100, P / 100), dpi=100 * SS, facecolor="black")
    ax = f.add_axes([0, 0, 1, 1], facecolor="black")
    ax.set_xlim(0, P)
    ax.set_ylim(P, 0)
    ax.set_axis_off()
    return f, ax


def to_img(f):
    f.canvas.draw()
    img = Image.fromarray(np.asarray(f.canvas.buffer_rgba())[..., :3].copy())
    plt.close(f)
    return img.resize((P, P), Image.LANCZOS)


def fmt(v):
    a = abs(v)
    s = f"{v:.0f}" if a >= 10 else f"{v:.1f}" if a >= 1 else f"{v:.2f}"
    return s.replace("-", "−")


def arrow(ax, xc, yc, v, col, alpha, vmax=15.0, amax=30.0, edge="#0b0b0b"):
    ln = amax * PX * v / vmax
    if abs(ln) < 12:
        return
    a = FancyArrow(
        xc - ln / 2,
        yc,
        ln,
        0,
        width=1.8,  # slim
        head_width=9.0,
        head_length=min(10.0, 0.4 * abs(ln)),
        length_includes_head=True,
        color=col,
        lw=0,
        zorder=7,
        alpha=alpha,
    )
    a.set_path_effects([pe.withStroke(linewidth=1.2, foreground=edge, alpha=alpha)])
    ax.add_patch(a)


def streamline(ax, xs, vv, y, vmax, a, step=30.0):
    """One straight streamline of the 1D flow at height y: drawn where the
    water moves (above 6 % of the largest speed), with small chevrons every
    `step` um pointing along the flow."""
    on = np.abs(vv) > 0.06 * vmax
    ink = {
        "color": "#111111",
        "lw": 1.6,
        "zorder": 6,
        "alpha": a,
        "solid_capstyle": "round",
    }
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    for i0, i1 in zip(edges[::2], edges[1::2]):
        ax.plot([X0 + xs[i0] * PX, X0 + xs[i1 - 1] * PX], [y, y], **ink)
    for xc in np.arange(step / 2, L_UM, step):
        v = float(np.interp(xc, xs, vv))
        if abs(v) <= 0.06 * vmax:
            continue
        x, d = X0 + xc * PX, np.sign(v) * 7.0
        ax.plot([x - d, x, x - d], [y - 6.0, y, y + 6.0], **ink)


def lic_texture(speed_px, h, w, seed=7):
    """A line-integral-convolution texture of a horizontal flow: white noise
    averaged along x over a window as long as the local speed (in px), so
    streaks are long where the water moves fast and vanish where it is still."""
    rng = np.random.default_rng(seed)
    noise = rng.random((h, w + 1))
    c = np.cumsum(noise, axis=1)
    c = np.concatenate([np.zeros((h, 1)), c], axis=1)
    half = np.clip(speed_px / 2, 0.5, None)
    xi = np.arange(w)
    lo = np.clip(np.round(xi - half).astype(int), 0, w)
    hi = np.clip(np.round(xi + half).astype(int) + 1, 1, w + 1)
    tex = (c[:, hi] - c[:, lo]) / (hi - lo)
    return (tex - tex.mean()) / (tex.std() + 1e-9)


def stealth(
    ax,
    x,
    y,
    sgn,
    ln,
    col,
    alpha,
    vertical=False,
    head=11.0,
    width=8.0,
    lw=1.4,
    halo=False,
):
    """A thin arrow with a stealth head (concave back), centred at (x, y),
    pointing along +-x (or +-y if vertical) with total length ln (px)."""
    hx = head * sgn
    if vertical:  # sgn > 0 points up (towards smaller y)
        y0, y1 = y + sgn * ln / 2, y - sgn * ln / 2
        ax.plot(
            [x, x],
            [y0, y1 + sgn * 0.6 * head],
            color=col,
            lw=lw,
            alpha=alpha,
            zorder=7,
            solid_capstyle="round",
        )
        pts = [
            (x, y1),
            (x - width / 2, y1 + hx),
            (x, y1 + 0.62 * hx),
            (x + width / 2, y1 + hx),
        ]
    else:
        x0, x1 = x - sgn * ln / 2, x + sgn * ln / 2
        ax.plot(
            [x0, x1 - sgn * 0.6 * head],
            [y, y],
            color=col,
            lw=lw,
            alpha=alpha,
            zorder=7,
            solid_capstyle="round",
        )
        pts = [
            (x1, y),
            (x1 - hx, y - width / 2),
            (x1 - 0.62 * hx, y),
            (x1 - hx, y + width / 2),
        ]
    ax.add_patch(
        Polygon(
            pts,
            closed=True,
            fc=col,
            ec="#0b0b0b" if halo else col,
            lw=0.8 if halo else 0,
            alpha=alpha,
            zorder=7,
        )
    )


def flow_marks(ax, xs, vh, ya, yb, vmax, a, style, rgb):
    """The flow drawn over one half (ya..yb): straight 1D streamlines with
    chevrons ("lines"), a flow texture ("lic"), ribbons whose width follows
    the speed ("ribbons") or tapered brush strokes ("comets")."""
    if "+" in style:  # layered, e.g. "lic+stealth"
        for st in style.split("+"):
            flow_marks(ax, xs, vh, ya, yb, vmax, a, st, rgb)
        return
    sp = np.abs(vh) / vmax
    if style == "lines":
        for fy in (0.22, 0.5, 0.78):
            streamline(ax, xs, vh, ya + fy * (yb - ya), vmax, a)
        return
    if style == "lic":
        h, w = round(yb - ya) * 2, round(X1 - X0) * 2
        spx = np.interp(np.linspace(0, L_UM, w), xs, sp)
        tex = lic_texture(4 + 90 * spx, h, w)
        base = np.repeat(rgb[0][None, :, :], h, axis=0)
        base = np.array(
            [
                [
                    np.interp(
                        np.linspace(0, len(rgb[0]) - 1, w),
                        np.arange(len(rgb[0])),
                        base[0, :, k],
                    )
                ]
                for k in range(3)
            ]
        )[:, 0, :]
        img = base.T[None, :, :] * (
            1.0 + 0.32 * np.clip(spx, 0.15, 1)[None, :, None] * tex[:, :, None]
        )
        ax.imshow(
            np.clip(img, 0, 1),
            extent=(X0, X1, yb, ya),
            aspect="auto",
            interpolation="bilinear",
            zorder=3,
            alpha=a,
        )
        return
    ink = "#0b0b0b"
    if style == "ribbons":
        from matplotlib.collections import LineCollection

        for fy in np.linspace(0.12, 0.88, 7):
            y = ya + fy * (yb - ya)
            px = X0 + xs * PX
            pts = np.stack([px, np.full_like(px, y)], axis=1)
            seg = np.stack([pts[:-1], pts[1:]], axis=1)
            sm = 0.5 * (sp[:-1] + sp[1:])
            cols = [(0.04, 0.04, 0.04, a * min(1.0, 0.15 + 0.9 * q)) for q in sm]
            ax.add_collection(
                LineCollection(
                    seg,
                    linewidths=0.4 + 4.2 * sm,
                    colors=cols,
                    zorder=6,
                    capstyle="round",
                )
            )
            for xc in np.arange(40.0, L_UM, 60.0):
                q = float(np.interp(xc, xs, sp))
                if q < 0.2:
                    continue
                v = float(np.interp(xc, xs, vh))
                x, d = X0 + xc * PX, np.sign(v) * 9.0
                ax.add_patch(
                    Polygon(
                        [(x + d, y), (x - d / 2, y - 5.5), (x - d / 2, y + 5.5)],
                        closed=True,
                        color=ink,
                        alpha=a * min(1.0, 0.3 + q),
                        lw=0,
                        zorder=7,
                    )
                )
        return
    if (
        style == "stealth"
    ):  # thin shafts with concave (stealth) heads, length from the speed
        for r, fy in enumerate(np.linspace(0.14, 0.86, 5)):
            y = ya + fy * (yb - ya)
            for xc in np.arange(20.0 + (r % 2) * 20.0, L_UM, 40.0):
                q = float(np.interp(xc, xs, sp))
                if q < 0.1:
                    continue
                v = float(np.interp(xc, xs, vh))
                stealth(
                    ax,
                    X0 + xc * PX,
                    y,
                    np.sign(v),
                    14 + 36 * q,
                    ink,
                    a * (0.45 + 0.55 * q),
                )
        return
    if style == "comets":
        rows = np.linspace(0.12, 0.88, 6)
        for r, fy in enumerate(rows):
            y = ya + fy * (yb - ya)
            for xc in np.arange(15.0 + (r % 2) * 15.0, L_UM, 30.0):
                q = float(np.interp(xc, xs, sp))
                if q < 0.08:
                    continue
                v = float(np.interp(xc, xs, vh))
                ln, wd = 10 + 34 * q, 2.0 + 3.0 * q
                x, sgn = X0 + xc * PX, np.sign(v)
                head, tail = x + sgn * ln / 2, x - sgn * ln / 2
                t = np.linspace(0, 1, 24)
                xsr = tail + (head - tail) * t
                half = wd * np.sin(np.pi * np.clip(t, 0, 1) ** 0.6) * (0.25 + 0.75 * t)
                poly = list(zip(xsr, y - half)) + list(zip(xsr[::-1], (y + half)[::-1]))
                ax.add_patch(
                    Polygon(
                        poly,
                        closed=True,
                        color=ink,
                        alpha=a * (0.35 + 0.6 * q),
                        lw=0,
                        zorder=7,
                    )
                )
        return


def membrane(ax, xs, w, wref, ym, a, style):
    """The water crossing the astrocyte membrane (the line between the two
    halves): up into the astrocytes around the firing neurons, down out of
    them further away; sizes from the computed flux, w / wref."""
    ink = "#111111"
    if style == "band":  # the membrane as a band, bright where water enters
        n = len(xs)
        f = np.clip(w / wref, -1, 1)
        rgba = np.zeros((1, n, 4))
        rgba[0, :, :3] = np.where(f[:, None] > 0, [1.0, 1.0, 1.0], [0.55, 0.55, 0.6])
        rgba[0, :, 3] = a * np.clip(0.15 + 0.85 * np.abs(f) ** 0.6, 0, 1)
        ax.imshow(
            rgba,
            extent=(X0, X1, ym + 5, ym - 5),
            aspect="auto",
            interpolation="bilinear",
            zorder=6,
        )
        lab = {
            "fontsize": 15,
            "ha": "center",
            "zorder": 8,
            "alpha": a,
            "path_effects": [
                pe.withStroke(linewidth=3, foreground="#0b0b0b", alpha=0.8 * a)
            ],
        }
        ax.text(X0 + 150 * PX, ym - 12, "in", color="white", va="bottom", **lab)
        for xo in (60.0, 240.0):
            ax.text(X0 + xo * PX, ym + 12, "out", color="#cfcfd6", va="top", **lab)
        return
    if style == "stealth":
        for xc in np.arange(10.0, L_UM, 20.0):
            ln = 90.0 * float(np.interp(xc, xs, w)) / wref
            if abs(ln) >= 10.0:  # heads that fit the arrow, a fine dark edge
                hd = min(12.0, 0.5 * abs(ln))
                stealth(
                    ax,
                    X0 + xc * PX,
                    ym,
                    np.sign(ln),
                    abs(ln),
                    "#f4f4f4",
                    a,
                    vertical=True,
                    head=hd,
                    width=0.85 * hd,
                    lw=1.3,
                    halo=True,
                )
        return
    step = 12.0 if style == "hairline" else 20.0
    for xc in np.arange(step / 2, L_UM, step):
        ln = (
            (60.0 if style == "hairline" else 70.0) * float(np.interp(xc, xs, w)) / wref
        )
        if abs(ln) < 6.0:
            continue
        x = X0 + xc * PX
        if style == "chevrons":  # the streamlines' glyphs, vertical
            ax.plot(
                [x, x],
                [ym + ln / 2, ym - ln / 2],
                color=ink,
                lw=1.6,
                zorder=7,
                alpha=a,
                solid_capstyle="round",
            )
            d = -np.sign(ln) * 7.0  # up when water enters
            yh = ym - ln / 2
            ax.plot(
                [x - 6.0, x, x + 6.0],
                [yh - d, yh, yh - d],
                color=ink,
                lw=1.6,
                zorder=7,
                alpha=a,
            )
            continue
        hair = style == "hairline"
        ann = ax.annotate(
            "",
            xy=(x, ym - ln / 2),
            xytext=(x, ym + ln / 2),
            arrowprops={
                "arrowstyle": "->" if hair else "-|>",
                "lw": 1.1 if hair else 1.8,
                "color": "#f2f2f2",
                "mutation_scale": 9 if hair else 13,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=7,
            alpha=a,
        )
        if not hair:
            ann.arrow_patch.set_path_effects(
                [pe.withStroke(linewidth=3.2, foreground="#0b0b0b", alpha=0.85 * a)]
            )


def square(ax, data, key, t, a, rng, profile, bar_axis=False):
    v = data.profile(key, t)
    xs = np.linspace(0, L_UM, 900)
    vv = np.interp(xs, data.x, v)
    if key == "U":  # split: astrocytes above, extracellular space below
        nrm, ym = norm_for(key, rng), 0.5 * (Y0 + Y1)
        lo, hi = colour_range(key, rng)
        halves = (
            ("ui_tot", Y0, ym, "astrocytes"),
            ("ue_tot", ym, Y1, "extracellular space"),
        )
        for name, ya, yb, label in halves:
            vh = np.interp(xs, data.x, data.profile(name, t))
            vr = vh * np.sign(xs - 150.0)  # + away from the firing zone
            rgb = FIELDS[key][2](nrm(vr))[None, :, :3]
            ax.imshow(
                rgb,
                extent=(X0, X1, yb, ya),
                aspect="auto",
                interpolation="bilinear",
                zorder=2,
                alpha=a,
            )
            flow_marks(
                ax,
                xs,
                vh,
                ya,
                yb,
                max(abs(lo), abs(hi)),
                a,
                os.environ.get("STREAM", "lic+stealth"),
                rgb,
            )
            top_half = label == "astrocytes"
            where = os.environ.get("HALF_LABELS", "margin")  # inside | outside | margin
            if where == "margin":  # rotated, left of the venule, beside each half
                pos, kw = (
                    (X0 - VW - 14, 0.5 * (ya + yb)),
                    {"rotation": 90, "ha": "right", "va": "center"},
                )
            elif where == "outside":  # above and below the square, at its left
                pos = (X0 - VW, ya - 8 if top_half else yb + 8)
                kw = {"va": "bottom" if top_half else "top"}
            else:  # inside, against the top and bottom edges
                pos = (X0 + 12, ya + 10 if top_half else yb - 10)
                kw = {"va": "top" if top_half else "bottom"}
            ax.text(
                *pos,
                label,
                color="white",
                fontsize=17,
                zorder=8,
                alpha=a,
                path_effects=[
                    pe.withStroke(linewidth=3, foreground="#0b0b0b", alpha=0.8 * a)
                ],
                **kw,
            )
        ax.plot([X0, X1], [ym, ym], color="#0b0b0b", lw=2.4, zorder=5, alpha=a)
        # the water crossing the membrane between the halves: up into the
        # astrocytes around the firing neurons, down out of them further away
        w = np.interp(xs, data.x, data.profile("W", t))
        wref = float(np.abs(data.profile("W", 40.0)).max())
        membrane(ax, xs, w, wref, ym, a, os.environ.get("MEMBRANE", "stealth"))
    else:
        rgb = FIELDS[key][2](norm_for(key, rng)(vv))[None, :, :3]
        ax.imshow(
            rgb,
            extent=(X0, X1, Y1, Y0),
            aspect="auto",
            interpolation="bilinear",
            zorder=2,
            alpha=a,
        )
    if (
        key == "F"
    ):  # the flow in the astrocytes and the return flow in the extracellular space
        rows = np.arange(25.0, L_UM, 50.0)  # fewer, on a 50 um grid
        cols = np.arange(25.0, L_UM, 50.0)
        ui, ue = data.profile("ui_tot", t), data.profile("ue_tot", t)
        for r, yr in enumerate(rows):
            ics = r % 2 == 0
            cc = cols if ics else cols[:-1] + 25.0
            for c, vc in zip(cc, np.interp(cc, data.x, ui if ics else ue)):
                arrow(
                    ax,
                    X0 + c * PX,
                    Y0 + yr * PX,
                    vc,
                    (ICS_DARK if key == "U" else ICS_ARROW) if ics else ECS_ARROW,
                    a,
                    edge="#f2f2f2" if key == "U" and ics else "#0b0b0b",
                )
    if (
        profile and bar_axis
    ):  # on the colour bar's scale and height: the bar is its axis
        lo, hi = colour_range(key, rng)
        by0, by1 = VBAR_Y
        yv = lambda q: by1 - (q - lo) / (hi - lo) * (by1 - by0)
        if FIELDS[key][3]:
            ax.plot(
                [X0, X1],
                [yv(0.0)] * 2,
                color="#bbbbbb",
                lw=1.2,
                ls=(0, (4, 4)),
                zorder=8,
                alpha=a,
            )
        ln = ax.plot(X0 + xs * PX, yv(vv), color="white", lw=3.0, zorder=9, alpha=a)[0]
        ln.set_path_effects(
            [pe.Stroke(linewidth=6, foreground="#0b0b0b", alpha=0.8 * a), pe.Normal()]
        )
    elif profile:
        lo, hi = rng[key]
        pad = 40.0
        yv = lambda q: Y1 - pad - (q - lo) / (hi - lo) * (Y1 - Y0 - 2 * pad)
        if FIELDS[key][3]:
            ax.plot(
                [X0, X1],
                [yv(0.0)] * 2,
                color="#bbbbbb",
                lw=1.2,
                ls=(0, (4, 4)),
                zorder=8,
                alpha=a,
            )
        ln = ax.plot(X0 + xs * PX, yv(vv), color="white", lw=3.0, zorder=9, alpha=a)[0]
        ln.set_path_effects(
            [pe.Stroke(linewidth=6, foreground="#0b0b0b", alpha=0.8 * a), pe.Normal()]
        )
        xa = X1 + VW + 14  # its small axis, right of the arteriole
        ax.plot([xa, xa], [yv(lo), yv(hi)], color="#888888", lw=1.6, zorder=8, alpha=a)
        ticks = [lo, hi] + ([0.0] if FIELDS[key][3] else [])
        for q in ticks:
            ax.plot(
                [xa, xa + 7], [yv(q)] * 2, color="#888888", lw=1.6, zorder=8, alpha=a
            )
            ax.text(
                xa + 11,
                yv(q),
                fmt(q),
                color="#bbbbbb",
                fontsize=15,
                va="center",
                zorder=8,
                alpha=a,
            )


def trace(ax, data, key, t, a, rng, bx0=680.0):
    """Upper right: the field at its probe, 0-40 s, drawn up to t."""
    bx1, by0, by1 = 1020.0, 60.0, 190.0
    tt, v = data.series(key, FIELDS[key][4])
    k = tt <= t
    lo, hi = float(min(v.min(), rng[key][0])), float(max(v.max(), rng[key][1]))
    tx = lambda q: bx0 + (bx1 - bx0) * q / 40.0
    ty = lambda q: by1 - (q - lo) / (hi - lo) * (by1 - by0)
    ax.plot([bx0, bx1], [by1, by1], color="#666666", lw=1.4, zorder=3, alpha=a)
    for q in (0, 10, 20, 30, 40):
        ax.plot([tx(q)] * 2, [by1, by1 + 6], color="#666666", lw=1.4, zorder=3, alpha=a)
        ax.text(
            tx(q),
            by1 + 10,
            f"{q}",
            color="#9a9a9a",
            fontsize=13,
            ha="center",
            va="top",
            alpha=a,
        )
    ax.text(
        bx1,
        by1 + 30,
        "time (s)",
        color="#9a9a9a",
        fontsize=13,
        ha="right",
        va="top",
        alpha=a,
    )
    col = FIELDS[key][5]
    ax.plot(
        tx(np.append(tt[k], t)),
        ty(np.append(v[k], np.interp(t, tt, v))),
        color=col,
        lw=2.6,
        zorder=4,
        alpha=a,
    )
    ax.scatter([tx(t)], [ty(np.interp(t, tt, v))], s=46, color=col, zorder=5, alpha=a)
    where = (
        "at the centre" if FIELDS[key][4] == 150.0 else "at 116 µm, where it is fastest"
    )
    ax.text(bx0, by0 - 8, where, color="#9a9a9a", fontsize=14, va="bottom", alpha=a)


def name_and_bar(ax, key, a, rng, vertical=False):
    """The field's name under the square and its colour bar: horizontal under
    the name (versions plain / profile / pull) or vertical at the right side
    of the square (chain3)."""
    name, unit, cmap, signed, _, _ = FIELDS[key]
    lo, hi = colour_range(key, rng)
    txt = {"color": "#bbbbbb", "zorder": 8, "alpha": a}
    ny = Y1 + (36 if vertical else 54)
    if (
        vertical and len(name) > 48 and " (" in name
    ):  # a long name breaks before its bracket
        name = name.replace(" (", "\n(", 1)
    ax.text(
        X0 - VW,
        ny,
        name,
        linespacing=1.3,
        color=MUTED if vertical else FG,
        fontsize=20 if vertical else 23,
        va="top",
        zorder=8,
        alpha=a,
    )
    ticks = [lo, hi] + ([0.0] if signed else [])
    if vertical:
        bx0, bx1 = X1 + VW + 26, X1 + VW + 50
        by0, by1 = VBAR_Y
        grad = cmap(np.linspace(0, 1, 256))[::-1, None, :3]
        ax.imshow(grad, extent=(bx0, bx1, by1, by0), aspect="auto", zorder=8, alpha=a)
        for q in ticks:
            yq = by1 - (by1 - by0) * (q - lo) / (hi - lo)
            ax.plot(
                [bx1, bx1 + 7], [yq, yq], color="#bbbbbb", lw=1.6, zorder=8, alpha=a
            )
            ax.text(bx1 + 12, yq, fmt(q), fontsize=17, va="center", **txt)
        ax.text(
            bx1 + 80,
            0.5 * (by0 + by1),
            unit,
            fontsize=17,
            rotation=90,
            ha="center",
            va="center",
            **txt,
        )
    else:
        cx0, cx1, cy = X0 - VW, X0 + 330.0, Y1 + 108
        grad = cmap(np.linspace(0, 1, 256))[None, :, :3]
        ax.imshow(
            grad, extent=(cx0, cx1, cy + 14, cy), aspect="auto", zorder=8, alpha=a
        )
        for q in ticks:
            xq = cx0 + (cx1 - cx0) * (q - lo) / (hi - lo)
            if q == 0.0:
                ax.plot(
                    [xq, xq],
                    [cy + 14, cy + 20],
                    color="#bbbbbb",
                    lw=1.6,
                    zorder=8,
                    alpha=a,
                )
            ax.text(xq, cy + 20, fmt(q), fontsize=15, ha="center", va="top", **txt)
        ax.text(cx1 + 16, cy + 7, unit, fontsize=16, va="center", **txt)
    if key == "F":  # (the flow field U: no notes under the square)
        y = Y1 + (80 if vertical else 158)
        for k, line in enumerate(
            (
                "upper half: astrocytes; lower half: extracellular space; white arrows: across the membrane"
                if key == "U"
                else "lilac: water in the astrocytes",
                "the return flow in the extracellular space is forced by the model's closed ends"
                if key == "U"
                else "white: the return flow in the extracellular space, forced by the model's closed ends",
            )
        ):
            ax.text(
                X0 - VW,
                y + 22 * k,
                line,
                color=MUTED,
                fontsize=14,
                va="top",
                zorder=8,
                alpha=a,
            )


def frame(data, order, rng, profile, s):
    """Versions plain / profile / pull: weights from the fade schedule."""
    weights = {}
    for n, (key, s0) in enumerate(order):
        w_in = 1.0 if n == 0 else float(np.clip((s - s0) / FADE, 0, 1))
        w_out = (
            1.0
            if n + 1 == len(order)
            else 1.0 - float(np.clip((s - order[n + 1][1]) / FADE, 0, 1))
        )
        weights[key] = w_in * w_out
    keys = set(FIELDS) if profile else set()
    return draw(data, model_time(s), weights, rng, keys, speed_note(s))


def draw(
    data,
    t,
    weights,
    rng,
    profile_keys,
    note,
    variant="with osmosis between astrocytes",
    trace_on=True,
    vbar=False,
    labels=None,
    vessel_labels=True,
    top_labels=False,
):
    """One frame at model time t: each field at its weight (cross-fades), the
    profile line on the fields in profile_keys, note under the time stamp.
    top_labels: the explanatory labels at the top, under the time stamp
    (chain3), the trace box moved right to make room."""
    f, ax = canvas()
    # vessels and frame
    for xv, col, lab in ((X0 - VW, VEN_COL, "venule"), (X1, ART_COL, "arteriole")):
        ax.add_patch(Rectangle((xv, Y0), VW, Y1 - Y0, color=col, lw=0, zorder=3))
        if vessel_labels:
            ax.text(
                xv + VW / 2,
                Y1 + 10,
                lab,
                color=MUTED,
                fontsize=15,
                ha="center",
                va="top",
            )
    ax.add_patch(
        Rectangle(
            (X0 - VW, Y0),
            X1 - X0 + 2 * VW,
            Y1 - Y0,
            fill=False,
            ec="#5a5a5a",
            lw=1.6,
            zorder=4,
        )
    )
    for key, a in weights.items():
        if a <= 0:
            continue
        square(ax, data, key, t, a, rng, key in profile_keys, bar_axis=vbar)
        if labels and key in labels:
            explain(ax, labels[key], a, top=top_labels, y0=LABEL_Y[bool(variant)])
        if trace_on:
            trace(ax, data, key, t, a, rng, bx0=760.0 if top_labels else 680.0)
        name_and_bar(ax, key, a, rng, vertical=vbar)

    # the neurons fire, while the input is on
    if INPUT[0] <= t <= INPUT[1]:
        yb = Y0 - 20
        ax.plot(
            [X0 + ZONE[0] * PX, X0 + ZONE[1] * PX], [yb, yb], color=FG, lw=2.4, zorder=6
        )
        for z in ZONE:
            ax.plot([X0 + z * PX] * 2, [yb, yb + 12], color=FG, lw=2.4, zorder=6)
        ax.text(
            X0 + 150 * PX,
            yb - 8,
            "neurons fire",
            color=FG,
            fontsize=21,
            ha="center",
            va="bottom",
        )
    stamp = f"{t:.1f} s" if t < 20.0 else f"{t:.0f} s"
    ax.text(60, 40, stamp, color=FG, fontsize=34, fontweight="bold", va="top")
    if variant:
        ax.text(60, 90, variant, color=MUTED, fontsize=18, va="top")
    ax.text(60, 120 if variant else 88, note, color=MUTED, fontsize=16, va="top")
    return to_img(f)


EXPLAIN = {  # one short label per field (chain3), centred under the square
    "K": "Firing neurons release potassium.",
    "KI": "The astrocytes take it up and spread it along their network.",
    "O": "Around the firing neurons, solutes now pull water into the astrocytes. Further away, water leaves them.",
    "SD": "The astrocytes swell.",
    "U": "Water flows away through the astrocytes and back through the extracellular space.",
}


def wrap(text, width=44):
    lines, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + [cur]


LABEL_Y = {False: 120.0, True: 152.0}  # top labels: without / with a subtitle


def explain(ax, text, a, top=False, y0=120.0):
    if top:  # left-aligned under the time stamp
        for k, line in enumerate(wrap(text, 40)):
            ax.text(
                60,
                y0 + 36 * k,
                line,
                color=FG,
                fontsize=23,
                va="top",
                zorder=8,
                alpha=a,
            )
        return
    for k, line in enumerate(wrap(text)):
        ax.text(
            0.5 * (X0 + X1),
            Y1 + 74 + 44 * k,
            line,
            color=FG,
            fontsize=27,
            ha="center",
            va="top",
            zorder=8,
            alpha=a,
        )


# --- chain3: K+ -> osmolarity difference -> volume -> flow, with holds -----
# each field: model time runs while it develops, then a hold (model time
# paused, the frame still), then a cross-fade to the next; model windows (s)
# and the video seconds each develops over
CHAIN3 = [
    ("K", 9.8, 11.5, 1.6),
    ("KI", 11.5, 12.5, 1.5),
    ("O", 12.5, 13.5, 1.5),
    ("SD", 13.5, 20.0, 1.5),
    ("U", 20.0, 40.0, 1.5),
]
XF3, HOLD3, FINAL3 = (
    0.8,
    1.4,
    1.6,
)  # s: fade in / cross-fade, hold, final hold (shorter)
CH3_OPTS = {  # chain3 panels: no subtitle, no vessel labels, the labels on top
    "variant": "",
    "vbar": True,
    "labels": None,  # the explanations are the card titles (video.yml)
    "vessel_labels": False,
    "top_labels": True,
}
PROFILE3 = {
    "K",
    "KI",
    "O",
    "SD",
}  # profile lines, on the colour bar's scale; none on the flow (it ran over the arrows)


def rate_note(ta, tb, dur):
    r = (tb - ta) / dur
    if 0.9 <= r <= 1.1:
        return "real time"
    if r < 0.9:
        return f"slowed {1 / r:.1f}×"
    return f"sped up {r:.0f}×" if r >= 3 else f"sped up {r:.1f}×"


def chain3_phases():
    """(kind, key from, key to, video seconds, model start, model end)."""
    ph = [("in", None, CHAIN3[0][0], XF3, CHAIN3[0][1], CHAIN3[0][1])]
    for n, (key, ta, tb, dev) in enumerate(CHAIN3):
        last = n + 1 == len(CHAIN3)
        ph.append(("dev", key, key, dev, ta, tb))
        ph.append(("hold", key, key, FINAL3 if last else HOLD3, tb, tb))
        if not last:
            ph.append(("xf", key, CHAIN3[n + 1][0], XF3, tb, tb))
    return ph


def chain3_state(s):
    """Model time, field weights and the note at video second s."""
    s0 = 0.0
    for kind, k0, k1, dur, ta, tb in chain3_phases():
        if s < s0 + dur or kind == "hold" and k0 == CHAIN3[-1][0]:
            p = float(np.clip((s - s0) / dur, 0, 1))
            if kind == "in":
                return ta, {k1: p}, ""
            if kind == "dev":
                return ta + p * (tb - ta), {k0: 1.0}, rate_note(ta, tb, dur)
            if kind == "hold":
                return tb, {k0: 1.0}, ""
            return tb, {k0: 1.0 - p, k1: p}, ""
        s0 += dur
    raise ValueError(s)


def chain3_ranges(data):
    rng = {}
    for key, ta, tb, _ in CHAIN3:
        vals = [data.profile(key, t) for t in np.linspace(ta, tb, 40)]
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if FIELDS[key][3]:
            lo, hi = min(lo, -0.05 * hi), max(hi, 0.05 * abs(lo))
        elif 0.0 <= lo < 0.05 * hi:
            lo = 0.0
        rng[key] = (lo, hi)
    return rng


def render3(data, out):
    """chain3_profile.mp4, its frames (chain3_frames/f0000.png ... with
    frames.json for the composer), the stills at each hold and their sheet."""
    import json

    rng = chain3_ranges(data)
    total = sum(ph[3] for ph in chain3_phases())
    n = round(total * FPS)
    fdir = out / "chain3_frames"
    shutil.rmtree(fdir, ignore_errors=True)
    fdir.mkdir(parents=True)
    for k in range(n):
        t, w, note = chain3_state(k / FPS)
        draw(data, t, w, rng, PROFILE3, note, **CH3_OPTS).save(fdir / f"f{k:04d}.png")
    (fdir / "frames.json").write_text(
        json.dumps({"fps": FPS, "frames": [{"phase": "chain"}] * n})
    )
    mp4 = out / "chain3_profile.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(FPS),
            "-i",
            str(fdir / "f%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(mp4),
        ],
        check=True,
    )
    imgs = []
    for i, (key, _, tb, _) in enumerate(CHAIN3):
        img = draw(data, tb, {key: 1.0}, rng, PROFILE3, "", **CH3_OPTS)
        img.save(out / f"chain3_{i + 1}{key}.png")
        imgs.append((f"{i + 1} {FIELDS[key][0].split(' (')[0]} · {tb:g} s", img))
    sheet(imgs, out / "chain3_sheet.png", cols=4, s=520)
    print(f"[chain3] {n} frames ({total:.1f} s) -> {mp4}, frames in {fdir}", flush=True)
    return rng


def flow_stills(res, out, rng):
    """The signed flow at 200 s on chain3's flow scale (map B) and arrow scale:
    with osmosis between astrocytes (M2) and without (M1)."""
    for model, variant, text in (
        (
            "M2",
            "with osmosis between astrocytes",
            "With osmosis between astrocytes, water flows along the network.",
        ),
        (
            "M1",
            "without osmosis between astrocytes",
            "Without it, the flow is 45 times weaker, too small to draw.",
        ),
    ):
        data = Data(res, fine=f"{model}.npz", coarse=f"{model}.npz")
        peak = float(np.abs(data.profile("ui_tot", 200.0)).max())
        note = (
            ""
            if peak > 2.0
            else f"the flow, at most {peak:.2f} µm/min, is too small to draw"
        )
        img = draw(
            data,
            200.0,
            {"U": 1.0},
            rng,
            set(),
            note,
            variant=variant,
            trace_on=False,
            vbar=True,
            labels=None,  # the label is the card title (video.yml)
            vessel_labels=False,
            top_labels=True,
        )
        img.save(out / f"flow_{model}_200s.png")
    print(f"[chain3] flow stills -> {out}", flush=True)


def render(data, version, out):
    order, profile = VERSIONS[version]
    rng = tight_ranges(data, order)
    tmp = out / f"frames_{version}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    n = round(KNOTS[-1][0] * FPS)
    for k in range(n):
        frame(data, order, rng, profile, k / FPS).save(tmp / f"{k:04d}.png")
    mp4 = out / f"chain2_{version}.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(FPS),
            "-i",
            str(tmp / "%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(mp4),
        ],
        check=True,
    )
    shutil.rmtree(tmp)
    print(f"[chain2] {n} frames -> {mp4}", flush=True)


def stills(data, out):
    imgs = []
    for version in ("plain", "profile", "pull"):
        order, profile = VERSIONS[version]
        rng = tight_ranges(data, order)
        for n, (key, s0) in enumerate(order):
            s = (order[n + 1][1] - 0.02) if n + 1 < len(order) else KNOTS[-1][0] - 0.02
            if version == "plain" and key == "P":
                continue
            img = frame(data, order, rng, profile, s)
            img.save(out / f"{version}_{n + 1}{key}.png")
            imgs.append((f"{version} · {n + 1} {key} · {model_time(s):.2f} s", img))
    sheet(imgs, out / "sheet.png")
    print(f"[chain2] {len(imgs)} stills and sheet -> {out}", flush=True)


def sheet(imgs, path, cols=6, s=400, pad=14, top=34):
    rows = (len(imgs) + cols - 1) // cols
    im = Image.new(
        "RGB", (cols * s + (cols + 1) * pad, rows * (s + top) + pad), "black"
    )
    dr = ImageDraw.Draw(im)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    for k, (name, img) in enumerate(imgs):
        x = pad + (k % cols) * (s + pad)
        y = (k // cols) * (s + top)
        dr.text((x, y + 8), name, font=font, fill="white")
        im.paste(img.resize((s, s), Image.LANCZOS), (x, y + top))
    im.save(path)


def main():
    data = Data(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    what = sys.argv[3:] or ["stills", "plain", "profile", "pull"]
    if "chain3" in what:
        rng = render3(data, out)
        flow_stills(sys.argv[1], out, rng)
    if "stills" in what:
        stills(data, out)
    for v in VERSIONS:
        if v in what:
            render(data, v, out)


if __name__ == "__main__":
    main()

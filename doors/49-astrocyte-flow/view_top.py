"""View A: the model's tissue seen from above, as the top view of the door on 15 Dec.

The model is a homogenised 1D column, 300 um of tissue between two blood
vessels, with the astrocyte network (ICS) and the extracellular space (ECS)
present at every point. Nothing varies across, so seen from above every line
parallel to the vessels is the same: a 300 x 300 um square patch, x from left
to right, the two vessels as plain bands along its left and right edges.

- colour: the computed extracellular K+ in the calendar's lime (3-10 mM)
- arrows: the computed superficial water velocities, in the astrocytes
  (ui_tot, lilac) and between the cells (ue_tot, white), interleaved rows on
  one shared length scale (near-zero flow draws no arrow)
- the firing zone (the model's 30 um input zone, 135-165 um) as a bracket
  above the patch while the input is on (10-210 s)

Drawn at twice the size and downsampled, so lines are smooth.

Usage: python view_top.py <results dir> <out dir>
writes A_M2_000s.png, A_M2_060s.png, A_M2_200s.png, A_M1_200s.png, sheet.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrow, Rectangle
from PIL import Image, ImageDraw, ImageFont

plt.rcParams.update({"font.family": "DejaVu Sans"})
P = 1080  # final panel size (px)
SS = 2  # supersampling
FG = "#ecefe9"
MUTED = "#9aa69f"
K_CMAP = LinearSegmentedColormap.from_list(  # the calendar's extracellular K+
    "lime", ["#1a2606", "#3f6a10", "#7fb81f", "#c6ec5a", "#f4ffd0"]
)
K_LIM = (3.0, 10.0)  # mM
VESSEL = "#7a3b3f"
ICS_ARROW = "#c9a7ff"  # water in the astrocytes (lilac, the astrocytes' purple)
ECS_ARROW = "#ffffff"  # water between the cells
ZONE = (135.0, 165.0)  # um, the model's input zone
INPUT = (10.0, 210.0)  # s, the input is on
L_UM = 300.0
# the patch on the 1080 canvas (y down)
X0, X1 = 250.0, 830.0
Y0 = 235.0
PX = (X1 - X0) / L_UM  # px per um
Y1 = Y0 + L_UM * PX
VW = 34.0  # vessel band width (px), outside the tissue, same height
VEL_LIM = 15.0  # um/min (M2's largest superficial speed is 14.4)
ARROW_MAX = 30.0  # um of patch for VEL_LIM
COLS = np.arange(18.75, L_UM, 37.5)  # arrow centres along x (um)
ROWS = np.arange(18.75, L_UM, 37.5)  # rows across (um), alternating ICS / ECS


def load(res, m):
    d = np.load(Path(res) / f"{m}.npz")
    return {k: d[k] for k in d.files}


def at(d, key, t):
    j = int(np.argmin(np.abs(d["t"] - t)))
    return d[key][j]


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


def ux(x_um):
    return X0 + x_um * PX


def arrow(ax, xc, yc, v, col):
    """A horizontal arrow centred at (xc, yc) px for velocity v (um/min)."""
    ln = ARROW_MAX * PX * v / VEL_LIM
    if abs(ln) < 14:  # near-zero flow: no arrow
        return
    head = min(16.0, 0.45 * abs(ln))
    a = FancyArrow(
        xc - ln / 2,
        yc,
        ln,
        0,
        width=4.0,
        head_width=15.0,
        head_length=head,
        length_includes_head=True,
        color=col,
        lw=0,
        zorder=6,
    )
    a.set_path_effects([pe.withStroke(linewidth=3.5, foreground="#0b0b0b")])
    ax.add_patch(a)


def panel(d, t, title, sub, clean=False):
    """clean: card 1's end frame (the tissue at rest, venule left and
    arteriole right in card1_vessels.py's colours, the scale bar only)."""
    f, ax = canvas()
    x = d["x"]
    K = at(d, "K_e", t)
    xs = np.linspace(0, L_UM, 900)
    rgb = K_CMAP(np.clip((np.interp(xs, x, K) - K_LIM[0]) / np.diff(K_LIM), 0, 1))
    ax.imshow(
        rgb[None, :, :3],
        extent=(X0, X1, Y1, Y0),
        interpolation="bilinear",
        aspect="auto",
        zorder=1,
    )
    for xv, vcol in ((X0 - VW, "#6f8fb0"), (X1, "#b0525a")):  # the vessels, flush
        col = vcol if clean else VESSEL  # clean: venule, arteriole (card1_vessels.py)
        ax.add_patch(Rectangle((xv, Y0), VW, Y1 - Y0, color=col, lw=0, zorder=2))
        if clean:
            continue
        ax.text(
            xv + VW / 2,
            Y1 + 14,
            "vessel",
            color=MUTED,
            fontsize=17,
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
            zorder=3,
        )
    )
    if clean:
        yb = Y1 + 60
        ax.plot([X0, X0 + 50 * PX], [yb, yb], color=FG, lw=2.4, solid_capstyle="butt")
        ax.plot([X0, X0], [yb - 7, yb + 7], color=FG, lw=2.4)
        ax.plot([X0 + 50 * PX] * 2, [yb - 7, yb + 7], color=FG, lw=2.4)
        ax.text(X0 + 50 * PX + 12, yb, "50 µm", color=FG, fontsize=18, va="center")
        return to_img(f)
    # water flow: astrocyte rows and between-cell rows, interleaved
    ui, ue = at(d, "ui_tot", t), at(d, "ue_tot", t)
    for r, yr in enumerate(ROWS):
        ics = r % 2 == 0
        cols = COLS if ics else COLS[:-1] + 18.75
        v = np.interp(cols, x, ui if ics else ue)
        for c, vc in zip(cols, v):
            arrow(ax, ux(c), Y0 + yr * PX, vc, ICS_ARROW if ics else ECS_ARROW)
    # the firing zone, while the input is on
    if INPUT[0] <= t <= INPUT[1]:
        yb = Y0 - 22
        ax.plot([ux(ZONE[0]), ux(ZONE[1])], [yb, yb], color=FG, lw=2.4, zorder=6)
        for z in ZONE:
            ax.plot([ux(z), ux(z)], [yb, yb + 12], color=FG, lw=2.4, zorder=6)
        ax.text(ux(150), yb - 10, "neurons fire", color=FG, fontsize=21, ha="center")
    # scale bar, 50 um
    yb = Y1 + 60
    ax.plot([X0, X0 + 50 * PX], [yb, yb], color=FG, lw=2.4, solid_capstyle="butt")
    ax.plot([X0, X0], [yb - 7, yb + 7], color=FG, lw=2.4)
    ax.plot([X0 + 50 * PX] * 2, [yb - 7, yb + 7], color=FG, lw=2.4)
    ax.text(X0 + 50 * PX + 12, yb, "50 µm", color=FG, fontsize=18, va="center")
    # stamp and title
    ax.text(60, 70, f"{t:.0f} s", color=FG, fontsize=34, fontweight="bold", va="top")
    ax.text(60, 120, title, color=FG, fontsize=22, va="top")
    ax.text(60, 152, sub, color=MUTED, fontsize=17, va="top")
    # legend: arrows and their scale
    ly = Y1 + 128
    for k, (col, lab) in enumerate(
        ((ICS_ARROW, "water in the astrocytes"), (ECS_ARROW, "water between the cells"))
    ):
        y = ly + 40 * k
        a = FancyArrow(
            60,
            y,
            46,
            0,
            width=4.0,
            head_width=15.0,
            head_length=14,
            length_includes_head=True,
            color=col,
            lw=0,
        )
        a.set_path_effects([pe.withStroke(linewidth=3.5, foreground="#0b0b0b")])
        ax.add_patch(a)
        ax.text(122, y, lab, color=FG, fontsize=18, va="center")
    ref = ARROW_MAX * PX * 10.0 / VEL_LIM
    ax.plot([60, 60 + ref], [ly + 92, ly + 92], color=MUTED, lw=2.4)
    ax.text(70 + ref, ly + 92, "10 µm/min", color=MUTED, fontsize=16, va="center")
    # colour bar, extracellular K+
    cx0, cx1, cy = 640.0, 880.0, ly + 8
    bar = K_CMAP(np.linspace(0, 1, 256))[None, :, :3]
    ax.imshow(bar, extent=(cx0, cx1, cy + 16, cy), aspect="auto", zorder=2)
    ax.text(cx0, cy - 8, "extracellular K⁺ (mM)", color=FG, fontsize=17)
    for v, s in ((cx0, "3"), ((cx0 + cx1) / 2, "6.5"), (cx1, "10")):
        ax.text(v, cy + 24, s, color=MUTED, fontsize=15, ha="center", va="top")
    return to_img(f)


def sheet(imgs, labels, out):
    w = P // 2
    s = Image.new("RGB", (2 * w + 10, 2 * w + 10 + 2 * 44), "black")
    dr = ImageDraw.Draw(s)
    fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    for k, (im, lab) in enumerate(zip(imgs, labels)):
        cx, cy = (k % 2) * (w + 10), (k // 2) * (w + 54)
        dr.text((cx + 8, cy + 8), lab, fill="#ecefe9", font=fnt)
        s.paste(im.resize((w, w), Image.LANCZOS), (cx, cy + 44))
    s.save(out)


def main():
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    m2, m1 = load(res, "M2"), load(res, "M1")
    panel(m2, 0, "", "", clean=True).save(out / "A_clean_000s.png")  # card 1's end
    jobs = [
        (m2, 0, "with osmosis in the astrocytes", "at rest", "A_M2_000s.png"),
        (
            m2,
            60,
            "with osmosis in the astrocytes",
            "the model, seen from above",
            "A_M2_060s.png",
        ),
        (
            m2,
            200,
            "with osmosis in the astrocytes",
            "the model, seen from above",
            "A_M2_200s.png",
        ),
        (m1, 200, "without osmosis", None, "A_M1_200s.png"),
    ]
    imgs = []
    for d, t, title, sub, name in jobs:
        if sub is None:  # the flow is below the arrow threshold: say how small
            vmax = float(np.abs(at(d, "ui_tot", t)).max())
            sub = f"same scales; the flow, at most {vmax:.2f} µm/min, is too small to draw"
        im = panel(d, t, title, sub)
        im.save(out / name)
        imgs.append(im)
        print(f"[view_top] {out / name}", flush=True)
    sheet(
        imgs,
        [
            "A · with osmosis, 0 s",
            "A · with osmosis, 60 s",
            "A · with osmosis, 200 s",
            "A · without osmosis, 200 s",
        ],
        out / "sheet.png",
    )
    print(f"[view_top] {out / 'sheet.png'}", flush=True)


if __name__ == "__main__":
    main()

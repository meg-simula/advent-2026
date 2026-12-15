"""Frames and stills for the door (Ellingsrud et al., eNeuro 2022, Model A),
from the extracted fields (extract.py or extract_xdmf.py -> fields.npz: every
saved second on the 10 mm line).

The model is one-dimensional: it varies along x only. A block of tissue
drawn uniform across (the same colour through its depth and width at every
x) shows exactly that: the 3D look is for viewing, every cross-section is the
same. The block is drawn in an oblique (cabinet) projection: x across the
screen, the pial surface on top, the block's width receding up and right.

Views (P x P = 1080 x 1080 frames, black):
  slab_K     the block coloured by the computed extracellular K+ (lime)
  slab_E     the block coloured by the computed extracellular volume fraction
  slab_lanes the block's top split into three lanes (neurons, glia, the space
             between cells) as wide as the computed volume fractions; a
             schematic of the fractions, the front face shows the ECS lane
  cube       the tissue at one point as a cube cut into three vertical slices
             (neurons | glia | space between cells), each as wide as its
             computed volume fraction; the ECS slice coloured by its K+
  speed      the wave front (the Plotter's: where the neuronal potential is
             highest, once above -20 mV) against time, with its fit

Further views (below): the cortex seen from above (top_view, top_rel), traces
at one point (traces), the run next to experiments (vs_experiments,
vs_experiments4) and what experiments rarely record (hidden_traces). frames4
writes the video's frames; stills, stills2-4 write contact sheets, and frames,
frames2 and frames3 other frame sets.

Usage:
  python csd3d_frames.py <fields.npz> stills|stills2|stills3|stills4 <out.png>
  python csd3d_frames.py <fields.npz> frames|frames2|frames3|frames4 <out_dir>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Polygon
from matplotlib.transforms import Affine2D
from PIL import Image

plt.rcParams.update({"font.family": "DejaVu Sans"})
P = 1080
FPS = 30
LIME = LinearSegmentedColormap.from_list(
    "lime", ["#1a2606", "#3f6a10", "#7fb81f", "#c6ec5a", "#f4ffd0"]
)  # the calendar's extracellular K+ (door 1)
K_LIM = (0.0, 80.0)  # mM
SAND = LinearSegmentedColormap.from_list(  # a calm slate (amber is Na+)
    "slate", ["#1c2127", "#38434e", "#5f6e7c", "#8fa0ae", "#cdd7df"]
)  # extracellular volume fraction: darker where the space has shrunk
E_LIM = (0.11, 0.20)
NEURON = "#6a4f9e"  # the calendar's membrane-potential purple at rest
GLIA = "#3fa88c"  # the astrocyte teal of the door on 6 Dec
GREY = "#9a9a9a"
ALPHA0 = {"N": 0.5, "G": 0.3, "E": 0.2}  # problems.py initial volume fractions

# the block: 10 mm along x (82 px/mm), drawn 1.5 mm deep and 3 mm wide
FX0, FX1 = 110.0, 930.0
PXMM = (FX1 - FX0) / 10.0
FY0 = 470.0
DEPTH = 1.5 * PXMM
REC = np.array([np.cos(np.radians(35)), -np.sin(np.radians(35))]) * 0.5 * PXMM
WIDTH_MM = 3.0
DX, DY = REC * WIDTH_MM


def load(path):
    d = dict(np.load(path))
    d["alpha_E"] = 1.0 - d["alpha_N"] - d["alpha_G"]
    return d


def canvas():
    f = plt.figure(figsize=(P / 100, P / 100), dpi=100, facecolor="black")
    ax = f.add_axes([0, 0, 1, 1], facecolor="black")
    ax.set_xlim(0, P)
    ax.set_ylim(P, 0)
    ax.set_axis_off()
    return f, ax


def to_img(f):
    f.canvas.draw()
    img = Image.fromarray(np.asarray(f.canvas.buffer_rgba())[..., :3].copy())
    plt.close(f)
    return img


def shade(rgb, s):
    return np.clip(np.asarray(rgb) * s, 0, 1)


def along(d, i, key, n=820):
    """The field at second i on n points across the block (cell or vertex)."""
    xs = np.linspace(0, 10, n)
    if key.startswith("alpha"):
        return xs, np.interp(xs, d["x_cell"], d[key][i])
    return xs, np.interp(xs, d["x_vertex"], d[key][i])


def face(ax, rgb, x0, y0, ux, uy, vx, vy, z=1):
    """An image strip (1 x n RGB, varying along u) on the parallelogram
    (x0, y0) + s (ux, uy) + t (vx, vy), s, t in [0, 1]."""
    img = rgb[None, :, :]
    tr = Affine2D.from_values(ux, uy, vx, vy, x0, y0) + ax.transData
    ax.imshow(
        img,
        extent=(0, 1, 0, 1),
        origin="lower",
        transform=tr,
        interpolation="bilinear",
        zorder=z,
    )


def outline(ax, pts, lw=1.2, c="#5a5a5a", z=5):
    pts = np.asarray(pts + [pts[0]])
    ax.plot(pts[:, 0], pts[:, 1], color=c, lw=lw, zorder=z, solid_joinstyle="round")


def block(ax, rgb_x, y0=FY0, depth=DEPTH):
    """The block, its colour uniform across at every x: the front face, the
    top face (lighter) and the right end (darker)."""
    L = FX1 - FX0
    face(ax, shade(rgb_x, 0.86), FX0, y0 + depth, L, 0, 0, -depth)  # front
    face(ax, shade(rgb_x, 1.0), FX0, y0, L, 0, DX, DY)  # top
    end = Polygon(
        [
            (FX1, y0),
            (FX1 + DX, y0 + DY),
            (FX1 + DX, y0 + DY + depth),
            (FX1, y0 + depth),
        ],
        closed=True,
        color=shade(rgb_x[-1], 0.6),
        lw=0,
        zorder=1,
    )
    ax.add_patch(end)
    outline(ax, [(FX0, y0), (FX1, y0), (FX1, y0 + depth), (FX0, y0 + depth)])
    outline(ax, [(FX0, y0), (FX0 + DX, y0 + DY), (FX1 + DX, y0 + DY), (FX1, y0)])
    outline(ax, [(FX1 + DX, y0 + DY), (FX1 + DX, y0 + DY + depth), (FX1, y0 + depth)])


def ruler(ax, y):
    """10 mm along the block, under its front face."""
    ax.plot([FX0, FX1], [y, y], color=GREY, lw=2.0, solid_capstyle="butt")
    for mm in (0, 5, 10):
        x = FX0 + mm * PXMM
        ax.plot([x, x], [y - 8, y + 8], color=GREY, lw=2.0)
        ax.text(
            x, y + 30, f"{mm} mm", color=GREY, fontsize=19, ha="center", va="center"
        )


def front_x(d, i):
    """The Plotter's wave front at second i (mm), or None."""
    phi = d["phi_N"][i] * 1e3
    j = int(phi.argmax())
    return float(d["x_vertex"][j]) if phi[j] > -20 else None


def front_marker(ax, x, y0=FY0):
    if x is None:
        return
    px = FX0 + x * PXMM + 0.5 * DX
    py = y0 + 0.5 * DY - 18
    ax.annotate(
        "",
        xy=(px, py),
        xytext=(px, py - 70),
        arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 2.4},
        zorder=6,
    )
    ax.text(
        px, py - 88, "wave front", color="white", fontsize=21, ha="center", va="bottom"
    )


def slab(d, i, kind="K", marker=True, note=True):
    f, ax = canvas()
    if kind == "rest":  # the tissue itself, before any field is shown
        rgb = np.tile(to_rgb("#6e6e6e"), (820, 1))
    elif kind == "E":
        _, v = along(d, i, "alpha_E")
        rgb = SAND((v - E_LIM[0]) / (E_LIM[1] - E_LIM[0]))[:, :3]
    else:
        _, v = along(d, i, "K_E")
        rgb = LIME((v - K_LIM[0]) / (K_LIM[1] - K_LIM[0]))[:, :3]
    block(ax, rgb)
    ruler(ax, FY0 + DEPTH + 40)
    if marker:
        front_marker(ax, front_x(d, i))
    if note:
        ax.text(
            P / 2,
            FY0 + DEPTH + 120,
            "the model varies along the cortex only: every cross-section is the same",
            color=GREY,
            fontsize=17,
            ha="center",
        )
    return to_img(f)


def lanes(d, i):
    """The block's width split into three lanes (neurons at the back, glia,
    the space between cells in front), each as wide as its computed volume
    fraction at that x; the front face is the ECS lane, coloured by its K+."""
    f, ax = canvas()
    xs, aN = along(d, i, "alpha_N")
    _, aG = along(d, i, "alpha_G")
    _, K = along(d, i, "K_E")
    rgbK = LIME((K - K_LIM[0]) / (K_LIM[1] - K_LIM[0]))[:, :3]
    L = FX1 - FX0
    face(ax, shade(rgbK, 0.86), FX0, FY0 + DEPTH, L, 0, 0, -DEPTH)
    # top: from the front edge back, ECS | glia | neurons (widths vary with x)
    aE = 1 - aN - aG
    edges = [np.zeros_like(aE), aE, aE + aG, np.ones_like(aE)]
    cols = [None, to_rgb(GLIA), to_rgb(NEURON)]
    X = FX0 + xs * PXMM
    for k in range(3):
        lo, hi = edges[k], edges[k + 1]
        poly = np.concatenate(
            [
                np.c_[X + lo * DX, FY0 + lo * DY],
                np.c_[X[::-1] + hi[::-1] * DX, FY0 + hi[::-1] * DY],
            ]
        )
        if k == 0:  # the ECS lane by its K+, drawn as thin quads
            for j in range(len(X) - 1):
                q = [
                    (X[j] + lo[j] * DX, FY0 + lo[j] * DY),
                    (X[j + 1] + lo[j + 1] * DX, FY0 + lo[j + 1] * DY),
                    (X[j + 1] + hi[j + 1] * DX, FY0 + hi[j + 1] * DY),
                    (X[j] + hi[j] * DX, FY0 + hi[j] * DY),
                ]
                ax.add_patch(Polygon(q, closed=True, color=rgbK[j], lw=0, zorder=2))
        else:
            ax.add_patch(Polygon(poly, closed=True, color=cols[k], lw=0, zorder=2))
    end = Polygon(
        [
            (FX1, FY0),
            (FX1 + DX, FY0 + DY),
            (FX1 + DX, FY0 + DY + DEPTH),
            (FX1, FY0 + DEPTH),
        ],
        closed=True,
        color=shade(to_rgb(NEURON), 0.6),
        lw=0,
        zorder=1,
    )
    ax.add_patch(end)
    outline(ax, [(FX0, FY0), (FX1, FY0), (FX1, FY0 + DEPTH), (FX0, FY0 + DEPTH)])
    outline(ax, [(FX0, FY0), (FX0 + DX, FY0 + DY), (FX1 + DX, FY0 + DY), (FX1, FY0)])
    for k, (lab, c) in enumerate(
        (("extracellular space", "#c6ec5a"), ("glia", GLIA), ("neurons", NEURON))
    ):
        mid = 0.5 * (edges[k][0] + edges[k + 1][0])
        ax.text(
            FX0 - 14 + mid * DX,
            FY0 + mid * DY,
            lab,
            color=c,
            fontsize=18,
            ha="right",
            va="center",
        )
    ruler(ax, FY0 + DEPTH + 40)
    front_marker(ax, front_x(d, i))
    return to_img(f)


# the cube: the tissue at one point
CX0, CY0, CS = 180.0, 400.0, 400.0  # front face's top-left corner and size
CREC = REC / np.linalg.norm(REC) * 0.42 * CS


def cube(d, i, x0=0.5, labels=True):
    f, ax = canvas()
    jc = int(np.argmin(np.abs(d["x_cell"] - x0)))
    jv = int(np.argmin(np.abs(d["x_vertex"] - x0)))
    a = {"N": float(d["alpha_N"][i, jc]), "G": float(d["alpha_G"][i, jc])}
    a["E"] = 1.0 - a["N"] - a["G"]
    K = float(d["K_E"][i, jv])
    cols = {
        "N": to_rgb(NEURON),
        "G": to_rgb(GLIA),
        "E": LIME((K - K_LIM[0]) / (K_LIM[1] - K_LIM[0]))[:3],
    }
    dx, dy = CREC
    x = CX0
    for k in ("N", "G", "E"):
        w = a[k] * CS
        front = [(x, CY0), (x + w, CY0), (x + w, CY0 + CS), (x, CY0 + CS)]
        top = [(x, CY0), (x + w, CY0), (x + w + dx, CY0 + dy), (x + dx, CY0 + dy)]
        ax.add_patch(Polygon(front, closed=True, color=shade(cols[k], 0.86), lw=0))
        ax.add_patch(Polygon(top, closed=True, color=shade(cols[k], 1.0), lw=0))
        outline(ax, front, lw=1.4, c="#202020")
        outline(ax, top, lw=1.4, c="#202020")
        if labels:
            ch = (a[k] - ALPHA0[k]) / ALPHA0[k] * 100
            val = f"{100 * a[k]:.0f} %"
            chg = f"{ch:+.0f} %".replace("-", "−") if abs(ch) >= 0.5 else ""
            if k == "E":  # to the right of the cube, with a short leader line
                lx, ly = x + w + dx + 40, CY0 + dy + 0.5 * CS
                ax.plot(
                    [x + w / 2 + 0.5 * dx, lx - 10],
                    [CY0 + 0.5 * dy + 0.5 * CS, ly],
                    color="#c8c8c8",
                    lw=1.6,
                    zorder=6,
                )
                ax.text(
                    lx,
                    ly - 16,
                    "extracellular space",
                    color="white",
                    fontsize=21,
                    va="bottom",
                )
                ax.text(
                    lx,
                    ly + 2,
                    val + (f" ({chg})" if chg else ""),
                    color="#c6ec5a",
                    fontsize=24,
                    va="top",
                    fontweight="bold",
                )
            else:  # below the slice, neurons left-aligned, glia right-aligned
                ha = "center" if k == "N" else "left"
                tx = x + w / 2 if k == "N" else x
                ax.text(
                    tx,
                    CY0 + CS + 22,
                    {"N": "neurons", "G": "glia"}[k],
                    color="white",
                    fontsize=21,
                    ha=ha,
                    va="top",
                )
                ax.text(
                    tx,
                    CY0 + CS + 54,
                    val + (f"\n{chg}" if chg else ""),
                    color="white",
                    fontsize=24,
                    ha=ha,
                    va="top",
                    fontweight="bold",
                )
        x += w
    side = [(x, CY0), (x + dx, CY0 + dy), (x + dx, CY0 + dy + CS), (x, CY0 + CS)]
    ax.add_patch(Polygon(side, closed=True, color=shade(cols["E"], 0.6), lw=0))
    outline(ax, side, lw=1.4, c="#202020")
    return to_img(f)


def speed(d, upto, fit=True):
    ts, xs = [], []
    for i in range(len(d["t"])):
        x = front_x(d, i)
        if x is not None:
            ts.append(float(d["t"][i]))
            xs.append(x)
    ts, xs = np.array(ts), np.array(xs)
    m = ts >= ts[0] + 5  # after the wave is fully initiated
    v, b = np.polyfit(ts[m], xs[m], 1)
    f = plt.figure(figsize=(P / 100, P / 100), dpi=100, facecolor="black")
    ax = f.add_axes([0.16, 0.22, 0.76, 0.62], facecolor="black")
    k = ts <= upto
    ax.plot(ts[k], xs[k], "o", ms=9, color="#c6ec5a", mec="black", mew=1.0)
    if fit:
        tt = np.array([ts[m][0], ts[-1]])
        ax.plot(tt, v * tt + b, color="white", lw=2.4)
        ax.text(
            ts[m][0],
            2.75,
            f"{60 * v:.1f} mm per minute",
            color="white",
            fontsize=28,
            ha="left",
            va="top",
        )
    ax.set_xlim(0, max(35, ts[-1] + 2))
    ax.set_ylim(0, 3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#888888")
    ax.tick_params(colors="#bbbbbb", labelsize=20)
    ax.set_xlabel("time (s)", color="#cccccc", fontsize=22)
    ax.set_ylabel("wave front (mm)", color="#cccccc", fontsize=22)
    return to_img(f), 60 * v


def stills(d, out):
    """A contact sheet of the first set of views."""
    n = len(d["t"]) - 1
    tiles = [
        ("A: the block by extracellular K⁺, 20 s", slab(d, min(20, n), "K")),
        (f"A: the same, {n} s", slab(d, n, "K")),
        (f"B: the block by extracellular volume fraction, {n} s", slab(d, n, "E")),
        ("C: the wave front against time", speed(d, d["t"][-1])[0]),
        ("D: the tissue at 0.5 mm, at rest", cube(d, 0)),
        ("D: the same, 31 s (its largest shrinkage)", cube(d, min(31, n))),
    ]
    W = 540
    sheet = Image.new("RGB", (3 * W + 40, 2 * (W + 50) + 20), "black")
    from PIL import ImageDraw, ImageFont

    fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    dr = ImageDraw.Draw(sheet)
    for k, (title, im) in enumerate(tiles):
        r, c = divmod(k, 3)
        x, y = 10 + c * (W + 10), 10 + r * (W + 50)
        sheet.paste(im.resize((W, W), Image.LANCZOS), (x, y + 30))
        dr.text((x + 4, y + 4), title, fill="#e8d7ab", font=fnt)
    sheet.save(out)
    print(f"[csd3d] stills -> {out}", flush=True)


def frames(d, out):
    out.mkdir(parents=True, exist_ok=True)
    n = len(d["t"]) - 1
    info, k = [], 0

    def put(img, entry):
        nonlocal k
        img.save(out / f"f{k:04d}.png")
        info.append(entry)
        k += 1

    rest = slab(d, 0, "rest", marker=False)
    for _ in range(FPS):
        put(rest, {"phase": "block"})
    still = cube(d, 0)
    for _ in range(FPS):
        put(still, {"phase": "cube0"})
    for i in range(n + 1):  # every saved second, held for 5 frames
        img = slab(d, i, "K", note=False)
        for _ in range(5):
            put(img, {"phase": "wave", "stamp": f"{i} s"})
    for f in range(int(3.0 * FPS)):
        img, v = speed(d, d["t"][-1] * (f + 1) / (2.0 * FPS), fit=f >= 2.0 * FPS)
        put(img, {"phase": "speed"})
    jc = int(np.argmin(np.abs(d["x_cell"] - 0.5)))
    i_max = int(np.argmax(-(1 - d["alpha_N"][:, jc] - d["alpha_G"][:, jc])))
    for i in range(i_max + 1):  # to its largest shrinkage
        img = cube(d, i)
        for _ in range(4):
            put(img, {"phase": "shrink", "stamp": f"{i} s"})
    meta = {"fps": FPS, "frames": info, "front_mm_per_min": v}
    (out / "frames.json").write_text(json.dumps(meta))
    print(f"[csd3d] {k} frames -> {out}; front {v:.2f} mm/min", flush=True)


# --- the cortex seen from above, as in a microscope: a square view with the
# wave entering on the diagonal ---------------------------------------------
# The model's 1D solution u(s, t) drawn as a plane wave in a square field of
# view: I(x, y, t) = u(s, t), s = S0 + (x + y)/sqrt(2), x right and y up from
# the bottom-left corner, so the front enters at that corner and crosses on
# the diagonal. The window (1.6 mm, corners at s = 0.15 and 2.41 mm) is sized
# so that the front fills it within the model time shown (0-32 s).
TOP_L = 1.6  # mm, side of the field of view
TOP_S0 = 0.15  # mm, s at the bottom-left corner
TOP_PX = 780  # px, side of the square on the frame
TOP_X0, TOP_Y0 = (P - TOP_PX) / 2, 90.0  # its top-left corner on the frame
GREYS = LinearSegmentedColormap.from_list("greys", ["#1b1b1b", "#d8d8d8"])


def top_s(n=TOP_PX):
    """s (mm) at every pixel of the square, rows top to bottom."""
    c = (np.arange(n) + 0.5) / n * TOP_L
    x, yd = np.meshgrid(c, c)  # yd: distance down from the top
    y = TOP_L - yd
    return TOP_S0 + (x + y) / np.sqrt(2)


_S = None


def top_rgb(d, i, kind):
    global _S
    if _S is None:
        _S = top_s()
    if kind == "K":
        v = np.interp(_S, d["x_vertex"], d["K_E"][i])
        return LIME((v - K_LIM[0]) / (K_LIM[1] - K_LIM[0]))[..., :3]
    v = np.interp(_S, d["x_cell"], d["alpha_E"][i])
    t = (v - E_LIM[0]) / (E_LIM[1] - E_LIM[0])
    return (GREYS if kind == "Egrey" else SAND)(t)[..., :3]


def scalebar_top(ax, mm=0.5):
    """A mm bar under the square's right edge (drawn ~3 px, straight)."""
    x1 = TOP_X0 + TOP_PX
    x0 = x1 - mm / TOP_L * TOP_PX
    y = TOP_Y0 + TOP_PX + 34
    ax.plot([x0, x1], [y, y], color="white", lw=3.2, solid_capstyle="butt")
    ax.text(
        (x0 + x1) / 2,
        y + 14,
        f"{mm:g} mm",
        color="white",
        fontsize=20,
        ha="center",
        va="top",
    )


def wave_arrow(ax):
    """The direction of travel, outside the bottom-left corner."""
    x, y = TOP_X0 - 8, TOP_Y0 + TOP_PX + 8
    ax.annotate(
        "",
        xy=(x + 70, y - 70),
        xytext=(x - 20, y + 20),
        arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 2.4},
    )
    ax.text(x - 22, y + 30, "wave", color="white", fontsize=19, ha="center", va="top")


def top_note(ax):
    ax.text(
        P / 2,
        TOP_Y0 + TOP_PX + 100,
        "the model is one-dimensional; its wave is drawn as a plane front seen from above",
        color=GREY,
        fontsize=17,
        ha="center",
        va="top",
    )


def top_view(d, i, kind="K", note=False, line=False, scope=False, probe=False):
    """The square field of view at second i. kind: K (extracellular K+,
    lime), E (extracellular volume fraction, sand), Egrey (the same in grey
    levels), rest (the tissue, no field). scope: a circular field stop, as a
    microscope's (used in one still). line: the model's line (the diagonal)."""
    f, ax = canvas()
    if kind == "rest":
        img = np.tile(np.array(to_rgb("#5e5e5e")), (TOP_PX, TOP_PX, 1))
    else:
        img = top_rgb(d, i, kind)
    if scope:  # circular field stop with a soft edge
        c = (np.arange(TOP_PX) + 0.5) / TOP_PX - 0.5
        r = np.hypot(*np.meshgrid(c, c))
        img = img * np.clip((0.5 - r) / 0.02, 0, 1)[..., None]
    ax.imshow(
        img,
        extent=(TOP_X0, TOP_X0 + TOP_PX, TOP_Y0 + TOP_PX, TOP_Y0),
        interpolation="bilinear",
    )
    if not scope:
        outline(
            ax,
            [
                (TOP_X0, TOP_Y0),
                (TOP_X0 + TOP_PX, TOP_Y0),
                (TOP_X0 + TOP_PX, TOP_Y0 + TOP_PX),
                (TOP_X0, TOP_Y0 + TOP_PX),
            ],
            c="#4a4a4a",
        )
    if line:  # the model's line, along the diagonal of travel
        ax.plot(
            [TOP_X0, TOP_X0 + TOP_PX],
            [TOP_Y0 + TOP_PX, TOP_Y0],
            color="white",
            lw=2.4,
            ls=(0, (6, 5)),
        )
        ax.text(
            TOP_X0 + 0.62 * TOP_PX,
            TOP_Y0 + 0.30 * TOP_PX,
            "the model's line",
            color="white",
            fontsize=22,
            rotation=45,
            rotation_mode="anchor",
            ha="center",
            va="bottom",
        )
    scalebar_top(ax)
    wave_arrow(ax)
    if probe:
        probe_dot(ax)
    if note:
        top_note(ax)
    return to_img(f)


# --- traces at one point: many quantities of interest; layout in the spirit
# of simultaneous recordings at one point as the wave passes; computed data,
# new drawing -------------------------
PROBE = 0.5  # mm along the model's line: 0-32 s holds the whole local response


def probe_xy():
    """The probe on the square: s = PROBE on the diagonal (x = y)."""
    u = (PROBE - TOP_S0) / np.sqrt(2)  # mm from the bottom-left corner
    return TOP_X0 + u / TOP_L * TOP_PX, TOP_Y0 + (TOP_L - u) / TOP_L * TOP_PX


def probe_dot(ax):
    px, py = probe_xy()
    ax.plot([px], [py], "o", ms=13, mfc="white", mec="black", mew=2.0, zorder=8)
    ax.text(px + 20, py - 6, "probe", color="white", fontsize=21, va="bottom", zorder=8)


def series_at(d):
    """Each quantity at the probe, every second: (key, name, unit, values,
    change text, colour)."""
    jv = int(np.argmin(np.abs(d["x_vertex"] - PROBE)))
    jc = int(np.argmin(np.abs(d["x_cell"] - PROBE)))
    pe = d["phi_E"][:, jv] * 1e3
    vn = d["phi_N"][:, jv] * 1e3 - pe
    vg = d["phi_G"][:, jv] * 1e3 - pe
    aN, aG = d["alpha_N"][:, jc], d["alpha_G"][:, jc]
    aE = 1 - aN - aG

    def to(a, f="{:.0f}", lo=False):
        b = a.min() if lo else a.max()
        return f"{f.format(a[0])} → {f.format(b)}".replace("-", "−")

    pct = lambda a, a0: (
        f"{(a.min() if a0 == 0.2 else a.max()) / a0 * 100 - 100:+.0f} %".replace(
            "-", "−"
        )
    )
    return {
        "K": (
            "extracellular K⁺",
            "mM",
            d["K_E"][:, jv],
            to(d["K_E"][:, jv]) + " mM",
            "#c6ec5a",
        ),
        "Na": (
            "extracellular Na⁺",
            "mM",
            d["Na_E"][:, jv],
            to(d["Na_E"][:, jv], lo=True) + " mM",
            "#dfa82e",
        ),
        "Cl": (
            "extracellular Cl⁻",
            "mM",
            d["Cl_E"][:, jv],
            to(d["Cl_E"][:, jv], lo=True) + " mM",
            "#c7a8e0",
        ),
        "Glu": (
            "extracellular glutamate",
            "mM",
            d["Glu_E"][:, jv],
            to(d["Glu_E"][:, jv], "{:.1f}") + " mM",
            "#d98cb3",
        ),
        "VN": ("neuronal membrane potential", "mV", vn, to(vn) + " mV", "#f6a05a"),
        "VG": ("glial membrane potential", "mV", vg, to(vg) + " mV", "#e0607e"),
        "DC": (
            "DC shift",
            "mV",
            pe,
            to(pe, lo=True) + " mV",
            "#e8e8e8",
        ),
        "E": ("extracellular space", "", aE, pct(aE, 0.2), "#8fa0ae"),
        "N": ("neuron volume", "", aN, pct(aN, 0.5), "#8b72c4"),
        "G": ("glial volume", "", aG, pct(aG, 0.3), "#3fa88c"),
    }


def arrival(d):
    """When the wave reaches the probe: the neuronal potential (the Plotter's
    front criterion) crosses -20 mV, linear between saved seconds."""
    jv = int(np.argmin(np.abs(d["x_vertex"] - PROBE)))
    p = d["phi_N"][:, jv] * 1e3
    i = int(np.argmax(p > -20))
    return float(d["t"][i - 1] + (-20 - p[i - 1]) / (p[i] - p[i - 1]))


ROWS_DEFAULT = ["K", "Na", "Cl", "VN", "DC", "E"]
ROWS_FEW = ["K", "VN", "DC", "E"]
ROWS_MANY = ["Glu", "K", "Na", "Cl", "VN", "VG", "DC", "E", "N", "G"]


def traces(d, rows, reveal=None):
    """Stacked traces at the probe on one time axis. reveal: rows shown so far
    (a float: the last one drawn up to that fraction of the time axis); None
    for all."""
    S = series_at(d)
    t = d["t"]
    ta = arrival(d)
    n = len(rows)
    reveal = n if reveal is None else reveal
    f, ax = canvas()
    top, bot = 70.0, 950.0
    h = (bot - top) / n
    X0, X1 = 450.0, 1030.0
    T1 = float(t[-1])
    tx = lambda tt: X0 + (X1 - X0) * tt / T1
    ax.plot([tx(ta), tx(ta)], [top - 10, bot], color="#888888", lw=1.6, ls=(0, (5, 4)))
    ax.text(
        tx(ta),
        top - 16,
        "wave arrives",
        color="#aaaaaa",
        fontsize=18,
        ha="center",
        va="bottom",
    )
    for r, key in enumerate(rows):
        if r >= reveal:
            break
        name, _unit, v, change, col = S[key]
        y0, y1 = top + r * h + 0.18 * h, top + (r + 1) * h - 0.12 * h
        lo, hi = float(v.min()), float(v.max())
        pad = 0.08 * (hi - lo if hi > lo else 1)
        yy = y1 - (v - lo + pad) / (hi - lo + 2 * pad) * (y1 - y0)
        frac = min(1.0, reveal - r)
        k = int(np.floor(frac * (len(t) - 1))) + 1
        ax.plot(
            [tx(tt) for tt in t[:k]], yy[:k], color=col, lw=3.0, solid_capstyle="round"
        )
        ax.text(40, (y0 + y1) / 2 - 4, name, color="white", fontsize=20, va="bottom")
        ax.text(
            40,
            (y0 + y1) / 2 + 2,
            change,
            color=col,
            fontsize=22,
            va="top",
            fontweight="bold",
        )
    yb = bot + 14
    ax.plot([X0, X1], [yb, yb], color="#888888", lw=1.6)
    for tt in range(0, int(T1) + 1, 10):
        ax.plot([tx(tt), tx(tt)], [yb, yb + 8], color="#888888", lw=1.6)
        ax.text(
            tx(tt),
            yb + 14,
            f"{tt}",
            color="#bbbbbb",
            fontsize=19,
            ha="center",
            va="top",
        )
    ax.text(
        (X0 + X1) / 2,
        yb + 46,
        "time (s)",
        color="#cccccc",
        fontsize=20,
        ha="center",
        va="top",
    )
    return to_img(f)


# --- the model next to experiments, and what experiments can't record ------
# Experiments: (a) the paper's own comparison (Table 3 and its text, wild-type
# mice, to 2017); (b) plus measurements published since 2016 (the refs
# column), drawn as outlined bands or marks, rat marked as such.
EXPERIMENTS = [
    # name, unit, axis (lo, hi), ours key, Table 3 (lo, hi) or None,
    # newer [(lo, hi, label)] (lo == hi: a single mark), refs (small type)
    (
        "wave speed",
        "mm/min",
        (0.0, 7.0),
        "speed",
        (3.61, 4.4),
        [(2.7, 4.9, "mice")],
        "since 2016: Houben 2017, Liu 2020, Chung 2019, Masvidal-Codina 2021, Zhao 2021, Ringuette 2024",
    ),
    (
        "DC shift",
        "mV",
        (0.0, 30.0),
        "dc",
        (12.44, 23.0),
        [(17.0, 25.0, "mice")],
        "since 2016: Houben 2017, Chung 2019",
    ),
    (
        "peak extracellular K⁺",
        "mM",
        (0.0, 90.0),
        "kpeak",
        (34.3, 75.54),
        [],
        "since 2016: no calibrated value in mice",
    ),
    ("neuronal swelling", "%", (0.0, 40.0), "nswell", (11.0, 37.1), [], ""),
    (
        "shrinkage of the\nextracellular space",
        "%",
        (0.0, 90.0),
        "eshrink",
        (70.6, 70.6),
        [(80.0, 80.0, "rat, up to")],
        "since 2016: Liu & Gluckman 2026 (rat hippocampus); a 3 kDa marker stops diffusing at the DC peak, Hrabe & Hrabetova 2019 (rat slices)",
    ),
    (
        "neuronal membrane\npotential at the peak",
        "mV",
        (-70.0, 5.0),
        "vnpeak",
        None,
        [(0.0, 0.0, "near 0")],
        "since 2016: Andrew 2017 (slices, rat and mouse)",
    ),
]


def ours(d):
    jv = int(np.argmin(np.abs(d["x_vertex"] - PROBE)))
    jc = int(np.argmin(np.abs(d["x_cell"] - PROBE)))
    ts, xs = [], []
    for i in range(len(d["t"])):
        x = front_x(d, i)
        if x is not None:
            ts.append(float(d["t"][i]))
            xs.append(x)
    ts, xs = np.array(ts), np.array(xs)
    m = ts >= ts[0] + 5
    v = np.polyfit(ts[m], xs[m], 1)[0] * 60
    aE = 1 - d["alpha_N"][:, jc] - d["alpha_G"][:, jc]
    return {
        "speed": v,
        "dc": -float(d["phi_E"][:, jv].min()) * 1e3,
        "kpeak": float(d["K_E"][:, jv].max()),
        "nswell": (float(d["alpha_N"][:, jc].max()) / 0.5 - 1) * 100,
        "eshrink": (1 - float(aE.min()) / 0.2) * 100,
        "vnpeak": float(((d["phi_N"][:, jv] - d["phi_E"][:, jv]) * 1e3).max()),
    }


def vs_experiments(d, newer=False):
    """One row per quantity: the experimental range as a grey band, this run
    as a lime dot; newer=True adds measurements since 2016 as outlined bands
    or marks ((b) above). No verdict: the numbers side by side."""
    o = ours(d)
    rows = [r for r in EXPERIMENTS if newer or r[4] is not None]
    f, ax = canvas()
    top, bot = 130.0, 930.0 if newer else 900.0
    h = (bot - top) / len(rows)
    X0, X1 = 470.0, 1010.0
    yl = top - 75
    ax.plot([X0, X0 + 46], [yl, yl], color="#6e6e6e", lw=10, solid_capstyle="butt")
    ax.text(
        X0 + 56,
        yl,
        "experiments in the paper",
        color="#9a9a9a",
        fontsize=17,
        va="center",
    )
    ax.plot([X0 + 400], [yl], "o", ms=13, color="#c6ec5a", mec="black", mew=1.5)
    ax.text(X0 + 414, yl, "this run", color="#9a9a9a", fontsize=17, va="center")
    if newer:
        ax.add_patch(
            plt.Rectangle((X0, yl + 26), 46, 10, fill=False, ec="#d8d8d8", lw=1.6)
        )
        ax.text(
            X0 + 56, yl + 31, "since 2016", color="#9a9a9a", fontsize=17, va="center"
        )
    for r, (name, unit, (a0, a1), key, t3, nw, refs) in enumerate(rows):
        yc = top + (r + 0.5) * h
        tx = lambda v, a0=a0, a1=a1: X0 + (X1 - X0) * (v - a0) / (a1 - a0)
        ax.plot([X0, X1], [yc, yc], color="#3a3a3a", lw=1.4)
        for v in (a0, a1):
            ax.text(
                tx(v),
                yc + 20,
                f"{v:g}".replace("-", "−"),
                color="#888888",
                fontsize=15,
                ha="center",
                va="top",
            )
        if t3 is not None:
            lo, hi = t3
            if hi > lo:
                ax.plot(
                    [tx(lo), tx(hi)],
                    [yc, yc],
                    color="#6e6e6e",
                    lw=12,
                    solid_capstyle="butt",
                )
            else:
                ax.plot([tx(lo), tx(lo)], [yc - 13, yc + 13], color="#8a8a8a", lw=5)
        if newer:
            for lo, hi, lab in nw:
                yb = yc - 30
                if hi > lo:
                    ax.add_patch(
                        plt.Rectangle(
                            (tx(lo), yb - 5),
                            tx(hi) - tx(lo),
                            10,
                            fill=False,
                            ec="#d8d8d8",
                            lw=1.6,
                        )
                    )
                    ax.text(
                        tx(hi) + 8, yb, lab, color="#bbbbbb", fontsize=14, va="center"
                    )
                else:
                    ax.plot(
                        [tx(lo)], [yb], "o", ms=11, mfc="none", mec="#d8d8d8", mew=1.8
                    )
                    ax.text(
                        tx(lo) - 10,
                        yb,
                        lab,
                        color="#bbbbbb",
                        fontsize=14,
                        va="center",
                        ha="right",
                    )
            if refs:
                ax.text(
                    X0, yc + 44, refs, color="#7a7a7a", fontsize=11, va="top", wrap=True
                )
        val = o[key]
        ax.plot(
            [tx(val)], [yc], "o", ms=15, color="#c6ec5a", mec="black", mew=1.5, zorder=5
        )
        ax.text(
            tx(val),
            yc + 12 if newer else yc - 20,
            f"{val:.1f}".replace("-", "−"),
            color="#c6ec5a",
            fontsize=18,
            ha="center",
            va="top" if newer else "bottom",
            zorder=6,
        )
        ax.text(40, yc - 4, name, color="white", fontsize=20, va="bottom")
        ax.text(40, yc + 4, unit, color="#9a9a9a", fontsize=17, va="top")
    ax.text(
        40,
        bot + 34,
        "experiments in the paper: its Table 3 (wild-type mice, to 2017)"
        + ("; since 2016: our literature check" if newer else ""),
        color=GREY,
        fontsize=15,
        va="top",
    )
    return to_img(f)


def hidden_rows(d):
    """At the probe: what the model computes that is hard to record in vivo:
    one row per quantity, several lines on one shared scale per row."""
    jv = int(np.argmin(np.abs(d["x_vertex"] - PROBE)))
    jc = int(np.argmin(np.abs(d["x_cell"] - PROBE)))
    aN, aG = d["alpha_N"][:, jc], d["alpha_G"][:, jc]
    aE = 1 - aN - aG
    pe = d["phi_E"][:, jv] * 1e3
    vg = d["phi_G"][:, jv] * 1e3 - pe
    q = lambda k: d[k][:, jv]
    arrow = lambda a, lo=False: (
        f"{a[0]:.0f} → {(a.min() if lo else a.max()):.0f}".replace("-", "−")
    )
    flux = lambda a, a0: np.r_[
        0.0, np.diff(a) / a0 * 100
    ]  # % of the resting volume per second
    return [
        (
            "K⁺ inside neurons and glia",
            "mM",
            [
                (q("K_N"), "#8ffff0", "neurons " + arrow(q("K_N"), lo=True)),
                (q("K_G"), "#2f9e8f", "glia " + arrow(q("K_G"))),
            ],
        ),
        (
            "Na⁺ inside neurons and glia",
            "mM",
            [
                (q("Na_N"), "#f3cd66", "neurons " + arrow(q("Na_N"))),
                (q("Na_G"), "#b9821f", "glia " + arrow(q("Na_G"), lo=True)),
            ],
        ),
        ("glial membrane potential", "mV", [(vg, "#e0607e", arrow(vg))]),
        (
            "volume change, all three at once",
            "%",
            [
                (
                    (aN / 0.5 - 1) * 100,
                    "#8b72c4",
                    f"neurons {(aN.max() / 0.5 - 1) * 100:+.0f}",
                ),
                (
                    (aG / 0.3 - 1) * 100,
                    "#3fa88c",
                    f"glia {(aG.max() / 0.3 - 1) * 100:+.0f}",
                ),
                (
                    (aE / 0.2 - 1) * 100,
                    "#8fa0ae",
                    f"extracellular {(aE.min() / 0.2 - 1) * 100:+.0f}".replace(
                        "-", "−"
                    ),
                ),
            ],
        ),
        (
            "water entering the cells,\n% of their volume per second",
            "%/s",
            [
                (flux(aN, 0.5), "#8b72c4", "neurons"),
                (flux(aG, 0.3), "#3fa88c", "glia"),
            ],
        ),
    ]


def hidden_traces(d, reveal=None):
    rows = hidden_rows(d)
    t = d["t"]
    ta = arrival(d)
    n = len(rows)
    reveal = n if reveal is None else reveal
    f, ax = canvas()
    top, bot = 70.0, 880.0
    h = (bot - top) / n
    X0, X1 = 515.0, 1030.0  # clear of the longest row label (ends near 477)
    T1 = float(t[-1])
    tx = lambda tt: X0 + (X1 - X0) * tt / T1
    ax.plot([tx(ta), tx(ta)], [top - 10, bot], color="#888888", lw=1.6, ls=(0, (5, 4)))
    ax.text(
        tx(ta),
        top - 16,
        "wave arrives",
        color="#aaaaaa",
        fontsize=18,
        ha="center",
        va="bottom",
    )
    for r, (name, unit, lines) in enumerate(rows):
        if r >= reveal:
            break
        y0, y1 = top + r * h + 0.16 * h, top + (r + 1) * h - 0.12 * h
        allv = np.concatenate([v for v, _, _ in lines])
        lo, hi = float(allv.min()), float(allv.max())
        pad = 0.08 * (hi - lo if hi > lo else 1)
        frac = min(1.0, reveal - r)
        k = int(np.floor(frac * (len(t) - 1))) + 1
        step = name.startswith(
            "water entering"
        )  # 1-s volume changes: one step per second
        for v, col, _ in lines:
            yy = y1 - (v - lo + pad) / (hi - lo + 2 * pad) * (y1 - y0)
            if step:
                ax.step(
                    [tx(tt) for tt in t[:k]],
                    yy[:k],
                    where="pre",
                    color=col,
                    lw=2.8,
                )
                continue
            ax.plot(
                [tx(tt) for tt in t[:k]],
                yy[:k],
                color=col,
                lw=2.8,
                solid_capstyle="round",
            )
        ax.text(
            40, y0 + 2, name, color="white", fontsize=19, va="top", linespacing=1.15
        )
        ax.text(X1, y0 - 4, unit, color="#9a9a9a", fontsize=15, ha="right", va="bottom")
        off = 24 * name.count("\n")
        for j, (_, col, lab) in enumerate(lines):
            ax.text(
                40,
                y0 + 30 + off + 24 * j,
                lab,
                color=col,
                fontsize=18,
                va="top",
                fontweight="bold",
            )
    yb = bot + 14
    ax.plot([X0, X1], [yb, yb], color="#888888", lw=1.6)
    for tt in range(0, int(T1) + 1, 10):
        ax.plot([tx(tt), tx(tt)], [yb, yb + 8], color="#888888", lw=1.6)
        ax.text(
            tx(tt),
            yb + 14,
            f"{tt}",
            color="#bbbbbb",
            fontsize=19,
            ha="center",
            va="top",
        )
    ax.text(
        (X0 + X1) / 2,
        yb + 46,
        "time (s)",
        color="#cccccc",
        fontsize=20,
        ha="center",
        va="top",
    )
    ax.text(
        40,
        bot + 96,
        "Relative signals only so far: Hamzei Taj et al. 2026 · Groschup et al. 2024"
        "\n· Armbruster et al. 2022. Glial potential in vivo (cats): Sugaya et al. 1975",
        color=GREY,
        fontsize=15,
        va="top",
        linespacing=1.3,
    )
    return to_img(f)


def stills2(d, out):
    """A contact sheet of the top views and traces: the opening (block vs top
    view), the top view by each quantity, and the traces layouts."""
    n = len(d["t"]) - 1
    tiles = [
        ("O1: opening, the block (draft 1)", slab(d, 0, "rest", marker=False)),
        (
            "O2: opening, from above with the model's line",
            top_view(d, 0, "rest", line=True),
        ),
        ("V1: from above, extracellular K⁺, 16 s", top_view(d, 16, "K")),
        (f"V1: the same, {n} s", top_view(d, n, "K")),
        (f"V2: space between cells, {n} s, probe", top_view(d, n, "E", probe=True)),
        (
            f"V3: microscope look (grey levels), {n} s",
            top_view(d, n, "Egrey", scope=True),
        ),
        ("T1: traces, six rows (default)", traces(d, ROWS_DEFAULT)),
        ("T1 revealed in sequence: row 4 drawing", traces(d, ROWS_DEFAULT, 3.5)),
        ("T2: traces, four rows", traces(d, ROWS_FEW)),
        ("T3: traces, ten rows (the paper's full set)", traces(d, ROWS_MANY)),
        ("E(a): next to experiments, the paper's Table 3", vs_experiments(d)),
        ("E(b): plus measurements since 2016", vs_experiments(d, newer=True)),
        ("H: what experiments can't measure (yet), at the probe", hidden_traces(d)),
    ]
    W = 480
    from PIL import ImageDraw, ImageFont

    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (W + 10) + 10, rows * (W + 44) + 10), "black")
    fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    dr = ImageDraw.Draw(sheet)
    for k, (title, im) in enumerate(tiles):
        r, c = divmod(k, cols)
        x, y = 10 + c * (W + 10), 10 + r * (W + 44)
        sheet.paste(im.resize((W, W), Image.LANCZOS), (x, y + 28))
        dr.text((x + 4, y + 4), title, fill="#e8d7ab", font=fnt)
    sheet.save(out)
    print(f"[csd3d] stills (draft 2) -> {out}", flush=True)


def frames2(d, out):
    """Frames: the top view at rest with the model's line; the cube at rest;
    the wave by K+ from above; the speed; the shrinking space from above; the
    cube to its largest shrinkage."""
    out.mkdir(parents=True, exist_ok=True)
    n = len(d["t"]) - 1
    info, k = [], 0

    def put(img, entry, times=1):
        nonlocal k
        for _ in range(times):
            img.save(out / f"f{k:04d}.png")
            info.append(entry)
            k += 1

    put(top_view(d, 0, "rest", line=True), {"phase": "top0"}, FPS)
    put(cube(d, 0), {"phase": "cube0"}, FPS)
    for i in range(n + 1):
        put(top_view(d, i, "K"), {"phase": "topK", "stamp": f"{i} s"}, 5)
    for f in range(int(3.0 * FPS)):
        img, v = speed(d, d["t"][-1] * (f + 1) / (2.0 * FPS), fit=f >= 2.0 * FPS)
        put(img, {"phase": "speed"})
    for i in range(n + 1):
        put(top_view(d, i, "E", probe=i == n), {"phase": "topE", "stamp": f"{i} s"}, 4)
    nr = len(ROWS_DEFAULT)
    per = int(1.0 * FPS)  # one second per row
    for f in range(nr * per):
        put(traces(d, ROWS_DEFAULT, (f + 1) / per), {"phase": "traces"})
    put(traces(d, ROWS_DEFAULT), {"phase": "traces"}, int(1.5 * FPS))
    put(vs_experiments(d), {"phase": "vsexp"}, FPS)  # carousel only
    put(hidden_traces(d), {"phase": "hidden"}, FPS)  # carousel only
    jc = int(np.argmin(np.abs(d["x_cell"] - 0.5)))
    i_max = int(np.argmax(-(1 - d["alpha_N"][:, jc] - d["alpha_G"][:, jc])))
    for i in range(i_max + 1):
        put(cube(d, i), {"phase": "shrink", "stamp": f"{i} s"}, 3)
    meta = {"fps": FPS, "frames": info, "front_mm_per_min": v}
    (out / "frames.json").write_text(json.dumps(meta))
    print(f"[csd3d] draft 2: {k} frames -> {out}; front {v:.2f} mm/min", flush=True)


# --- the shrinkage as a relative change of the extracellular volume ---------
# The extracellular volume relative to rest, (alpha_E / 0.2 - 1) x 100 %, on a
# strong sequential map anchored at 0 % (dark) to -40 % (bright): the computed
# values, a stronger contrast than the volume fraction map.
REL = LinearSegmentedColormap.from_list(
    "rel", ["#14181d", "#3e4b58", "#7f95ab", "#c3d2de", "#f2f7fb"]
)
REL_MIN = -40.0  # % at the bright end (the computed largest is -39.9 %)


def rel_change(d, i):
    return (d["alpha_E"][i] / 0.2 - 1.0) * 100.0


def top_rel(d, i, probe=True, readout=True):
    """The top view by the relative change of the extracellular volume, with
    the probe and its current value."""
    global _S
    if _S is None:
        _S = top_s()
    f, ax = canvas()
    v = np.interp(_S, d["x_cell"], rel_change(d, i))
    ax.imshow(
        REL(np.clip(v / REL_MIN, 0, 1))[..., :3],
        extent=(TOP_X0, TOP_X0 + TOP_PX, TOP_Y0 + TOP_PX, TOP_Y0),
        interpolation="bilinear",
    )
    outline(
        ax,
        [
            (TOP_X0, TOP_Y0),
            (TOP_X0 + TOP_PX, TOP_Y0),
            (TOP_X0 + TOP_PX, TOP_Y0 + TOP_PX),
            (TOP_X0, TOP_Y0 + TOP_PX),
        ],
        c="#4a4a4a",
    )
    scalebar_top(ax)
    wave_arrow(ax)
    if probe:
        px, py = probe_xy()
        ax.plot([px], [py], "o", ms=13, mfc="white", mec="black", mew=2.0, zorder=8)
        if readout:
            jc = int(np.argmin(np.abs(d["x_cell"] - PROBE)))
            val = float(rel_change(d, i)[jc])
            ax.text(
                px + 22,
                py - 8,
                f"{val:+.0f} %".replace("-", "−").replace("+0 %", "0 %"),
                color="white",
                fontsize=30,
                fontweight="bold",
                va="bottom",
                zorder=8,
                path_effects=[
                    __import__("matplotlib.patheffects").patheffects.withStroke(
                        linewidth=4, foreground="black"
                    )
                ],
            )
    return to_img(f)


def crop_content(img, thr=18, pad=10):
    a = np.asarray(img).max(axis=2)
    ys, xs = np.nonzero(a > thr)
    return img.crop(
        (max(0, xs.min() - pad), max(0, ys.min() - pad), xs.max() + pad, ys.max() + pad)
    )


def top_rel_and_cube(d, i):
    """The relative-change map and the cube side by side."""
    left = crop_content(top_rel(d, i, readout=True))
    right = crop_content(cube(d, i))
    W = P - 60
    s = min((W - 20) / (left.width + right.width), 900 / max(left.height, right.height))
    L = left.resize((round(left.width * s), round(left.height * s)), Image.LANCZOS)
    R = right.resize((round(right.width * s), round(right.height * s)), Image.LANCZOS)
    out = Image.new("RGB", (P, P), "black")
    y0 = 120
    out.paste(L, (30, y0))
    out.paste(R, (30 + L.width + 20, y0 + (L.height - R.height) // 2))
    return out


def stills3(d, out):
    """A contact sheet of the shrinkage views and the comparison with
    experiments."""
    jc = int(np.argmin(np.abs(d["x_cell"] - PROBE)))
    i_max = int(np.argmax(-(1 - d["alpha_N"][:, jc] - d["alpha_G"][:, jc])))
    tiles = [
        ("S1: relative change from above, 20 s", top_rel(d, 20)),
        (f"S1: the same, {i_max} s (default)", top_rel(d, i_max)),
        (f"S2: the map and the cube, {i_max} s", top_rel_and_cube(d, i_max)),
        (f"S3: the cube alone, {i_max} s", cube(d, i_max)),
        (
            "C(b): next to experiments, since 2016 (default)",
            vs_experiments(d, newer=True),
        ),
        ("C(a): the paper's Table 3 only", vs_experiments(d)),
    ]
    W = 540
    from PIL import ImageDraw, ImageFont

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (W + 10) + 10, rows * (W + 44) + 10), "black")
    fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    dr = ImageDraw.Draw(sheet)
    for k, (title, im) in enumerate(tiles):
        r, c = divmod(k, cols)
        x, y = 10 + c * (W + 10), 10 + r * (W + 44)
        sheet.paste(im.resize((W, W), Image.LANCZOS), (x, y + 28))
        dr.text((x + 4, y + 4), title, fill="#e8d7ab", font=fnt)
    sheet.save(out)
    print(f"[csd3d] stills (draft 3) -> {out}", flush=True)


def frames3(d, out, shrink="S1"):
    out.mkdir(parents=True, exist_ok=True)
    n = len(d["t"]) - 1
    info, k = [], 0

    def put(img, entry, times=1):
        nonlocal k
        for _ in range(times):
            img.save(out / f"f{k:04d}.png")
            info.append(entry)
            k += 1

    put(top_view(d, 0, "rest", line=True), {"phase": "top0"}, FPS)
    put(cube(d, 0), {"phase": "cube0"}, FPS)
    for i in range(n + 1):
        put(top_view(d, i, "K"), {"phase": "topK", "stamp": f"{i} s"}, 4)
    for i in range(n + 1):
        img = top_rel_and_cube(d, i) if shrink == "S2" else top_rel(d, i)
        put(img, {"phase": "shrinkrel", "stamp": f"{i} s"}, 3)
    nr = len(ROWS_DEFAULT)
    per = int(0.75 * FPS)
    for f in range(nr * per):
        put(traces(d, ROWS_DEFAULT, (f + 1) / per), {"phase": "traces"})
    put(traces(d, ROWS_DEFAULT), {"phase": "traces"}, int(1.0 * FPS))
    put(vs_experiments(d, newer=True), {"phase": "vsexp"}, FPS)
    put(vs_experiments(d), {"phase": "vsexp_a"}, FPS)  # (a), Table 3 only
    put(hidden_traces(d), {"phase": "hidden"}, FPS)
    for f in range(int(3.0 * FPS)):  # carousel only
        img, v = speed(d, d["t"][-1] * (f + 1) / (2.0 * FPS), fit=f >= 2.0 * FPS)
        put(img, {"phase": "speed"})
    jc = int(np.argmin(np.abs(d["x_cell"] - PROBE)))
    i_max = int(np.argmax(-(1 - d["alpha_N"][:, jc] - d["alpha_G"][:, jc])))
    for i in range(i_max + 1):  # carousel only
        put(cube(d, i), {"phase": "shrink", "stamp": f"{i} s"}, 3)
    meta = {"fps": FPS, "frames": info, "front_mm_per_min": v}
    (out / "frames.json").write_text(json.dumps(meta))
    print(f"[csd3d] draft 3: {k} frames -> {out}; front {v:.2f} mm/min", flush=True)


# --- one bar per quantity with the total experimental range (the
# paper's Table 3 and the measurements since 2016 together), the part that
# comes only from measurements since 2016 hatched; the run as a dot ---------
EXP4 = [
    # name, unit, axis, ours key, Table 3 (lo, hi) or None, since 2016 (lo, hi) or None, tag
    ("wave speed", "mm/min", (0.0, 7.0), "speed", (3.61, 4.4), (2.7, 4.9), ""),
    ("DC shift", "mV", (0.0, 30.0), "dc", (12.44, 23.0), (17.0, 25.0), ""),
    ("peak extracellular K⁺", "mM", (0.0, 90.0), "kpeak", (34.3, 75.54), None, ""),
    ("neuronal swelling", "%", (0.0, 40.0), "nswell", (11.0, 37.1), None, ""),
    (
        "extracellular space shrinkage",
        "%",
        (0.0, 90.0),
        "eshrink",
        (70.6, 70.6),
        (70.6, 80.0),
        "rat",
    ),
    (
        "neuronal potential at peak",
        "mV",
        (-70.0, 5.0),
        "vnpeak",
        None,
        (-0.6, 0.6),
        "slices",
    ),
]
CITES4 = (
    "Since 2016: Houben et al. 2017 · Andrew et al. 2017 · Chung et al. 2019 · Liu et al. 2020\n"
    "· Masvidal-Codina et al. 2021 · Zhao et al. 2021 · Ringuette et al. 2024 · Liu & Gluckman 2026"
)
BAR = "#6e6e6e"


def vs_experiments4(d):
    o = ours(d)
    f, ax = canvas()
    top, bot = 140.0, 880.0
    h = (bot - top) / len(EXP4)
    X0, X1 = 450.0, 1010.0
    yl = top - 90
    ax.add_patch(plt.Rectangle((X0, yl - 6), 46, 12, color=BAR, lw=0))
    ax.text(
        X0 + 56, yl, "the paper's ranges", color="#9a9a9a", fontsize=17, va="center"
    )
    ax.add_patch(
        plt.Rectangle((X0, yl + 22), 46, 12, fill=False, ec=BAR, hatch="////", lw=1.2)
    )
    ax.text(X0 + 56, yl + 28, "since 2016", color="#9a9a9a", fontsize=17, va="center")
    ax.plot([X0 + 300], [yl + 14], "o", ms=13, color="#c6ec5a", mec="black", mew=1.5)
    ax.text(X0 + 314, yl + 14, "this run", color="#9a9a9a", fontsize=17, va="center")
    for r, (name, unit, (a0, a1), key, t3, nw, tag) in enumerate(EXP4):
        yc = top + (r + 0.55) * h
        tx = lambda v, a0=a0, a1=a1: X0 + (X1 - X0) * (v - a0) / (a1 - a0)
        ax.plot([X0, X1], [yc, yc], color="#3a3a3a", lw=1.4)
        for v in (a0, a1):
            ax.text(
                tx(v),
                yc + 20,
                f"{v:g}".replace("-", "−"),
                color="#888888",
                fontsize=15,
                ha="center",
                va="top",
            )
        bh = 14
        if nw is not None:  # the hatched part: the total range, under the solid one
            lo, hi = nw
            if t3 is not None:
                lo, hi = min(lo, t3[0]), max(hi, t3[1])
            ax.add_patch(
                plt.Rectangle(
                    (tx(lo), yc - bh / 2),
                    max(tx(hi) - tx(lo), 6),
                    bh,
                    fill=False,
                    ec=BAR,
                    hatch="////",
                    lw=1.2,
                )
            )
            if tag:
                ax.text(tx(hi) + 8, yc, tag, color="#aaaaaa", fontsize=15, va="center")
        if t3 is not None:
            lo, hi = t3
            ax.add_patch(
                plt.Rectangle(
                    (tx(lo), yc - bh / 2), max(tx(hi) - tx(lo), 5), bh, color=BAR, lw=0
                )
            )
        val = o[key]
        ax.plot(
            [tx(val)], [yc], "o", ms=15, color="#c6ec5a", mec="black", mew=1.5, zorder=5
        )
        ax.text(
            tx(val),
            yc - 16,
            f"{val:.1f}".replace("-", "−"),
            color="#c6ec5a",
            fontsize=18,
            ha="center",
            va="bottom",
            zorder=6,
        )
        ax.text(40, yc - 4, name, color="white", fontsize=20, va="bottom")
        ax.text(40, yc + 4, unit, color="#9a9a9a", fontsize=17, va="top")
    ax.text(40, bot + 40, CITES4, color=GREY, fontsize=15, va="top", linespacing=1.4)
    return to_img(f)


def top_quiet(d, i, k=0.55):
    """For card 1: the computed K+ view in a quiet tone (blended with the
    tissue grey), no stamp, no labels."""
    img = np.asarray(top_view(d, i, "K")).astype(float)
    grey = np.array(to_rgb("#3a3a3a")) * 255
    m = img.max(axis=2) > 18  # the drawn content
    img[m] = k * img[m] + (1 - k) * grey
    return Image.fromarray(img.astype(np.uint8))


def card1(d, which="b"):
    """Card 1: a, the wave partly across in a quiet tone; b (frames4's
    default), the resting tissue in the calendar's K+ colours with the wave's
    first moment entering at the corner; c, the same with the model's line."""
    if which == "a":
        return top_quiet(d, 16)
    return top_view(d, 10, "K", line=which == "c")


def stills4(d, out):
    tiles = [
        ("Card 1 a: the wave partly across, quiet tone", card1(d, "a")),
        ("Card 1 b: resting tissue, the wave entering (default)", card1(d, "b")),
        ("Card 1 c: b with the model's line", card1(d, "c")),
        ("Experiments: one bar, since 2016 hatched (default)", vs_experiments4(d)),
        ("Experiments: draft 3 (two bars)", vs_experiments(d, newer=True)),
        ("Water as one step per saved second", hidden_traces(d)),
    ]
    W = 540
    from PIL import ImageDraw, ImageFont

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (W + 10) + 10, rows * (W + 44) + 10), "black")
    fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    dr = ImageDraw.Draw(sheet)
    for k, (title, im) in enumerate(tiles):
        r, c = divmod(k, cols)
        x, y = 10 + c * (W + 10), 10 + r * (W + 44)
        sheet.paste(im.resize((W, W), Image.LANCZOS), (x, y + 28))
        dr.text((x + 4, y + 4), title, fill="#e8d7ab", font=fnt)
    sheet.save(out)
    print(f"[csd3d] stills (draft 4) -> {out}", flush=True)


def frames4(d, out, first="b"):
    out.mkdir(parents=True, exist_ok=True)
    n = len(d["t"]) - 1
    info, k = [], 0

    def put(img, entry, times=1):
        nonlocal k
        for _ in range(times):
            img.save(out / f"f{k:04d}.png")
            info.append(entry)
            k += 1

    put(card1(d, first), {"phase": "top0"}, FPS)
    put(cube(d, 0), {"phase": "cube0"}, FPS)
    for i in range(n + 1):
        put(top_view(d, i, "K"), {"phase": "topK", "stamp": f"{i} s"}, 4)
    for i in range(n + 1):
        put(top_rel(d, i), {"phase": "shrinkrel", "stamp": f"{i} s"}, 3)
    nr = len(ROWS_DEFAULT)
    per = int(0.7 * FPS)
    for f in range(nr * per):
        put(traces(d, ROWS_DEFAULT, (f + 1) / per), {"phase": "traces"})
    put(traces(d, ROWS_DEFAULT), {"phase": "traces"}, int(1.0 * FPS))
    put(vs_experiments4(d), {"phase": "vsexp"}, FPS)
    put(hidden_traces(d), {"phase": "hidden"}, FPS)
    for f in range(int(3.0 * FPS)):  # carousel only
        img, v = speed(d, d["t"][-1] * (f + 1) / (2.0 * FPS), fit=f >= 2.0 * FPS)
        put(img, {"phase": "speed"})
    jc = int(np.argmin(np.abs(d["x_cell"] - PROBE)))
    i_max = int(np.argmax(-(1 - d["alpha_N"][:, jc] - d["alpha_G"][:, jc])))
    for i in range(i_max + 1):  # carousel only
        put(cube(d, i), {"phase": "shrink", "stamp": f"{i} s"}, 3)
    meta = {"fps": FPS, "frames": info, "front_mm_per_min": v}
    (out / "frames.json").write_text(json.dumps(meta))
    print(f"[csd3d] draft 4: {k} frames -> {out}; front {v:.2f} mm/min", flush=True)


def main():
    d = load(sys.argv[1])
    if sys.argv[2] == "stills4":
        stills4(d, sys.argv[3])
        return
    if sys.argv[2] == "frames4":
        frames4(d, Path(sys.argv[3]), *(sys.argv[4:5]))
        return
    if sys.argv[2] == "stills3":
        stills3(d, sys.argv[3])
        return
    if sys.argv[2] == "frames3":
        frames3(d, Path(sys.argv[3]), *(sys.argv[4:5]))
        return
    if sys.argv[2] == "stills":
        stills(d, sys.argv[3])
    elif sys.argv[2] == "stills2":
        stills2(d, sys.argv[3])
    elif sys.argv[2] == "frames2":
        frames2(d, Path(sys.argv[3]))
    else:
        frames(d, Path(sys.argv[3]))


if __name__ == "__main__":
    main()

"""Frames for the cortical-network card (Gjerde et al., J Math Biol 2024):
the paper's Sect. 3.3 / Fig. 4 setup on the image-based network of 1 mm^3 of
mouse cortex (Goirand, Le Borgne & Lorthois, Nat Commun 2021, Harvard
Dataverse doi 10.7910/DVN/QJDUUA, CC0; from Blinder et al. 2013), from the run
with the dataset's own labels: the arterioles pulsate (eps = 0.1, 1 Hz),
capillaries and venules have fixed walls (cortex_run.py -> results/cortex/
cortex_labels.npz).

What is drawn is computed: the model's network of lines (one straight line
per graph edge, as solved), coloured by the mean speed in each cross-section,
|q| / A (A the annulus at rest, R2 = 3 R1), on a log scale; and the net volume
in through two boundary ends, integrated over the forcing time (graphnics
advances it by (T - dt)/(n - 2) per step; cortex_net.py).

Phases (panel frames, 1080 x 1080):
  cortex   the network alone, zoomed to fill the panel, the last BEATS
           computed heartbeats (the video's card)
  cortexB  the network coloured by the peak speed over the last heartbeat,
           above the net volume in through the arterial end with the largest
           flux and the venous end with the largest flux, over 15 heartbeats
  cortexC  the network with the two ends marked, over the same heartbeats
           as cortex

Usage: imported by tree_frames.py (phase "cortex");
       python cortex_frames.py options <out dir> [workers]
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pyvista as pv
from cortex_net import forcing_times
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
VIRIDIS = matplotlib.colormaps["viridis"]
LOG_CLIM = (-1.0, 2.0)  # log10 of the mean speed in um/s: 0.1 ... 100
ART_COL = "#e0605a"  # the arterial end (the paper's Fig. 4: red)
VEN_COL = "#8fd3e8"  # the venous end
WIDTH = {3: 9.0, 2: 4.0, 0: 2.0}  # screen px: arterioles, venules, capillaries
BEATS = 1  # heartbeats shown in "cortex"
CREDIT = (
    "Network of Goirand, Le Borgne & Lorthois,",
    "Nat Commun 2021, after Blinder et al., 2013",
)
N = {"cortex": 150, "cortexB": 120, "cortexC": 150}

_d = {}


def data():
    if "u" in _d:
        return _d
    d = np.load(HERE / "results/cortex/cortex_labels.npz")
    q = d["q_edge"].astype(float)  # mm^3/s along u -> v, per graph edge
    r1 = d["r1"]
    area = np.pi * ((3 * r1) ** 2 - r1**2)  # mm^2, the annulus at rest
    freq, steps = float(d["freq"]), int(d["steps"])
    tf, dt, s = forcing_times(q.shape[0], steps / freq)
    inflow, bt, bnd = d["inflow"].astype(float), d["bnd_type"], d["bnd"]
    amp = inflow[:, -steps:].max(axis=1) - inflow[:, -steps:].min(axis=1)
    ends = {}
    for ty, name in ((3, "art"), (2, "ven")):
        idx = np.flatnonzero(bt == ty)
        ends[name] = int(idx[np.argmax(amp[idx])])
    # net volume in (nL) since t = 0, in forcing time; dt / s: solver time
    # per unit of forcing time
    vol = {}
    for name, k in ends.items():
        row = inflow[k]
        g = np.r_[0.0, np.cumsum(0.5 * (row[1:] + row[:-1]) * np.diff(tf))]
        vol[name] = g * (dt / s) * 1e3
    _d.update(
        pos=d["pos"].astype(float),
        E=d["edges"],
        etype=d["etype"],
        u=np.abs(q) / area[None, :] * 1e3,  # um/s
        tf=tf,
        freq=freq,
        steps=steps,
        ends={k: int(bnd[v]) for k, v in ends.items()},
        vol=vol,
    )
    return _d


def speed_at(t):
    """|q| / A (um/s) on every edge at forcing time t (linear in time)."""
    d = data()
    tf = d["tf"]
    k = int(np.clip(np.searchsorted(tf, t) - 1, 0, len(tf) - 2))
    w = (t - tf[k]) / (tf[k + 1] - tf[k])
    return (1 - w) * d["u"][k] + w * d["u"][k + 1]


def plotter(size):
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    return pl


def camera(pl, dist=2.55):
    """From the side, a little above the brain surface (z = 0, the top of
    the screen): depth runs down."""
    d = data()
    f = 0.5 * (d["pos"].min(axis=0) + d["pos"].max(axis=0))
    a, e = np.radians(-58.0), np.radians(16.0)
    view = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), -np.sin(e)])
    pl.camera.focal_point = tuple(f)
    pl.camera.position = tuple(f + dist * view)
    pl.camera.up = (0, 0, -1)
    pl.camera.view_angle = 30
    pl.renderer.ResetCameraClippingRange()
    return f, view


def network(pl, values):
    """The model's network of lines, one straight line per graph edge as
    solved, coloured by log10 of the speed; arterioles widest."""
    d = data()
    lv = np.log10(np.maximum(values, 10 ** LOG_CLIM[0]))
    for ty in (0, 2, 3):  # capillaries first, arterioles on top
        m = d["etype"] == ty
        E = d["E"][m]
        lines = pv.PolyData(d["pos"], lines=np.c_[np.full(len(E), 2), E].ravel())
        lines.cell_data["v"] = lv[m]
        pl.add_mesh(
            lines,
            scalars="v",
            cmap=VIRIDIS,
            clim=LOG_CLIM,
            line_width=WIDTH[ty],
            render_lines_as_tubes=True,
            show_scalar_bar=False,
        )


def ends(pl):
    d = data()
    for name, col in (("art", ART_COL), ("ven", VEN_COL)):
        pl.add_mesh(
            pv.Sphere(radius=0.024, center=d["pos"][d["ends"][name]]),
            color=col,
            smooth_shading=True,
        )


def screen(pl, xyz):
    from vtkmodules.vtkRenderingCore import vtkCoordinate

    c = vtkCoordinate()
    c.SetCoordinateSystemToWorld()
    c.SetValue(*map(float, xyz))
    x, y = c.GetComputedDoubleDisplayValue(pl.renderer)
    return x, pl.window_size[1] - y


def shot(pl):
    pl.render()
    return Image.fromarray(pl.screenshot(None, return_img=True))


def overlay(img, texts=(), lines=(), size=26, rings=()):
    """Labels, straight leader lines / scale bars and rings round the marked
    ends, drawn 3x supersampled (lines about 3 px wide)."""
    ss = 3
    ov = Image.new("RGBA", (img.width * ss, img.height * ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    ft = ImageFont.truetype(FONT, size * ss)
    for (x, y), col in rings:
        r = 15
        dr.ellipse(
            [((x - r) * ss, (y - r) * ss), ((x + r) * ss, (y + r) * ss)],
            outline=col,
            width=3 * ss,
        )
    for (x0, y0), (x1, y1), col in lines:
        dr.line([(x0 * ss, y0 * ss), (x1 * ss, y1 * ss)], fill=col, width=3 * ss)
    for text, (x, y), anchor, col in texts:
        dr.text((x * ss, y * ss), text, font=ft, fill=col, anchor=anchor)
    ov = ov.resize(img.size, Image.LANCZOS)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def arteriole_mark(pl):
    """A point on a pulsating arteriole for the label: of the arteriole
    edges at mid depth, the one furthest left on screen."""
    d = data()
    m = np.flatnonzero(d["etype"] == 3)
    mid = d["pos"][d["E"][m]].mean(axis=1)
    keep = (mid[:, 2] > 0.35) & (mid[:, 2] < 0.6)
    xy = np.array([screen(pl, p) for p in mid[keep]])
    W = pl.window_size[0]
    ok = (xy[:, 0] > 340) & (xy[:, 0] < W - 40)
    if ok.any():  # the leftmost with room for the label on its left
        cand = xy[ok]
        return cand[np.argmin(cand[:, 0])]
    return xy[np.argmin(xy[:, 0])]


def scene(values, size, dist=2.55, show_ends=True):
    """The network render with the two ends and the arterioles labelled, and
    a 200 um scale bar at the focal depth."""
    d = data()
    pl = plotter(size)
    network(pl, values)
    if show_ends:
        ends(pl)
    f, view = camera(pl, dist)
    img = shot(pl)
    right = np.cross(np.array([0.0, 0.0, -1.0]), view)
    right /= np.linalg.norm(right)
    a = np.array(screen(pl, f))
    b = np.array(screen(pl, f + 0.2 * right))
    n = float(np.linalg.norm(b - a))
    xa = {k: screen(pl, d["pos"][d["ends"][k]]) for k in ("art", "ven")}
    xart = arteriole_mark(pl)
    pl.close()
    W, H = size
    y = H - 46
    grey = (220, 220, 220, 255)
    texts = [("200 µm", (W - 60 - n / 2, y + 14), "ma", grey)]
    lines = [((W - 60 - n, y), (W - 60, y), grey)]
    rings = []
    for k, text, col, (lx, ly) in (
        ("art", "arterial end", (224, 96, 90, 255), (150, -10)),
        ("ven", "venous end", (143, 211, 232, 255), (70, -45)),
    ):
        if not show_ends:
            break
        x, yy = xa[k]
        rings.append(((x, yy), col))
        side = 1 if x + lx + 8 + 15 * len(text) < W - 20 else -1  # room right?
        tx, ty = x + side * lx, max(yy + ly, 22)
        lines.append(((x + side * 16, yy + 16 * np.sign(ly) * 0.6), (tx, ty), col))
        texts.append((text, (tx + side * 8, ty), "lm" if side > 0 else "rm", col))
    x, yy = xart
    if x > 340:  # room on the left for the label
        lines.append(((x - 10, yy), (x - 80, yy), grey))
        texts.append(("pulsating arterioles", (x - 88, yy), "rm", grey))
    else:  # or on the right
        lines.append(((x + 10, yy), (x + 80, yy), grey))
        texts.append(("pulsating arterioles", (x + 88, yy), "lm", grey))
    return overlay(img, texts, lines, rings=rings)


def note(img, text):
    """The time note, top left of the panel (as the other doors' stamps), and
    the data credit, small, under it."""
    img = overlay(img, [(text, (40, 34), "lm", (205, 205, 205, 255))], size=26)
    grey = (165, 165, 165, 255)
    return overlay(
        img, [(t, (40, 70 + 24 * j), "lm", grey) for j, t in enumerate(CREDIT)], size=19
    )


def curves(t_now, t0, t1, size=(1080, 380)):
    """Net volume in through the two ends since t0 (nL), drawn up to t_now."""
    import matplotlib.pyplot as plt

    d = data()
    tf = d["tf"]
    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100, facecolor="black")
    ax = fig.add_axes([0.14, 0.24, 0.8, 0.7], facecolor="black")
    m = (tf >= t0) & (tf <= t_now)
    for name, col in (("art", ART_COL), ("ven", VEN_COL)):
        v = d["vol"][name]
        v0 = np.interp(t0, tf, v)
        x = np.r_[t0, tf[m], t_now] - t0
        y = np.r_[v0, v[m], np.interp(t_now, tf, v)] - v0
        ax.plot(x, y, color=col, lw=2.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#888888")
    ax.tick_params(colors="#bbbbbb", labelsize=17)
    ax.set_xlim(0, t1 - t0)
    ax.set_ylim(-0.3, 0.3)
    ax.set_xlabel("time (s)", color="#cccccc", fontsize=19)
    ax.set_ylabel("net volume in (nL)", color="#cccccc", fontsize=19)
    ax.axhline(0, color="#555555", lw=1)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return img


def window():
    d = data()
    t1 = d["tf"][-1]
    return t1 - BEATS / d["freq"], t1


def cortex_frame(i):
    """The network alone, zoomed to fill the panel; the last computed
    heartbeat over the 4 s card (slowed down 4x), the speed interpolated
    linearly in time between the 25 computed steps (smoothness only, no
    information added); no plot, no end markers."""
    t0, t1 = window()
    t = t0 + (t1 - t0) * i / (N["cortex"] - 1)
    img = Image.new("RGB", (1080, 1080), "black")
    img.paste(scene(speed_at(t), (1080, 970), dist=2.35, show_ends=False), (0, 110))
    return note(img, "one heartbeat, slowed down 4×"), {"phase": "cortex"}


def cortexB_frame(i):
    """The peak speed over the last heartbeat on the network, still; below,
    the two ends' net volume over 15 heartbeats after the first, drawn
    3x faster than real time."""
    d = data()
    tf = d["tf"]
    m = tf >= tf[-1] - 1 / d["freq"]
    peak = d["u"][m].max(axis=0)
    t0, t1 = 1.0, 16.0
    t = t0 + (t1 - t0) * min(1.0, i / (0.85 * (N["cortexB"] - 1)))
    img = Image.new("RGB", (1080, 1080), "black")
    img.paste(scene(peak, (1080, 590), dist=2.6), (0, 110))
    img.paste(curves(t, t0, t1), (0, 700))
    return note(img, "peak speed in a heartbeat"), {"phase": "cortexB"}


def cortexC_frame(i):
    t0, t1 = window()
    t = t0 + (t1 - t0) * i / (N["cortexC"] - 1)
    img = Image.new("RGB", (1080, 1080), "black")
    img.paste(scene(speed_at(t), (1080, 970), dist=2.35), (0, 110))
    return note(img, "four heartbeats, slowed down 1.25×"), {"phase": "cortexC"}


MAKE = {"cortex": cortex_frame, "cortexB": cortexB_frame, "cortexC": cortexC_frame}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def options(out, workers=3):
    """Frames of all three phases (cortex, cortexB, cortexC), for stills."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, k = [], 0
    for phase in MAKE:
        for i in range(N[phase]):
            jobs.append((phase, i, out / f"f{k:04d}.png"))
            k += 1
    with Pool(workers) as pool:
        info = pool.map(job, jobs, chunksize=4)
    (out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
    print("wrote", k, "frames to", out)


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        ph = sys.argv[2]
        MAKE[ph](round(float(sys.argv[3]) * (N[ph] - 1)))[0].save(sys.argv[4])
    elif sys.argv[1] == "options":
        options(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)

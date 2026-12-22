"""Cards on what changes the tracer's way, each its own phase in
results/frames/<phase>/ (the composer's per-phase layout).

  pvsnet      the tracer in the periarterial network only (rose), baseline
              (cardiac pulsations) above faster flow (low-frequency
              vasomotion in addition), the same front view; time flowing 0 -> 6 h,
              then a short hold
  strongflow  the fluid and the brain tissue on sagittal and coronal planes
              (the paper's Fig. 5F-H layout), baseline against faster flow,
              no network; time flowing 0 -> 24 h, then a short hold; the tissue per
              volume of tissue (compartments.tissue_bulk) on its own scale
              (TISSUE_TOP); XMAS64_STRONG=discs for the alternative:
              the paper's Fig. 5C-D: the tracer in a small disc of tissue
              and fluid cut across an artery (the slice's normal along the
              artery, 13.3 mm radius, as detail_plot.py), its perivascular
              space as an annulus and the artery as a grey disc; baseline
              (top) and strong vasomotion (bottom); two sites (SITES, the
              paper's MCA-R and MCA2-R by default); 0 -> 6 h with stops at
              2, 4 and 6 h, as card 3; each compartment in its map
              (compartments.py, option C: the fluid gold, the brain ember orange,
              around the arteries rose); under each disc, the first arrival
              there (c > 0.1 mmol/l, the paper's FTA) once reached
  widepvs     the paper's Figs. 6-7: the arterial network coloured by how
              much later the tracer first arrives (c > 0.1 mmol/l) in wider
              perivascular spaces (LargePVS, outer radius 3 R) than in
              normal ones (modelA-strongVM), both with high perivascular
              flow; labels at the MCA and MCA2 sites (fig67_fta.json); a
              line for Fig. 6 (a 100x more permeable perivascular wall)
  amounts     the paper's Fig. 2E: the tracer in each compartment over 24 h,
              % of the 0.5 mmol injected: in the fluid around the brain, in
              the ventricles, around the vessels (arteries, veins and the
              unresolved continuations), in the brain, and gone from the
              head; baseline solid, strong vasomotion dashed

Data: results/extract3/compartments.json (the runs' mean_concentrations.yml
totals, mol, every 120 s; the brain's amount is the extracellular one, as
the paper's); the ventricles from the 3D extracts (results/extract3/
<model>_3d.npz) integrated over the cells labelled 3 and 4 in
results/extract/standard.h5 (each cell: its volume times the mean of its
vertices' CSF-side values; the same sum over all CSF labels matches the runs'
CSF total to 0.1 %); the network concentrations of results/extract/ and
results/extract_fig67/ (every 120 s).

Usage: python pvs_effects.py frames <root> [--phase a,b|all] [--workers N]
       python pvs_effects.py preview <phase> <frac> <out.png>
       python pvs_effects.py sheet <strongflow|amounts> <out.jpg>
"""

import argparse
import json
import os
from pathlib import Path

import compartments as CM
import finale3 as G3
import finale4 as F4
import h5py
import matplotlib
import numpy as np
import pyvista as pv
import transport_frames as T
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
P = T.P
SS = T.SS
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
INJECTED = 5e-4  # mol: the 0.5 mmol injected (the runs' total peaks at it)
N = {"pvsnet": 225, "strongflow": 210, "widepvs": 120, "amounts": 150}
# the door's compartment maps, option C of compartments.py (read there, so a
# tuned map comes through on the next render)
_C = CM.TRIPLES["C"]
MAPS = {
    "csf": CM.MAPS[_C["csf"]],
    "par": CM.MAPS[_C["tissue"]],
    "pvs": CM.MAPS[_C["pvs"]],
}
NAMES = {"csf": "in the fluid", "pvs": "around the arteries", "par": "in the brain"}
MODEL_NAMES = ("baseline", "faster flow")  # modelA, modelA-strongVM (T.MODELS)
MODEL_WHAT = (  # what drives the net flow along the arteries in each run
    "cardiac pulsations",
    "low-frequency vasomotion in addition to cardiac pulsations",
)
# the tissue's colour scale top, per volume of tissue (mmol/l): the grid's
# choice in compartments.py when there is one, else the paper's own
# (overview_plot.py: mako 0-0.05 mmol/l for the tissue)
TISSUE_TOP = getattr(
    CM, "TISSUE_TOP", float(os.environ.get("XMAS64_TISSUE_TOP", "0.1"))
)
GREY = (150, 150, 150)
LIGHT = (225, 225, 225)


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def ease(x):
    return T.ease(x)


def hm(hours, sign=False):
    m = round(abs(hours) * 60)
    s = ("+" if hours >= 0 else "−") if sign else ""
    return f"{s}{m // 60}:{m % 60:02d}"


# --- card A: the discs across the arteries ------------------------------------------

POINTS = {  # the paper's label points (scripts/label_arteries.py), m
    "MCA-R": (0.0975131, 0.110452, 0.0626856),
    "MCA-L": (0.063242, 0.115508, 0.0613588),
    "MCA2-R": (0.127254, 0.118198, 0.0756301),
    "MCA2-L": (0.0360319, 0.114267, 0.0717319),
}
SITE_NAMES = {
    "MCA-R": "middle cerebral artery",
    "MCA-L": "middle cerebral artery, left",
    "MCA2-R": "its M2 branch",
    "MCA2-L": "M2 branch, left",
}
SITES = tuple(os.environ.get("XMAS64_SITES", "MCA-R,MCA2-R").split(","))
R_DISC = 4e-2 / 3  # m: detail_plot.py clips the slice to this radius
STOPS = (2.0, 4.0, 6.0)  # h, as card 3
HOLD = 18  # frames per stop (0.6 s)
INSET = os.environ.get("XMAS64_INSET", "0") == "1"  # the brain's amount below
DISC = 330  # px: one disc's diameter
COLS = (365, 755)  # disc centres, x
ROWS = (345, 715)  # disc centres, y
_S = {}


def stopgo(i, n, stops, hold=HOLD):
    """Stop-go over n frames: an eased move to each stop, then hold frames on
    it (the stamp reads the stop exactly while it holds)."""
    seg = n // len(stops)
    move = seg - hold
    k = min(i // seg, len(stops) - 1)
    j = i - k * seg
    t0 = 0.0 if k == 0 else stops[k - 1]
    if j >= move:
        return stops[k]
    return t0 + (stops[k] - t0) * ease(j / (move - 1))


def flowing(i, n, t_end, hold=HOLD):
    """Time flowing steadily from 0 to t_end over the first n - hold frames,
    then held on t_end (the cards after card 3 flow, without stops)."""
    move = n - hold
    return t_end if i >= move - 1 else t_end * i / (move - 1)


def hours(t_h):
    """The ticker: whole hours."""
    return f"{int(t_h + 1e-9)} h"


def strong_time(i):
    t_end = (STRONG_STOPS if STYLE == "planes" else STOPS)[-1]
    return flowing(i, N["strongflow"], t_end)


def neighbours():
    d = T.data()
    if "nb" not in _S:
        seg = np.asarray(d["lines"]).reshape(-1, 3)[:, 1:]
        nb = [[] for _ in range(len(d["pts"]))]
        for a, b in seg:
            nb[a].append(b)
            nb[b].append(a)
        _S["nb"] = nb
    return _S["nb"]


def site(label):
    """The network vertex nearest the label point, the artery's direction there
    (as detail_plot.py: towards the first neighbour), its radius, and the
    tissue and fluid within the disc around it (sub-grids with their full-grid
    point ids)."""
    if label in _S:
        return _S[label]
    d = T.data()
    p0 = np.array(POINTS[label])
    v = int(np.argmin(np.linalg.norm(d["pts"] - p0, axis=1)))
    p = d["pts"][v]
    nb = neighbours()[v]
    n = p - d["pts"][nb[0]] if len(nb) == 1 else d["pts"][nb[0]] - d["pts"][nb[-1]]
    n = n / np.linalg.norm(n)
    G = G3.grid()
    subs = {}
    for region in ("csf", "par"):
        g = G[region]
        near = np.linalg.norm(np.asarray(g.points) - p, axis=1) < 1.4 * R_DISC
        s = g.extract_points(near, adjacent_cells=True)
        gid = np.asarray(g.point_data["vtkOriginalPointIds"])
        s.point_data["gid"] = gid[np.asarray(s.point_data["vtkOriginalPointIds"])]
        subs[region] = s
    up = np.array([0.0, 0.0, 1.0]) - n[2] * n
    if np.linalg.norm(up) < 0.2:
        up = np.array([0.0, 1.0, 0.0]) - n[1] * n
    _S[label] = {"v": v, "p": p, "n": n, "r": float(d["r"][v]), "subs": subs, "up": up}
    return _S[label]


def disc_image(label, k, t_h, ratio=2.0):
    """The disc across the artery at label, model k, t_h: the tissue and fluid
    on the slice in their maps, the perivascular annulus in its map, the
    artery grey."""
    s = site(label)
    p, n, r = s["p"], s["n"], s["r"]
    pl = T.plotter(DISC, DISC)
    ctx = {"csf": F4.CTX_CSF, "par": F4.CTX_TISSUE}
    for region in ("csf", "par"):
        sub = s["subs"][region]
        sub.point_data["c"] = G3.field(region, k, t_h)[sub.point_data["gid"]]
        sl = sub.slice(normal=n, origin=p)
        if sl.n_points == 0:
            continue
        sl.point_data["dist"] = np.linalg.norm(np.asarray(sl.points) - p, axis=1)
        sl = sl.clip_scalar(scalars="dist", value=R_DISC, invert=True)
        if sl.n_points == 0:
            continue
        sl.point_data["rgb"] = CM.rgb_over(
            sl.point_data["c"], ctx[region], MAPS[region]
        )
        pl.add_mesh(sl, scalars="rgb", rgb=True, lighting=False)
    c_pvs = float(np.clip(T.conc_at(k, t_h)[s["v"]], 0, F4.CLIM[1]))
    col = tuple(int(x) for x in CM.rgb_over([c_pvs], F4.CTX_TUBE, MAPS["pvs"])[0])
    eps = 2e-5 * n
    ann = pv.Disc(center=p + eps, inner=r, outer=ratio * r, normal=n, c_res=120)
    pl.add_mesh(ann, color=col, lighting=False)
    pl.add_mesh(
        pv.Disc(center=p + 2 * eps, inner=0, outer=r, normal=n, c_res=120),
        color="#2b2e33",
        lighting=False,
    )
    for rad, colour in ((ratio * r, "#9aa0a8"), (R_DISC * 0.997, "#55595f")):
        ring = pv.Polygon(
            center=p + 3 * eps, radius=rad, normal=n, n_sides=180, fill=False
        )
        pl.add_mesh(ring, color=colour, line_width=1.6 * SS, lighting=False)
    pl.enable_parallel_projection()
    cam = pl.camera
    cam.focal_point = tuple(p)
    cam.position = tuple(p + 0.1 * n)
    cam.up = tuple(s["up"])
    cam.parallel_scale = R_DISC * 1.02
    pl.renderer.ResetCameraClippingRange()
    img = T.shot(pl)
    # outside the disc: black
    yy, xx = np.mgrid[:DISC, :DISC]
    out = (xx - DISC / 2 + 0.5) ** 2 + (yy - DISC / 2 + 0.5) ** 2 > (DISC / 2 - 1) ** 2
    a = np.asarray(img).copy()
    a[out] = 0
    return Image.fromarray(a)


def arrivals():
    if "fta" not in _S:
        m = json.loads((HERE / "results/extract/metrics.json").read_text())
        _S["fta"] = {
            (k, lab): m[name][f"{lab}_fta"] / 3600
            for k, name in enumerate(T.MODELS)
            for lab in POINTS
        }
    return _S["fta"]


def legend(img, shown, x0=60, y0=None):
    """Thin stacked bars, one 0-2+ mmol/l axis (as compartments.legend, no title)."""
    d = ImageDraw.Draw(img)
    f = font(24)
    w, h, gap = 260, 12, 30
    y = (P - 40 - gap * len(shown)) if y0 is None else y0
    for key in shown:
        cm = MAPS[key]
        for i in range(w):
            col = tuple(int(255 * v) for v in cm(i / (w - 1))[:3])
            d.line([(x0 + i, y), (x0 + i, y + h)], fill=col)
        d.rectangle([x0, y, x0 + w, y + h], outline=(110, 110, 110))
        d.text((x0 + w + 14, y - 8), NAMES[key], font=f, fill=LIGHT)
        y += gap
    for t, xx in (("0", x0), ("1", x0 + w / 2 - 7), ("2+ mmol/l", x0 + w - 26)):
        d.text((xx, y - 10), t, font=f, fill=(180, 180, 180))


def brain_inset(img, t_h, box=(640, 905, 1040, 1060)):
    """The brain's amount over 24 h, % of the injected, both runs (sheet option)."""
    import matplotlib.pyplot as plt

    a = amounts()
    x0, y0, x1, y1 = box
    fig = plt.figure(
        figsize=((x1 - x0) / 100, (y1 - y0) / 100), dpi=200, facecolor="black"
    )
    ax = fig.add_axes([0.12, 0.25, 0.8, 0.62], facecolor="black")
    col = MAPS["par"](1.0)
    for k, ls in ((0, "-"), (1, (0, (4, 3)))):
        t, y = a["t"], a["models"][k]["par"]
        sel = t <= max(t_h, 0.01)
        ax.plot(t[sel], y[sel], color=col, lw=1.6, ls=ls)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 25)
    for sd in ("top", "right"):
        ax.spines[sd].set_visible(False)
    for sd in ("left", "bottom"):
        ax.spines[sd].set_color("#555555")
    ax.tick_params(colors="#999999", labelsize=6, length=2)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_title(
        "in the brain, % of the dose", color="#cccccc", fontsize=6.5, loc="left"
    )
    fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    img.paste(im.resize((x1 - x0, y1 - y0), Image.LANCZOS), (x0, y0))


# the paper's Fig. 5F-H: sagittal and coronal planes through its overview
# point (overview_plot.py, as the grid card), baseline against faster flow
STYLE = os.environ.get("XMAS64_STRONG", "planes")  # or "discs" (Fig. 5C-D)
PLANES = (("sagittal", (1, 0, 0), "yz"), ("coronal", (0, 1, 0), "xz"))
ORIGIN = np.array([0.0836, 0.092, 0.1])
SLAB = 0.0025  # m: arteries within this distance of a plane are drawn on it
CELL, CELL_GAP, CELL_X0, CELL_Y0 = 360, 40, 160, 182
T_MAX = 24.0  # h: the time steps kept on the planes
STRONG_STOPS = (
    6.0,
    12.0,
    24.0,
)  # h: the fluid and the brain differ most; the last ends the card


def planes():
    """Each plane's two slices (fluid, tissue), sliced once with every saved
    step to T_MAX of both runs attached; the network segments near each
    plane; one view extent for all."""
    if "planes" in _S:
        return _S["planes"]
    G = G3.grid()
    steps = [j for j, t in enumerate(G["t"]) if t <= T_MAX + 0.2]
    d = T.data()
    net = pv.PolyData(np.asarray(d["pts"], float), lines=d["lines"])
    out, extent = {"steps": steps, "t": G["t"][steps]}, 0.0
    for name, normal, _ in PLANES:
        nv = np.array(normal, float)
        for region in ("csf", "par"):
            src = G[region].copy(deep=False)
            ids = np.asarray(G[region].point_data["vtkOriginalPointIds"])
            for k in (0, 1):
                arr = G["models"][k][region]
                for j in steps:
                    src.point_data[f"c{k}_{j}"] = np.nan_to_num(
                        arr[j].astype(np.float32)[ids], nan=0.0
                    )
            sl = G3.above(src.slice(normal=nv, origin=ORIGIN))
            out[(name, region)] = sl
            b = np.array(sl.bounds).reshape(3, 2)
            extent = max(extent, float(np.ptp(b, axis=1).max()))
        near = np.abs((np.asarray(net.points) - ORIGIN) @ nv) < SLAB
        out[(name, "net")] = net.extract_points(
            near, adjacent_cells=False, include_cells=True
        )
    out["extent"] = extent
    _S["planes"] = out
    return out


def plane_value(sl, k, t_h, steps, ts):
    j = int(np.clip(np.searchsorted(ts, t_h) - 1, 0, len(ts) - 2))
    w = float(np.clip((t_h - ts[j]) / (ts[j + 1] - ts[j]), 0, 1))
    a = np.asarray(sl.point_data[f"c{k}_{steps[j]}"])
    b = np.asarray(sl.point_data[f"c{k}_{steps[j + 1]}"])
    return (1 - w) * a + w * b


def plane_image(name, k, t_h, network=False):
    pp = planes()
    nv = np.array({n: v for n, v, _ in PLANES}[name], float)
    view = {n: vw for n, _, vw in PLANES}[name]
    pl = T.plotter(CELL, CELL)
    ctx = {"csf": F4.CTX_CSF, "par": F4.CTX_TISSUE}
    for region in ("csf", "par"):
        sl = pp[(name, region)].copy(deep=False)
        c = plane_value(sl, k, t_h, pp["steps"], pp["t"])
        if region == "par":  # per volume of tissue, on the tissue's own scale
            c = CM.tissue_bulk(c) / TISSUE_TOP * F4.CLIM[1]
        sl.point_data["rgb"] = CM.rgb_over(c, ctx[region], MAPS[region])
        pl.add_mesh(sl, scalars="rgb", rgb=True, lighting=False)
    pl.camera_position = view
    pl.enable_parallel_projection()
    cam = pl.camera
    centre = np.array(pp[(name, "csf")].center) * (1 - nv) + ORIGIN * nv
    cam.focal_point = tuple(centre)
    toward = np.array(cam.position) - np.array(cam.focal_point)
    toward /= np.linalg.norm(toward)
    cam.parallel_scale = 0.52 * pp["extent"]
    seg = pp[(name, "net")]
    if network and seg.n_points:
        sg = seg.copy()
        q = np.asarray(sg.points)
        sg.points = q - np.outer((q - ORIGIN) @ nv, nv) + 0.0008 * toward
        vid = np.asarray(sg.point_data["vtkOriginalPointIds"])
        cc = np.clip(T.conc_at(k, t_h), 0, F4.CLIM[1])[vid]
        sg.point_data["rgb"] = CM.rgb_over(cc, F4.CTX_TUBE, MAPS["pvs"])
        pl.add_mesh(
            sg,
            scalars="rgb",
            rgb=True,
            line_width=2.2 * SS,
            render_lines_as_tubes=True,
            lighting=False,
        )
    pl.renderer.ResetCameraClippingRange()
    return T.shot(pl)


def scales_legend(img, rows, x0=60, y0=None):
    """Thin bars, each with its own scale: rows of (map key, label, top text)."""
    d = ImageDraw.Draw(img)
    f = font(24)
    w, h, gap = 240, 12, 36
    y = (P - 30 - gap * len(rows)) if y0 is None else y0
    for key, label, top in rows:
        cm = MAPS[key]
        for i in range(w):
            col = tuple(int(255 * v) for v in cm(i / (w - 1))[:3])
            d.line([(x0 + i, y), (x0 + i, y + h)], fill=col)
        d.rectangle([x0, y, x0 + w, y + h], outline=(110, 110, 110))
        d.text((x0 - 26, y - 8), "0", font=f, fill=(180, 180, 180))
        d.text((x0 + w + 12, y - 8), f"{top}  {label}", font=f, fill=LIGHT)
        y += gap


def planes_frame(t_h):
    """Two columns (baseline, faster flow) x two planes (sagittal, coronal):
    the fluid and the tissue (per volume of tissue, its own scale)."""
    img = Image.new("RGB", (P, P))
    d = ImageDraw.Draw(img)
    f = font(28)
    for k, (title, _) in enumerate(NET_HEADS):  # as the network card, no subline
        x = CELL_X0 + k * (CELL + CELL_GAP)
        d.text(
            (x + CELL / 2 - f.getlength(title) / 2, CELL_Y0 - 40),
            title,
            font=f,
            fill=LIGHT,
        )
        for r, (name, _, _) in enumerate(PLANES):
            y = CELL_Y0 + r * (CELL + 10)
            img.paste(plane_image(name, k, t_h), (x, y))
    rows = (
        ("csf", "in the fluid", "2+ mmol/l"),
        ("par", "in the brain tissue", f"{TISSUE_TOP:g}+ mmol/l"),
    )
    scales_legend(img, rows, x0=90, y0=P - 92)
    return img


def strongflow_frame(i, sites=None, t_h=None, style=None):
    """Baseline against faster flow, time flowing 0 -> 24 h: the planes
    (default), or 0 -> 6 h for the discs across two arteries."""
    t_h = strong_time(i) if t_h is None else t_h
    if (style or STYLE) == "planes":
        img = planes_frame(t_h)
        return img, {
            "phase": "strongflow",
            "stamp": hours(t_h),
            "t_ms": round(t_h * 3.6e6),
        }
    return discs_frame(t_h, sites)


def discs_frame(t_h, sites=None):
    """Two rows (baseline, faster flow) x two sites (the paper's Fig. 5C-D)."""
    sites = sites or SITES
    img = Image.new("RGB", (P, P))
    d = ImageDraw.Draw(img)
    fta = arrivals()
    for c, lab in enumerate(sites):
        cx = COLS[c]
        name = SITE_NAMES[lab]
        d.text(
            (cx - font(26).getlength(name) / 2, 150), name, font=font(26), fill=LIGHT
        )
        for k in (0, 1):
            cy = ROWS[k]
            disc = disc_image(lab, k, t_h)
            img.paste(disc, (cx - DISC // 2, cy - DISC // 2))
            a = fta[(k, lab)]
            txt = f"arrived at {hm(a)} h" if t_h >= a else "not yet arrived"
            colour = LIGHT if t_h >= a else (120, 120, 120)
            f = font(22)
            d.text(
                (cx - f.getlength(txt) / 2, cy + DISC // 2 + 6),
                txt,
                font=f,
                fill=colour,
            )
    for k, row in enumerate(MODEL_NAMES):
        f = font(26)
        w = int(f.getlength(row)) + 8
        tile = Image.new("RGBA", (w, 40), (0, 0, 0, 0))
        ImageDraw.Draw(tile).text((4, 4), row, font=f, fill=LIGHT)
        tile = tile.rotate(90, expand=True)
        img.paste(tile, (COLS[0] - DISC // 2 - 52, ROWS[k] - tile.height // 2), tile)
    legend(img, ("csf", "pvs", "par"), x0=60 if not INSET else 40)
    if INSET:
        brain_inset(img, t_h)
    return img, {
        "phase": "strongflow",
        "stamp": hours(t_h),
        "t_ms": round(t_h * 3.6e6),
    }


# --- the network card: the tracer along the arteries only ----------------------------

NET_STOPS = (
    2.0,
    4.0,
    6.0,
)  # h (the card flows to the last): the share of the network reached, baseline /
# faster: 9 / 16 % at 2 h, 21 / 56 % at 4 h, 35 / 83 % at 6 h (c > 0.1 mmol/l)
# 9 h: 51 / 89 %, 12 h: 64 / 84 % (the faster run already clearing)
NET_END = float(os.environ.get("XMAS64_NET_END", "12"))  # h: the card flows to this
NET_HEADS = (  # above each run: what drives its net flow along the arteries
    ("cardiac pulsations", None),
    ("low-frequency vasomotion", "in addition to cardiac pulsations"),
)
NET_W, NET_H = 515, 560  # px: each run's view, side by side


def net_view(k, t_h):
    """The periarterial network of run k at t_h, coloured by its
    concentration (rose over grey), from the front."""
    tb = G3.above(T.tube("artery")).copy()
    vid = np.asarray(tb.point_data["vid"]).astype(int)
    c = np.clip(T.conc_at(k, t_h), *F4.CLIM)[vid]
    tb.point_data["rgb"] = CM.rgb_over(c, F4.CTX_TUBE, MAPS["pvs"])
    pl = T.plotter(NET_W, NET_H)
    pl.add_mesh(tb, scalars="rgb", rgb=True, smooth_shading=True)
    d = T.data()
    pts = d["pts"][d["pts"][:, 2] > G3.Z_CUT]
    pl.enable_parallel_projection()
    centre = 0.5 * (pts.min(axis=0) + pts.max(axis=0))  # the box's centre
    T.camera(pl, centre, 0.5, 0.0)
    width = max(float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 2])) * NET_W / NET_H)
    pl.camera.parallel_scale = 0.5 * width * NET_H / NET_W * 1.04
    pl.renderer.ResetCameraClippingRange()
    return T.shot(pl)


def pvsnet_frame(i):
    """Cardiac pulsations beside low-frequency vasomotion in addition, the
    network only, time flowing 0 -> NET_END."""
    t_h = flowing(i, N["pvsnet"], NET_END)
    img = Image.new("RGB", (P, P))
    d = ImageDraw.Draw(img)
    f, g = font(30), font(23)
    for k, (head, sub) in enumerate(NET_HEADS):
        x = 20 + k * (NET_W + 10)
        cx = x + NET_W / 2
        d.text((cx - f.getlength(head) / 2, 150), head, font=f, fill=LIGHT)
        if sub:
            d.text((cx - g.getlength(sub) / 2, 192), sub, font=g, fill=GREY)
        img.paste(net_view(k, t_h), (x, 270))
    scales_legend(img, (("pvs", "around the arteries", "2+ mmol/l"),), x0=90, y0=P - 56)
    return img, {"phase": "pvsnet", "stamp": hours(t_h), "t_ms": round(t_h * 3.6e6)}


# --- card B: wider perivascular spaces ------------------------------------------------

DELAY_MAX = 6.0  # h: the delay colour scale's top (6+); per vertex the delay
# grows downstream (median 3.6 h, 95th percentile 13 h; 630 vertices reach
# 0.1 mmol/l with normal but not with wider spaces in 24 h: counted to 24 h)
# the delay map: grey (no change) to teal to pale mint; teal is free in this
# door (the brain takes ember orange) and stays apart from the net-flow navy/ice
DELAY_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "delay", ["#4a4f57", "#1f6f78", "#2fa9a3", "#8fe0c8", "#e6fff4"]
)
WIDE_LABELS = ("MCA2-L", "MCA2-R", "MCA-L", "MCA-R")


def delays():
    """Per network vertex: the first arrival (c > 0.1 mmol/l) with wider
    perivascular spaces minus with normal ones, both with high flow, h; NaN
    where neither arrives in 24 h."""
    if "delay" in _S:
        return _S["delay"]

    def fta(path):
        z = np.load(path)
        c, t = z["c_art"], z["art_t"]
        above = c > T.C_LO
        return np.where(above.any(0), t[np.argmax(above, 0)] / 3600, np.nan)

    normal = fta(HERE / "results/extract/modelA-strongVM.npz")
    wide = fta(HERE / "results/extract_fig67/LargePVS.npz")
    late = np.where(np.isnan(wide) & ~np.isnan(normal), 24.0 - normal, wide - normal)
    _S["delay"] = late
    _S["ftas"] = (normal, wide)
    return late


def label_delays():
    d = json.loads((HERE / "results/fig67_fta.json").read_text())
    out = {}
    for lab in POINTS:
        k = f"{lab}_fta"
        out[lab] = (d["LargePVS"][k] - d["modelA-strongVM"][k]) / 3600
    perm = max(
        abs(d["modelB2-100"][f"{lab}_fta"] - d["modelA-strongVM"][f"{lab}_fta"]) / 3600
        for lab in ("BA", "MCA-R", "MCA-L", "MCA2-R", "MCA2-L", "ACA-A2", "ACA-A3")
    )
    return out, perm


def widepvs_frame(i):
    """The network coloured by the later arrival, revealed, turning a little;
    labels at the MCA sites; the Fig. 6 line."""
    x = i / (N["widepvs"] - 1)
    late = delays()
    tb = G3.above(T.tube("artery")).copy()
    vid = np.asarray(tb.point_data["vid"]).astype(int)
    dl = late[vid]
    a = ease((x - 0.05) / 0.35)
    base = np.array(matplotlib.colors.to_rgb(F4.CTX_TUBE))
    col = DELAY_CMAP(np.clip(np.nan_to_num(dl, nan=0.0) / DELAY_MAX, 0, 1))[:, :3]
    rgb = (1 - a) * base + a * col
    tb.point_data["rgb"] = (255 * rgb).astype(np.uint8)
    d = T.data()
    pl = T.plotter(P, P)
    pial = d["pial"]
    pl.add_mesh(pial, color="#8a8f99", opacity=0.07, smooth_shading=True)
    pl.add_mesh(tb, scalars="rgb", rgb=True, smooth_shading=True)
    pts = d["pts"][d["pts"][:, 2] > G3.Z_CUT]
    focal = pts.mean(axis=0)
    span = float(np.ptp(pts, axis=0).max())
    az = 12.0 * (x - 0.5)  # from the front (+y is anterior), a slow turn
    T.camera(pl, focal + np.array([0, 0, -0.004]), 2.45 * span, az)
    # project the label points before the shot closes the plotter
    pl.render()
    ren = pl.renderer
    xy = {}
    for lab in WIDE_LABELS:
        ren.SetWorldPoint(*POINTS[lab], 1.0)
        ren.WorldToDisplay()
        dx, dy, _ = ren.GetDisplayPoint()
        xy[lab] = (dx / SS, P - dy / SS)
    img = T.shot(pl)
    dr = ImageDraw.Draw(img)
    lab_d, perm = label_delays()
    b = ease((x - 0.45) / 0.2)
    if b > 0:
        f = font(30, bold=True)
        for lab in WIDE_LABELS:
            px, py = xy[lab]
            txt = f"{hm(lab_d[lab], sign=True)} h"
            w = f.getlength(txt)
            tx = px + (24 if px > P / 2 else -24 - w)
            ty = py - 50
            fill = tuple(int(b * v) for v in (235, 235, 235))
            dr.line(
                [(px, py), (tx + (0 if px > P / 2 else w), ty + 18)], fill=fill, width=2
            )
            dr.text((tx + 2, ty + 2), txt, font=f, fill=(0, 0, 0))
            dr.text((tx, ty), txt, font=f, fill=fill)
    c = ease((x - 0.6) / 0.2)
    if c > 0:
        f = font(24)
        line = (
            "A 100× more permeable perivascular wall instead: arrivals at the "
            f"main arteries shift by at most {round(perm * 60)} min."
        )
        lines = [line[: line.index("arrivals")].strip(), line[line.index("arrivals") :]]
        for j, txt in enumerate(lines):
            dr.text(
                (P - 40 - f.getlength(txt), P - 92 + 32 * j),
                txt,
                font=f,
                fill=tuple(int(c * v) for v in (200, 200, 200)),
            )
    return img, {"phase": "widepvs"}


# --- card C: the amounts ---------------------------------------------------------------

SERIES = (  # key, label, colour
    ("gone", "gone from the head", "#9a9a9a"),
    ("csf", "fluid around the brain", None),
    ("par", "brain", None),
    ("pvs", "around the vessels", None),
    ("ven", "ventricles", "#96dcf5"),
)


def ventricles(model):
    """The amount in the ventricles (mol) at the 3D extracts' times (h)."""
    with h5py.File(HERE / "results/extract/standard.h5", "r") as h:
        pts = h["MeshFunction/0/mesh/geometry"][:]
        tets = h["MeshFunction/0/mesh/topology"][:].astype(np.int64)
        lab = h["MeshFunction/0/values"][:, 0]
    sel = np.isin(lab, (3, 4))
    t4 = tets[sel]
    a, b, c, d = (pts[t4[:, i]] for i in range(4))
    vol = np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6
    z = np.load(HERE / f"results/extract3/{model}_3d.npz")
    cv = np.nan_to_num(z["c_csf"].astype(np.float64))
    amount = cv[:, t4].mean(axis=2) @ vol
    return z["t"] / 3600, np.clip(amount, 0, None)


def amounts():
    """% of the injected per compartment, both runs, on the runs' 120 s grid."""
    if "amounts" in _S:
        return _S["amounts"]
    comp = json.loads((HERE / "results/extract3/compartments.json").read_text())
    out = {"models": []}
    for model in T.MODELS:
        c = comp[model]
        t = np.array(c["ctot_CSF"]["t"]) / 3600
        tot = {k[5:]: np.array(v["v"]) for k, v in c.items() if k.startswith("ctot_")}
        tv, av = ventricles(model)
        ven = np.interp(t, tv, av)
        pct = 100 / INJECTED
        s = {
            "csf": pct * (tot["CSF"] - ven),
            "ven": pct * ven,
            "pvs": pct * (tot["PVS artery"] + tot["PVS vein"] + tot["Tips"]),
            "par": pct * tot["parenchyma"],
        }
        # the dose enters over the first 2 h (a hat-shaped influx, configfiles/
        # modelA.yml), so "gone" counts from what has entered so far: the
        # running maximum of the total in the head (100 % by 1.97 h)
        inside = sum(s.values())
        s["gone"] = np.clip(np.maximum.accumulate(inside) - inside, 0, None)
        out["t"] = t
        out["models"].append(s)
    _S["amounts"] = out
    return out


def colour(key):
    for k, _, c in SERIES:
        if k == key and c:
            return c
    return MAPS[key](0.92)


def amounts_frame(i, dashed=True):
    """One plot, 0-24 h: each compartment's share of the dose; the lines drawn
    up to the moment, then held with their final values."""
    import matplotlib.pyplot as plt

    a = amounts()
    t = a["t"]
    frac = min(1.0, (i / (N["amounts"] - 1)) / 0.8)
    t_now = 24.0 * ease(frac) if frac < 1 else 24.0
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(P / 100, P / 100), dpi=200, facecolor="black")
    ax = fig.add_axes([0.10, 0.12, 0.49, 0.76], facecolor="black")
    sel = t <= max(t_now, 1e-6)
    ends = []
    for key, label, _ in SERIES:
        col = colour(key)
        y0 = a["models"][0][key]
        ax.plot(t[sel], y0[sel], color=col, lw=3.0, solid_capstyle="round")
        if dashed:
            y1 = a["models"][1][key]
            ax.plot(t[sel], y1[sel], color=col, lw=1.6, ls=(0, (3, 2.5)), alpha=0.9)
        if sel.any():
            ax.plot(t[sel][-1], y0[sel][-1], "o", color=col, ms=6)
            ends.append([y0[sel][-1], label, col, a["models"][1][key][sel][-1]])
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100 %"])
    for sd in ("top", "right"):
        ax.spines[sd].set_visible(False)
    for sd in ("left", "bottom"):
        ax.spines[sd].set_color("#555555")
    ax.tick_params(colors="#9a9a9a", labelsize=16, length=4)
    ax.set_xlabel("hours after it reached the head", color="#9a9a9a", fontsize=17)
    ax.set_title(
        "share of the 0.5 mmol injected", color="#9a9a9a", fontsize=17, loc="left"
    )
    # the labels at the lines' ends, nudged apart
    ends.sort(key=lambda e: e[0])
    pos = []
    for y, *_ in ends:
        pos.append(max(y, pos[-1] + 6.5) if pos else y)
    for (y, label, col, y1), py in zip(ends, pos):
        txt = f"{label}  {y:.0f} %"
        if dashed:
            txt += f"  ({y1:.0f})"
        ax.annotate(
            txt,
            xy=(t_now, y),
            xytext=(24.6, py),
            textcoords="data",
            color=col,
            fontsize=15,
            va="center",
            annotation_clip=False,
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.6, "alpha": 0.5}
            if abs(py - y) > 2
            else None,
        )
    if dashed:
        fig.text(0.10, 0.935, "—  baseline", color="#dddddd", fontsize=17)
        fig.text(
            0.32, 0.935, "- -  faster flow (in brackets)", color="#dddddd", fontsize=17
        )
    fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return im.resize((P, P), Image.LANCZOS), {"phase": "amounts"}


# the baseline's traces, built up one group at a time, each whole 0-24 h curve
# fading in at once: the fluid around the brain and the ventricles, then the
# perivascular spaces, the brain, and what has been cleared
STAGES = (("csf", "ven"), ("pvs",), ("par",), ("gone",))
STAGE_EVERY, STAGE_FADE = 30, 12  # frames: one group per second, 0.4 s fade
BUILD_LABELS = {"gone": "cleared from the head"}


def amounts_build(i):
    """The baseline alone: each compartment's share of the dose over 0-24 h,
    the whole curve at once, group after group (STAGES), then held."""
    import matplotlib.pyplot as plt

    a = amounts()
    t = a["t"]
    m = a["models"][0]
    alpha = {}
    for k, keys in enumerate(STAGES):
        for key in keys:
            alpha[key] = ease((i - k * STAGE_EVERY) / STAGE_FADE)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(P / 100, P / 100), dpi=200, facecolor="black")
    ax = fig.add_axes([0.10, 0.12, 0.49, 0.76], facecolor="black")
    labels = {k: BUILD_LABELS.get(k, lab) for k, lab, _ in SERIES}
    ends = sorted((float(m[k][-1]), k) for k in alpha)  # all ends, so no label jumps
    pos = []
    for y, _ in ends:
        pos.append(max(y, pos[-1] + 6.5) if pos else y)
    for (y, key), py in zip(ends, pos):
        al = alpha[key]
        if al <= 0:
            continue
        col = colour(key)
        ax.plot(t, m[key], color=col, lw=3.0, alpha=al, solid_capstyle="round")
        ax.plot(t[-1], y, "o", color=col, ms=6, alpha=al)
        ax.annotate(
            f"{labels[key]}  {y:.0f} %",
            xy=(24.0, y),
            xytext=(24.6, py),
            textcoords="data",
            color=col,
            alpha=al,
            fontsize=15,
            va="center",
            annotation_clip=False,
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.6, "alpha": 0.5 * al}
            if abs(py - y) > 2
            else None,
        )
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0", "25", "50", "75", "100 %"])
    for sd in ("top", "right"):
        ax.spines[sd].set_visible(False)
    for sd in ("left", "bottom"):
        ax.spines[sd].set_color("#555555")
    ax.tick_params(colors="#9a9a9a", labelsize=16, length=4)
    ax.set_xlabel("hours after it reached the head", color="#9a9a9a", fontsize=17)
    ax.set_title(
        "share of the 0.5 mmol injected", color="#9a9a9a", fontsize=17, loc="left"
    )
    fig.canvas.draw()
    im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return im.resize((P, P), Image.LANCZOS), {"phase": "amounts"}


# --- frames, previews, sheets -----------------------------------------------------------

MAKE = {
    "pvsnet": pvsnet_frame,
    "strongflow": strongflow_frame,
    "widepvs": widepvs_frame,
    "amounts": amounts_build,  # amounts_frame: both runs drawn over time
}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(root, only=("all",), workers=3):
    """Render the given phases into <root>/<phase>/ (f*.png cleared and
    written again; frames.json rewritten only when it changes)."""
    from multiprocessing import Pool

    todo = list(MAKE) if "all" in only else list(only)
    unknown = [p for p in todo if p not in MAKE]
    if unknown:
        raise SystemExit(f"no phase {unknown}; phases: {', '.join(MAKE)}")
    T.data()
    if "strongflow" in todo:
        G3.grid()
        if STYLE == "planes":
            planes()
        else:
            for lab in SITES:
                site(lab)
            arrivals()
    if "widepvs" in todo:
        delays()
    if {"widepvs", "pvsnet"} & set(todo):
        T.tube("artery")
    if {"amounts", "strongflow"} & set(todo):
        amounts()
    root = Path(root)
    for phase in todo:
        out = root / phase
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("f*.png"):
            f.unlink()
        jobs = [(phase, i, out / f"f{i:04d}.png") for i in range(N[phase])]
        with Pool(workers) as pool:
            info = pool.map(job, jobs, chunksize=4)
        meta = json.dumps({"fps": 30, "frames": info})
        old = out / "frames.json"
        if not old.exists() or old.read_text() != meta:
            old.write_text(meta)
        print(f"wrote {len(info)} frames to {out}")


def sheet(kind, out):
    """Versions side by side: strongflow (sites x times, with and without the
    inset) or amounts (with and without the faster-flow lines)."""
    global INSET
    tiles = []
    if kind == "strongflow":
        for t_h in (2.0, 4.0, 6.0):
            img, _ = strongflow_frame(0, t_h=t_h, style="planes")
            tiles.append((img, f"1 planes (Fig. 5F-H, default) · {t_h:.0f} h"))
        for sites, tag in ((("MCA-R", "MCA2-R"), "2"), (("MCA2-R", "MCA2-L"), "3")):
            img, _ = strongflow_frame(0, sites=sites, t_h=4.0, style="discs")
            tiles.append((img, f"{tag} discs (Fig. 5C-D) {', '.join(sites)} · 4 h"))
        INSET = True
        img, _ = strongflow_frame(0, sites=("MCA-R", "MCA2-R"), t_h=6.0, style="discs")
        tiles.append((img, "2 with the brain's amount below · 6 h"))
        INSET = False
    else:
        for dashed, tag in (
            (True, "with faster flow dashed (default)"),
            (False, "baseline only"),
        ):
            img, _ = amounts_frame(N["amounts"] - 1, dashed=dashed)
            tiles.append((img, tag))
    cols = 3 if len(tiles) > 2 else 2
    rows = (len(tiles) + cols - 1) // cols
    s = 700
    sheet_img = Image.new("RGB", (cols * (s + 10), rows * (s + 60)), (40, 40, 40))
    d = ImageDraw.Draw(sheet_img)
    for j, (img, tag) in enumerate(tiles):
        x, y = (j % cols) * (s + 10), (j // cols) * (s + 60)
        sheet_img.paste(img.resize((s, s), Image.LANCZOS), (x, y + 50))
        d.text((x + 10, y + 12), tag, font=font(26), fill=(235, 235, 235))
    sheet_img.save(out, quality=88)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    fr = sub.add_parser("frames")
    fr.add_argument("root")
    fr.add_argument("--phase", default="all")
    fr.add_argument("--workers", type=int, default=3)
    pr = sub.add_parser("preview")
    pr.add_argument("phase")
    pr.add_argument("frac", type=float)
    pr.add_argument("out")
    sh = sub.add_parser("sheet")
    sh.add_argument("kind", choices=("strongflow", "amounts"))
    sh.add_argument("out")
    a = ap.parse_args()
    pv.OFF_SCREEN = True
    if a.cmd == "frames":
        frames(a.root, a.phase.split(","), a.workers)
    elif a.cmd == "preview":
        img, info = MAKE[a.phase](round(a.frac * (N[a.phase] - 1)))
        img.save(a.out)
        print(info)
    else:
        sheet(a.kind, a.out)


if __name__ == "__main__":
    main()

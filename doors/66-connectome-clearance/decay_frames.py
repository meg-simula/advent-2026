"""Clearance-decay frames: the computed clearance lambda_i(t) of the
published model (Eq. 1b, "a reduction in the local clearance rate in the
presence of misfolded proteins"), from results/decay_runs.npz
(decay_runs.py): the uniform reference (0.40 lambda_crit) beside the clinical
pattern (same mean).

  a  two columns (same everywhere | clinical pattern), protein above and
     clearance below, side views, 0-60 model years in 210 frames (7 s)
  b  clearance per model year over time, entorhinal and last regions,
     uniform dashed vs clinical pattern solid
  c  two columns, clearance on the connectome at years 0, 25 and 40

Colour bars: protein as the spread card (relative protein concentration,
0-1); clearance in absolute units (per model year, 0-0.41), so the uneven
start and the decay share one scale.

  a1 the decay card: the clinical pattern only, protein above and
     clearance below, one column, 210 frames (7 s)

Usage: python decay_frames.py <a|a1|b|c> <out_dir> [workers]
"""

import json
import os
import sys
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "../../render"))
import braak_frames as B
import connectome_frames as F

import compose_door as CD

RUNS = os.path.join(HERE, "results", "decay_runs.npz")
P = F.P
LAM_COLORS = ["#161a24", "#2a3554", "#2b5a88", "#1c9a93", "#86de8a", "#fff8b0"]
LAM_CMAP = LinearSegmentedColormap.from_list("lam", LAM_COLORS)
LAM_CLIM = (0.0, 0.41)
LAM_CB = {
    "colors": LAM_COLORS,
    "clim": list(LAM_CLIM),
    "label": "clearance per model year",
    "lo": "0",
    "mid": "0.2",
    "hi": "0.41",
}
P_CB = {
    "colors": ["#2b2f36", "#5b1a2e", "#b83a2b", "#f08a24", "#ffe08a"],
    "clim": [0, 1],
    "label": "relative protein concentration",
    "lo": "0",
    "mid": "0.5",
    "hi": "1",
}
A_N, YEARS = 210, 60.0
A_ROW, C_ROW = 360, 255
_G = {}


def side(values, cmap, clim, size, zoom=1.45):
    """The connectome from the left, points coloured by the computed field."""
    coords, ok, e = _G["coords"], _G["ok"], _G["e"]
    pl = F.scene(coords, ok, e, size)
    cloud = pv.PolyData(coords[ok].astype(float))
    cloud["v"] = values[ok]
    pl.add_mesh(
        cloud,
        scalars="v",
        cmap=cmap,
        clim=clim,
        point_size=11,
        render_points_as_spheres=True,
        show_scalar_bar=False,
    )
    c = np.nanmean(coords[ok], 0)
    pl.camera.position = c + np.array([-330.0, 0.0, -60.0])
    pl.camera.up = (0, 0, 1)
    pl.camera.focal_point = c
    pl.reset_camera()
    pl.camera.zoom(zoom)
    pl.render()
    img = pl.screenshot(return_img=True)
    pl.close()
    return Image.fromarray(img)


def text(img, s, xy, size, color, anchor="center"):
    f = CD.font(size)
    x = xy[0] - (f.getlength(s) / 2 if anchor == "center" else 0)
    y = xy[1] - size * 0.6
    d = ImageDraw.Draw(img)
    d.text((x + 2, y + 2), s, font=f, fill=(0, 0, 0))
    d.text((x, y), s, font=f, fill=color)


def at(field, year):
    t = _G["t"]
    j = np.searchsorted(t, year)
    if j == 0:
        return field[:, 0].astype(float)
    w = (year - t[j - 1]) / (t[j] - t[j - 1])
    return (1 - w) * field[:, j - 1] + w * field[:, j]


def frame_a(args):
    k, out = args
    d, cap = _G["d"], _G["cap"]
    year = YEARS * k / (A_N - 1)
    img = Image.new("RGB", (P, P))
    for col, key in enumerate(("uni", "cli")):
        x = col * 540
        img.paste(
            side(at(d[f"P_{key}"], year) / cap, F.CONC, (0, 1), (540, A_ROW)), (x, 80)
        )
        img.paste(
            side(at(d[f"LAM_{key}"], year), LAM_CMAP, LAM_CLIM, (540, A_ROW)),
            (x, 80 + A_ROW + 10),
        )
    text(img, "same everywhere", (270, 40), 28, CD.LIGHT)
    text(img, "clinical pattern", (810, 40), 28, CD.LIGHT)
    text(img, f"year {year:.0f}", (540, 40), 34, CD.WHITE)
    text(img, "protein", (24, 100), 24, CD.GREY, "left")
    text(img, "clearance", (24, 100 + A_ROW + 10), 24, CD.GREY, "left")
    for cb, x in ((P_CB, 40), (LAM_CB, 580)):
        bar = CD.colorbar(cb, 26, 440)
        img.paste(bar, (x, P - bar.height - 90))
    img.save(out)
    return k


A1_HALF, A1_ZOOM = 430, 1.75


def frame_a1(args):
    """The decay card: the clinical pattern only, protein
    above and clearance below, as large as the panel allows."""
    k, out = args
    d, cap = _G["d"], _G["cap"]
    year = YEARS * k / (A_N - 1)
    img = Image.new("RGB", (P, P))
    img.paste(
        side(at(d["P_cli"], year) / cap, F.CONC, (0, 1), (P, A1_HALF), A1_ZOOM), (0, 0)
    )
    img.paste(
        side(at(d["LAM_cli"], year), LAM_CMAP, LAM_CLIM, (P, A1_HALF), A1_ZOOM),
        (0, A1_HALF),
    )
    text(img, "protein", (960, 34), 28, CD.LIGHT)
    text(img, "clearance", (945, A1_HALF + 34), 28, CD.LIGHT)
    for cb, x in ((P_CB, 40), (LAM_CB, 580)):
        bar = CD.colorbar(cb, 26, 440)
        img.paste(bar, (x, P - bar.height - 90))
    img.save(out)
    return k


def render_b(out):
    d = np.load(RUNS)
    t = d["t"]
    fig, ax = B.axes((0.14, 0.12, 0.8, 0.70))
    ax.set_xlim(0, 70)
    ax.set_ylim(0, 0.45)
    ax.set_ylabel("mean clearance per model year", color="#cfcfcf")
    for s, name, txy in (
        (1, "entorhinal cortex", (20.0, 0.40)),
        (6, "the last regions", (41.0, 0.22)),
    ):
        yu, yc = d[f"lam{s}_uni"], d[f"lam{s}_cli"]
        ax.plot(t, yu, color=B.UNI_C, lw=3, ls=(0, (5, 3)))
        ax.plot(t, yc, color=B.PAT_C, lw=4)
        hu = t[np.argmax(yu <= 0.5 * yu[0])]
        hc = t[np.argmax(yc <= 0.5 * yc[0])]
        B.label(
            ax,
            f"{name}\nhalved at {hu:.1f} → {hc:.1f} years",
            (hc, 0.5 * yc[0]),
            txy,
            B.PAT_C,
            size=20,
        )
    ax.plot(
        [], [], color=B.UNI_C, lw=3, ls=(0, (5, 3)), label="same clearance everywhere"
    )
    ax.plot([], [], color=B.PAT_C, lw=4, label="clinical pattern, same mean")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        frameon=False,
        labelcolor="#e0e0e0",
        fontsize=21,
    )
    for line in ax.lines:  # the 15 % protein line of B.axes does not belong here
        if line.get_linestyle() == ":":
            line.remove()
    fig.savefig(out, facecolor="black")
    plt.close(fig)


def render_c(out):
    d = _G["d"]
    img = Image.new("RGB", (P, P))
    text(img, "same everywhere", (270, 40), 28, CD.LIGHT)
    text(img, "clinical pattern", (810, 40), 28, CD.LIGHT)
    for r, year in enumerate((0.0, 25.0, 40.0)):
        y0 = 70 + r * (C_ROW + 8)
        for col, key in enumerate(("uni", "cli")):
            img.paste(
                side(at(d[f"LAM_{key}"], year), LAM_CMAP, LAM_CLIM, (540, C_ROW), 1.5),
                (col * 540, y0),
            )
        text(img, f"year {year:.0f}", (24, y0 + 20), 26, CD.WHITE, "left")
    bar = CD.colorbar(LAM_CB, 26, 440)
    img.paste(bar, (40, P - bar.height - 70))
    img.save(out)


def init():
    d = np.load(RUNS)
    _G.update(
        d={k: d[k] for k in d.files},
        t=d["t"],
        cap=float(d["capacity"]),
        coords=d["coords"],
        ok=np.isfinite(d["coords"]).all(1),
        e=F.top_edges(None),
    )


def main():
    mode, out_dir = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    os.makedirs(out_dir, exist_ok=True)
    phase = {"a": "decay_a", "a1": "decay", "b": "decay_b", "c": "decay_c"}[mode]
    if mode == "a1":
        jobs = [(k, os.path.join(out_dir, f"f{k:04d}.png")) for k in range(A_N)]
        with Pool(workers, initializer=init) as pool:
            for _ in pool.imap_unordered(frame_a1, jobs):
                pass
        frames = [
            {"phase": phase, "stamp": f"year {YEARS * k / (A_N - 1):.0f}"}
            for k in range(A_N)
        ]
    elif mode == "a":
        jobs = [(k, os.path.join(out_dir, f"f{k:04d}.png")) for k in range(A_N)]
        with Pool(workers, initializer=init) as pool:
            for _ in pool.imap_unordered(frame_a, jobs):
                pass
        frames = [{"phase": phase}] * A_N
    elif mode == "b":
        render_b(os.path.join(out_dir, "f0000.png"))
        frames = [{"phase": phase}]
    else:
        init()
        render_c(os.path.join(out_dir, "f0000.png"))
        frames = [{"phase": phase}]
    with open(os.path.join(out_dir, "frames.json"), "w") as f:
        json.dump({"fps": 30, "frames": frames}, f)
    print(f"{mode}: {len(frames)} frames in {out_dir}")


if __name__ == "__main__":
    main()

"""Frames from bundle_data.py's npz (the eX3 runs of the authors'
run_3D_axonbundle.py: (1b) KNP-EMI, axons B and C, i.e. the eight around
the centre, stimulated; 0-50 ms). Computed fields only:

  pot     the cross-section at x = 200 um, 0.1-8 ms (the first
          volley): the intracellular potential inside the axons, the
          membrane potential on their membranes (rings) and the
          extracellular potential in the gaps (uV); every 0.1 ms
  sec     the cross-section at x = 200 um (the paper's Fig. 7-8 position):
          the ECS mesh triangles coloured by the computed ECS K+, each
          axon's membrane coloured by its computed membrane potential (a
          ring); every 0.2 ms
  block   the same section as the front of a 3.75 um long block of the
          bundle, the axons running back inside it (true scale)
  bundle  all nine axons along their whole 400 um, coloured by the computed
          membrane potential (mean over each axon's membrane per x position);
          the length is shortened (LEN_SCALE) and said so on the card

Usage: python bundle_frames.py <data.npz> frames <out dir> [workers] [phases]
       python bundle_frames.py <data.npz> still <phase> <t_ms> <out.png>
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
P = 1080
# the lime for K+ of the door on 1 Dec, the calendar's membrane-potential colours
K_CMAP = LinearSegmentedColormap.from_list(
    "lime", ["#1a2606", "#3f6a10", "#7fb81f", "#c6ec5a", "#f4ffd0"]
)
V_CMAP = LinearSegmentedColormap.from_list(
    "v", ["#3a3f73", "#5b3f8f", "#a23b8f", "#e0607e", "#f6a05a", "#fde08b"]
)
# the potentials: phi_e relative to its mean over the section (as the door
# on 6 Dec), in uV, with that door's map; phi_i relative to the same mean, in mV
# (grey, so the membrane's colours stay the membrane potential's)
PHIE_CMAP = matplotlib.colormaps[os.environ.get("D3_PHIE_CMAP", "berlin")]
PHIE_CLIM = (-2.0, 2.0)  # uV: the section's spread is up to ~3 uV, at the spikes
PHII_CMAP = LinearSegmentedColormap.from_list("phii", ["#202028", "#6a6a74", "#f2f2f2"])
INNER_DARK = "#202028"  # the axons' interior when only the membrane is coloured
RING_W = float(os.environ.get("D3_RING_W", "0.02"))  # um, the membrane line's width
K_CLIM = (4.0, 6.2)  # mM: the ECS starts at 4 (Table 1); our run ends at 6.11
V_CLIM = (-75.0, 40.0)  # mV
LEN_SCALE = 80.0  # the 'bundle' view shortens the 400 um length 80x
AXON_POS = [0.6, 0.9, 1.2]
_D = {}


def data():
    if not _D:
        with np.load(sys.argv[1]) as f:
            _D.update({k: f[k] for k in f.files})
    return _D


def plotter():
    pl = pv.Plotter(off_screen=True, window_size=(P, P), border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    return pl


def shot(pl):
    pl.render()
    return Image.fromarray(pl.screenshot(None, return_img=True)).convert("RGB")


def screen(pl, xyz):
    from vtkmodules.vtkRenderingCore import vtkCoordinate

    c = vtkCoordinate()
    c.SetCoordinateSystemToWorld()
    c.SetValue(*map(float, xyz))
    x, y = c.GetComputedDoubleDisplayValue(pl.renderer)
    return x, pl.window_size[1] - y


def axon_index(y, z):
    for i, y0 in enumerate(AXON_POS):
        for j, z0 in enumerate(AXON_POS):
            if y0 - 1e-6 <= y <= y0 + 0.2 + 1e-6 and z0 - 1e-6 <= z <= z0 + 0.2 + 1e-6:
                return 3 * i + j
    return -1


def _pts(a, x=None, lift=0.0):
    """Section coordinates (y, z) -> 3D: flat (x=None: y, z -> screen X, Y;
    lifted by `lift` towards the camera) or in the plane x (moved by `lift`
    in +x, towards the camera of the cut)."""
    if x is None:
        return np.c_[a[:, 0], a[:, 1], np.full(len(a), lift)]
    return np.c_[np.full(len(a), x + lift), a[:, 0], a[:, 1]]


def section_meshes(k, x=None):
    """The ECS section (point data: K+, phi_e) and the axons' interior
    section (point data: phi_i; cell data: each axon's membrane potential, for
    filling the whole axon) at step k."""
    d = data()
    tri = d["sec_tri"]
    ecs = pv.PolyData(_pts(d["sec_yz"], x), np.c_[np.full(len(tri), 3), tri].ravel())
    ecs.point_data["K"] = d["sec_K"][k]
    ecs.point_data["phie"] = d["sec_phie"][k]
    itri = d["isec_tri"]
    iyz = d["isec_yz"]
    ins = pv.PolyData(_pts(iyz, x), np.c_[np.full(len(itri), 3), itri].ravel())
    ins.point_data["phii"] = d["isec_phii"][k]
    cen = iyz[itri].mean(axis=1)
    lab = np.array([axon_index(*c) for c in cen])
    ins.cell_data["V"] = d["axV"][k][lab]
    return ecs, ins


def ring_mesh(k, x=None, w=None):
    """Each axon's membrane in the section as a band of width w (um) centred
    on it, coloured by the computed membrane potential at the membrane's
    vertices there (8 per axon), interpolated along the band."""
    d = data()
    w = RING_W if w is None else w
    yz, lab, V = d["ring_yz"], d["ring_axon"], d["ring_V"][k]
    pts, faces, vals = [], [], []
    for a in range(9):
        idx = np.where(lab == a)[0]
        i, j = divmod(a, 3)
        c = np.array([AXON_POS[i] + 0.1, AXON_POS[j] + 0.1])
        ang = np.arctan2(yz[idx, 1] - c[1], yz[idx, 0] - c[0])
        idx = idx[np.argsort(ang)]
        base = len(pts)
        for v in idx:  # the square's half-width is 0.1 um
            p = yz[v] - c
            pts += [c + p * (0.1 - w / 2) / 0.1, c + p * (0.1 + w / 2) / 0.1]
            vals += [V[v], V[v]]
        m = len(idx)
        for q in range(m):
            i0, i1 = base + 2 * q, base + 2 * ((q + 1) % m)
            faces += [4, i0, i1, i1 + 1, i0 + 1]
    lift = 2e-3
    mesh = pv.PolyData(_pts(np.array(pts), x, lift), np.array(faces))
    mesh.point_data["V"] = np.array(vals, float)
    return mesh


def add_section(pl, k, x=None, edge_alpha=1.0, ecs="K", inner="dark", ring=True):
    """Unlit, so the colours are the colour bars' (no shading on a flat cut).
    ecs: 'K' (extracellular K+) or 'phie' (extracellular potential);
    inner: 'dark' (the membrane alone carries the colour), 'phii' (the
    intracellular potential) or 'V' (the membrane potential filled);
    ring: the membranes coloured by the membrane potential. The mesh edges
    are drawn on top with opacity edge_alpha (0: none)."""
    e_mesh, i_mesh = section_meshes(k, x)
    if ecs == "K":
        pl.add_mesh(
            e_mesh,
            scalars="K",
            cmap=K_CMAP,
            clim=K_CLIM,
            show_scalar_bar=False,
            lighting=False,
        )
    else:
        pl.add_mesh(
            e_mesh,
            scalars="phie",
            cmap=PHIE_CMAP,
            clim=PHIE_CLIM,
            show_scalar_bar=False,
            lighting=False,
        )
    if inner == "phii":
        pl.add_mesh(
            i_mesh,
            scalars="phii",
            cmap=PHII_CMAP,
            clim=V_CLIM,
            show_scalar_bar=False,
            lighting=False,
        )
    elif inner == "V":
        pl.add_mesh(
            i_mesh,
            scalars="V",
            cmap=V_CMAP,
            clim=V_CLIM,
            show_scalar_bar=False,
            lighting=False,
        )
    else:
        pl.add_mesh(i_mesh, color=INNER_DARK, lighting=False)
    if edge_alpha > 0.01:
        # dark edges on the bright lime (K+); light ones on the dark potentials
        cols = ("#0d1206", "#14142a") if ecs == "K" else ("#8a8a8a", "#8a8a8a")
        for m, c in zip((e_mesh, i_mesh), cols):
            e = m.extract_all_edges()
            if x is None:  # just above the flat section
                e.points[:, 2] += 1e-3
            else:  # just in front of the cut face
                e.points[:, 0] += 1e-3
            pl.add_mesh(e, color=c, opacity=edge_alpha, line_width=1.4, lighting=False)
    if ring:
        pl.add_mesh(
            ring_mesh(k, x),
            scalars="V",
            cmap=V_CMAP,
            clim=V_CLIM,
            show_scalar_bar=False,
            lighting=False,
        )


MESH_FADE = 30  # sec frames (6 ms) over which the mesh fades out


def bars(img, k_label="extracellular K⁺ (mM)", v_label="membrane potential (mV)"):
    """Both colour bars along the bottom (K+ left, membrane potential right)."""
    items = []
    if k_label is not None:
        items.append((K_CMAP, k_label, ("4", "5.1", "6.2")))
    if v_label is not None:
        items.append((V_CMAP, v_label, ("−75", "−17.5", "40")))
    return bars_n(img, items, right_align=k_label is None)


PHIE_BAR = (PHIE_CMAP, "extracellular (µV)", ("−2", "0", "2"))
PHII_BAR = (PHII_CMAP, "intracellular (mV)", ("−75", "−17.5", "40"))
VM_BAR = (V_CMAP, "membrane (mV)", ("−75", "−17.5", "40"))


def bars_n(img, items, right_align=False):
    """Colour bars along the bottom, drawn supersampled: two as before
    (400 px, at the edges), three side by side (280 px, 60 px apart and from
    the edges, their end ticks inside each bar so neighbours stay apart)."""
    ss = 3
    w, h = img.size
    ov = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    f = ImageFont.truetype(FONT, 24 * ss)
    fs = ImageFont.truetype(FONT, 22 * ss)
    y = h - 112
    three = len(items) == 3
    if three:
        bw = 280
        xs = [60, (w - bw) // 2, w - 60 - bw]
    else:
        bw = 400
        xs = [60, w - 60 - bw][: len(items)] if not right_align else [w - 60 - bw]
    bh = 22
    for x0, (cmap, lab, ticks) in zip(xs, items):
        dr.text((x0 * ss, (y - 34) * ss), lab, font=f, fill=(235, 235, 235, 255))
        for i in range(bw * ss):
            c = tuple(int(255 * v) for v in cmap(i / (bw * ss - 1))[:3]) + (255,)
            dr.line([((x0 * ss + i), y * ss), ((x0 * ss + i), (y + bh) * ss)], fill=c)
        dr.rectangle(
            [x0 * ss, y * ss, (x0 + bw) * ss, (y + bh) * ss],
            outline=(200, 200, 200, 255),
            width=ss,
        )
        for j, tk in enumerate(ticks):
            tx = (x0 + j * bw / 2) * ss
            dr.text(
                (tx, (y + bh + 6) * ss),
                tk,
                font=fs,
                fill=(200, 200, 200, 255),
                anchor=("la", "ma", "ra")[j] if three else "ma",
            )
    ov = ov.resize((w, h), Image.LANCZOS)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def annotate(img, items, lines=()):
    """Labels (text, x, y, anchor) and leader lines ((x0, y0, x1, y1)), 3 px,
    supersampled."""
    ss = 3
    w, h = img.size
    ov = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    f = ImageFont.truetype(FONT, 28 * ss)
    for x0, y0, x1, y1 in lines:  # a dark edge keeps it legible on pale lime
        seg = [(x0 * ss, y0 * ss), (x1 * ss, y1 * ss)]
        dr.line(seg, fill=(0, 0, 0, 200), width=7 * ss)
        dr.line(seg, fill=(235, 235, 235, 255), width=3 * ss)
    for text, x, y, anchor in items:
        dr.text(
            (x * ss, y * ss),
            text,
            font=f,
            fill=(240, 240, 240, 255),
            anchor=anchor,
            stroke_width=3 * ss,
            stroke_fill=(0, 0, 0, 230),
        )
    ov = ov.resize((w, h), Image.LANCZOS)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def scalebar(img, pl, a, b, label):
    """A straight bar between the screen points of a and b, 3 px,
    supersampled, label below."""
    pa, pb = np.array(screen(pl, a)), np.array(screen(pl, b))
    ss = 3
    w, h = img.size
    ov = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    dr.line([tuple(pa * ss), tuple(pb * ss)], fill=(225, 225, 225, 255), width=4 * ss)
    f = ImageFont.truetype(FONT, 22 * ss)
    mid = (pa + pb) / 2
    dr.text(
        (mid[0] * ss, (mid[1] + 12) * ss),
        label,
        font=f,
        fill=(225, 225, 225, 255),
        anchor="ma",
    )
    ov = ov.resize((w, h), Image.LANCZOS)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def flat_camera(pl):
    """The flat section, square, under the stamp: the section (1.4 um)
    ~760 px tall between the stamp (top) and the colour bars (bottom)."""
    pl.camera_position = "xy"
    pl.enable_parallel_projection()
    pl.camera.focal_point = (1.0, 0.9816, 0.0)
    pl.camera.position = (1.0, 0.9816, 5.0)
    pl.camera.up = (0, 1, 0)
    pl.camera.parallel_scale = 0.995


def sec_frame(k, i=0, n=1):
    """The flat cross-section over 50 ms: extracellular K+ and the membrane
    potential on each axon's membrane (no mesh here; it shows on the
    potentials card before). Options (env): D3_SEC_INNER = dark | phii | V,
    D3_SEC_ECS = K | phie."""
    inner = os.environ.get("D3_SEC_INNER", "dark")
    ecs = os.environ.get("D3_SEC_ECS", "K")
    pl = plotter()
    add_section(pl, k, edge_alpha=0.0, ecs=ecs, inner=inner)
    flat_camera(pl)
    img = shot(pl)
    c = screen(pl, (1.0, 1.0, 0))
    img = scalebar(img, pl, (1.2, 1.80, 0), (1.7, 1.80, 0), "0.5 µm")
    img = annotate(
        img,
        [("central axon", c[0] + 255, c[1] - 255, "ls")],
        [(c[0] + 40, c[1] - 40, c[0] + 245, c[1] - 245)],
    )
    pl.close()
    items = [
        PHIE_BAR
        if ecs == "phie"
        else (K_CMAP, "extracellular K⁺ (mM)", ("4", "5.1", "6.2"))
    ]
    if inner == "phii":
        items.append(PHII_BAR)
    items.append(
        (V_CMAP, "membrane potential (mV)", ("−75", "−17.5", "40"))
        if len(items) == 1
        else VM_BAR
    )
    return bars_n(img, items)


def profile_image(k, width, height, x_lo=None, x_hi=None):
    """The potentials along the line z = 1 um through the middle row of
    axons: the intracellular potential (grey) inside, the extracellular
    potential outside (on the mV scale it is flat at 0; its uV changes show
    in the section), and the jump between them at each membrane, coloured by
    the membrane potential."""
    import matplotlib.pyplot as plt

    d = data()
    on_e = np.abs(d["sec_yz"][:, 1] - 1.0) < 1e-6
    on_i = np.abs(d["isec_yz"][:, 1] - 1.0) < 1e-6
    ye, pe = d["sec_yz"][on_e, 0], 1e-3 * d["sec_phie"][k][on_e]
    yi, pi = d["isec_yz"][on_i, 0], d["isec_phii"][k][on_i]
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="black")
    # the plot's y = 0.3..1.7 um under the section's (x_lo, x_hi in pixels)
    x_lo = 0.13 * width if x_lo is None else x_lo
    x_hi = 0.97 * width if x_hi is None else x_hi
    ax = fig.add_axes(
        [x_lo / width, 0.2, (x_hi - x_lo) / width, 0.74], facecolor="black"
    )
    gaps = [(0.3, 0.6), (0.8, 0.9), (1.1, 1.2), (1.4, 1.7)]
    for lo, hi in gaps:
        m = (ye >= lo - 1e-6) & (ye <= hi + 1e-6)
        o = np.argsort(ye[m])
        ax.plot(ye[m][o], pe[m][o], color="#bfbfbf", lw=4, solid_capstyle="butt")
    for y0 in AXON_POS:
        m = (yi >= y0 - 1e-6) & (yi <= y0 + 0.2 + 1e-6)
        o = np.argsort(yi[m])
        yy, vv = yi[m][o], pi[m][o]
        ax.plot(yy, vv, color="#f2f2f2", lw=4, solid_capstyle="butt")
        for yb, vb in ((yy[0], vv[0]), (yy[-1], vv[-1])):  # the membranes
            ax.plot(
                [yb, yb],
                [0, vb],
                color=V_CMAP((vb - V_CLIM[0]) / (V_CLIM[1] - V_CLIM[0])),
                lw=9,
                solid_capstyle="butt",
            )
    ax.set_xlim(0.3, 1.7)
    ax.set_ylim(-85, 45)
    ax.axhline(0, color="#444444", lw=1, zorder=0)
    ax.set_yticks([-75, 0, 40])
    ax.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.tick_params(colors="#cccccc", labelsize=20, length=0)
    ax.set_ylabel("potential (mV)", color="#dddddd", fontsize=21)
    for y0 in AXON_POS:
        ax.text(
            y0 + 0.1,
            -84,
            "inside",
            color="#cccccc",
            fontsize=17,
            ha="center",
            va="bottom",
        )
    for yc in (0.45, 1.55):
        ax.text(
            yc, -84, "outside", color="#cccccc", fontsize=17, ha="center", va="bottom"
        )
    fig.canvas.draw()
    img = Image.frombuffer(
        "RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()
    ).convert("RGB")
    plt.close(fig)
    return img


def guide_line(img, a, b, col=(232, 215, 171, 255)):
    """A straight champagne line, 3 px, supersampled."""
    ss = 3
    w, h = img.size
    ov = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    dr.line([(a[0] * ss, a[1] * ss), (b[0] * ss, b[1] * ss)], fill=col, width=3 * ss)
    ov = ov.resize((w, h), Image.LANCZOS)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def pot_frame(k, i=0, n=1):
    """The card before the K+ one: the three potentials on the
    section during the first volley. The mesh shows at the start and fades
    out over the first MESH_FADE frames. D3_POT = A (the section, three
    colour bars) | C (the section smaller, with the potentials along its
    middle row below)."""
    ver = os.environ.get("D3_POT", "A")
    a = float(np.clip(1 - i / MESH_FADE, 0, 1))
    pl = plotter()
    add_section(
        pl, k, edge_alpha=0.5 - 0.5 * np.cos(np.pi * a), ecs="phie", inner="phii"
    )
    flat_camera(pl)
    if ver == "C":  # the section higher and smaller
        pl.camera.focal_point = (1.0, 0.62, 0.0)
        pl.camera.position = (1.0, 0.62, 5.0)
        pl.camera.parallel_scale = 1.36
    img = shot(pl)
    img = scalebar(img, pl, (1.2, 1.80, 0), (1.7, 1.80, 0), "0.5 µm")
    if ver == "C":  # a guide line on the middle row, and the potentials along it
        a0, a1 = screen(pl, (0.3, 1.0, 0)), screen(pl, (1.7, 1.0, 0))
        img = guide_line(img, a0, a1)
        pl.close()
        prof = profile_image(k, P, 330, a0[0], a1[0])
        img.paste(prof, (0, P - 112 - 60 - 330))
        return bars_n(img, [VM_BAR, PHIE_BAR])
    pl.close()
    return bars_n(img, [PHII_BAR, VM_BAR, PHIE_BAR])


def block_frame(k, i=0, n=1):
    """The section as the front of a 3.75 um block of the bundle,
    the axons running back inside it; a thin outline marks the block."""
    d = data()
    x0 = float(d["x0"])
    kb = int(np.argmin(np.abs(d["blk_t"] - d["t_ms"][k])))
    pl = plotter()
    add_section(pl, k, x=x0, edge_alpha=1.0)
    mem = pv.PolyData(
        d["mem_xyz"],
        np.c_[np.full(len(d["mem_tri"]), 3), d["mem_tri"]].ravel(),
    )
    mem.point_data["V"] = d["mem_V"][kb]
    pl.add_mesh(
        mem,
        scalars="V",
        cmap=V_CMAP,
        clim=V_CLIM,
        show_scalar_bar=False,
        smooth_shading=False,
        show_edges=True,
        edge_color="#14142a",
        line_width=1.0,
    )
    L = 3.75
    box = pv.Box((x0 - L, x0, 0.3, 1.7, 0.3, 1.7)).extract_feature_edges()
    pl.add_mesh(box, color="#9a9a9a", line_width=2)
    f = np.array([x0 - 0.9 * L / 2, 1.0, 1.0])
    pl.camera.focal_point = tuple(f)
    pl.camera.position = tuple(f + np.array([5.2, 3.0, 2.1]))
    pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = 30
    pl.renderer.ResetCameraClippingRange()
    img = shot(pl)
    img = scalebar(img, pl, (x0, 1.7, 1.75), (x0 - 1.0, 1.7, 1.75), "1 µm")
    pl.close()
    return bars(img)


def bundle_mesh(k):
    """The nine axons along their whole length, shortened LEN_SCALE times,
    coloured by the computed membrane potential per x position."""
    d = data()
    xs = d["along_x"] / LEN_SCALE
    V = d["along_V"][k]
    pts, faces, vals = [], [], []
    n = len(xs)
    for i, y0 in enumerate(AXON_POS):
        for j, z0 in enumerate(AXON_POS):
            a = 3 * i + j
            ring = [(y0, z0), (y0 + 0.2, z0), (y0 + 0.2, z0 + 0.2), (y0, z0 + 0.2)]
            base = len(pts)
            for x in xs:
                for y, z in ring:
                    pts.append((x, y, z))
            vals += list(np.repeat(V[a], 4))
            for s in range(n - 1):
                for c in range(4):
                    p0 = base + 4 * s + c
                    p1 = base + 4 * s + (c + 1) % 4
                    faces += [4, p0, p1, p1 + 4, p0 + 4]
    m = pv.PolyData(np.array(pts, float), np.array(faces))
    m.point_data["V"] = np.array(vals, float)
    return m


def bundle_frame(k, i=0, n=1):
    """The whole bundle, length shortened, seen at an angle."""
    d = data()
    pl = plotter()
    pl.add_mesh(
        bundle_mesh(k),
        scalars="V",
        cmap=V_CMAP,
        clim=V_CLIM,
        show_scalar_bar=False,
        smooth_shading=False,
    )
    xl = d["along_x"][-1] / LEN_SCALE
    f = np.array([xl / 2, 1.0, 1.0])
    pl.camera.focal_point = tuple(f)
    pl.camera.position = tuple(f + np.array([-1.4, -9.0, 4.6]))
    pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = 30
    pl.renderer.ResetCameraClippingRange()
    img = shot(pl)
    pl.close()
    return bars(img, k_label=None)


def ease(t):
    t = float(np.clip(t, 0, 1))
    return 0.5 - 0.5 * np.cos(np.pi * t)


def cut_frame(k, i, n):
    """The transition: the whole bundle at rest, a cut plane sweeping to
    x = 200 um, the far part fading away to reveal the computed section
    there (mesh visible), and the camera turning to face the cut head-on
    (the framing of the flat section that follows)."""
    d = data()
    s = i / max(n - 1, 1)
    xl = d["along_x"][-1] / LEN_SCALE
    xc = float(d["x0"]) / LEN_SCALE
    sweep, reveal, turn = ease(s / 0.4), ease((s - 0.4) / 0.25), ease((s - 0.6) / 0.4)
    pl = plotter()
    kw = {"scalars": "V", "cmap": V_CMAP, "clim": V_CLIM, "show_scalar_bar": False}
    near = bundle_mesh(k).clip_box((0, xc, -1, 3, -1, 3), invert=False)
    far = bundle_mesh(k).clip_box((xc, xl + 1, -1, 3, -1, 3), invert=False)
    pl.add_mesh(near, **kw)
    if reveal < 0.99:
        pl.add_mesh(far, opacity=1 - reveal, **kw)
    xp = 0.25 + (xc - 0.25) * sweep  # the cut plane
    if reveal < 0.99:
        plane = pv.Plane((xp, 1.0, 1.0), (1, 0, 0), 1.7, 1.7)
        pl.add_mesh(plane, color="#e8d7ab", opacity=0.28 * (1 - reveal), lighting=False)
        pl.add_mesh(
            plane.extract_feature_edges(),
            color="#e8d7ab",
            opacity=1 - reveal,
            line_width=3,
        )
    if reveal > 0.01:  # the potentials card's section, at rest:
        # step 1 (0.1 ms), as the potentials are first computed there
        add_section(
            pl, max(k, 1), x=xc + 2e-3, edge_alpha=reveal, ecs="phie", inner="phii"
        )
    # camera: from the bundle view to head-on at the cut (y right, z up)
    f0 = np.array([xl / 2, 1.0, 1.0])
    p0 = f0 + np.array([-1.4, -9.0, 4.6])
    f1 = np.array([xc, 1.0, 1.0])
    p1 = f1 + np.array([3.71, 0.0, 0.0])
    f = f0 + (f1 - f0) * turn
    p = p0 + (p1 - p0) * turn
    pl.camera.focal_point = tuple(f)
    pl.camera.position = tuple(p)
    pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = 30
    pl.renderer.ResetCameraClippingRange()
    img = shot(pl)
    note = 1 - turn
    if note > 0.01:
        img = annotate(img, [("length shortened 80×", 60, 140, "ls")])
    pl.close()
    return bars_n(img, [PHII_BAR, VM_BAR, PHIE_BAR])  # as the potentials card


PHASES = {
    "pot": pot_frame,
    "sec": sec_frame,
    "block": block_frame,
    "bundle": bundle_frame,
    "cut": cut_frame,
}


def render_one(args):
    phase, k, i, n, path = args
    img = PHASES[phase](k, i, n)
    img.save(path)
    return path


def main():
    mode = sys.argv[2]
    d = data()
    t = d["t_ms"]
    if mode == "still":
        phase, t_ms, out = sys.argv[3], float(sys.argv[4]), sys.argv[5]
        k = int(np.argmin(np.abs(t - t_ms)))
        n = 75 if phase == "cut" else 1
        if phase == "pot":  # the mesh at its frame index in the card
            n = 80
        i = int(float(sys.argv[6]) * (n - 1)) if len(sys.argv) > 6 else 0
        PHASES[phase](k, i, n).save(out)
        print(f"{phase} at {t[k]:.1f} ms -> {out}")
        return
    out = Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    phases = sys.argv[5].split(",") if len(sys.argv) > 5 else ["sec"]
    out.mkdir(parents=True, exist_ok=True)
    jobs, info = [], []
    for ph in phases:
        if ph == "bundle":
            steps = list(range(101))
        elif ph == "cut":
            steps = [0] * 75  # at rest, 2.5 s
        elif ph == "pot":
            steps = list(range(1, 81))  # 0.1-8 ms, every step: the first volley
        else:
            steps = list(range(0, len(t), 2))
        for j, k in enumerate(steps):
            p = out / f"f{len(info):04d}.png"
            jobs.append((ph, k, j, len(steps), str(p)))
            info.append({"phase": ph, "step": int(k), "t_ms": float(t[k])})
    with Pool(workers) as pool:
        for i, _ in enumerate(pool.imap(render_one, jobs, chunksize=4)):
            if i % 50 == 0:
                print(f"frame {i}/{len(jobs)}", flush=True)
    (out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
    print(f"wrote {len(info)} frames to {out}")


if __name__ == "__main__":
    main()

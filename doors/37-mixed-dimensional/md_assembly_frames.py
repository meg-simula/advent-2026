"""Daversin-Catty et al., ACM Trans Math Softw 2021, the assembly cards: frames
from the data FEniCS's mixed-dimensional branch produces for the paper's
Example 1 on the mesh of its Figs. 2 and 4 (md_data.py ->
results/assembly/data_n2.json).

Everything drawn as data is DOLFIN's: vertex coordinates and numbers, facets,
cells, the submesh and its vertex and cell maps to the parent mesh,
facet-to-cell connectivity, the dof maps, every local element tensor and the
assembled block matrix (before boundary conditions). Arrows, highlights and
the order of reveal are schematic. New drawings; the paper's figures (arXiv
non-exclusive licence) only inspired the layout.

Phases (1080 x 1080, drawn at 2x and downsampled):
  mesh     vertices, facets and cells appear, then the submesh beside the
           mesh, sliding out of its parent facets, with its vertex and cell
           maps (the paper's Fig. 2 numbers)
  maps     each submesh cell, its parent facet and the two cells on either
           side (the star of Fig. 5)
  local    a cell's element tensor and a submesh cell's coupling tensor
           through its star (zero rows for the vertices off the line; Fig. 6)
  insert   the local tensors added, cell by cell, into the 12 x 12 block
           matrix [A B; B^T 0] at their dofs, ending in the assembled matrix
Usage: python md_assembly_frames.py frames <out_dir>
       python md_assembly_frames.py versions <out_dir>
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
DATA = HERE / "results" / "assembly" / "data_n2.json"
P, SS = 1080, 2
BG = "black"
LINE = "#9aa0a8"
TXT = "#d2d2d2"
WHITE = "#f0f0f0"
# the submesh (a line): the line x = 0.5, its nodes, maps, tensor and coupling
# blocks in champagne; MD_SCHEME=red draws them in Christmas red (#c8364a,
# lightened). The parent mesh and its block stay neutral.
GOLD = "#e0566a" if os.environ.get("MD_SCHEME") == "red" else "#e8d7ab"
BLUE = "#8fb7d6"
CELL = "#24272c"
HI = "#3d4a57"
N = {"mesh": 140, "maps": 140, "local": 120, "insert": 200}
plt.rcParams["font.family"] = "DejaVu Sans"


def load():
    return json.loads(DATA.read_text())


def figure():
    fig = plt.figure(figsize=(P * SS / 200, P * SS / 200), dpi=200, facecolor=BG)
    return fig


def finish(fig):
    fig.canvas.draw()
    img = Image.frombuffer(
        "RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()
    )
    plt.close(fig)
    return img.convert("RGB").resize((P, P), Image.LANCZOS)


def ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


def axes(fig, box, xlim, ylim):
    ax = fig.add_axes(box)
    ax.set_facecolor(BG)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def draw_mesh(
    ax,
    d,
    a_vert=1.0,
    a_facet=1.0,
    a_cell=1.0,
    cell_fill=None,
    facet_hi=(),
    numbers=True,
    lw=1.6,
    fs=11,
):
    X = np.array(d["vertices"])
    cell_fill = cell_fill or {}
    for c, tri in enumerate(d["cells"]):
        col = cell_fill.get(c, CELL)
        ax.add_patch(
            Polygon(X[tri], closed=True, fc=col, ec="none", alpha=a_cell, zorder=1)
        )
    for f, (i, j) in enumerate(d["facets"]):
        hi = f in facet_hi
        ax.plot(
            *X[[i, j]].T,
            color=GOLD if hi else LINE,
            lw=(lw * 2.4 if hi else lw) * SS,
            alpha=a_facet,
            zorder=3 if hi else 2,
            solid_capstyle="round",
        )
    ax.scatter(*X.T, s=(34 * SS) ** 1, c=WHITE, alpha=a_vert, zorder=4, linewidths=0)
    if numbers and a_vert > 0:
        for k, (x, y) in enumerate(X):
            ax.text(
                x - 0.045,
                y + 0.035,
                str(k),
                color=TXT,
                fontsize=fs * SS / 2 * 1.4,
                alpha=a_vert,
                ha="right",
                va="bottom",
                zorder=5,
            )


def draw_sub(ax, d, dx, a=1.0, numbers=True, hi_cell=None, lw=1.6, fs=11):
    S = np.array(d["sub_vertices"]) + [dx, 0]
    for k, (i, j) in enumerate(d["sub_cells"]):
        w = 4.2 if hi_cell == k else 2.6
        ax.plot(
            *S[[i, j]].T,
            color=GOLD,
            lw=w * SS,
            alpha=a,
            zorder=3,
            solid_capstyle="round",
        )
    ax.scatter(*S.T, s=34 * SS, c=GOLD, alpha=a, zorder=4, linewidths=0)
    if numbers:
        for k, (x, y) in enumerate(S):
            ax.text(
                x + 0.05,
                y + 0.035,
                str(k),
                color=GOLD,
                fontsize=fs * SS / 2 * 1.4,
                alpha=a,
                ha="left",
                va="bottom",
                zorder=5,
            )
    return S


def label(ax, x, y, text, color=TXT, size=15, alpha=1.0, ha="left"):
    ax.text(
        x,
        y,
        text,
        color=color,
        fontsize=size * SS / 2 * 1.4,
        alpha=alpha,
        ha=ha,
        va="center",
        zorder=6,
    )


# ---------------------------------------------------------------- phases ----
def frame_mesh(d, t, style="A"):
    """vertices -> facets -> cells -> the submesh (beside, vertex map)"""
    fig = figure()
    if style == "C":
        return frame_mesh_3d(d, t, fig)
    ax = axes(fig, (0.05, 0.12, 0.9, 0.78), (-0.25, 2.25), (-0.35, 1.45))
    av, af, ac = ease(t / 0.18), ease((t - 0.18) / 0.18), ease((t - 0.36) / 0.16)
    asub = ease((t - 0.56) / 0.16)
    amap = ease((t - 0.74) / 0.14)
    draw_mesh(
        ax,
        d,
        a_vert=av,
        a_facet=af,
        a_cell=ac,
        facet_hi=d["cell_map"] if (style == "B" and asub > 0) else (),
    )
    names = [("vertices", av), ("facets", af), ("cells", ac), ("submesh", asub)]
    for k, (nm, a) in enumerate(names):
        label(
            ax,
            -0.2 + 0.52 * k,
            1.36,
            nm,
            GOLD if nm == "submesh" else TXT,
            17,
            alpha=0.25 + 0.75 * a,
        )
    if style == "A" and asub > 0:
        # the submesh is first drawn on its parent facets, then slides out to
        # the right; its maps to the parent mesh as DOLFIN reports them
        slide = ease((t - 0.62) / 0.18)
        draw_mesh(
            ax,
            d,
            a_vert=0,
            a_facet=asub * (1 - 0.4 * slide),
            a_cell=0,
            facet_hi=d["cell_map"],
            numbers=False,
        )
        draw_sub(ax, d, dx=0.85 * slide, a=asub, numbers=slide > 0.95)
        vm = "\n".join(f"{k} → {p}" for k, p in enumerate(d["vertex_map"]))
        cm = "\n".join(f"{k} → {p}" for k, p in enumerate(d["cell_map"]))
        label(ax, 1.58, 0.78, f"vertex map\n{vm}", GOLD, 13, alpha=amap)
        label(ax, 1.58, 0.2, f"cell map\n{cm}", GOLD, 13, alpha=amap)
    if style == "B" and asub > 0:
        label(ax, 1.18, 0.5, "submesh:\nfacets 4 and 11", GOLD, 15, alpha=asub)
    return finish(fig)


def frame_mesh_3d(d, t, fig):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    ax = fig.add_axes((0.0, 0.05, 1.0, 0.9), projection="3d")
    ax.set_facecolor(BG)
    ax.axis("off")
    X = np.array(d["vertices"])
    Z = np.zeros(len(X))
    ac = ease(t / 0.4)
    polys = [np.column_stack([X[c], Z[c]]) for c in d["cells"]]
    ax.add_collection3d(
        Poly3DCollection(
            polys,
            facecolors=CELL,
            edgecolors=LINE,
            linewidths=1.4 * SS,
            alpha=max(ac, 0.01),
        )
    )
    asub = ease((t - 0.45) / 0.3)
    S = np.array(d["sub_vertices"])
    lift = 0.45 * asub
    ax.plot(S[:, 0], S[:, 1], lift, color=GOLD, lw=3 * SS, alpha=max(asub, 0.01))
    ax.scatter(S[:, 0], S[:, 1], lift, color=GOLD, s=30 * SS, alpha=max(asub, 0.01))
    for p in S:
        ax.plot(
            [p[0], p[0]],
            [p[1], p[1]],
            [0, lift],
            ls=(0, (4, 3)),
            color=GOLD,
            lw=1.4 * SS,
            alpha=max(asub, 0.01),
        )
    ax.view_init(elev=28, azim=-62)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 0.6)
    ax.set_box_aspect((1, 1, 0.55))
    return finish(fig)


def frame_maps(d, t):
    """submesh cell k -> facet M(k) -> the two cells sharing it (its star)"""
    fig = figure()
    ax = axes(fig, (0.05, 0.12, 0.9, 0.78), (-0.25, 2.05), (-0.35, 1.45))
    k = 0 if t < 0.5 else 1
    tt = (t % 0.5) / 0.5
    facet = d["cell_map"][k]
    star = d["facet_cells"][facet]
    a1, a2, a3 = ease(tt / 0.25), ease((tt - 0.3) / 0.25), ease((tt - 0.6) / 0.25)
    fill = {c: HI for c in star} if a3 > 0 else {}
    draw_mesh(ax, d, cell_fill=fill, facet_hi=[facet] if a2 > 0 else ())
    S = draw_sub(ax, d, dx=1.1, hi_cell=k, a=1.0)
    i, j = d["sub_cells"][k]
    mid_s = (S[i] + S[j]) / 2
    X = np.array(d["vertices"])
    fi, fj = d["facets"][facet]
    mid_f = (X[fi] + X[fj]) / 2
    if a2 > 0:
        ax.add_patch(
            FancyArrowPatch(
                mid_s - [0.06, 0],
                mid_f + [0.08, 0],
                arrowstyle="-|>",
                mutation_scale=16 * SS,
                color=GOLD,
                lw=2 * SS,
                alpha=a2,
                connectionstyle="arc3,rad=0.25",
                zorder=7,
            )
        )
    rows = [
        (f"submesh cell {k}", a1),
        (f"→ facet {facet}", a2),
        (f"→ cells {star[0]} and {star[1]}", a3),
    ]
    for r, (txt, a) in enumerate(rows):
        label(ax, -0.2, -0.12 - 0.11 * r, txt, GOLD if r < 2 else WHITE, 16, alpha=a)
    for c in star:
        cx, cy = X[d["cells"][c]].mean(axis=0)
        ax.text(
            cx,
            cy,
            str(c),
            color=WHITE,
            fontsize=12 * SS / 2 * 1.4,
            ha="center",
            va="center",
            alpha=a3,
            zorder=6,
        )
    return finish(fig)


def matrix(
    ax,
    M,
    x0,
    y0,
    size,
    rows,
    cols,
    color,
    show=None,
    hi=None,
    fs=11,
    zero_rows=(),
    alpha=1.0,
    vmax=None,
    corner=None,
):
    """a grid of computed values; show: mask of entries drawn so far;
    corner: a label in the top-left corner, naming the row and column
    labels (e.g. "dofs")"""
    nr, nc = M.shape
    vmax = vmax or np.abs(M).max()
    for r in range(nr):
        for c in range(nc):
            x, y = x0 + c * size, y0 - (r + 1) * size
            on = show is None or show[r, c]
            v = M[r, c]
            fc = BG
            if on and abs(v) > 1e-14:
                fc = color
            a = (0.18 + 0.6 * abs(v) / vmax) if (on and abs(v) > 1e-14) else 1.0
            ax.add_patch(
                Rectangle(
                    (x, y),
                    size,
                    size,
                    fc=fc,
                    ec="#3a3d42",
                    lw=0.8 * SS,
                    alpha=a * alpha,
                    zorder=2,
                )
            )
            if hi is not None and hi[r, c]:
                ax.add_patch(
                    Rectangle(
                        (x, y),
                        size,
                        size,
                        fc="none",
                        ec=WHITE,
                        lw=2.0 * SS,
                        alpha=alpha,
                        zorder=4,
                    )
                )
            if on and abs(v) > 1e-14:
                s = f"{v:.2f}".replace("-", "−")
                ax.text(
                    x + size / 2,
                    y + size / 2,
                    s,
                    color=WHITE,
                    fontsize=fs * SS / 2 * 1.4,
                    ha="center",
                    va="center",
                    alpha=alpha,
                    zorder=5,
                )
            elif r in zero_rows and on:
                ax.text(
                    x + size / 2,
                    y + size / 2,
                    "0",
                    color="#6b6f75",
                    fontsize=fs * SS / 2 * 1.4,
                    ha="center",
                    va="center",
                    alpha=alpha,
                    zorder=5,
                )
    for r, lab in enumerate(rows):
        ax.text(
            x0 - 0.15 * size,
            y0 - (r + 0.5) * size,
            str(lab),
            color=TXT,
            ha="right",
            va="center",
            fontsize=fs * SS / 2 * 1.3,
            alpha=alpha,
        )
    for c, lab in enumerate(cols):
        ax.text(
            x0 + (c + 0.5) * size,
            y0 + 0.2 * size,
            str(lab),
            color=TXT,
            ha="center",
            va="bottom",
            fontsize=fs * SS / 2 * 1.3,
            alpha=alpha,
        )
    if corner:
        ax.text(
            x0 - 0.15 * size,
            y0 + 0.2 * size,
            corner,
            color="#8a8e94",
            ha="right",
            va="bottom",
            fontsize=fs * SS / 2 * 1.1,
            alpha=alpha,
        )


def frame_local(d, t):
    fig = figure()
    ax = axes(fig, (0.0, 0.0, 1.0, 1.0), (0, 10), (0, 10))
    X = np.array(d["vertices"])
    a1, a2 = ease(t / 0.3), ease((t - 0.45) / 0.3)
    # left: cell 0 and its 3 x 3 element tensor
    m = fig.add_axes((0.07, 0.55, 0.36, 0.36))
    m.set_facecolor(BG)
    m.axis("off")
    m.set_aspect("equal")
    m.set_xlim(-0.1, 1.1)
    m.set_ylim(-0.1, 1.1)
    draw_mesh(m, d, cell_fill={0: HI}, numbers=False, lw=1.2)
    for p in d["cells"][0]:
        m.text(
            *(X[p] + [0.0, -0.09]),
            str(d["V_dofs"][0][d["cells"][0].index(p)]),
            color=BLUE,
            ha="center",
            fontsize=13 * SS / 2 * 1.4,
            alpha=a1,
        )
    t0 = d["A_local"][0]
    matrix(
        ax,
        np.array(t0["tensor"]),
        0.9,
        4.9,
        1.05,
        t0["dofs"],
        t0["dofs"],
        BLUE,
        fs=12,
        alpha=a1,
        corner="dofs",
    )
    ax.text(
        0.9,
        1.0,
        "cell 0, element tensor",
        color=BLUE,
        fontsize=15 * SS / 2 * 1.4,
        alpha=a1,
    )
    # right: submesh cell 0 through its star (cells 0 and 3), 4 x 2
    m2 = fig.add_axes((0.55, 0.55, 0.36, 0.36))
    m2.set_facecolor(BG)
    m2.axis("off")
    m2.set_aspect("equal")
    m2.set_xlim(-0.1, 1.1)
    m2.set_ylim(-0.1, 1.1)
    b0 = d["B_local"][0]
    draw_mesh(
        m2,
        d,
        cell_fill={c: HI for c in b0["cells"]},
        facet_hi=[b0["facet"]],
        numbers=False,
        lw=1.2,
    )
    T = np.array(b0["tensor_star"])
    zero = [r for r in range(T.shape[0]) if not np.any(np.abs(T[r]) > 1e-14)]
    matrix(
        ax,
        T,
        6.4,
        5.2,
        1.05,
        b0["star_dofs"],
        [f"λ{x}" for x in b0["lm_dofs"]],
        GOLD,
        fs=12,
        zero_rows=zero,
        alpha=a2,
        corner="dofs",
    )
    ax.text(
        5.6,
        0.5,
        "submesh cell 0,\nvia cells 0 and 3",
        color=GOLD,
        fontsize=15 * SS / 2 * 1.4,
        alpha=a2,
    )
    return finish(fig)


def events(d):
    ev = []
    for t in d["A_local"]:
        ev.append(("A", t["cell"], t["dofs"], t["dofs"], np.array(t["tensor"])))
    for t in d["B_local"]:
        ev.append(
            (
                "B",
                t["subcell"],
                t["star_dofs"],
                t["lm_dofs"],
                np.array(t["tensor_star"]),
            )
        )
    return ev


def frame_insert(d, t, style="A"):
    nV, nL = len(d["V_dof_coords"]), len(d["LM_dof_coords"])
    n = nV + nL
    ev = events(d)
    # timing: the first two events slower, then steady; the last 15 % held
    w = np.array([2.2, 1.6] + [1.0] * (len(ev) - 2))
    edges = np.concatenate([[0], np.cumsum(w) / w.sum()]) * 0.85
    k = int(np.searchsorted(edges, t, side="right") - 1)
    k = min(k, len(ev) - 1) if t < 0.85 else len(ev)
    G = np.zeros((n, n))
    shown = np.zeros((n, n), bool)
    hi = np.zeros((n, n), bool)
    for j, (kind, idx, r, c, T) in enumerate(
        ev[: max(k, 0) + (0 if k == len(ev) else 1)]
    ):
        cur = j == k
        # the current tensor: first the target entries are framed, then it
        # is added in full. Every number shown is a real partial sum of the
        # assembly (never a scaled value)
        add = True
        if cur:
            frac = (t - edges[k]) / (edges[k + 1] - edges[k])
            add = frac >= 0.4
        if kind == "A":
            rr, cc = np.ix_(r, c)
            if add:
                G[rr, cc] += T
                shown[rr, cc] = True
            if cur:
                hi[rr, cc] = True
        else:
            cc = [nV + x for x in c]
            nz = np.abs(T) > 1e-14
            for a, ri in enumerate(r):
                for b, ci in enumerate(cc):
                    if nz[a, b]:
                        if add:
                            G[ri, ci] += T[a, b]
                            G[ci, ri] += T[a, b]
                            shown[ri, ci] = shown[ci, ri] = True
                        if cur:
                            hi[ri, ci] = hi[ci, ri] = True
    fig = figure()
    ax = axes(fig, (0.0, 0.0, 1.0, 1.0), (0, 10), (0, 10))
    size = 0.58 if style == "A" else 0.7
    x0, y0 = (2.6, 7.2) if style == "A" else (1.2, 8.9)
    matrix_blocks(ax, G, shown, hi, x0, y0, size, nV, nL, style)
    # the mesh, current element highlighted
    if style == "A":
        m = fig.add_axes((0.04, 0.73, 0.24, 0.24))
        m.set_facecolor(BG)
        m.axis("off")
        m.set_aspect("equal")
        m.set_xlim(-0.1, 1.1)
        m.set_ylim(-0.1, 1.1)
        fill, fh = {}, ()
        if k < len(ev):
            kind, idx = ev[k][0], ev[k][1]
            if kind == "A":
                fill = {idx: HI}
            else:
                b = d["B_local"][idx]
                fill = {c: HI for c in b["cells"]}
                fh = [b["facet"]]
        draw_mesh(
            m, d, cell_fill=fill, facet_hi=fh or d["cell_map"], numbers=False, lw=1.0
        )
        if k < len(ev):
            kind, idx = ev[k][0], ev[k][1]
            txt = f"cell {idx}" if kind == "A" else f"submesh cell {idx}"
            ax.text(
                0.45,
                7.05,
                txt,
                color=BLUE if kind == "A" else GOLD,
                fontsize=15 * SS / 2 * 1.4,
            )
    return finish(fig)


def matrix_blocks(ax, G, shown, hi, x0, y0, size, nV, nL, style):
    n = nV + nL
    for i in range(n):
        for j in range(n):
            x, y = x0 + j * size, y0 - (i + 1) * size
            v = G[i, j]
            on = shown[i, j] and abs(v) > 1e-14
            col = BLUE if (i < nV and j < nV) else GOLD
            vmax = 4.0 if col == BLUE else 1 / 3
            a = 0.2 + 0.65 * min(abs(v) / vmax, 1) if on else 1.0
            ax.add_patch(
                Rectangle(
                    (x, y),
                    size,
                    size,
                    fc=col if on else BG,
                    ec="#34373c",
                    lw=0.7 * SS,
                    alpha=a,
                    zorder=2,
                )
            )
            if hi[i, j]:
                ax.add_patch(
                    Rectangle(
                        (x, y), size, size, fc="none", ec=WHITE, lw=1.8 * SS, zorder=4
                    )
                )
            if on and style != "C":
                s = f"{v:.2f}".replace("-", "−")
                ax.text(
                    x + size / 2,
                    y + size / 2,
                    s,
                    color=WHITE,
                    fontsize=(7.4 if style == "A" else 8.6) * SS / 2 * 1.4,
                    ha="center",
                    va="center",
                    zorder=5,
                )
    # block frame and names
    for r0, c0, nr, nc, nm, col in (
        (0, 0, nV, nV, "A", BLUE),
        (0, nV, nV, nL, "B", GOLD),
        (nV, 0, nL, nV, "Bᵀ", GOLD),
        (nV, nV, nL, nL, "0", "#8a8e94"),
    ):
        ax.add_patch(
            Rectangle(
                (x0 + c0 * size, y0 - (r0 + nr) * size),
                nc * size,
                nr * size,
                fc="none",
                ec=col,
                lw=2.2 * SS,
                zorder=6,
            )
        )
    ax.text(
        x0 + nV * size / 2,
        y0 + 0.25,
        "u",
        color=BLUE,
        ha="center",
        fontsize=16 * SS / 2 * 1.4,
    )
    ax.text(
        x0 + (nV + nL / 2) * size,
        y0 + 0.25,
        "λ",
        color=GOLD,
        ha="center",
        fontsize=16 * SS / 2 * 1.4,
    )
    ax.text(
        x0 - 0.3,
        y0 - nV * size / 2,
        "v",
        color=BLUE,
        ha="right",
        va="center",
        fontsize=16 * SS / 2 * 1.4,
    )
    ax.text(
        x0 - 0.3,
        y0 - (nV + nL / 2) * size,
        "η",  # the multiplier's test function, as in the paper (the code's e)
        color=GOLD,
        ha="right",
        va="center",
        fontsize=16 * SS / 2 * 1.4,
    )


PHASES = {
    "mesh": frame_mesh,
    "maps": frame_maps,
    "local": frame_local,
    "insert": frame_insert,
}


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = load()
    if mode == "versions":
        for s in "ABC":
            frame_mesh(d, 1.0, s).save(out / f"mesh-{s}.png")
            frame_insert(d, 0.5, s).save(out / f"insert-mid-{s}.png")
            frame_insert(d, 1.0, s).save(out / f"insert-end-{s}.png")
        frame_maps(d, 0.45).save(out / "maps.png")
        frame_local(d, 1.0).save(out / "local.png")
        return
    for f in out.glob("f*.png"):
        f.unlink()
    info, k = [], 0
    for ph, fn in PHASES.items():
        for i in range(N[ph]):
            fn(d, i / (N[ph] - 1)).save(out / f"f{k:04d}.png")
            info.append({"phase": ph})
            k += 1
    (out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
    print(f"wrote {k} frames to {out}")


if __name__ == "__main__":
    main()

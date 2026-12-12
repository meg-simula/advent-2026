"""Frames for the door on 12 Dec (Gjerde et al., J Math Biol 2024): the
paper's Fig. 3 setup (a five-generation arterial tree after Murray's law,
gamma = 1, uniform wall pulsation eps = 0.1 at 1 Hz, open ends at p = 0), from
the re-run with the flux written out (run_flux.sh -> results/flux/flux.npz).

The model lives on the graph: one line per vessel, the cross-section flux q
(DG0, 4 cells per vessel) and pressure p (CG1). The tubes drawn around the
lines are the model's own cross-sections: the artery (inner radius r1, moving
as prescribed, true amplitude) inside the perivascular space (annulus out to
r2 = 3 r1, fixed). Lengths in mm, as the code (root radius 1 mm).

Seen from above, the root at the top and the branches pointing down, as in
the doors on 7 and 10 Dec.

Phases (panel frames, 1080 x 1080):
  lines  the model's network of lines, its mesh vertices marked
  flow   the computed flow on the network of lines, two heartbeats: the
         lines coloured by the mean speed in each cross-section, |q| / A
         (mm/s, viridis; the flux q itself splits ~16x down the tree, so its
         colours would vanish in the small vessels), one white cone per
         vessel the way the fluid moves
  net    the net volume through the root, Q(t) (the paper's Fig. 3, red),
         over the first 15 heartbeats after the first, under the network
  cortex the paper's Fig. 4 network of 1 mm^3 of mouse cortex
         (cortex_frames.py)
  b1-b3  the Table 3 artery-capillary-vein networks (table3_frames.py)
Defined but not in MAKE: tree_frame (the tree as tubes, pulsing, fading into
the model's network of lines) and map_frame (the net flow per heartbeat: the
cycle-averaged mean speed <q> / A over the last computed heartbeat, um/s, on
the lines).

Usage: python tree_frames.py frames <out dir> [workers] [only phase]
       python tree_frames.py preview <phase> <frac> <out.png>
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pyvista as pv
import seaborn as sns
from cortex_frames import cortex_frame
from PIL import Image, ImageDraw, ImageFont
from plotstyle import LEFT, WIDTH, end_label, style_axes
from table3_frames import b1_frame, b2_frame, b3_frame

HERE = Path(__file__).resolve().parent
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
N = {
    "lines": 1,
    "tree": 150,
    "flow": 150,
    "net": 150,
    "map": 60,
    "cortex": 150,
    "b1": 90,
    "b2": 72,
    "b3": 84,
}
SLEEVE = "#4fc0e6"  # the perivascular space
ARTERY = "#c0504d"
INLET = "#e8e8e8"
MAKO = matplotlib.colors.ListedColormap(
    sns.color_palette("mako", as_cmap=True)(np.linspace(0.35, 1.0, 256))
)
# the arrows: mako from 0.55 (its darkest blues vanish against the sleeve)
MAKO_HI = matplotlib.colors.ListedColormap(
    sns.color_palette("mako", as_cmap=True)(np.linspace(0.55, 1.0, 256))
)
U_CLIM = (0.0, 2.5)  # mm/s, |q| / A (the run: max 2.8 at a leaf, 2.4 at the root)
VIRIDIS = matplotlib.colormaps["viridis"]
LINE = "#e8e8e8"  # the network before the flow is shown
NET_LINE = "#9fd0f2"  # net mean flow in blues; speeds in viridis
NET_CLIM = (0.0, 40.0)  # um/s, <q> / A over a heartbeat (root 32)
S = 50  # time steps per heartbeat (the run's --time_steps)

_d = {}


def data():
    if "q" in _d:
        return _d
    d = np.load(HERE / "results/flux/flux.npz")
    pos = d["pos"].astype(float)
    E = d["edges"]
    r1, r2 = d["r1"], d["r2"]
    X, C, ce = d["mesh_x"], d["mesh_cells"], d["cell_edge"]
    mid = X[C].mean(axis=1)
    tan = pos[E[ce, 1]] - pos[E[ce, 0]]
    tan /= np.linalg.norm(tan, axis=1)[:, None]
    area = np.pi * (r2**2 - r1**2)  # the annulus at rest (the code's Ainv)
    u = d["q"] / area[ce][None, :]  # mm/s
    _d.update(
        pos=pos,
        E=E,
        r1=r1,
        r2=r2,
        X=X,
        C=C,
        ce=ce,
        mid=mid,
        tan=tan,
        u=u,
        q=d["q"],  # uL/s (mm^3/s), the flux through each cross-section
        t=d["t"],
        eps=float(d["eps"]),
        Q=d["Q_leaf"][0],
        ts=d["ts"],
        avg=float(d["avg_leaf"][0]),
        eta=float(d["eta_leaf"][0]),
        centre=np.array([2.3, 13.2, 0.0]),
    )
    return _d


def scale_at(t):
    """The prescribed inner-wall motion: R1 = R1_0 (1 + eps sin(2 pi t))."""
    return 1 + data()["eps"] * np.sin(2 * np.pi * t)


def sleeve():
    """The perivascular space's outer wall (r2, fixed): the union of the
    vessels' cylinders (flat ends) and a ball at every junction, as one
    surface (an implicit function contoured at 0), so the translucent wall
    has no overlaps."""
    if "sleeve" in _d:
        return _d["sleeve"]
    d = data()
    h = 0.12
    lo = d["pos"].min(axis=0) - 3.3
    hi = d["pos"].max(axis=0) + 3.3
    lo[2], hi[2] = -3.3, 3.3
    n = np.ceil((hi - lo) / h).astype(int) + 1
    g = pv.ImageData(dimensions=n, spacing=(h, h, h), origin=lo)
    P = g.points
    f = np.full(len(P), np.inf, dtype=np.float32)
    deg = np.bincount(d["E"].ravel(), minlength=len(d["pos"]))
    for k, (a, b) in enumerate(d["E"]):
        A, B = d["pos"][a], d["pos"][b]
        L = np.linalg.norm(B - A)
        e = (B - A) / L
        s = (P - A) @ e
        rho = np.linalg.norm(P - A - np.outer(s, e), axis=1)
        fe = np.maximum.reduce([rho - d["r2"][k], -s, s - L])
        np.minimum(f, fe, out=f)
    for v in np.where(deg > 1)[0]:
        rad = max(d["r2"][k] for k, e in enumerate(d["E"]) if v in e)
        np.minimum(f, np.linalg.norm(P - d["pos"][v], axis=1) - rad, out=f)
    g.point_data["f"] = f
    surf = g.contour([0.0], scalars="f").smooth_taubin(n_iter=30).compute_normals()
    _d["sleeve"] = surf
    return surf


def artery(s=1.0):
    """The artery (inner wall, opaque): one cylinder per vessel and a ball at
    every junction, radius r1 * s."""
    d = data()
    deg = np.bincount(d["E"].ravel(), minlength=len(d["pos"]))
    parts = []
    for k, (a, b) in enumerate(d["E"]):
        A, B = d["pos"][a], d["pos"][b]
        parts.append(
            pv.Cylinder(
                center=(A + B) / 2,
                direction=B - A,
                radius=d["r1"][k] * s,
                height=np.linalg.norm(B - A),
                resolution=48,
                capping=True,
            )
        )
    for v in np.where(deg > 1)[0]:
        rad = max(d["r1"][k] for k, e in enumerate(d["E"]) if v in e) * s
        parts.append(
            pv.Sphere(
                radius=rad, center=d["pos"][v], theta_resolution=32, phi_resolution=24
            )
        )
    return pv.merge(parts)


def plotter(size=(1080, 1080)):
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    pl.enable_depth_peeling(number_of_peels=8)
    return pl


VIEW = {"azimuth": -90.0, "elevation": 58.0, "dist": 64.0}
TOP_DIST = 61.8  # the top view: the whole tree (31 mm) ~1010 px wide, root at the top
# the network just under the headline (root ~40 px below the panel
# top), not centred in the panel; the band below holds caption and scale bar
TOP_FOCAL = np.array([2.3, 15.3, 0.0])


def camera(pl, azimuth=None, elevation=None, dist=None, focal=None):
    a = np.radians(VIEW["azimuth"] if azimuth is None else azimuth)
    e = np.radians(VIEW["elevation"] if elevation is None else elevation)
    view = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    f = data()["centre"] if focal is None else np.asarray(focal, float)
    pl.camera.focal_point = tuple(f)
    pl.camera.position = tuple(f + (VIEW["dist"] if dist is None else dist) * view)
    pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = 30
    pl.renderer.ResetCameraClippingRange()


def top(pl, dist=TOP_DIST, focal=None):
    """Seen from above (the tree is planar), the root at the top: y runs
    down the screen."""
    f = TOP_FOCAL if focal is None else np.asarray(focal, float)
    pl.camera.focal_point = tuple(f)
    pl.camera.position = tuple(f + np.array([0.0, 0.0, dist]))
    pl.camera.up = (0, -1, 0)
    pl.camera.view_angle = 30
    pl.renderer.ResetCameraClippingRange()


def network(pl, values=None, cmap=None, clim=None, opacity=1.0, width=20):
    """The model's network of lines: the mesh cells (4 per vessel), drawn as
    tubes of constant screen width; coloured per cell, or plain."""
    d = data()
    lines = pv.PolyData(d["X"], lines=np.c_[np.full(len(d["C"]), 2), d["C"]].ravel())
    if values is None:
        pl.add_mesh(
            lines,
            color=LINE,
            opacity=opacity,
            line_width=width,
            render_lines_as_tubes=True,
        )
    else:
        lines.cell_data["v"] = values
        pl.add_mesh(
            lines,
            scalars="v",
            cmap=cmap,
            clim=clim,
            opacity=opacity,
            line_width=width,
            render_lines_as_tubes=True,
            show_scalar_bar=False,
        )


def cones(pl, q, thresh):
    """One white cone per vessel, at its middle, the way the flow goes
    (+ away from the root); none where |q| is below thresh (near a
    reversal)."""
    d = data()
    parts = []
    for k, (a, b) in enumerate(d["E"]):
        cells = np.flatnonzero(d["ce"] == k)
        v = float(q[cells].mean())
        if abs(v) <= thresh:
            continue
        m = 0.5 * (d["pos"][a] + d["pos"][b])
        t = (d["pos"][b] - d["pos"][a]) / np.linalg.norm(d["pos"][b] - d["pos"][a])
        parts.append(
            pv.Cone(
                center=m + np.array([0, 0, 0.4]),
                direction=np.sign(v) * t,
                height=0.75,  # small, so the cones do not dominate the lines
                radius=0.28,
                resolution=24,
            )
        )
    if not parts:
        return
    pl.add_mesh(pv.merge(parts), color="#f2f2f2", smooth_shading=True)


def shot(pl):
    pl.render()
    return Image.fromarray(pl.screenshot(None, return_img=True))


def screen(pl, xyz):
    from vtkmodules.vtkRenderingCore import vtkCoordinate

    c = vtkCoordinate()
    c.SetCoordinateSystemToWorld()
    c.SetValue(*map(float, xyz))
    x, y = c.GetComputedDoubleDisplayValue(pl.renderer)
    return x, pl.window_size[1] - y


def add_tree(pl, s=1.0, sleeve_op=1.0, artery_op=1.0):
    if sleeve_op > 0:
        pl.add_mesh(
            sleeve(),
            color=SLEEVE,
            opacity=0.22 * sleeve_op,
            smooth_shading=True,
            specular=0.3,
        )
    if artery_op > 0:
        pl.add_mesh(
            artery(s),
            color=ARTERY,
            opacity=artery_op,
            smooth_shading=True,
            specular=0.2,
        )


def add_arrows(pl, vec_len, colour_val, clim, max_len, lift):
    """Arrows at the cell midpoints along the vessel, lifted above the
    perivascular wall so they show from above; length vec_len (mm in the
    scene, signed: + away from the root), coloured by colour_val."""
    d = data()
    keep = np.abs(vec_len) > 0.3  # mm: shorter arrows are not drawn
    if not keep.any():
        return
    mid = d["mid"][keep] + np.array([0, 0, 1.0]) * lift[keep][:, None]
    vec = d["tan"][keep] * vec_len[keep][:, None]
    # one arrow per cell, built to its length with a fixed width (a glyph
    # scaled uniformly would make the short ones too thin to see)
    parts = []
    for m, v, c in zip(mid, vec, colour_val[keep]):
        L = float(np.linalg.norm(v))
        tip = min(0.75, 0.45 * L)
        a = pv.Arrow(
            start=m - v / 2,
            direction=v,
            scale=L,
            tip_length=tip / L,
            tip_radius=0.34 / L,
            shaft_radius=0.13 / L,
            shaft_resolution=16,
            tip_resolution=24,
        )
        a.point_data["c"] = np.full(a.n_points, c)
        parts.append(a)
    pl.add_mesh(
        pv.merge(parts),
        scalars="c",
        cmap=MAKO_HI,
        clim=clim,
        show_scalar_bar=False,
        smooth_shading=True,
    )


def overlay_text(img, items, alpha=1.0, size=26):
    """Labels (text, x, y, anchor) drawn supersampled."""
    ss = 3
    ov = Image.new("RGBA", (img.width * ss, img.height * ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    ft = ImageFont.truetype(FONT, size * ss)
    col = (225, 235, 240, int(255 * alpha))
    for text, x, y, anchor in items:
        dr.text((x * ss, y * ss), text, font=ft, fill=col, anchor=anchor)
    ov = ov.resize(img.size, Image.LANCZOS)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def scale_bar(img, pl, y=1000):
    """A plain 5 mm bar (lower right)."""
    c = data()["centre"]
    a = np.array(screen(pl, c))
    b = np.array(screen(pl, c + np.array([5.0, 0, 0])))
    n = np.linalg.norm(b - a)
    dr = ImageDraw.Draw(img)
    x = img.width - 60 - n
    dr.line([(x, y), (x + n, y)], fill=(220, 220, 220), width=4)
    f = ImageFont.truetype(FONT, 22)
    dr.text((x + n / 2, y + 12), "5 mm", font=f, fill=(220, 220, 220), anchor="ma")
    return img


def tree_frame(i):
    """The paper's tree as tubes, pulsing as prescribed (1 Hz, real time),
    then fading into the model's network of lines with its mesh vertices."""
    t = i / 30.0
    a = float(np.clip((i - 55) / 45, 0, 1))
    a = 0.5 - 0.5 * np.cos(np.pi * a)
    pl = plotter()
    add_tree(pl, s=scale_at(t), sleeve_op=1 - a, artery_op=1 - a)
    if a > 0:
        network(pl, opacity=a)
        _, verts = graph_lines()
        pl.add_mesh(
            verts,
            color="#e8d7ab",
            opacity=a,
            point_size=15,
            render_points_as_spheres=True,
        )
    top(pl)
    img = shot(pl)
    img = scale_bar(img, pl)
    pl.close()
    return img, {"phase": "tree"}


def lines_frame(i):
    """The model's network of lines with its mesh vertices (the tree card's
    end state), seen from above, with the 5 mm bar."""
    pl = plotter()
    network(pl)
    _, verts = graph_lines()
    pl.add_mesh(verts, color="#e8d7ab", point_size=15, render_points_as_spheres=True)
    top(pl)
    img = shot(pl)
    img = scale_bar(img, pl)
    pl.close()
    return img, {"phase": "lines"}


def leader(img, items, alpha):
    ss = 3
    ov = Image.new("RGBA", (img.width * ss, img.height * ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    ft = ImageFont.truetype(FONT, 26 * ss)
    col = (225, 235, 240, int(255 * alpha))
    for text, (x, y), (tx, ty) in items:
        dr.line([(x * ss, y * ss), (tx * ss, ty * ss)], fill=col, width=2 * ss)
        dr.text(((tx + 8) * ss, ty * ss), text, font=ft, fill=col, anchor="lm")
    ov = ov.resize(img.size, Image.LANCZOS)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def graph_lines():
    d = data()
    lines = pv.PolyData(d["X"], lines=np.c_[np.full(len(d["C"]), 2), d["C"]].ravel())
    return lines, pv.PolyData(d["X"])


def flow_frame(i):
    """Two heartbeats (the last two computed), slowed down 2.5x: the
    computed flux through each cross-section on the network of lines."""
    d = data()
    nt = len(d["t"])
    s = (nt - 1 - 2 * S) + 2 * S * i / (N["flow"] - 1)
    k = min(int(s), nt - 2)
    w = s - k
    u = (1 - w) * d["u"][k] + w * d["u"][k + 1]  # mm/s, q / A
    pl = plotter()
    network(pl, np.abs(u), VIRIDIS, U_CLIM)
    cones(pl, u, 0.04 * U_CLIM[1])
    top(pl)
    img = shot(pl)
    pl.close()
    return img, {"phase": "flow", "stamp": "two heartbeats"}


def tree_still(size=(1080, 620)):
    """The network of lines with the root marked (for the net card), cached."""
    if "still" in _d:
        return _d["still"]
    d = data()
    pl = plotter(size)
    network(pl, width=10)
    pl.add_mesh(
        pv.Sphere(radius=0.9, center=d["pos"][0]), color=INLET, smooth_shading=True
    )
    # the tree fills the band (root ~20 px from its top), the curve
    # right under it
    top(pl, dist=53.8, focal=np.array([2.3, 12.3, 0.0]))
    img = shot(pl)
    # the top view turns the tree by 180 degrees: world -x is screen right
    xy = screen(pl, d["pos"][0] + np.array([-1.6, 0, 0]))
    pl.close()
    _d["still"] = (img, xy)
    return _d["still"]


def net_frame(i):
    """The net volume in through the root, Q(t) since the end of the first
    heartbeat (the code's own measure; the paper's Fig. 3, red), drawn over
    15 heartbeats, then the trend."""
    import matplotlib.pyplot as plt

    d = data()
    beats = 15
    Q, ts = d["Q"][: beats * S + 1], d["ts"][: beats * S + 1]
    grow = float(np.clip(i / 115, 0, 1))
    n = max(int(grow * (len(Q) - 1)), 1)
    tree, (rx, ry) = tree_still()
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    ax = fig.add_axes([LEFT, 0.085, WIDTH, 0.30], facecolor="black")
    ax.plot(ts[: n + 1], Q[: n + 1], color=INLET, lw=2.6)
    trend = float(np.clip((i - 118) / 20, 0, 1))
    if trend > 0:
        # the cycle-mean line: the net volume grows by <Q> per heartbeat (net flow
        # in blues)
        mean = np.convolve(Q, np.ones(S) / S, mode="valid")
        tm = ts[S // 2 : S // 2 + len(mean)]
        ax.plot(tm, mean, color=NET_LINE, lw=3.2, alpha=trend, ls="--")
        end_label(
            ax, beats, mean[-1], f"+{d['avg']:.1f} µL\nper heartbeat", NET_LINE, trend
        )
    style_axes(ax, "time (s)", "net volume in (µL)", (0, beats), (-15, 22))
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    img.paste(tree, (0, 0))
    lab = [("the root", rx + 16, ry, "lm")]
    img = overlay_text(img, lab, 1.0, 24)
    return img, {"phase": "net"}


def net_cells():
    """Per cell, over the last computed heartbeat: the net mean speed <q> / A
    (um/s) and the net flux <q> (uL/s), signed (+ away from the root)."""
    d = data()
    return 1e3 * d["u"][-S:].mean(axis=0), d["q"][-S:].mean(axis=0)


def ends_for_labels():
    """The root and four leaves spread over the tree, for "in" / "out"."""
    d = data()
    deg = np.bincount(d["E"].ravel(), minlength=len(d["pos"]))
    leaves = np.flatnonzero(deg == 1)
    leaves = leaves[leaves != 0]
    x = d["pos"][leaves, 0]
    pick = leaves[np.argsort(x)[[0, len(x) // 3, 2 * len(x) // 3, -1]]]
    return 0, pick


def inout(img, pl, lift=0.0):
    """ "in" at the root, "out" at four leaves: labels with straight 3 px
    leaders, supersampled."""
    d = data()
    root, leaves = ends_for_labels()
    ss = 3
    ov = Image.new("RGBA", (img.width * ss, img.height * ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    ft = ImageFont.truetype(FONT, 26 * ss)
    col = (235, 235, 235, 255)
    rx, ry = screen(pl, d["pos"][root])
    dr.line(
        [((rx + 14) * ss, (ry + 6) * ss), ((rx + 60) * ss, (ry + 6) * ss)],
        fill=col,
        width=3 * ss,
    )
    dr.text(((rx + 68) * ss, (ry + 6) * ss), "in", font=ft, fill=col, anchor="lm")
    for v in leaves:
        x, y = screen(pl, d["pos"][v])
        dr.line(
            [(x * ss, (y + 14) * ss), (x * ss, (y + 44) * ss)], fill=col, width=3 * ss
        )
        dr.text((x * ss, (y + 48) * ss), "out", font=ft, fill=col, anchor="ma")
    ov = ov.resize(img.size, Image.LANCZOS)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def map_frame(i):
    """The net mean speed per heartbeat, <q> / A over
    the last computed heartbeat (um/s), on the lines, fading in; no arrows;
    "in" at the root and "out" at four ends."""
    un, _ = net_cells()
    a = float(np.clip(i / 20, 0, 1))
    pl = plotter()
    network(pl, opacity=1 - a)
    if a > 0:
        network(pl, np.abs(un), VIRIDIS, NET_CLIM, opacity=a)
    top(pl)
    img = shot(pl)
    if a >= 1:
        img = inout(img, pl)
    pl.close()
    return img, {"phase": "map"}


MAKE = {  # the video's phases (tree_frame and map_frame are not used)
    "lines": lines_frame,
    "flow": flow_frame,
    "net": net_frame,
    "cortex": cortex_frame,  # cortex_frames.py: the Fig. 4 network
    "b1": b1_frame,  # table3_frames.py: the Table 3 network
    "b2": b2_frame,
    "b3": b3_frame,
}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(out, workers=3, only=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs, k = [], 0
    for phase in MAKE:
        for i in range(N[phase]):
            jobs.append((phase, i, out / f"f{k:04d}.png"))
            k += 1
    meta = out / "frames.json"
    if only:
        info = json.loads(meta.read_text())["frames"]
        info += [{"phase": j[0]} for j in jobs[len(info) :]]  # a new phase
        todo = [(n, j) for n, j in enumerate(jobs) if j[0] == only]
        with Pool(workers) as pool:
            new = pool.map(job, [j for _, j in todo], chunksize=4)
        for (n, _), f in zip(todo, new):
            info[n] = f
    else:
        for f in out.glob("f*.png"):
            f.unlink()
        with Pool(workers) as pool:
            info = pool.map(job, jobs, chunksize=4)
    meta.write_text(json.dumps({"fps": 30, "frames": info}))
    print("wrote", k, "frames to", out)


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        ph = sys.argv[2]
        MAKE[ph](round(float(sys.argv[3]) * (N[ph] - 1)))[0].save(sys.argv[4])
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

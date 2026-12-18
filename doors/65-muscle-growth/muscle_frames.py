"""Frames for Devold et al. (PLoS Comput Biol 2026): the paper's
realistic muscle of Fig. 6, the female left biceps femoris long head (a
hamstring; MUSCLE=idealized for the idealized fusiform muscle of Fig. 4),
growing over the MWF (DeFreitas) protocol, from the re-run reduced by
extract_views.py (views.npz: the quadratic mesh, the growth displacement per
output time, the fibre direction, for the realistic muscle where the code
measures the CSA) and the run's growth_results.csv.

Phases (panel frames, 1080 x 1080):
  muscle  the muscle, translucent, its mesh faint and its fibres (the run's
          fibre field a0) as lines; the mid cross-section where the CSA is
          measured as a ring; a slow turn
  sessions  the protocol on its own card: nine weeks, the rest week, then the
          24 one-hour sessions appearing one by one
  signal  the signalling model on the same protocol (signal_ode.py): IGF1,
          mTOR and the myofibril population over the first training weeks
  fibres  growth across the fibres: the fibres, the mid ring and arrows
          outward in the cross-section plane (no growth along the fibres)
  growth  the nine weeks (one rest week, then three one-hour sessions a
          week for eight weeks): the surface moved by the computed growth
          displacement, magnified 10x as the paper's Fig. 6A (stated), and
          coloured by its true size (mm); a still camera; the whole week as
          the stamp; the computed volume and mid cross-section area
  uneven  the muscle after the nine weeks, turning: where it grew most, and
          the volume against the mid cross-section area

Also writes results/traces.json (the traces card: CSA, volume, synthesis
rate over the weeks).

Usage: python muscle_frames.py frames <out dir> [workers]
       python muscle_frames.py preview <phase> <frac> <out.png>
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MUSCLE = os.environ.get("MUSCLE", "real")  # or "idealized"
RUN = (
    HERE
    / {
        "real": "results/BFLH_VHF_Left_defreitas",  # eX3 (ex3/run.sbatch)
        "idealized": "results/idealized_defreitas",  # run.sh idealized defreitas
    }[MUSCLE]
)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
N = {
    "muscle": 120,
    "sessions": 90,
    "signal": 90,
    "fibres": 80,
    "growth": 270,
    "uneven": 90,
}
WARP = 10.0  # the growth displacement on screen (as the paper's Figs. 4F, 6A)
TISSUE = "#e2bfb4"  # muscle, translucent on the first card
FIBRE = "#e8d7ab"  # champagne: fibre lines and the cross-section ring
CHAMP = (232, 215, 171)
ZOOM = 2.0  # camera distance / muscle size
AZ_GROW = -55  # the growth card's still view
# how far the tissue has grown: still tissue in its own colour, more growth
# warmer and darker (as the displacement in the door on 4 Dec)
GROW = matplotlib.colors.LinearSegmentedColormap.from_list(
    "grow", ["#e3d0c6", "#e9a77f", "#d4592f", "#8a1c17"]
)
WEEK = 7 * 24.0
SESSIONS = [WEEK + WEEK * w + d for w in range(8) for d in (0.0, 48.0, 96.0)]

_v = {}


def rotation_to_z(n):
    """The rotation taking the direction n (its z component made >= 0) to +z."""
    n = n / np.linalg.norm(n) * (1 if n[2] >= 0 else -1)
    z = np.array([0.0, 0.0, 1.0])
    ax = np.cross(n, z)
    sa, ca = np.linalg.norm(ax), float(n @ z)
    if sa < 1e-12:
        return np.eye(3)
    k = ax / sa
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sa * K + (1 - ca) * K @ K


def views():
    """views.npz in cm, the long axis along screen x, centred at the mid
    cross-section where the authors' code measures the CSA (the realistic
    muscle: the box the code places, its normal turned onto the long axis;
    the idealized muscle: its midplane, z = 10 cm); growth_results.csv."""
    if not _v:
        import csv

        v = dict(np.load(RUN / "views.npz"))
        p = 100.0 * v["points"].astype(float)
        u = 100.0 * v["u"].astype(float)
        a = v["a0"].astype(float)
        if "csa_center" in v:
            R = rotation_to_z(v["csa_normal"].astype(float))
            p = (p - 100.0 * v["csa_center"].astype(float)) @ R.T
            u, a = u @ R.T, a @ R.T
        else:
            p = p - np.array([0.0, 0.0, 10.0])
        v["xyz"] = p[:, [2, 0, 1]]
        v["uxyz"] = u[..., [2, 0, 1]]
        v["axyz"] = a[:, [2, 0, 1]]
        with open(RUN / "growth_results.csv") as fh:
            rows = list(csv.DictReader(fh))
        v["gt"] = np.array([float(r["t"]) for r in rows])
        v["csa"] = np.array([float(r["csa"]) for r in rows])
        v["vol"] = np.array([float(r["volume"]) for r in rows])
        v["k1"] = np.array([float(r["k1"]) for r in rows])
        _v.update(v)
    return _v


def grid(u=None):
    v = views()
    t = v["tets"].astype(np.int64)
    cells = np.c_[np.full(len(t), t.shape[1]), t].ravel()
    # DOLFINx writes degree-2 Lagrange tetrahedra (VTK type 71), whose node
    # order for degree 2 is VTK's quadratic tetrahedron's: as type 24 the
    # surface extraction curves the faces (nonlinear subdivision)
    ct = int(v["cell_type"])
    types = np.full(len(t), 24 if ct == 71 and t.shape[1] == 10 else ct, dtype=np.uint8)
    g = pv.UnstructuredGrid(cells, types, v["xyz"].copy())
    if u is not None:
        g.point_data["u"] = u
        g.point_data["umag"] = 10.0 * np.linalg.norm(u, axis=1)  # cm -> mm
    return g


def surface(g):
    """The outer surface, drawn smooth: the quadratic faces subdivided, then
    an interpolating (butterfly) subdivision that keeps every computed node
    and only rounds the drawing between them; point data carried along."""
    s = g.extract_surface(nonlinear_subdivision=2).triangulate().clean()
    s = s.subdivide(1, subfilter="butterfly")
    return s.compute_normals(
        consistent_normals=True, auto_orient_normals=True, split_vertices=False
    )


def fibre_lines():
    """The fibres as lines: streamlines of the run's fibre direction a0,
    seeded about 0.5 cm apart over the mid cross-section (the mesh nodes
    near it, pulled slightly inwards)."""
    if "fibres" not in _v:
        v = views()
        g = grid()
        g.point_data["a0"] = v["axyz"]
        q = v["xyz"][np.abs(v["xyz"][:, 0]) < 0.5, 1:]
        q = q.mean(axis=0) + 0.92 * (q - q.mean(axis=0))
        seeds = []
        for pt in q[np.lexsort((q[:, 1], q[:, 0]))]:
            if all(np.hypot(*(pt - s0)) > 0.5 for s0 in seeds):
                seeds.append(pt)
        seeds = np.array(seeds)
        sl = g.streamlines_from_source(
            pv.PolyData(np.c_[np.zeros(len(seeds)), seeds]),
            vectors="a0",
            integration_direction="both",
            max_steps=4000,
            initial_step_length=0.05,
            max_length=40.0,
        )
        _v["fibres"] = sl.tube(radius=0.045, n_sides=8)
    return _v["fibres"]


def plotter(size=(1080, 1080)):
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    pl.enable_depth_peeling(number_of_peels=8)
    return pl


def camera(pl, azimuth, elevation, dist=40.0, focal=(0.0, 0.0, 0.0)):
    a, e = np.radians(azimuth), np.radians(elevation)
    view = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    pl.camera.focal_point = focal
    pl.camera.position = tuple(np.array(focal) + dist * view)
    pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = 30
    pl.renderer.ResetCameraClippingRange()


def look(pl, azimuth, elevation=22, zoom=2.0):
    """The camera on the muscle at rest (its box centre, zoom x its size), so
    it stays put while the muscle grows."""
    if "box" not in _v:
        b = np.array(grid().bounds).reshape(3, 2)
        _v["box"] = (tuple(b.mean(axis=1)), float(np.ptp(b, axis=1).max()))
    focal, span = _v["box"]
    camera(pl, azimuth, elevation, dist=zoom * span, focal=focal)


def shot(pl):
    pl.render()
    return Image.fromarray(pl.screenshot(None, return_img=True))


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * float(np.clip(x, 0, 1)))


def ring(surf):
    """The mid cross-section's outline on the (moved) surface."""
    return surf.slice(normal="x", origin=(0, 0, 0)).tube(radius=0.07, n_sides=10)


def muscle_frame(i):
    s = i / (N["muscle"] - 1)
    g = grid()
    surf = surface(g)
    pl = plotter()
    pl.add_mesh(surf, color=TISSUE, opacity=0.38, smooth_shading=True, specular=0.2)
    edges = g.extract_surface().extract_all_edges()  # the mesh, faint
    pl.add_mesh(
        edges, color="#8a6f69", opacity=0.25 * (1 - ease((s - 0.4) / 0.4)), line_width=1
    )
    pl.add_mesh(fibre_lines(), color=FIBRE, smooth_shading=True, opacity=0.85)
    pl.add_mesh(ring(surf), color="#ffffff", smooth_shading=True)
    look(pl, azimuth=-80 + 30 * ease(s), zoom=ZOOM)
    img = shot(pl)
    pl.close()
    return img, {"phase": "muscle"}


def state(frac):
    """The growth displacement (cm) and the time (h) at a fraction of the
    nine weeks, linear in time between the saved outputs."""
    v = views()
    times = v["times"]
    t_h = times[0] + (times[-1] - times[0]) * float(np.clip(frac, 0, 1))
    k = int(np.clip(np.searchsorted(times, t_h) - 1, 0, len(times) - 2))
    w = (t_h - times[k]) / (times[k + 1] - times[k])
    return (1 - w) * v["uxyz"][k] + w * v["uxyz"][k + 1], t_h


def grown(pl, u):
    """The surface moved by the growth displacement (x WARP), coloured by
    its true size (mm; the colour bar's scale: 0 to the largest at the end),
    and the mid cross-section ring."""
    v = views()
    surf = surface(grid(u).warp_by_vector("u", factor=WARP))
    umax = 10.0 * np.linalg.norm(v["uxyz"][-1], axis=1).max()
    pl.add_mesh(
        surf,
        scalars="umag",
        cmap=GROW,
        clim=(0, umax),
        smooth_shading=True,
        specular=0.25,
        show_scalar_bar=False,
    )
    pl.add_mesh(ring(surf), color="#ffffff", smooth_shading=True)


def numbers(img, t_h):
    """The computed volume and mid cross-section area relative to the start."""
    v = views()
    vn = float(np.interp(t_h, v["gt"], v["vol"] / v["vol"][0]))
    cn = float(np.interp(t_h, v["gt"], v["csa"] / v["csa"][0]))
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 34)
    d.text((70, 900), f"volume  +{100 * (vn - 1):.1f} %", font=f, fill=CHAMP)
    d.text(
        (70, 950),
        f"mid cross-section area  +{100 * (cn - 1):.1f} %",
        font=f,
        fill=(235, 235, 235),
    )


def growth_frame(i):
    """The nine weeks with a still camera, a short hold at the end."""
    u, t_h = state(i / (N["growth"] - 1) / 0.92)
    pl = plotter()
    grown(pl, u)
    look(pl, azimuth=AZ_GROW, zoom=ZOOM)
    img = shot(pl)
    pl.close()
    numbers(img, t_h)
    wk = int(t_h // WEEK)  # the stamp ticks once a week
    return img, {"phase": "growth", "t_ms": round(t_h, 2), "stamp": f"week {wk}"}


def uneven_frame(i):
    """After the nine weeks, turning on from the growth card's view to the
    other side: where the muscle grew most, and where it grew less."""
    s = ease(i / (N["uneven"] - 1))
    u, t_h = state(1.0)
    pl = plotter()
    grown(pl, u)
    look(pl, azimuth=AZ_GROW - 70 * s, zoom=ZOOM)  # past the side view
    img = shot(pl)
    pl.close()
    numbers(img, t_h)
    return img, {"phase": "uneven", "t_ms": round(t_h, 2), "stamp": "week 9"}


def fibres_frame(i):
    """Growth across the fibres: the muscle with its fibres (no mesh), the
    mid cross-section ring, and arrows growing outward in the cross-section's
    plane, perpendicular to the fibres there (the growth tensor's
    G I + (1 - G) a0 a0: no growth along a0)."""
    s = i / (N["fibres"] - 1)
    g = grid()
    surf = surface(g)
    pl = plotter()
    pl.add_mesh(surf, color=TISSUE, opacity=0.30, smooth_shading=True, specular=0.2)
    pl.add_mesh(fibre_lines(), color=FIBRE, smooth_shading=True, opacity=0.85)
    rg = surf.slice(normal="x", origin=(0, 0, 0))
    pl.add_mesh(rg.tube(radius=0.07, n_sides=10), color="#ffffff", smooth_shading=True)
    pts = rg.points
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 2] - c[2], pts[:, 1] - c[1])
    a = ease((s - 0.15) / 0.5)
    if a > 0:
        for th in np.linspace(0, 2 * np.pi, 13)[:-1]:
            d = np.array([0.0, np.cos(th), np.sin(th)])
            j = int(np.argmin(np.abs(np.angle(np.exp(1j * (ang - th))))))
            arrow = pv.Arrow(
                start=pts[j] + 0.15 * d,
                direction=d,
                scale=1.6 * a,
                tip_length=0.35,
                tip_radius=0.12,
                shaft_radius=0.045,
            )
            pl.add_mesh(arrow, color="#e9a77f", smooth_shading=True)
    look(pl, azimuth=AZ_GROW, zoom=ZOOM)
    img = shot(pl)
    pl.close()
    return img, {"phase": "fibres"}


def sessions_frame(i):
    """The protocol on its own card, before any growth: nine weeks as a line,
    the rest week marked, then the 24 one-hour sessions (days 1, 3 and 5 of
    weeks 1-8) appearing one by one."""
    frac = i / (N["sessions"] - 1)
    ss = 3
    W = 1080 * ss
    img = Image.new("RGB", (W, W), (0, 0, 0))
    d = ImageDraw.Draw(img)
    x0, w, y0 = 90 * ss, 900 * ss, 560 * ss
    end = 9 * WEEK
    d.line([(x0, y0), (x0 + w, y0)], fill=(120, 120, 120), width=3 * ss)
    f = ImageFont.truetype(FONT, 30 * ss)
    fs = ImageFont.truetype(FONT, 26 * ss)
    for wk in range(10):
        x = x0 + w * wk * WEEK / end
        d.line(
            [(x, y0 + 14 * ss), (x, y0 + 24 * ss)], fill=(120, 120, 120), width=2 * ss
        )
        lab = f"{wk}"
        d.text(
            (x - f.getlength(lab) / 2, y0 + 34 * ss), lab, font=f, fill=(160, 160, 160)
        )
    lab = "weeks"
    d.text((x0 + w - f.getlength(lab), y0 + 84 * ss), lab, font=f, fill=(160, 160, 160))
    # the rest week
    xr = x0 + w * WEEK / end
    d.rectangle((x0, y0 - 6 * ss, xr, y0 + 6 * ss), fill=(60, 60, 60))
    lab = "rest"
    d.text(
        ((x0 + xr) / 2 - fs.getlength(lab) / 2, y0 - 60 * ss),
        lab,
        font=fs,
        fill=(150, 150, 150),
    )
    # the sessions, one by one over the first 80 % of the card
    for k, ts in enumerate(SESSIONS):
        a = float(np.clip((frac / 0.8 * len(SESSIONS) - k) / 1.5, 0, 1))
        if a <= 0:
            continue
        x = x0 + w * ts / end
        c = tuple(int(a * v) for v in CHAMP)
        d.line([(x, y0 - 34 * ss), (x, y0 + 8 * ss)], fill=c, width=6 * ss)
    n = int(np.clip(frac / 0.8 * len(SESSIONS), 0, len(SESSIONS)))
    lab = f"{n} sessions of one hour" if n != 1 else "1 session of one hour"
    d.text((x0, y0 - 150 * ss), lab, font=ImageFont.truetype(FONT, 40 * ss), fill=CHAMP)
    return img.resize((1080, 1080), Image.LANCZOS), {"phase": "sessions"}


_sig = {}


def signal_frame(i):
    """The paper's signalling model on the same protocol (signal_ode.py, the
    uncoupled ExerciseModel; results/signal.json): the sessions as bars, then
    IGF1 (the exercise signal), mTOR (which promotes protein synthesis) and
    the myofibril population z, drawn left to right over the rest week and
    three training weeks."""
    import matplotlib.pyplot as plt

    if not _sig:
        _sig.update(json.loads((HERE / "results/signal.json").read_text()))
    g = _sig
    t = np.array(g["t"]) / WEEK
    frac = i / (N["signal"] - 1)
    tmax = 4.0 * float(np.clip(ease(frac / 0.85), 0.02, 1))
    k = t <= tmax
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    rows = [
        ("igf1", "IGF1, the exercise signal", "#e8e8e8", None),
        ("mtor", "mTOR, which promotes protein synthesis", "#79d6ae", None),
        ("z", "myofibrils", "#e9a77f", "pct"),
    ]
    top, h, gap = 0.80, 0.17, 0.05
    for r, (key, label, col, mode) in enumerate(rows):
        ax = fig.add_axes([0.10, top - r * (h + gap) - h, 0.82, h], facecolor="black")
        y = np.array(g[key])
        if mode == "pct":
            y = 100 * (y / y[0] - 1)
        for a, b in g["sessions"]:
            if a / WEEK <= tmax:
                ax.axvspan(a / WEEK, b / WEEK + 0.03, color="#e8d7ab", alpha=0.35, lw=0)
        ax.plot(t[k], y[k], color=col, lw=2.6)
        ax.set_xlim(0, 4)
        lo, hi = y.min(), y.max()
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_yticks([])
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#555555")
        ax.tick_params(colors="#9a9a9a", labelsize=18)
        ax.set_xticks([0, 1, 2, 3, 4])
        if r < len(rows) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("weeks", color="#9a9a9a", fontsize=20)
        txt = label
        if mode == "pct" and k.any():
            txt = f"{label}: +{y[k][-1]:.1f} %"
        ax.text(
            0.0, 1.02, txt, transform=ax.transAxes, color=col, fontsize=22, va="bottom"
        )
    fig.text(0.10, 0.06, "bars: the one-hour sessions", color="#9a9a9a", fontsize=18)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return img, {"phase": "signal"}


def traces(out):
    """The traces card's data over the nine weeks: the mid cross-section area
    and the volume relative to the start, and the protein synthesis rate k_M
    (its feedback from the CSA, Eq. 11), from growth_results.csv."""
    v = views()
    keep = np.linspace(0, len(v["gt"]) - 1, 200).astype(int)
    data = {
        "weeks": [round(v["gt"][i] / WEEK, 3) for i in keep],
        "csa": [round(100 * (v["csa"][i] / v["csa"][0] - 1), 3) for i in keep],
        "volume": [round(100 * (v["vol"][i] / v["vol"][0] - 1), 3) for i in keep],
        "k1": [round(float(v["k1"][i]), 6) for i in keep],
    }
    Path(out).write_text(json.dumps(data))


MAKE = {
    "muscle": muscle_frame,
    "sessions": sessions_frame,
    "signal": signal_frame,
    "fibres": fibres_frame,
    "growth": growth_frame,
    "uneven": uneven_frame,
}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(out, workers=3):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("f*.png"):
        f.unlink()
    jobs, k = [], 0
    for phase in MAKE:
        for i in range(N[phase]):
            jobs.append((phase, i, out / f"f{k:04d}.png"))
            k += 1
    with Pool(workers) as pool:
        info = pool.map(job, jobs, chunksize=4)
    (out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
    traces(HERE / "results/traces.json")
    print("wrote", k, "frames to", out, "and results/traces.json")


if __name__ == "__main__":
    if sys.argv[1] == "preview":
        phase = sys.argv[2]
        fn = MAKE[phase]
        fn(round(float(sys.argv[3]) * (N[phase] - 1)))[0].save(sys.argv[4])
    elif sys.argv[1] == "frames":
        frames(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)

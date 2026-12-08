"""Daversin-Catty et al., ACM Trans Math Softw 2021, the opening: where meshes
of different dimension meet, one dimension lower each time (codimension-1).
Drawings of small meshes,
every vertex and edge shown, the meshes neutral; the meeting place coloured
by its dimension: a point in champagne, a line in Christmas red, a surface in
pine green (DIM; `versions` also renders the all-champagne look).

  codim_lines     three 1D line meshes meeting at a junction point
  codim_surfaces  three 2D surface meshes meeting along a line
  codim_volumes   two 3D volume meshes sharing a face
  codim_name      the three side by side, labelled by dimension (one frame)

Usage: python md_codim_frames.py frames <out_dir>
       python md_codim_frames.py versions <out_dir>   mid-frames in 3 accents
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
P = 1080
ACCENTS = {
    "champagne": (232, 215, 171),  # the calendar's accent
    "red": (200, 54, 74),  # the calendar's ribbon red
    "sky": (143, 199, 217),
}
# the meeting place coloured by its dimension (default): a point in
# champagne, a line in Christmas red (#c8364a, lightened to read on black), a
# surface in pine green (#1d6b4f, lightened) with lighter edges
DIM = {
    "codim_lines": (232, 215, 171),
    "codim_surfaces": (221, 68, 88),
    "codim_volumes": (58, 154, 110),
}
EDGE = {(58, 154, 110): (150, 214, 180)}  # a surface's edges, lighter than its fill
LINE = (200, 200, 200)  # mesh edges
NODE = (160, 160, 160)  # mesh vertices
FACE_A = (120, 126, 134)
FACE_B = (92, 98, 106)
N = {"codim_lines": 66, "codim_surfaces": 66, "codim_volumes": 66}


def rgb(c):
    return tuple(v / 255 for v in c)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * x)


def plotter(size=P):
    pl = pv.Plotter(off_screen=True, window_size=(size, size))
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    return pl


def camera(pl, az, el=24.0, r=4.6, c=(0.0, 0.0, 0.0), angle=24):
    a, e = np.radians(az), np.radians(el)
    c = np.asarray(c, float)
    pos = c + r * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    pl.camera_position = [tuple(pos), tuple(c), (0, 0, 1)]
    pl.camera.view_angle = angle


def shot(pl):
    img = Image.fromarray(pl.screenshot(return_img=True)).convert("RGB")
    pl.close()
    return img


# --- the three meshes --------------------------------------------------------
def lines_scene(pl, accent, a):
    """Three 1D meshes (5 segments each) from the junction J = 0 outwards."""
    dirs = [(1.0, 0.0, 0.18), (-0.5, 0.87, -0.12), (-0.5, -0.87, 0.06)]
    for d in dirs:
        d = np.asarray(d) / np.linalg.norm(d)
        pts = np.outer(np.linspace(0, 1.15, 6), d)
        pl.add_mesh(pv.Spline(pts, 2).tube(radius=0.012), color=rgb(LINE))
        for p in pts[1:]:
            pl.add_mesh(pv.Sphere(0.026, p), color=rgb(NODE), smooth_shading=True)
    pl.add_mesh(pv.Sphere(0.11, (0, 0, 0)), color=rgb(accent), opacity=0.18 * a)
    pl.add_mesh(
        pv.Sphere(0.05, (0, 0, 0)),
        color=rgb(accent),
        opacity=max(a, 0.02),
        smooth_shading=True,
    )


def page(theta, n_s=6, n_z=7, s1=1.1, z=0.65):
    s, zz = np.meshgrid(np.linspace(0, s1, n_s + 1), np.linspace(-z, z, n_z + 1))
    x, y = s * np.cos(theta), s * np.sin(theta)
    g = pv.StructuredGrid(x, y, zz)
    return g.extract_surface().triangulate()


def surfaces_scene(pl, accent, a):
    """Three triangulated surfaces sharing the line x = y = 0."""
    for k, th in enumerate(np.radians([90, 210, 330])):
        m = page(th)
        pl.add_mesh(
            m, color=rgb(FACE_A if k % 2 == 0 else FACE_B), opacity=0.28, lighting=True
        )
        pl.add_mesh(m.extract_all_edges(), color=rgb(LINE), line_width=1.4)
    zs = np.linspace(-0.65, 0.65, 8)
    spine = pv.Line((0, 0, -0.65), (0, 0, 0.65))
    pl.add_mesh(spine.tube(radius=0.016), color=rgb(accent), opacity=max(a, 0.02))
    for z in zs:
        pl.add_mesh(
            pv.Sphere(0.03, (0, 0, z)),
            color=rgb(accent),
            opacity=max(a, 0.02),
            smooth_shading=True,
        )


def box(x0):
    g = pv.ImageData(
        dimensions=(5, 5, 5), spacing=(0.25, 0.25, 0.25), origin=(x0, -0.5, -0.5)
    )
    return g.triangulate().extract_surface()


def volumes_scene(pl, accent, a):
    """Two tetrahedral volume meshes, [-1, 0] and [0, 1] in x, sharing x = 0."""
    left, right = box(-1.0), box(0.0)
    pl.add_mesh(left, color=rgb(FACE_A), opacity=0.30)
    pl.add_mesh(right, color=rgb(FACE_B), opacity=0.30)
    for m in (left, right):
        pl.add_mesh(m.extract_all_edges(), color=rgb(LINE), line_width=1.1)
    cx = left.cell_centers().points[:, 0]
    face = left.extract_cells(np.flatnonzero(np.abs(cx) < 1e-6)).extract_surface()
    pl.add_mesh(face, color=rgb(accent), opacity=0.7 * a)
    pl.add_mesh(
        face.extract_all_edges(),
        color=rgb(EDGE.get(tuple(accent), accent)),  # a surface's edges, lighter
        line_width=2.2,
        opacity=max(a, 0.02),
    )


SCENES = {  # camera: start azimuth, elevation, distance (all three in frame)
    "codim_lines": (lines_scene, {"az0": -60.0, "el": 38.0, "r": 6.0}),
    "codim_surfaces": (surfaces_scene, {"az0": -20.0, "el": 30.0, "r": 6.2}),
    "codim_volumes": (volumes_scene, {"az0": -40.0, "el": 24.0, "r": 7.0}),
}


def frame(phase, i, accent, size=P):
    fn, cam = SCENES[phase]
    n = N[phase]
    f = i / (n - 1)
    pl = plotter(size)
    fn(pl, accent, ease((f - 0.08) / 0.35))  # the meeting place fades in
    cam = dict(cam)
    camera(pl, cam.pop("az0") + 16 * f, **cam)
    return shot(pl)


def name_frame(accent=None):
    """The three, small, side by side, each with its dimensions; each meeting
    place in its dimension's colour (DIM), or all in one accent if given."""
    img = Image.new("RGB", (P, P), "black")
    d = ImageDraw.Draw(img)
    fs, fb = ImageFont.truetype(str(FONT), 34), ImageFont.truetype(str(FONT), 30)
    w = P // 3
    for k, (ph, lab) in enumerate(
        (
            ("codim_lines", ("1D", "0D")),
            ("codim_surfaces", ("2D", "1D")),
            ("codim_volumes", ("3D", "2D")),
        )
    ):
        fn, cam = SCENES[ph]
        acc = accent or DIM[ph]
        pl = plotter(w * 2)
        fn(pl, acc, 1.0)
        cam = dict(cam)
        camera(pl, cam.pop("az0") + 8, **cam)
        sub = shot(pl).resize((w, w), Image.LANCZOS)
        img.paste(sub, (k * w, 330))
        cx = k * w + w // 2
        t1, t2 = lab[0], f"meet in {lab[1]}"
        d.text((cx - fs.getlength(t1) / 2, 700), t1, font=fs, fill=LINE)
        d.text((cx - fb.getlength(t2) / 2, 750), t2, font=fb, fill=EDGE.get(acc, acc))
    return img


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if mode == "versions":  # by dimension (default) and all champagne
        for ph in SCENES:
            frame(ph, int(0.7 * N[ph]), DIM[ph]).save(out / f"{ph}-dimension.png")
            frame(ph, int(0.7 * N[ph]), ACCENTS["champagne"]).save(
                out / f"{ph}-champagne.png"
            )
        name_frame().save(out / "codim_name-dimension.png")
        name_frame(ACCENTS["champagne"]).save(out / "codim_name-champagne.png")
        return
    for f in out.glob("c*.png"):
        f.unlink()
    info, k = [], 0
    for ph in SCENES:
        for i in range(N[ph]):
            frame(ph, i, DIM[ph]).save(out / f"c{k:04d}.png")
            info.append({"phase": ph})
            k += 1
    name_frame().save(out / f"c{k:04d}.png")
    info.append({"phase": "codim_name"})
    k += 1
    (out / "codim.json").write_text(json.dumps({"fps": 30, "frames": info}))
    print(f"wrote {k} frames to {out}")


if __name__ == "__main__":
    main()

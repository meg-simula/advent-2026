"""Daversin-Catty et al., ACM Trans Math Softw 2021: door frames from the
re-runs of the paper's examples (run.sh; README.md). Computed fields only.

Phases (1080 x 1080 panel frames, rendered at 2x and downsampled so that
lines stay smooth):
  meshes   the Poisson example's meshes as computed: the unit cube's
           tetrahedral mesh (n = 32) and the midplane's triangle mesh (the
           MeshView submesh carrying the Lagrange multiplier), slow turn
  poisson  the computed u in the cube, a quarter cut away so the midplane
           (u = c = 0.25 imposed through the multiplier) shows inside
  stokes   the paper's Fig. 11 pair on the 2D channel: the computed vertical
           velocity and streamlines with standard conditions (top) and with the
           traction conditions imposed by multipliers on the 1D inlet and
           outlet meshes (bottom); each multiplier, a function on its line, is
           drawn beside the line, offset in proportion to its computed value
Usage: python md_frames.py frames <out_dir>     all phases + frames.json
       python md_frames.py versions <out_dir>   three stills of the opening
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
P, SS = 1080, 2  # panel size, supersampling
GOLD = (232, 215, 171)
GRAY = (150, 156, 166)
LIGHT = (210, 210, 210)
FONT = "DejaVuSans.ttf"
N = {"meshes": 105, "poisson": 120, "stokes": 1}
U_CMAP = "mako"  # seaborn's; passed to pyvista as the colormap object
V_CMAP = "berlin"  # the vertical velocity, diverging
VY_MAX = 450.0  # the colour bar's ends: the computed |v_y| reaches 435


def font(size):
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / FONT
    return ImageFont.truetype(str(path), size)


def first(m):
    return m.point_data[m.point_data.keys()[0]]


def load_poisson():
    vol = pv.read(RES / "poisson" / "poisson-lm-3D-0000000.vtu")
    vol.point_data["u"] = first(vol)
    plane = pv.read(RES / "poisson" / "poisson-lm-3D-1000000.vtu")
    return vol, plane


def camera(pl, az):
    c = np.array([0.5, 0.5, 0.45])
    r, el = 4.3, np.radians(24)
    a = np.radians(az)
    pos = c + r * np.array([np.cos(el) * np.cos(a), np.cos(el) * np.sin(a), np.sin(el)])
    pl.camera_position = [tuple(pos), tuple(c), (0, 0, 1)]
    pl.camera.view_angle = 26


def project(pl, xyz):
    import vtk

    co = vtk.vtkCoordinate()
    co.SetCoordinateSystemToWorld()
    co.SetValue(*xyz)
    x, y = co.GetComputedDoubleDisplayValue(pl.renderer)
    h = pl.window_size[1]
    return x, h - y


def plotter():
    pl = pv.Plotter(off_screen=True, window_size=(P * SS, P * SS))
    pl.set_background("black")
    pl.enable_depth_peeling(8)
    return pl


def shot(pl):
    img = Image.fromarray(pl.screenshot(return_img=True))
    return img


def leader(img, text, anchor, at, color, size=30):
    """A label at `at` (panel px) with a straight 3 px leader to `anchor`
    (screen px at SS); drawn at SS and downsampled with the frame."""
    d = ImageDraw.Draw(img)
    f = font(size * SS)
    ax, ay = anchor
    tx, ty = at[0] * SS, at[1] * SS
    w = f.getlength(text)
    end = (
        (tx + w + 14 * SS, ty + size * SS * 0.6)
        if tx < ax
        else (tx - 14 * SS, ty + size * SS * 0.6)
    )
    d.line([end, (ax, ay)], fill=color, width=3 * SS)
    d.ellipse([ax - 5 * SS, ay - 5 * SS, ax + 5 * SS, ay + 5 * SS], fill=color)
    d.text((tx, ty), text, font=f, fill=color)


def down(img):
    return img.resize((P, P), Image.LANCZOS)


def meshes_frame(vol, plane, az, style="A", label=True):
    pl = plotter()
    surf = vol.extract_surface()
    if style == "A":  # the cube's faces see-through, the plane inside
        pl.add_mesh(
            surf,
            color=(40, 43, 48),
            opacity=0.35,
            show_edges=True,
            edge_color=GRAY,
            line_width=1.0 * SS,
        )
        pl.add_mesh(plane, color=(60, 52, 30), opacity=0.95)
        pl.add_mesh(plane, style="wireframe", color=GOLD, line_width=1.3 * SS)
    if style == "B":  # a quarter cut away, the plane inside
        cut = vol.clip_box(
            [0.5, 1.0, 0.0, 0.5, 0.0, 1.0], invert=True
        ).extract_surface()
        pl.add_mesh(
            cut,
            color=(28, 30, 34),
            show_edges=True,
            edge_color=GRAY,
            line_width=1.0 * SS,
        )
        half = plane.clip("y", origin=(0.5, 0.5, 0.5), invert=True)
        half = half.translate((0.004, 0, 0), inplace=False)
        pl.add_mesh(half, color=(60, 52, 30))
        pl.add_mesh(half, style="wireframe", color=GOLD, line_width=1.3 * SS)
    if style == "C":  # exploded: the plane lifted out beside the cube
        pl.add_mesh(
            surf,
            color=(28, 30, 34),
            show_edges=True,
            edge_color=GRAY,
            line_width=1.0 * SS,
        )
        out = plane.translate((0.0, 1.35, 0.0), inplace=False)
        pl.add_mesh(out, color=(60, 52, 30), opacity=0.95)
        pl.add_mesh(out, style="wireframe", color=GOLD, line_width=1.3 * SS)
    camera(pl, az)
    if style == "C":
        pl.camera.view_angle = 31
        pl.camera.focal_point = (0.5, 1.15, 0.45)
    img = shot(pl)
    if label:
        a_vol = project(
            pl, (1.0, 0.75, 0.55)
        )  # the cube's face x = 1, visible in all versions
        a_pl = project(pl, (0.5, 1.35 + 0.75 if style == "C" else 0.25, 0.85))
        # the plane is left of centre, the cube's face x = 1 right: labels on
        # their own sides, so the leaders do not cross
        leader(img, "surface mesh", a_pl, (60, 130), GOLD)
        leader(img, "volume mesh", a_vol, (800, 130), LIGHT)
    pl.close()
    return down(img)


def poisson_frame(vol, plane, az, cut, half):
    pl = plotter()
    pl.add_mesh(
        cut,
        scalars="u",
        cmap=sns.color_palette(U_CMAP, as_cmap=True),
        clim=(0, 0.25),
        show_scalar_bar=False,
        lighting=True,
    )
    pl.add_mesh(half, style="wireframe", color=GOLD, line_width=1.3 * SS)
    pl.add_mesh(cut.extract_feature_edges(), color=LIGHT, line_width=1.6 * SS)
    camera(pl, az)
    img = shot(pl)
    a_pl = project(pl, (0.505, 0.22, 0.7))
    leader(img, "u = 0.25 on the plane", a_pl, (640, 120), GOLD)
    pl.close()
    return down(img)


def stokes_frame():
    def field(tag):
        m = pv.read(RES / "traction" / f"Stokes-{tag}-v000000.vtu")
        v = first(m)[:, :2]
        tri = mtri.Triangulation(
            m.points[:, 0], m.points[:, 1], m.cells.reshape(-1, 4)[:, 1:]
        )
        return tri, v

    gold = np.array(GOLD) / 255
    fig = plt.figure(figsize=(P * SS / 200, P * SS / 200), dpi=200, facecolor="black")
    # room below for the card's colour bar (compose_door.py, panel y ~ 870-990)
    boxes = [(0.09, 0.62, 0.82, 0.33), (0.09, 0.225, 0.82, 0.33)]
    tags = [
        ("NoTractionBCs", "standard inlet and outlet"),
        ("TractionBCs", "multipliers on the inlet and outlet lines"),
    ]
    gx, gy = np.meshgrid(np.linspace(0.01, 9.99, 400), np.linspace(0.01, 4.99, 200))
    for box, (tag, title) in zip(boxes, tags):
        ax = fig.add_axes(box)
        ax.set_facecolor("black")
        tri, v = field(tag)
        ax.tripcolor(
            tri, v[:, 1], shading="gouraud", cmap=V_CMAP, vmin=-VY_MAX, vmax=VY_MAX
        )
        ux = mtri.LinearTriInterpolator(tri, v[:, 0])(gx, gy)
        uy = mtri.LinearTriInterpolator(tri, v[:, 1])(gx, gy)
        seeds = np.column_stack([np.full(11, 0.02), np.linspace(0.4, 4.6, 11)])
        ax.streamplot(
            gx,
            gy,
            ux,
            uy,
            start_points=seeds,
            color=(0.85, 0.85, 0.85, 0.9),
            linewidth=1.3 * SS / 2,
            arrowsize=0,
            density=12,
            integration_direction="forward",
            broken_streamlines=False,
        )
        if tag == "TractionBCs":
            for side, x0, sgn in (("li", 0.0, -1.0), ("lo", 10.0, 1.0)):
                m = pv.read(RES / "traction" / f"Stokes-TractionBCs-{side}000000.vtu")
                o = np.argsort(m.points[:, 1])
                y, lam = m.points[o, 1], first(m)[o]
                ax.plot([x0, x0], [0, 5], color=gold, lw=3.0 * SS / 2, clip_on=False)
                ax.plot(
                    [x0] * len(y), y, "o", ms=3.2 * SS / 2, color=gold, clip_on=False
                )
                # the multiplier, a function on the line: drawn beside it,
                # offset outwards in proportion to its computed value
                base = x0 + sgn * 0.55
                ax.plot(
                    [base, base],
                    [0, 5],
                    color=gold,
                    lw=0.8 * SS / 2,
                    alpha=0.5,
                    clip_on=False,
                )
                ax.plot(
                    base + sgn * 0.3 * lam,
                    y,
                    color=gold,
                    lw=2.2 * SS / 2,
                    clip_on=False,
                )
                if side == "lo":
                    ax.text(
                        base + 0.1,
                        -0.6,
                        "multiplier",
                        color=gold,
                        fontsize=11 * SS,
                        ha="center",
                        family="DejaVu Sans",
                    )
        ax.set_xlim(-1.0, 11.0)
        ax.set_ylim(0, 5)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(
            -1.0,
            5.35,
            title,
            color=np.array(LIGHT) / 255,
            fontsize=13 * SS,
            family="DejaVu Sans",
        )
    fig.canvas.draw()
    img = Image.frombuffer(
        "RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()
    ).convert("RGB")
    plt.close(fig)
    return down(img.resize((P * SS, P * SS)))


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    vol, plane = load_poisson()
    if mode == "versions":
        for s in "ABC":
            meshes_frame(vol, plane, -50, s).save(out / f"opening-{s}.png")
        return
    for f in out.glob("f*.png"):
        f.unlink()
    info, k = [], 0
    for i in range(N["meshes"]):
        az = -58 + 16 * i / (N["meshes"] - 1)
        meshes_frame(vol, plane, az, "B").save(out / f"f{k:04d}.png")
        info.append({"phase": "meshes"})
        k += 1
    cut = vol.clip_box([0.5, 1.0, 0.0, 0.5, 0.0, 1.0], invert=True).extract_surface()
    half = plane.clip("y", origin=(0.5, 0.5, 0.5), invert=True).translate(
        (0.004, 0, 0), inplace=False
    )
    for i in range(N["poisson"]):
        az = -42 + 14 * i / (N["poisson"] - 1)
        poisson_frame(vol, plane, az, cut, half).save(out / f"f{k:04d}.png")
        info.append({"phase": "poisson"})
        k += 1
    stokes_frame().save(out / f"f{k:04d}.png")
    info.append({"phase": "stokes"})
    (out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
    print(f"wrote {k + 1} frames to {out}")


if __name__ == "__main__":
    main()

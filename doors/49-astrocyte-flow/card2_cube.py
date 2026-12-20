"""Card 2: door 1's 5 um cube of densely reconstructed cortex (its mesh,
MICrONS data), coloured by what it holds, then a zoom
out until the cube is a speck, to scale, in the 300 um square of view A
(view_top.py): each point of the 1D model stands for a small volume of
tissue like this.

The cube is the outer surface of door 1's mesh (the six cut faces show the
cells and the extracellular space between them): neurons in the purple of
the door on 15 Dec, the glial cells (tags 71, 90, 95, 100; door 1's source
names 100 an astrocyte) in that door's teal, the extracellular space (tag 1)
in the calendar lime. Parallel
projection; the cube is drawn once per frame and scaled in 2D, so the zoom is
exact: at the end its 4.85 um edge spans 4.85 um of view A's square
(1.93 px/um). The square's colour is view A's at rest (M2, 0 s).

Usage (knp-emi-cgx env): python card2_cube.py <out dir>
"""

import json
import subprocess
import sys
from pathlib import Path

import meshio
import numpy as np
import pyvista as pv
from matplotlib.colors import to_rgb
from PIL import Image, ImageDraw, ImageFont
from view_top import FG, K_CMAP, K_LIM, MUTED, PX, VESSEL, VW, X0, Y0

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MESH = (
    ROOT / "external/emimesh/results/cortical_mm3/meshes/size+5000"
    "/dx+20_ncells+100/envelopsize+18_edgelengthr+0.0125/mesh.xdmf"
)
ECS, GLIA = 1, (71, 90, 95, 100)
NEURON, GLIAL, LIME = "#6a4f9e", "#3fa88c", "#7fb81f"
P, SS, FPS = 1080, 2, 30
T_TURN, T_ZOOM, T_HOLD = 1.3, 1.7, 0.7  # s
PSCALE = 5300.0  # parallel scale (nm, half the view height): 0.102 px/nm
SPECK = (X0 + 150 * PX, Y0 + 150 * PX)  # the cube's place in view A (x = 150 um)
START = (P / 2, 500.0)  # the cube's centre on screen while it turns
MODEL = (("astrocytes", "40 %", GLIAL), ("extracellular space", "20 %", LIME))
MODEL_N = ("neurons", "40 %", NEURON)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def ease(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size * SS)


def load_cube():
    """The mesh's outer surface, coloured by cell type, and the volume
    fractions of the whole cube (unsigned tetrahedron volumes)."""
    m = meshio.read(MESH)
    lab = np.concatenate(m.cell_data["label"]).ravel()
    pts, tets = m.points, m.cells_dict["tetra"]
    a, b, c, d = (pts[tets[:, k]] for k in range(4))
    vol = np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6
    glia = np.isin(lab, GLIA)
    frac = {
        "neurons": vol[(lab != ECS) & ~glia].sum() / vol.sum(),
        "glia": vol[glia].sum() / vol.sum(),
        "astrocyte (100)": vol[lab == 100].sum() / vol.sum(),
        "extracellular space": vol[lab == ECS].sum() / vol.sum(),
    }
    grid = pv.from_meshio(m)
    grid.cell_data["label"] = lab
    surf = grid.extract_surface()
    sl = surf.cell_data["label"]
    rng = np.random.default_rng(7)
    shade = {k: rng.uniform(0.82, 1.12) for k in np.unique(sl)}  # cell by cell
    rgb = np.zeros((surf.n_cells, 3))
    for k in np.unique(sl):
        base = LIME if k == ECS else GLIAL if k in GLIA else NEURON
        s = 1.0 if k == ECS else shade[k]
        rgb[sl == k] = np.clip(np.array(to_rgb(base)) * s, 0, 1)
    surf.cell_data["rgb"] = (rgb * 255).astype(np.uint8)
    edge = float(np.cbrt(np.prod(pts.max(0) - pts.min(0))))
    return surf, frac, np.array(surf.center), edge


def camera(t):
    """Azimuth, elevation (deg) and the up vector at time t (s): turning
    slowly, then tilting to straight down with x to the right."""
    if t <= T_TURN:
        return 212.0 + 22.0 * t / T_TURN, 30.0, np.array([0.0, 0.0, 1.0])
    u = ease((t - T_TURN) / T_ZOOM)
    az, el = 234.0 + 36.0 * u, 30.0 + 60.0 * u
    up = (1 - u) * np.array([0.0, 0.0, 1.0]) + u * np.array([0.0, 1.0, 0.0])
    return az, el, up / np.linalg.norm(up)


def zoom(t):
    """Screen px per um of tissue, and the cube centre on screen."""
    s0, s1 = P / (2 * PSCALE) * 1000.0, PX
    u = ease((t - T_TURN) / T_ZOOM) if t > T_TURN else 0.0
    s = s0 * (s1 / s0) ** u
    c = (START[0] + u * (SPECK[0] - START[0]), START[1] + u * (SPECK[1] - START[1]))
    return s, c, u


def render_cube(pl, focal, az, el, up):
    a, e = np.radians(az), np.radians(el)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    pl.camera.position = focal + 40000.0 * d
    pl.camera.focal_point = focal
    pl.camera.up = up
    pl.camera.parallel_scale = PSCALE
    pl.camera_set = True
    pl.render()
    return Image.fromarray(pl.screenshot(transparent_background=True, return_img=True))


def background(s, c, alpha):
    """View A's square at rest, at s px/um, the point x = y = 150 um at c."""
    img = Image.new("RGB", (P * SS, P * SS), "black")
    if alpha <= 0:
        return img.resize((P, P), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    k0 = (3.2157 - K_LIM[0]) / (K_LIM[1] - K_LIM[0])  # M2 at 0 s, [K+]e 3.2157 mM
    rest = np.array(K_CMAP(k0)[:3])
    vessel = np.array(to_rgb(VESSEL))

    def col(rgb):
        return tuple(int(255 * alpha * v) for v in rgb)

    x0, x1 = (c[0] - 150 * s) * SS, (c[0] + 150 * s) * SS
    y0, y1 = (c[1] - 150 * s) * SS, (c[1] + 150 * s) * SS
    vw = VW / PX * s * SS  # the vessel bands, 17.6 um wide
    big = 4 * P * SS  # clip huge coordinates while zoomed in
    cl = lambda v: float(np.clip(v, -big, big))
    d.rectangle([cl(x0), cl(y0), cl(x1), cl(y1)], fill=col(rest))
    for a, b in ((x0 - vw, x0), (x1, x1 + vw)):
        d.rectangle([cl(a), cl(y0), cl(b), cl(y1)], fill=col(vessel))
    grey = col(np.array(to_rgb("#5a5a5a")))
    d.rectangle([cl(x0 - vw), cl(y0), cl(x1 + vw), cl(y1)], outline=grey, width=3)
    return img.resize((P, P), Image.LANCZOS)


def overlay(start_a, end_a, edge):
    """Labels at 2x, downsampled: the cube's legend while it turns, view A's
    labels, the speck's ring and the model's fractions at the end."""
    lay = Image.new("RGBA", (P * SS, P * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)

    def rgba(hexcol, a):
        r, g, b = (int(255 * v) for v in to_rgb(hexcol))
        return (r, g, b, int(255 * a))

    if start_a > 0:
        y = 968
        x = 60
        for name, col in (
            ("neurons", NEURON),
            ("glial cells", GLIAL),
            ("extracellular space", LIME),
        ):
            d.rectangle(
                [x * SS, (y - 11) * SS, (x + 22) * SS, (y + 11) * SS],
                fill=rgba(col, start_a),
            )
            d.text(
                ((x + 34) * SS, y * SS),
                name,
                font=font(23),
                fill=rgba(FG, start_a),
                anchor="lm",
            )
            x += 34 + d.textlength(name, font=font(23)) / SS + 44
        d.text(
            (60 * SS, 1022 * SS),
            f"A cube of mouse cortex, {edge / 1000:.1f} µm across, from electron "
            "microscopy (1 Dec)",
            font=font(18),
            fill=rgba(MUTED, start_a),
            anchor="lm",
        )
    if end_a > 0:
        yv = Y0 + 300 * PX + 14
        for xv in (X0 - VW / 2, X0 + 300 * PX + VW / 2):
            d.text(
                (xv * SS, yv * SS),
                "vessel",
                font=font(17),
                fill=rgba(MUTED, end_a),
                anchor="mt",
            )
        # 50 um scale bar, as view A
        yb = Y0 + 300 * PX + 60
        w = 3 * SS
        for seg in (
            [X0, yb, X0 + 50 * PX, yb],
            [X0, yb - 7, X0, yb + 7],
            [X0 + 50 * PX, yb - 7, X0 + 50 * PX, yb + 7],
        ):
            d.line([v * SS for v in seg], fill=rgba(FG, end_a), width=w)
        d.text(
            ((X0 + 50 * PX + 12) * SS, yb * SS),
            "50 µm",
            font=font(18),
            fill=rgba(FG, end_a),
            anchor="lm",
        )
        # the speck: four small corner marks and a quiet label beside it
        cx, cy = SPECK
        g, arm = 11, 7  # gap from the speck, arm length (px)
        for sx in (-1, 1):
            for sy in (-1, 1):
                x0, y0 = cx + sx * g, cy + sy * g
                d.line(
                    [x0 * SS, y0 * SS, (x0 - sx * arm) * SS, y0 * SS],
                    fill=rgba(FG, end_a),
                    width=SS * 2,
                )
                d.line(
                    [x0 * SS, y0 * SS, x0 * SS, (y0 - sy * arm) * SS],
                    fill=rgba(FG, end_a),
                    width=SS * 2,
                )
        d.text(
            ((cx + g + 12) * SS, cy * SS),
            "the cube, to scale",
            font=font(18),
            fill=rgba("#bdbdbd", end_a),
            anchor="lm",
        )
        # the model's fractions, below the square
        y = yb + 70
        d.text(
            (X0 * SS, y * SS),
            "Every point holds",
            font=font(22),
            fill=rgba(FG, end_a),
            anchor="lm",
        )
        x = X0
        for name, val, col in (*MODEL, MODEL_N):
            yy = y + 42
            d.rectangle(
                [x * SS, (yy - 10) * SS, (x + 20) * SS, (yy + 10) * SS],
                fill=rgba(col, end_a),
            )
            t = f"{name} {val}"
            d.text(
                ((x + 30) * SS, yy * SS),
                t,
                font=font(21),
                fill=rgba(FG, end_a),
                anchor="lm",
            )
            x += 30 + d.textlength(t, font=font(21)) / SS + 36
    return lay.resize((P, P), Image.LANCZOS)


def frame(pl, focal, edge, t):
    az, el, up = camera(t)
    s, c, u = zoom(t)
    cube = render_cube(pl, focal, az, el, up)
    k = s / (P / (2 * PSCALE) * 1000.0)  # scale of the rendered cube
    n = max(2, round(P * k))
    cube = cube.resize((n, n), Image.LANCZOS)
    img = background(s, c, float(np.clip((u - 0.25) / 0.45, 0, 1))).convert("RGBA")
    img.alpha_composite(cube, (round(c[0] - n / 2), round(c[1] - n / 2)))
    start_a = 1.0 - float(np.clip((t - T_TURN) / 0.35, 0, 1))
    end_a = float(np.clip((t - T_TURN - T_ZOOM) / 0.35, 0, 1))
    img.alpha_composite(overlay(start_a, end_a, edge))
    return img.convert("RGB")


def main(out_dir):
    out = Path(out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    surf, frac, focal, edge = load_cube()
    pl = pv.Plotter(off_screen=True, window_size=(P, P), border=False)
    pl.set_background("black")
    pl.enable_parallel_projection()
    actor = pl.add_mesh(
        surf,
        scalars="rgb",
        rgb=True,
        show_edges=True,
        edge_color="black",
        line_width=0.6,
        ambient=0.25,
    )
    n = round((T_TURN + T_ZOOM + T_HOLD) * FPS)
    keys = {
        0: "0.0 s",
        30: "1.0 s",
        52: "1.7 s",
        66: "2.2 s",
        82: "2.7 s",
        n - 1: "end",
    }
    stills = []
    for f in range(n):
        t = f / FPS
        u = ease((t - T_TURN) / T_ZOOM) if t > T_TURN else 0.0
        actor.prop.edge_opacity = 0.35 * (1 - min(1.0, u / 0.4))
        img = frame(pl, focal, edge, t)
        img.save(out / "frames" / f"f{f:04d}.png")
        if f in keys:
            p = out / f"card2_{f:03d}.png"
            img.save(p)
            stills.append((p, keys[f]))
    pl.close()
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(FPS),
            "-i",
            str(out / "frames" / "f%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(out / "card2_preview.mp4"),
        ],
        check=True,
    )
    # contact sheet, 3 x 2
    w = P // 2
    sheet = Image.new("RGB", (3 * w + 20, 2 * (w + 44) + 10), "black")
    dr = ImageDraw.Draw(sheet)
    for i, (p, lab) in enumerate(stills):
        x, y = (i % 3) * (w + 10), (i // 3) * (w + 54)
        dr.text((x + 6, y + 8), lab, font=ImageFont.truetype(FONT, 24), fill="white")
        sheet.paste(Image.open(p).resize((w, w), Image.LANCZOS), (x, y + 44))
    sheet.save(out / "sheet.png")
    info = {"volume_fractions": frac, "edge_nm": edge, "frames": n, "fps": FPS}
    (out / "card2.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])

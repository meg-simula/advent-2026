"""Frames for the MRI2FEM I door (Mardal, Rognes, Thompson & Valnes,
Mathematical Modeling of the Human Brain, Simula SpringerBriefs 2022; the
chapter 3 pipeline): from a T1-weighted MRI to surfaces, a mesh and, as an
example of what the mesh is for, a tracer diffusing into the left hemisphere,
from the re-runs (work/: as published; work_fine/: the mesh at SVM-Tk
resolution 64, run_fine.sh).

Phases (panel frames, 1080 x 1080):
  image      the T1 image as three parallel axial slices stacked in 3D,
             appearing from the bottom up (extract_image.py: only the brain
             and a few mm around it; soft, rounded edges)
  surface    the pial surface found by FreeSurfer (lh.pial, from the data
             set; recon-all not re-run) drawn on the slices, then the surface
             itself inside the stack, the slices fading away
  mesh       the volume mesh SVM-Tk made from the smoothed surface, its
             edges drawn, and a notch growing into it towards the slices'
             corner: whole tetrahedra
  diffusion  the computed tracer concentration (diffusion.py, saved every
             30 min) on the hemisphere with the same notch over the first
             SHOW hours, relative to the surface value (2.813e-3 AU), linear
             in time between saves; top right, the hemisphere's average
             (amounts.csv / volume)
  sections   the computed tracer on coronal, axial and sagittal sections at
             gMRI-like times (3, 6, 24, 48 h) over the T1 image of each
             section (sections-data first: results/sections.npz)

Each card is framed once: a probe render finds what is on screen, and the
camera is moved so that it sits centred and fills about FILL of the panel.
Coordinates: FreeSurfer surface RAS (mm), as lh.pial and the meshes.

Usage: python mri2fem_frames.py frames <out dir> [workers] [only this phase]
       python mri2fem_frames.py preview <phase> <frac> <out.png>
       python mri2fem_frames.py cmaps <out.png>   (the colour-map comparison)
       python mri2fem_frames.py sections-data results/sections.npz
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import meshio
import numpy as np
import pyvista as pv
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
W = HERE / "work"  # the published pipeline (surfaces)
MESH = HERE / os.environ.get("MESH_DIR", "work_fine")  # mesh and diffusion
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
N = {"image": 120, "surface": 105, "mesh": 150, "diffusion": 225, "sections": 120}
TISSUE = "#d9c2b8"  # the brain tissue
EDGE = "#5e4a45"  # mesh edges, darker than the tissue
INNER = "#b39088"  # the faces of the tetrahedra the notch opens
LINE = "#e8d7ab"  # champagne: the surface on the slices
SHINE = {"specular": 0.25, "specular_power": 20}
C_SURF = 2.813e-3  # AU, the boundary value (diffusion.py)
SAVE = 30.0  # min between saved solutions (every 10th step of 3 min)
SHOW = 24.0  # hours shown (the book's research question: "up to 24 hours")
FILL = 0.80  # the object's larger extent, as a share of the panel
# candidate colour maps for the tracer, side by side in the comparison sheet
# (cmaps); CMAP selects the one used
CMAPS = {
    "rocket": matplotlib.colors.ListedColormap(
        sns.color_palette("rocket", as_cmap=True)(np.linspace(0.12, 1.0, 256))
    ),
    "magma": matplotlib.colors.ListedColormap(
        matplotlib.colormaps["magma"](np.linspace(0.15, 1.0, 256))
    ),
    # deep navy -> violet -> rose -> champagne (the calendar's #e8d7ab)
    "dusk": matplotlib.colors.LinearSegmentedColormap.from_list(
        "dusk",
        ["#1b1d3c", "#33306f", "#6a3f98", "#b0558f", "#e2808a", "#f0b49a", "#efe2be"],
    ),
    # warm, lajolla-like: dark umber -> red -> amber -> pale cream
    "ember": matplotlib.colors.LinearSegmentedColormap.from_list(
        "ember",
        ["#211618", "#4f1f24", "#8f2c2c", "#c9532f", "#e58e45", "#f1c67c", "#fbf1cf"],
    ),
    # bilbao-like (reversed): deep maroon -> clay -> sand -> paper
    "clay": matplotlib.colors.LinearSegmentedColormap.from_list(
        "clay",
        ["#2a1214", "#5b1f22", "#8e3d36", "#a86d5a", "#c09f8c", "#ddd2c8", "#f8f6f0"],
    ),
}
# more candidates
CMAPS.update(
    {
        # dark bronze -> gold -> the calendar's champagne
        "gold": matplotlib.colors.LinearSegmentedColormap.from_list(
            "gold",
            [
                "#1c1408",
                "#4a3112",
                "#87581c",
                "#c08a2c",
                "#e3b955",
                "#f3dc9a",
                "#fbf3dc",
            ],
        ),
        # deep navy -> steel blue -> ice
        "ice": matplotlib.colors.LinearSegmentedColormap.from_list(
            "ice",
            [
                "#0b1026",
                "#16285a",
                "#24508f",
                "#3f84bd",
                "#7db8dc",
                "#c4e3f2",
                "#f2fafd",
            ],
        ),
        # deep teal -> sea green -> pale gold
        "lagoon": matplotlib.colors.LinearSegmentedColormap.from_list(
            "lagoon",
            [
                "#06222b",
                "#0c4450",
                "#11706e",
                "#3c9b80",
                "#8bc28c",
                "#d6df9f",
                "#fbf5d2",
            ],
        ),
        "plasma": matplotlib.colors.ListedColormap(
            matplotlib.colormaps["plasma"](np.linspace(0.05, 0.97, 256))
        ),
    }
)
# stains: no tracer in the brain's own colour, the tracer as a saturated
# stain that is strongest at the surface (no white peak)
for _name, _hi in (
    ("stain teal", ["#d9c2b8", "#a9b9ad", "#5f9c98", "#1f7a7f", "#0b5560"]),
    ("stain violet", ["#d9c2b8", "#bba3b9", "#8f6fae", "#62409a", "#3d2272"]),
    ("stain amber", ["#d9c2b8", "#dcae7f", "#d58a3e", "#b9621a", "#8a400d"]),
    ("stain crimson", ["#d9c2b8", "#d39a98", "#c0606a", "#9c2f45", "#6e1530"]),
):
    CMAPS[_name] = matplotlib.colors.LinearSegmentedColormap.from_list(_name, _hi)
CMAP = os.environ.get("CMAP", "stain teal")  # no white peak; tissue -> teal stain
_d = {}


def data():
    if "grid" in _d:
        return _d
    im = np.load(HERE / "results/image.npz")
    surf = pv.read(W / "lh.pial.stl")
    m = meshio.read(MESH / "ernie.mesh")
    tets = m.cells_dict["tetra"]
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, m.points)
    grid.point_data["pid"] = np.arange(grid.n_points)
    p = m.points[tets]
    vol = (
        np.abs(
            np.einsum(
                "ij,ij->i",
                p[:, 1] - p[:, 0],
                np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]),
            )
        ).sum()
        / 6
    )
    _d.update(
        vol=im["vol"].astype(float),
        mask=im["mask"].astype(bool),
        affine=im["affine"],
        window=im["window"],
        surf=surf,
        grid=grid,
        volume=vol,
        centre=np.array(surf.center),
        bounds=np.array(surf.bounds),
    )
    return _d


def plotter(size=(1080, 1080)):
    pl = pv.Plotter(off_screen=True, window_size=size, border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    pl.enable_depth_peeling(number_of_peels=6)
    return pl


def view_dir(azimuth, elevation):
    a, e = np.radians(azimuth), np.radians(elevation)
    return np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])


def camera(pl, azimuth, elevation, focal, dist):
    """Azimuth 180: from the left (-x); 90: from the front (+y); z up."""
    f = np.asarray(focal, float)
    pl.camera.focal_point = tuple(f)
    pl.camera.position = tuple(f + dist * view_dir(azimuth, elevation))
    pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = 30
    pl.camera_set = True
    pl.renderer.ResetCameraClippingRange()


def shot(pl):
    pl.render()
    img = Image.fromarray(pl.screenshot(None, return_img=True))
    pl.close()
    return img


def ease(x):
    return 0.5 - 0.5 * np.cos(np.pi * float(np.clip(x, 0, 1)))


def fit(key, build, azimuth, elevation, fill=FILL, lower=0.0):
    """The camera (focal point, distance) that shows what build(pl) draws
    centred (or `lower` of the panel below centre) and filling `fill` of the
    panel, seen from (azimuth, elevation):
    found from small probe renders (twice, for the perspective)."""
    if key in _d.setdefault("fits", {}):
        return _d["fits"][key]
    f, dist, n = data()["centre"].copy(), 330.0, 270
    look = -view_dir(azimuth, elevation)
    right = np.cross(look, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    for _ in range(4):
        pl = plotter((n, n))
        build(pl)
        camera(pl, azimuth, elevation, f, dist)
        a = np.asarray(shot(pl)).max(axis=2) > 10
        ys, xs = np.nonzero(a)
        per_px = 2 * dist * np.tan(np.radians(15)) / n
        # the centre: between the box's and the drawn pixels' (a notched
        # shape looks centred by its mass, not by its box)
        cx = 0.25 * (xs.min() + xs.max()) + 0.5 * xs.mean()
        cy = 0.25 * (ys.min() + ys.max()) + 0.5 * ys.mean()
        f = f + right * (cx - n / 2) * per_px - up * (cy - n / 2 - lower * n) * per_px
        size = max(xs.max() - xs.min(), ys.max() - ys.min()) / n
        dist *= size / fill
    _d["fits"][key] = (f, dist)
    return f, dist


def mix(a, b, w):
    return (1 - w) * np.asarray(a[0]) + w * np.asarray(b[0]), (1 - w) * a[1] + w * b[1]


def corner():
    """The corner of the cut-away: 30 % of the way in from the medial side,
    and the hemisphere's middle front-to-back and top-to-bottom. The slices
    pass through it; the notch removes what lies lateral, in front of and
    above it (towards the camera)."""
    b = data()["bounds"]
    return np.array(
        [b[1] - 0.3 * (b[1] - b[0]), 0.5 * (b[2] + b[3]), 0.5 * (b[4] + b[5])]
    )


def notch(f=1.0):
    """The notch's box, grown a fraction f of the way from the hemisphere's
    outer corner (lateral, front, top) to the corner."""
    b, c = data()["bounds"], corner()
    outer = np.array([b[0], b[3], b[5]])
    q = outer + f * (c - outer)
    return (b[0] - 1, q[0], q[1], b[3] + 1, q[2], b[5] + 1)


# the opening: three parallel axial T1 slices, low, middle and high through
# the hemisphere
AXIAL = (0.30, 0.57, 0.85)  # fractions of the hemisphere's height


def axial_slices():
    """The three axial slices as textured planes in surface RAS: the T1 in
    grey, upsampled 3x, with a soft, rounded edge (the brain mask upsampled
    and blurred, so no voxel steps), transparent outside; and each slice's
    height."""
    if "axial" in _d:
        return _d["axial"]
    from scipy import ndimage

    d = data()
    # the brain itself: the stored mask (brain + 4 mm) eroded back by 4 voxels
    brain = ndimage.binary_erosion(d["mask"], iterations=4).astype(float)
    vol, aff = d["vol"], d["affine"]
    lo, hi = d["window"]
    b = d["bounds"]
    n0, _, n2 = vol.shape
    out = []
    for f in AXIAL:
        z = b[4] + f * (b[5] - b[4])
        k = int(np.rint(np.linalg.solve(aff, np.r_[d["centre"][:2], z, 1.0])[1]))
        z = aff[2, 1] * k + aff[2, 3]
        # texture rows: y (front) descending; columns: x ascending
        g = np.clip((vol[:, k, :] - lo) / (hi - lo), 0, 1).T[::-1, ::-1]
        m = brain[:, k, :].T[::-1, ::-1]
        g = ndimage.zoom(g, 3, order=1)
        m = ndimage.gaussian_filter(ndimage.zoom(m, 3, order=1), 2.5)
        alpha = np.clip((m - 0.35) / 0.3, 0, 1)
        rgba = np.dstack([g, g, g, alpha])
        tex = pv.Texture((255 * rgba).astype(np.uint8))
        x0, x1 = aff[0, 0] * (n0 - 1) + aff[0, 3], aff[0, 3]  # x of i0 = n0-1, 0
        y0, y1 = aff[1, 3], aff[1, 2] * (n2 - 1) + aff[1, 3]
        plane = pv.Plane(
            center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), z),
            direction=(0, 0, 1),
            i_size=abs(x1 - x0) + 1,
            j_size=abs(y1 - y0) + 1,
            i_resolution=1,
            j_resolution=1,
        )
        out.append((plane, tex, z))
    _d["axial"] = out
    return out


def add_slices(pl, alphas=(1.0, 1.0, 1.0)):
    for (plane, tex, _), a in zip(axial_slices(), alphas):
        if a > 0.01:
            pl.add_mesh(plane, texture=tex, opacity=float(a), lighting=False)


def add_surface(pl):
    pl.add_mesh(data()["surf"], color=TISSUE, smooth_shading=True, **SHINE)


# one camera path over the phases, from the front left and above: the stack
# of slices at a slant, then into the notch
PATH = {
    "image": ((116, 21), (132, 22)),
    "surface": ((132, 22), (148, 28)),
    "mesh": ((148, 28), (136, 28)),
    "diffusion": ((136, 28), (152, 26)),
}


def pose(phase, s):
    (a0, e0), (a1, e1) = PATH[phase]
    return a0 + (a1 - a0) * s, e0 + (e1 - e0) * s


def frame_of(phase, which="mid"):
    """The camera framing of a phase's content, at the phase's middle pose."""
    az, el = pose(phase, 0.5)
    if which == "slices":
        return fit(("slices", phase), add_slices, az, el)
    if which == "surface":
        return fit(("surface", phase), add_surface, az, el)
    small = phase == "diffusion"  # room for the curve at the top right
    return fit(
        ("notch", phase),
        lambda pl: pl.add_mesh(notched(1.0), color="white", show_scalar_bar=False),
        az,
        el,
        fill=0.72 if small else FILL,
        lower=0.06 if small else 0.0,
    )


def image_frame(i):
    """The three axial slices appearing from the bottom up, the camera
    turning gently round the stack."""
    s = i / (N["image"] - 1)
    alphas = [ease((s - 0.04 - 0.2 * j) / 0.28) for j in range(3)]
    pl = plotter()
    add_slices(pl, alphas)
    az, el = pose("image", s)
    camera(pl, az, el, *frame_of("image", "slices"))
    return shot(pl), {"phase": "image"}


def surface_frame(i):
    """The pial surface drawn on the slices; then the surface itself appears
    inside the stack, and the slices fade away (whole renders cross-faded,
    so nothing is see-through), the camera closing in on the surface."""
    s = i / (N["surface"] - 1)
    d = data()
    lines = ease(s / 0.28)
    inside = ease((s - 0.3) / 0.25)  # the surface appears in the stack
    alone = ease((s - 0.6) / 0.28)  # the slices go
    az, el = pose("surface", s)
    cam = mix(frame_of("surface", "slices"), frame_of("surface", "surface"), alone)

    def render(slices_on, surface_on):
        pl = plotter()
        if slices_on:
            add_slices(pl)
            for _, _, z in axial_slices():
                cut = d["surf"].slice(normal=(0, 0, 1), origin=(0, 0, z))
                cut.points += np.array([0, 0, 0.8], np.float32)  # just above
                pl.add_mesh(
                    cut,
                    color=LINE,
                    line_width=4,
                    render_lines_as_tubes=True,
                    opacity=float(lines),
                    lighting=False,
                )
        if surface_on:
            add_surface(pl)
        camera(pl, az, el, *cam)
        return shot(pl)

    if inside <= 0:
        return render(True, False), {"phase": "surface"}
    if alone <= 0:
        img = render(True, True)
        if inside < 1:
            img = Image.blend(render(True, False), img, inside)
        return img, {"phase": "surface"}
    img = render(False, True)
    if alone < 1:
        img = Image.blend(render(True, True), img, alone)
    return img, {"phase": "surface"}


def boundary_keys():
    """The mesh's boundary triangles (sorted vertex ids), to tell them from
    the faces the notch opens."""
    if "bkeys" not in _d:
        b = data()["grid"].extract_surface()
        f = np.sort(b.point_data["pid"][b.faces.reshape(-1, 4)[:, 1:]], axis=1)
        _d["bkeys"] = set(map(tuple, f))
    return _d["bkeys"]


def notched(f):
    """The mesh's surface with a notch grown a fraction f: whole tetrahedra,
    each face marked as the brain's surface (0) or opened by the notch (1)."""
    g = data()["grid"]
    if f < 0.01:
        part = g.extract_surface()
    else:
        part = g.clip_box(notch(f), invert=True, crinkle=True).extract_surface()
    tri = np.sort(part.point_data["pid"][part.faces.reshape(-1, 4)[:, 1:]], axis=1)
    keys = boundary_keys()
    part.cell_data["inner"] = np.array([tuple(t) not in keys for t in tri], float)
    return part


def mesh_frame(i):
    """The mesh's surface with its edges (cross-faded in from the smooth
    surface), then a notch growing in towards the corner: whole tetrahedra,
    the opened faces a shade darker; the camera follows the notch."""
    s = i / (N["mesh"] - 1)
    f = ease((s - 0.2) / 0.5)
    az, el = pose("mesh", s)
    cam = mix(frame_of("mesh", "surface"), frame_of("mesh"), f)
    close = ease((s - 0.72) / 0.28)  # then closer, into the notch's corner
    if close > 0:
        c = corner()
        cam = (
            (1 - 0.4 * close) * cam[0] + 0.4 * close * c,
            cam[1] * (1 - 0.4 * close),
        )
    pl = plotter()
    pl.add_mesh(
        notched(f),
        scalars="inner",
        cmap=matplotlib.colors.ListedColormap([TISSUE, INNER]),
        clim=(0, 1),
        show_edges=True,
        edge_color=EDGE,
        line_width=0.8,
        show_scalar_bar=False,
        **SHINE,
    )
    camera(pl, az, el, *cam)
    img = shot(pl)
    if s < 0.15:  # from the smooth surface of the surface card
        pl = plotter()
        add_surface(pl)
        camera(pl, az, el, *cam)
        img = Image.blend(shot(pl), img, ease(s / 0.15))
    return img, {"phase": "mesh"}


def solution(t):
    """The concentration (relative to the surface value) at time t (min),
    linear between the saved solutions, on the solution's own mesh."""
    k = int(t // SAVE)
    w = (t - k * SAVE) / SAVE
    a = pv.read(MESH / f"results/u{k:06d}.vtu")
    name = a.point_data.keys()[0]
    u = a.point_data[name]
    if w > 1e-9:
        u = (1 - w) * u + w * pv.read(MESH / f"results/u{k + 1:06d}.vtu").point_data[
            name
        ]
    a.point_data["c"] = u / C_SURF
    return a


def average_curve(img, frac, x0=640, y0=40, w=380, h=90):
    """The hemisphere's average concentration over the hours shown
    (amounts.csv divided by the mesh's volume, relative to the surface
    value), drawn small with a dot at the moment; at 4x, scaled down."""
    ss = 4
    t = np.loadtxt(MESH / "results/times.csv") / (60 * SHOW)
    q = np.loadtxt(MESH / "results/amounts.csv") / (data()["volume"] * C_SURF)
    keep = t <= 1.0
    t, q = t[keep], q[keep]
    big = Image.new("RGBA", ((w + 24) * ss, (h + 24) * ss), (0, 0, 0, 0))
    b = ImageDraw.Draw(big)

    def fy(v):
        return (12 + h - h * v) * ss

    for v in (0.0, 1.0):
        b.line(
            [(12 * ss, fy(v)), ((12 + w) * ss, fy(v))], fill=(70, 70, 70, 255), width=ss
        )
    b.line(
        [((12 + w * tt) * ss, fy(v)) for tt, v in zip(t, q)],
        fill=(232, 215, 171, 255),
        width=3 * ss,
    )
    cx, cy, r = (12 + w * frac) * ss, fy(np.interp(frac, t, q)), 8 * ss
    b.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(255, 255, 255, 255))
    small = big.resize((w + 24, h + 24), Image.LANCZOS)
    img.paste(small, (x0 - 12, y0 - 12), small)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 22)
    label = "average in the hemisphere"
    d.text(
        (x0 + w - f.getlength(label), y0 + h + 16), label, font=f, fill=(220, 220, 220)
    )
    fs = ImageFont.truetype(FONT, 18)
    d.text((x0 - 30, y0 - 2), "1", font=fs, fill=(160, 160, 160))
    d.text((x0 - 30, y0 + h - 10), "0", font=fs, fill=(160, 160, 160))


def notch_cut(grid):
    """The grid without the notch, cut in one go along the scalar
    min(qx - x, y - qy, z - qz) (positive inside the notch's box), so the cut
    is watertight (clip_box's separate planes left cracks)."""
    b = notch()
    p = grid.points
    grid.point_data["into"] = np.minimum(
        np.minimum(b[1] - p[:, 0], p[:, 1] - b[2]), p[:, 2] - b[4]
    )
    return grid.clip_scalar(scalars="into", value=0.0, invert=True)


def tracer_render(t, az, el, cam, cmap):
    part = notch_cut(solution(t))
    pl = plotter()
    pl.add_mesh(
        part,
        scalars="c",
        cmap=cmap,
        clim=(0, 1),
        show_scalar_bar=False,
        smooth_shading=True,
        **SHINE,
    )
    camera(pl, az, el, *cam)
    return shot(pl)


def diffusion_frame(i):
    s = i / (N["diffusion"] - 1)
    t = 60 * SHOW * s
    az, el = pose("diffusion", s)
    img = tracer_render(t, az, el, frame_of("diffusion"), CMAPS[CMAP])
    average_curve(img, s)
    h = t / 60
    return img, {"phase": "diffusion", "t_h": round(h, 2), "stamp": f"{h:.0f} h"}


# the sections card: the computed tracer on coronal, axial and sagittal
# sections at gMRI-like times after injection (the book's ref. [54], Ringstad
# et al., JCI Insight 2018: T1 MRI before and after intrathecal gadobutrol "at
# defined time points, including at 24 hours, 48 hours"; 3 h and 6 h on the
# day of injection), over the T1 image of each section
SECTION_TIMES = (3.0, 6.0, 24.0, 48.0)  # hours
SECTIONS = ("coronal", "axial", "sagittal")


def section_grids():
    """Per section through the hemisphere's centre: the windowed T1 (NaN
    outside the brain and its margin) and its voxel centres in surface RAS,
    as 2D arrays in display orientation (coronal and axial: the patient's
    left on the right, as radiology shows them; axial: front at the top;
    sagittal: front on the left), cropped to the brain."""
    d = data()
    vol, mask, aff = d["vol"], d["mask"], d["affine"]
    lo, hi = d["window"]
    c = np.rint(np.linalg.solve(aff, np.r_[d["centre"], 1.0])[:3]).astype(int)
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in vol.shape], indexing="ij"), -1)
    t1 = np.where(mask, np.clip((vol - lo) / (hi - lo), 0, 1), np.nan)
    out = {}
    for name in SECTIONS:
        if name == "coronal":  # axis 2 (A) fixed: rows I down, columns L right
            a, v = t1[:, :, c[2]].T, ijk[:, :, c[2]].transpose(1, 0, 2)
        elif name == "axial":  # axis 1 (I) fixed: rows A up, columns L right
            a, v = t1[:, c[1], :].T[::-1], ijk[:, c[1], :].transpose(1, 0, 2)[::-1]
        else:  # axis 0 (L) fixed: rows I down, columns A left
            a, v = t1[c[0], :, :][:, ::-1], ijk[c[0], :, :][:, ::-1]
        rows = np.flatnonzero(np.isfinite(a).any(axis=1))
        cols = np.flatnonzero(np.isfinite(a).any(axis=0))
        sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        xyz = v[sl] @ aff[:3, :3].T + aff[:3, 3]
        out[name] = (a[sl], xyz)
    return out


def sections_data(out):
    """The T1 sections and the computed tracer on them (relative to the
    surface value; NaN outside the simulated hemisphere) at SECTION_TIMES,
    sampled from the fine-mesh run's saved solutions at the voxel centres."""
    res = {}
    grids = section_grids()
    for name, (t1, xyz) in grids.items():
        res[f"{name}_t1"] = t1.astype(np.float32)
    for h in SECTION_TIMES:
        u = solution(60 * h)
        for name, (t1, xyz) in grids.items():
            probe = pv.PolyData(xyz.reshape(-1, 3)).sample(u)
            ok = probe.point_data["vtkValidPointMask"].astype(bool)
            c = np.where(ok, probe.point_data["c"], np.nan).reshape(t1.shape)
            res[f"{name}_{h:g}h"] = c.astype(np.float32)
        print(f"sections at {h:g} h", flush=True)
    np.savez_compressed(out, **res)


def overlay(t1, c, cmap):
    """The tracer over the T1 section, as gMRI shows enhancement: the
    colour's opacity rising with the concentration (transparent below 2 %,
    78 % from 32 % of the surface value up, so the anatomy shows through),
    the T1 in grey beneath, black outside the brain."""
    g = np.nan_to_num(t1, nan=0.0)
    rgb = np.repeat(g[..., None], 3, axis=2)
    cc = np.nan_to_num(c, nan=0.0)
    col = np.asarray(cmap(np.clip(cc, 0, 1)))[..., :3]
    a = 0.78 * np.clip((cc - 0.02) / 0.3, 0, 1)[..., None]
    rgb = (1 - a) * rgb + a * col
    rgb[~np.isfinite(t1)] = 0.0
    return Image.fromarray((255 * rgb).astype(np.uint8))


def sections_frame(i):
    """Rows: coronal, axial, sagittal; columns: the times after injection,
    each fading in in turn."""
    s = i / (N["sections"] - 1)
    if "sections" not in _d:
        _d["sections"] = dict(np.load(HERE / "results/sections.npz"))
    sd = _d["sections"]
    cmap = CMAPS[CMAP]
    img = Image.new("RGB", (1080, 1080), "black")
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 26)
    fr = ImageFont.truetype(FONT, 22)
    cw, gap = 212, 12
    x0 = (1080 - (4 * cw + 3 * gap)) // 2  # centred; the colour bar below
    heights = [
        int(cw * sd[f"{n}_t1"].shape[0] / sd[f"{n}_t1"].shape[1]) for n in SECTIONS
    ]
    y = 40
    for j, h in enumerate(SECTION_TIMES):  # column labels
        a = ease((s - 0.06 - 0.17 * j) / 0.14)
        label = f"{h:g} h"
        g = int(235 * a)
        d.text(
            (x0 + j * (cw + gap) + (cw - f.getlength(label)) / 2, y),
            label,
            font=f,
            fill=(g, g, g),
        )
    y += 50
    for r, name in enumerate(SECTIONS):
        d.text((x0, y), name, font=fr, fill=(170, 170, 170))
        y += 32
        t1 = sd[f"{name}_t1"]
        for j, h in enumerate(SECTION_TIMES):
            a = ease((s - 0.06 - 0.17 * j) / 0.14)
            if a <= 0:
                continue
            tile = overlay(t1, sd[f"{name}_{h:g}h"], cmap).resize(
                (cw, heights[r]), Image.LANCZOS
            )
            if a < 1:
                tile = Image.blend(Image.new("RGB", tile.size, "black"), tile, a)
            img.paste(tile, (x0 + j * (cw + gap), y))
        y += heights[r] + gap
    return img, {"phase": "sections"}


def cmap_sheet(out):
    """The colour-map comparison, on black: per candidate, the 3D card at 6 h
    and 24 h and two sections over the T1 (coronal at 24 h, axial at 6 h),
    with its colour bar."""
    az, el = pose("diffusion", 0.5)
    cam = frame_of("diffusion")
    sd = dict(np.load(HERE / "results/sections.npz"))
    cell = 300
    sheet = Image.new("RGB", (cell * 4, (cell + 56) * len(CMAPS)), "black")
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(FONT, 22)
    for r, (name, cmap) in enumerate(CMAPS.items()):
        y = r * (cell + 56)
        for c, h in enumerate((6.0, 24.0)):
            img = tracer_render(60 * h, az, el, cam, cmap).resize((cell, cell))
            sheet.paste(img, (c * cell, y + 46))
            d.text((c * cell + 8, y + 50), f"{h:g} h", font=f, fill=(200, 200, 200))
        for c, (sec, h) in enumerate((("coronal", 24.0), ("axial", 6.0))):
            t1 = sd[f"{sec}_t1"]
            tile = overlay(t1, sd[f"{sec}_{h:g}h"], cmap)
            tile.thumbnail((cell - 10, cell - 10), Image.LANCZOS)
            sheet.paste(tile, ((2 + c) * cell + 5, y + 46))
            d.text(
                ((2 + c) * cell + 8, y + 50),
                f"{sec}, {h:g} h",
                font=f,
                fill=(200, 200, 200),
            )
        bar = (np.asarray(cmap(np.linspace(0, 1, 360)))[:, :3] * 255).astype(np.uint8)
        sheet.paste(
            Image.fromarray(np.repeat(bar[None], 16, axis=0)), (cell * 2, y + 14)
        )
        d.text((10, y + 10), name, font=f, fill=(255, 255, 255))
    sheet.save(out)


MAKE = {
    "image": image_frame,
    "surface": surface_frame,
    "mesh": mesh_frame,
    "diffusion": diffusion_frame,
    "sections": sections_frame,
}


def job(args):
    phase, i, path = args
    img, info = MAKE[phase](i)
    img.save(path)
    return info


def frames(out, workers=3, only=None):
    """All phases, or only one (re-rendered in place, the rest kept)."""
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
        info += [None] * (len(jobs) - len(info))  # a phase added at the end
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
        phase = sys.argv[2]
        MAKE[phase](round(float(sys.argv[3]) * (N[phase] - 1)))[0].save(sys.argv[4])
    elif sys.argv[1] == "cmaps":
        cmap_sheet(sys.argv[2])
    elif sys.argv[1] == "sections-data":
        sections_data(sys.argv[2])
    elif sys.argv[1] == "frames":
        frames(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            sys.argv[4] if len(sys.argv) > 4 else None,
        )

"""One tracer colour per compartment, and a sheet comparing the schemes.

The idea: one shared lightness ramp, black to bright on the paper's linear
0-2 mmol/l, so brighter always means more tracer; the hue says where. The
fluid (CSF) keeps the gadolinium gold; the other maps take gold's CIELAB
lightness at each of its stops, with their own hue and gold's chroma where
the sRGB gamut allows it.

  A  fluid gold, around the arteries rose, brain tissue teal
  B  fluid gold, around the arteries rose, brain tissue violet
  C  fluid gold, around the arteries rose with a saturated top (CIELAB
     L* 80) instead of near-white, so its hue still shows where the tracer
     is densest, brain tissue ember orange (gold keeps its champagne top)

Tiles: card 3 (baseline, CSF volume and the arteries) at 4 and 6 h, the
24 h coronal cut (CSF, tissue and the clipped arteries), the two models at
5 h (CSF volume and arteries); then a row as seen with deuteranopia (Machado
et al. 2009, severity 1, in linear RGB). Each tile has thin stacked colour
bars for the compartments it shows, on one 0-2+ mmol/l axis.

Usage: python compartments.py <out.png>
"""

import sys

import finale3 as G3
import finale4 as F4
import finale5 as F5
import finale_frames as F
import matplotlib
import numpy as np
import transport_frames as T
from PIL import Image, ImageDraw, ImageFont

P = T.P
FONT = F5.FONT
GOLD = ("#000000", "#3a2e12", "#8a6d24", "#f1b52f", "#f8ea83", "#fbfcda")
POS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
HUES = {"rose": 350.0, "teal": 200.0, "violet": 300.0}  # CIELAB hue angle, degrees
TRIPLES = {
    "A": {"csf": "gold", "pvs": "rose", "tissue": "teal"},
    "B": {"csf": "gold", "pvs": "rose", "tissue": "violet"},
    # C, the scheme in use: the brain in ember orange
    "C": {"csf": "gold", "pvs": "rose80", "tissue": "ember66"},
}
TOP = 80.0  # C: the lightness the capped maps stop at
NAMES = {"csf": "in the fluid", "pvs": "around the arteries", "tissue": "in the brain"}
# Brain tissue: the model's concentration there is the one in the
# extracellular space, a share ECS_SHARE of the tissue (time_dependent.py:
# phi = ecs_share in the parenchyma; configfiles: ecs_share 0.2). Per volume
# of tissue, as MRI sees it and as the paper's own slice figures show it
# (overview_plot.py: par["c_t"] *= 0.2, on its own colour scale, mako 0-0.05
# mmol/l, the CSF on ember 0-1), it is ECS_SHARE times that. Use tissue_bulk()
# wherever tissue tracer is drawn next to the fluid's.
ECS_SHARE = 0.2


def tissue_bulk(c):
    """Tissue concentration per volume of tissue (mmol/l)."""
    return ECS_SHARE * np.asarray(c)


# The top of the tissue scale per volume of tissue (mmol/l), shared by every
# card that draws tissue tracer: on the slices at 24 h the values are 0.03
# (median), 0.33 (90th percentile), 0.7 (99th); 0.2 keeps the gradient from
# the surface inwards (the paper's 0.05 saturates a third of the tissue).
TISSUE_TOP = 0.2


DEUTAN = np.array(  # Machado, Oliveira and Fernandes 2009, deuteranopia, severity 1
    [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ]
)

# --- colour --------------------------------------------------------------------------

XYZ = np.array(
    [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
)
WHITE = np.array([0.9505, 1.0, 1.089])


def to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(lin):
    lin = np.asarray(lin, float)
    return np.where(
        lin <= 0.0031308, 12.92 * lin, 1.055 * np.abs(lin) ** (1 / 2.4) - 0.055
    )


def lab(rgb):
    x = (XYZ @ to_linear(rgb)) / WHITE
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def from_lab(L, a, b):
    fy = (L + 16) / 116
    f = np.array([fy + a / 500, fy, fy - b / 200])
    x = np.where(f**3 > 0.008856, f**3, (f - 16 / 116) / 7.787) * WHITE
    return to_srgb(np.linalg.solve(XYZ, x))


def matched(hue, top=None, cmax=None):
    """A map with gold's lightness at each stop (at most top, if given), the
    given hue, and gold's chroma (at least its peak's above top - 6, or up to
    cmax there, if given) or the most the sRGB gamut allows at that
    lightness."""
    stops = []
    peak = max(np.hypot(*lab(matplotlib.colors.to_rgb(hx))[1:]) for hx in GOLD)
    for p, hx in zip(POS, GOLD):
        L, a, b = lab(matplotlib.colors.to_rgb(hx))
        C = np.hypot(a, b)
        if top is not None and L > top - 6:
            L, C = top - 6 + 6 * (p - 0.75) / 0.25, cmax or peak
        hh = hue if np.isscalar(hue) else hue[0] + (hue[1] - hue[0]) * p
        h = np.radians(hh)
        lo, hi = 0.0, C
        for _ in range(30):  # largest chroma <= gold's that stays in gamut
            mid = (lo + hi) / 2
            rgb = from_lab(L, mid * np.cos(h), mid * np.sin(h))
            lo, hi = (mid, hi) if np.all((rgb >= 0) & (rgb <= 1)) else (lo, mid)
        rgb = np.clip(from_lab(L, lo * np.cos(h), lo * np.sin(h)), 0, 1)
        stops.append((p, tuple(rgb)))
    return matplotlib.colors.LinearSegmentedColormap.from_list("", stops)


MAPS = {
    "gold": matplotlib.colors.LinearSegmentedColormap.from_list(
        "", list(zip(POS, GOLD))
    )
}
MAPS.update({k: matched(h) for k, h in HUES.items()})
MAPS.update({f"{k}80": matched(h, TOP) for k, h in HUES.items()})
# richer purples for the brain (gold's lightness broken at the top: a violet
# cannot be very saturated at L* 80 in sRGB), chroma up to the gamut there
PURPLES = {
    "purple66": (300.0, 66.0),  # violet, top L* 66
    "indigo64": (285.0, 64.0),  # towards indigo, top L* 64
    "royal64": (312.0, 64.0),  # royal purple, top L* 64
}
MAPS.update({k: matched(h, top, cmax=130.0) for k, (h, top) in PURPLES.items()})
# other candidates for the brain (orange, another gold, hot pink),
# each with a saturated top and no white, so it stays apart from the
# champagne fluid; hue as (start, end) runs along the ramp
BRAINS = {
    "ember66": ((30.0, 55.0), 66.0),  # deep red to saturated orange
    "amber62": (75.0, 62.0),  # deep amber / ochre
    "hotpink60": (0.0, 60.0),  # hot pink
    # a deeper magenta purple, a clear blue and a sky blue (the Okabe-Ito sky
    # blue's hue)
    "orchid58": (325.0, 58.0),  # deep orchid / magenta purple
    "azure62": (272.0, 62.0),  # clear blue, between cornflower and the Okabe-Ito blue
    "sky72": (251.0, 72.0),  # sky blue
}
MAPS.update({k: matched(h, top, cmax=130.0) for k, (h, top) in BRAINS.items()})
try:  # the paper's own map for the brain (overview_plot.py: mako)
    import seaborn

    MAPS["mako"] = seaborn.color_palette("mako", as_cmap=True)
except ImportError:
    pass


def rgb_over(c, context, cmap):
    """A map's colour over a context colour, opacity sqrt(c / 2 mmol/l) (as
    finale4.rgb_tracer)."""
    x = np.clip(np.nan_to_num(np.asarray(c, float)) / F4.CLIM[1], 0, 1)
    a = np.sqrt(x)[:, None]
    base = np.array(matplotlib.colors.to_rgb(context))
    return (255 * ((1 - a) * base + a * cmap(x)[:, :3])).astype(np.uint8)


def deutan(img):
    lin = to_linear(np.asarray(img, float) / 255)
    out = np.clip(to_srgb(np.clip(lin @ DEUTAN.T, 0, 1)), 0, 1)
    return Image.fromarray((255 * out).astype(np.uint8))


# --- views ---------------------------------------------------------------------------


def arteries(pl, k, t_h, cmap, clip=None):
    t = G3.above(T.tube("artery"))
    if clip is not None:
        t = t.clip(**clip)
    t = t.copy()
    c = np.clip(T.conc_at(k, t_h), *F4.CLIM)[
        np.asarray(t.point_data["vid"]).astype(int)
    ]
    t.point_data["rgb"] = rgb_over(c, F4.CTX_TUBE, cmap)
    pl.add_mesh(t, scalars="rgb", rgb=True, smooth_shading=True)


def movie(k, t_h, az, maps, W=P, H=P):
    """The movie card's view: the CSF volume and the arteries, each in its map."""
    pl = T.plotter(W, H)
    F4.add_points(pl)
    arteries(pl, k, t_h, MAPS[maps["pvs"]])
    vol = F5.csf_volume_at(k, t_h)
    if vol.point_data["c"].max() > 0:
        a = pl.add_volume(
            vol,
            scalars="c",
            cmap=MAPS[maps["csf"]],
            opacity=[0, F5.MOVIE_VOL_TOP],
            clim=F4.CLIM,
            shade=False,
            show_scalar_bar=False,
            opacity_unit_distance=0.0002,
            mapper="gpu",
        )
        a.mapper.SetAutoAdjustSampleDistances(True)
    F4.set_camera(pl, W, H, az)
    return T.shot(pl)


def cut(maps, k=0, t_h=24.0, az=0.0, el=10.0):
    """The coronal cut (finale4.clip_view), each compartment in its map."""
    G = G3.grid()
    origin = np.array([0.0836, 0.092, 0.1])
    normal = (0, 1, 0)
    pl = T.plotter(P, P)
    for region, ctx, key in (
        ("csf", F4.CTX_CSF, "csf"),
        ("par", F4.CTX_TISSUE, "tissue"),
    ):
        s = G[region].copy()
        s.point_data["c"] = np.clip(G3.sub(region, G3.field(region, k, t_h)), *F4.CLIM)
        surf = G3.above(
            s.clip(normal=normal, origin=origin, invert=True)
        ).extract_surface()
        surf.point_data["rgb"] = rgb_over(surf.point_data["c"], ctx, MAPS[maps[key]])
        pl.add_mesh(surf, scalars="rgb", rgb=True)
    arteries(
        pl,
        k,
        t_h,
        MAPS[maps["pvs"]],
        clip={"normal": normal, "origin": origin, "invert": True},
    )
    F4.add_points(pl, skull=False)
    focal, dist = G3.framing([(az, el)], w=int(0.84 * P), h=int(0.84 * P), W=P, H=P)
    G3.cam(pl, focal, dist, az, el)
    return T.shot(pl)


def pair(maps, t_h=5.0, az=60.0, S=720):
    """The pair layout (finale4.pair_view): both models at t_h."""
    img = Image.new("RGB", (P, P))
    for k, xy in ((0, (0, 0)), (1, (P - S, P - S))):
        v = movie(k, t_h, az, maps, W=S, H=S)
        m = Image.fromarray(((np.asarray(v).sum(2) > 24) * 255).astype(np.uint8))
        img.paste(v, xy, m)
    return img


def legend(img, maps, shown, title):
    """Thin stacked bars for the compartments shown, one 0-2+ mmol/l axis."""
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 26)
    x0, w, h, gap = 40, 300, 14, 34
    y = P - 60 - gap * len(shown)
    for key in shown:
        cm = MAPS[maps[key]]
        for i in range(w):
            col = tuple(int(255 * v) for v in cm(i / (w - 1))[:3])
            d.line([(x0 + i, y), (x0 + i, y + h)], fill=col)
        d.rectangle([x0, y, x0 + w, y + h], outline=(120, 120, 120))
        d.text((x0 + w + 14, y - 8), NAMES[key], font=f, fill=(225, 225, 225))
        y += gap
    for t, xx in (("0", x0), ("1", x0 + w / 2 - 8), ("2+ mmol/l", x0 + w - 30)):
        d.text((xx, y - 10), t, font=f, fill=(190, 190, 190))
    d.text((36, 26), title, font=ImageFont.truetype(FONT, 38), fill=(255, 255, 255))
    return img


def sheet(out):
    seg = F5.N5["movie"] // len(F5.STOPS)
    held = {h: k * seg + seg - F5.HOLD // 2 for k, h in enumerate(F5.STOPS)}
    az = {h: 120.0 * F.ease(i / (F5.N5["movie"] - 1)) for h, i in held.items()}
    rows, keep = [], {}
    for name, maps in TRIPLES.items():
        tiles = []
        for t_h in (4.0, 6.0):
            im = movie(0, t_h, az[t_h], maps)
            keep[(name, f"{t_h:.0f}")] = im.copy()
            tiles.append(
                legend(im, maps, ("csf", "pvs"), f"{name} · card 3, {t_h:.0f} h")
            )
        im = cut(maps)
        keep[(name, "cut")] = im.copy()
        tiles.append(legend(im, maps, ("csf", "pvs", "tissue"), f"{name} · 24 h cut"))
        tiles.append(
            legend(pair(maps), maps, ("csf", "pvs"), f"{name} · both models, 5 h")
        )
        rows.append(tiles)
    tiles = []
    for name, what in (("A", "cut"), ("B", "cut"), ("C", "6"), ("C", "cut")):
        maps = TRIPLES[name]
        for _, shown, lab_ in [
            x
            for x in (
                ("6", ("csf", "pvs"), "card 3, 6 h"),
                ("cut", ("csf", "pvs", "tissue"), "24 h cut"),
            )
            if x[0] == what
        ]:
            im = legend(keep[(name, what)].copy(), maps, shown, "")
            im = deutan(im)
            ImageDraw.Draw(im).text(
                (36, 26),
                f"{name} · {lab_}, deuteranopia",
                font=ImageFont.truetype(FONT, 38),
                fill=(255, 255, 255),
            )
            tiles.append(im)
    rows.append(tiles)
    S, gap = 640, 10
    out_img = Image.new(
        "RGB", (4 * S + 3 * gap, len(rows) * S + (len(rows) - 1) * gap), (90, 90, 90)
    )
    for r, tiles in enumerate(rows):
        for c, im in enumerate(tiles):
            out_img.paste(
                im.resize((S, S), Image.LANCZOS), (c * (S + gap), r * (S + gap))
            )
    out_img.save(out)


if __name__ == "__main__":
    import pyvista as pv

    pv.OFF_SCREEN = True
    sheet(sys.argv[1])

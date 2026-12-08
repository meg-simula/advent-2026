"""Daversin-Catty et al., ACM Trans Math Softw 2021, closing card: later
calendar doors whose code runs on this paper's mixed-dimensional FEniCS (legacy DOLFIN's MeshView and MixedFunctionSpace),
as picture-only clips, each with its codimension-1 part (the membrane, a
surface) marked as on card 3: outlined in pine green, with a two-word legend,
"volume" and "surface" (no leader lines).

- 17 Dec (Ellingsrud et al., Front Neuroinform 2020, KNP-EMI): the
  cross-section during the first volley, the potential inside the axons, on
  their membranes and outside (that door's "pot" frames); run in the paper's
  cited image ceciledc/fenics_mixed_dimensional (doors/30-knp-emi-axons). The
  membrane rings are outlined.
- 9 Dec (Francis et al., Nat Comput Sci 2024, SMART): a dendritic spine, the
  computed cytosolic Ca2+ (that door's colours, at 9 ms) with the plasma
  membrane's triangle mesh in pine green, rendered here with
  md_uses_frames.smart_image; and a mitochondrion (that door's "atp" frames,
  the cristae case), the inner membrane between the matrix and
  the intermembrane space outlined. SMART builds its compartments and
  membranes with MeshView.create and solves with MixedFunctionSpace
  (external/smart/smart/mesh_tools.py, common.py).

Usage: python md_builton_frames.py <out_dir>    phase built_on
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = Path(__file__).resolve().parent
DOORS = HERE.parent
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
P = 1080
STRIP = 90  # px at the bottom for the date label
CHAMPAGNE = (232, 215, 171)
GREY = (200, 200, 200)
SURFACE = (150, 214, 180)  # card 3's surface edges: pine green, lightened
PER_CLIP = 60  # 2.0 s at 30 fps


def frames_of(d, phase):
    info = json.loads((DOORS / d / "frames.json").read_text())["frames"]
    files = sorted((DOORS / d).glob("f*.png"))
    return [f for f, i in zip(files, info) if i["phase"] == phase]


def place(src, crop):
    """The source (cropped) fitted into the P x (P - STRIP) area."""
    box = crop or (0, 0, *src.size)
    bw, bh = box[2] - box[0], box[3] - box[1]
    s = min(P / bw, (P - STRIP) / bh)
    out = Image.new("RGB", (P, P), "black")
    part = src.crop(box).resize((round(bw * s), round(bh * s)), Image.LANCZOS)
    out.paste(part, (round((P - bw * s) / 2), round((P - STRIP - bh * s) / 2)))
    return out


def outline(img, mask):
    """Pine-green outline on the pixels of `mask` (bool, image size)."""
    a = np.asarray(img).copy()
    a[mask] = SURFACE
    return Image.fromarray(a)


def ring_outline(a):
    """KNP-EMI (the door on 17 Dec): just outside each axon's membrane ring.
    The axon interiors are grey (intracellular potential), the rings coloured,
    the outside a diverging map; the outline sits around the dilated
    interiors."""
    a = a.astype(int)
    grey = (a.max(axis=2) - a.min(axis=2) < 16) & (a.max(axis=2) > 35)
    grey = ndimage.binary_opening(grey, iterations=3)  # the interiors only
    inner = ndimage.binary_dilation(grey, iterations=13)
    ring = ndimage.binary_dilation(inner, iterations=2) & ~inner
    ring[860:] = False  # not around the colour bars below the field
    return ring


def membrane_outline(a):
    """SMART (the door on 9 Dec): the inner membrane, where the gold matrix
    meets the bluish intermembrane space."""
    a = a.astype(int)
    r, b = a[..., 0], a[..., 2]
    matrix = (r > b + 40) & (r > 80)
    ims = (b >= r - 5) & (a.max(axis=2) > 70)
    matrix = ndimage.binary_opening(matrix, iterations=1)
    return (
        ndimage.binary_dilation(matrix, iterations=2)
        & ~matrix
        & ndimage.binary_dilation(ims, iterations=2)
    )


def legend(img):
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(str(FONT), 32)
    d.text((44, 40), "volume", font=f, fill=GREY)
    d.text((44, 84), "surface", font=f, fill=SURFACE)


def caption(img, date, what):
    d = ImageDraw.Draw(img)
    fb, fs = ImageFont.truetype(str(FONT), 34), ImageFont.truetype(str(FONT), 30)
    x, y = 40, P - STRIP + 22
    d.text((x, y), date, font=fb, fill=CHAMPAGNE)
    d.text((x + fb.getlength(date) + 18, y + 3), what, font=fs, fill=GREY)


def clip_axons():
    fs = frames_of("30-knp-emi-axons/results/frames", "pot")
    idx = np.linspace(0.15 * (len(fs) - 1), len(fs) - 1, PER_CLIP).round().astype(int)
    ref = np.asarray(
        Image.open(fs[idx[0]]).convert("RGB")
    )  # rest: rings and interiors clear
    mask = ring_outline(ref)
    for i in idx:
        im = place(outline(Image.open(fs[i]).convert("RGB"), mask), None)
        yield im, ("17 Dec", "nine axons in cross-section")


def clip_spine():
    sys.path.insert(0, str(HERE))
    import md_uses_frames as U

    U.GOLD = SURFACE  # the plasma membrane's mesh in pine green
    for k in range(PER_CLIP):
        img = U.smart_image((P, P), -78 + 16 * k / (PER_CLIP - 1))[0]
        yield place(img, None), ("9 Dec", "a dendritic spine")


def clip_mito():
    fs = frames_of("60-smart-spine/results/frames", "atp")
    idx = np.linspace(0.4 * (len(fs) - 1), len(fs) - 1, PER_CLIP).round().astype(int)
    crop = (560, 250, 1060, 1000)  # the cristae case, below its heading
    for i in idx:
        src = Image.open(fs[i]).convert("RGB")
        a = np.asarray(src)
        x0, y0, x1, y1 = crop
        m = np.zeros(a.shape[:2], bool)
        m[y0:y1, x0:x1] = membrane_outline(a[y0:y1, x0:x1])
        yield place(outline(src, m), crop), ("9 Dec", "a mitochondrion")


CLIPS = [clip_axons, clip_spine, clip_mito]


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("b*.png"):
        f.unlink()
    info, k = [], 0
    for clip in CLIPS:
        for im, (date, what) in clip():
            legend(im)
            caption(im, date, what)
            im.save(out / f"b{k:04d}.png")
            info.append({"phase": "built_on"})
            k += 1
    (out / "built_on.json").write_text(json.dumps({"fps": 30, "frames": info}))
    print(f"wrote {k} frames to {out}")


if __name__ == "__main__":
    main()

"""Compose one calendar door from a door spec: a 30 s video and carousel slides.

The door is a sequence of full-frame cards shown one after another, like an
ad, so the same cards also work as a LinkedIn carousel (one slide per card):

- ``text``: one statement, large type, centred; an optional ``source`` (e.g. a
  quote's reference) in small grey type below it;
- ``visual``: the re-run's square panel, with an optional headline above it;
  plays a clip phase (``phase: reveal|fire``) or part of one (``span: [a, b]``,
  fractions of the phase), cross-fades between stills (``stills_ms``), or
  holds one frame of a phase (``at: 0..1``); optional
  time stamp + colour bar (``stamp``, ``colorbar``, placed at ``cb_at``: panel
  pixels, when given; ``cb_width``: its width, default 420 px) or a one-line
  caption (``caption_width``: wrapped narrower, e.g. beside a colour bar);
  equations over the bottom of the panel (``overlay``). Frames may carry
  their own stamp text (``stamp``, e.g. "day 15") and labels projected from
  the 3D scene (``labels``);
- ``paper``: the paper's front page as a close-up (crop of title, authors and
  abstract; ``paper_mask`` whites out rectangles, e.g. an e-mail address),
  shown still, the reference and an optional funding line "Author et al.,
  Journal or Book title, YYYY" below;
- ``code``: a short code listing in monospace, with an optional headline
  above, marked substrings in champagne (``mark``) and a caption below;
- ``check``: the re-run's numbers next to the published ones (labelled
  "paper:", or ``ref_word``, e.g. "book");
- ``tools``: the software that made it, with main web pages, an optional
  ``note`` (champagne), plus data and
  code links.

Formats: ``4x5`` (default, 1080x1350, LinkedIn feed) and ``16x9`` (1920x1080).
Outputs: <out>.mp4 (30 fps, H.264, silent AAC track), <out>.thumb.jpg, and
<out>-slides/ with one PNG per card plus slides.pdf for a carousel post.
A card with ``video: false`` appears only in the carousel, one with
``slide: false`` only in the video. Cards fade through
black into each other; a card with ``join: true`` cuts straight in from the
previous one instead (e.g. a new headline while the same clip plays on).
House style: pure black, DejaVu Sans, no music.

Panel frames: one folder with frames.json and f*.png, or one subfolder per
phase (``<frames>/<phase>/frames.json`` and its f*.png), so that a door's
frame script can render one phase again without touching the others.

Usage: python compose_door.py <door spec .yml> <out.mp4> [4x5|16x9]
           [--cache DIR] [--cards LIST] [--no-slides]
Paths in the spec are relative to the spec file.

For iterating on a door, card by card:
  --cache DIR   keep each card's video segment in DIR, keyed by everything it
                is made from (the card, its neighbours' fades, the files it
                reads, this script); a rebuild encodes only the cards that
                changed and joins the rest. Without it, the whole video is
                encoded in one pass (use that for the final video).
  --cards LIST  only these video cards, as a short preview (with its fades
                as in the full video): 1-based positions and/or phase names,
                comma-separated, e.g. ``--cards 4`` or ``--cards movie,5``.
  --no-slides   skip the carousel slides (they are always skipped for a
                preview).
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import yaml
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FPS, FADE = (
    30,
    0.15,
)  # fade through black between cards (s): short, so cards stay on screen
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
GREY, LIGHT, WHITE = (150, 150, 150), (205, 205, 205), (255, 255, 255)
CHAMPAGNE = (232, 215, 171)


def hex_rgb(h):
    """'#rrggbb' -> (r, g, b)."""
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


P = 1080  # panel frames are P x P
SIZES = {"4x5": (1080, 1350), "16x9": (1920, 1080)}
# The door-level settings each card type's renderer reads (a card's cache key
# covers only these; the project's tests check the list against the
# renderers). A type not listed here depends on all of them.
SPEC_KEYS = {
    "text": (),
    "code": (),
    "check": (),
    "visual": ("panel", "colorbar", "key"),
    "paper": (
        "reference",
        "link",
        "paper_pdf",
        "paper_page",
        "paper_crop",
        "paper_stamps",
        "paper_mask",
    ),
    "tools": ("tools", "links", "rerun"),
}


def font(size: int, bold: bool = False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def wrap(text: str, f, width: int) -> list[str]:
    lines = []
    for para in text.split("\n"):
        chars = max(8, int(width / (0.45 * f.size)))
        wrapped = textwrap.wrap(para, chars) or [""]
        while any(f.getlength(line) > width for line in wrapped) and chars > 8:
            chars -= 1
            wrapped = textwrap.wrap(para, chars)
        lines += wrapped
    return lines


def draw_text(img, xy, text, size, color, width, bold=False, spacing=1.3, align="left"):
    """Draw wrapped text with its top-left (or top-centre) at xy; return its height."""
    f = font(size, bold)
    d = ImageDraw.Draw(img)
    x, y = xy
    line_h = int(size * spacing)
    for i, line in enumerate(wrap(text, f, width)):
        lx = x + (width - f.getlength(line)) / 2 if align == "center" else x
        d.text((lx, y + i * line_h), line, font=f, fill=color)
    return line_h * len(wrap(text, f, width))


def draw_label(img, xy, text, f, color, alpha=1.0, centre=False) -> None:
    """A scene label with a soft black shadow, from (x, y), its top left (or
    with ``centre``, the middle of its top edge); "\n" starts a new line,
    each line centred under the first when ``centre``. ``alpha`` < 1 fades
    text and shadow together over what is behind them (not towards black)."""
    x, y = xy
    lines = text.split("\n")
    step = round(f.size * 1.15)
    widths = [f.getlength(line) for line in lines]
    left = [x - w / 2 if centre else x for w in widths]
    if alpha >= 1.0:
        d = ImageDraw.Draw(img)
        for j, line in enumerate(lines):
            d.text((left[j] + 2, y + j * step + 2), line, font=f, fill=(0, 0, 0))
            d.text((left[j], y + j * step), line, font=f, fill=tuple(color))
        return
    x0 = min(left)
    w, h = int(max(widths)) + 8, step * (len(lines) - 1) + int(f.size * 1.6) + 8
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for j, line in enumerate(lines):
        lx, ly = left[j] - x0 + 4, j * step + 4
        d.text((lx + 2, ly + 2), line, font=f, fill=(0, 0, 0, 255))
        d.text((lx, ly), line, font=f, fill=(*tuple(color)[:3], 255))
    layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
    img.paste(layer, (round(x0) - 4, round(y) - 4), layer)


def text_height(text, size, width, bold=False, spacing=1.3) -> int:
    return int(size * spacing) * len(wrap(text, font(size, bold), width))


def fmt_value(v: float, digits: int, unit: str) -> str:
    """A value with a typographic minus sign and no "-0.0"."""
    text = f"{v:.{digits}f}"
    if float(text) == 0.0:
        text = text.lstrip("-")
    minus = "\u2212"
    return text.replace("-", minus) + " " + unit


class Clip:
    """The door's square panel frames and their (phase, step, t_ms) list: one
    folder, or one subfolder per phase (read in name order)."""

    def __init__(self, frames_dir: Path):
        if (frames_dir / "frames.json").exists():
            meta = json.loads((frames_dir / "frames.json").read_text())
            self.files = sorted(frames_dir.glob("f*.png"))
            self.info = meta["frames"]
            self.dirs = [frames_dir]
        else:
            self.dirs = sorted(
                d for d in frames_dir.iterdir() if (d / "frames.json").exists()
            )
            if not self.dirs:
                raise FileNotFoundError(f"no frames.json in {frames_dir} or below")
            self.files, self.info, meta = [], [], None
            for d in self.dirs:
                m = json.loads((d / "frames.json").read_text())
                files = sorted(d.glob("f*.png"))
                if len(files) != len(m["frames"]):
                    raise ValueError(
                        f"{d}: {len(files)} frames, frames.json lists {len(m['frames'])}"
                    )
                self.files += files
                self.info += m["frames"]
                meta = meta or m
        phases = sorted({f["phase"] for f in self.info})
        self.phase = {
            p: [i for i, f in enumerate(self.info) if f["phase"] == p] for p in phases
        }
        self.meta = meta
        self._cache = {}

    def image(self, i: int) -> Image.Image:
        if i not in self._cache:
            self._cache = {i: Image.open(self.files[i]).convert("RGB")}
        return self._cache[i]

    def at(self, phase: str, frac: float) -> int:
        idx = self.phase[phase]
        return idx[int(np.clip(round(frac * (len(idx) - 1)), 0, len(idx) - 1))]

    def at_ms(self, t_ms: float) -> int:
        fire = self.phase["fire"]
        return fire[int(np.argmin([abs(self.info[i]["t_ms"] - t_ms) for i in fire]))]


def colorbar(cb: dict, size: int, width: int = 420) -> Image.Image:
    if "colors" in cb:
        from matplotlib.colors import LinearSegmentedColormap

        cmap = LinearSegmentedColormap.from_list("card", cb["colors"])
    else:
        cmap = colormaps[cb["cmap"]]
    lo, hi = cb["clim"]
    r0, r1 = cb.get("range", cb["clim"])
    rgb = (cmap((np.linspace(r0, r1, width) - lo) / (hi - lo))[:, :3] * 255).astype(
        np.uint8
    )
    bar = Image.fromarray(np.repeat(rgb[None], size, axis=0), "RGB")
    small = font(size - 2)
    img = Image.new("RGB", (width + 4, 3 * size + 26), (0, 0, 0))
    d = ImageDraw.Draw(img)
    d.text((0, 0), cb["label"], font=font(size), fill=WHITE)
    img.paste(bar, (0, size + 8))
    if cb.get("outline"):  # for a scale whose dark part meets the black page
        d.rectangle((0, size + 8, width - 1, 2 * size + 7), outline=GREY)
    if cb.get("mid"):  # the centre of a diverging scale
        d.text(
            ((width - small.getlength(cb["mid"])) / 2, 2 * size + 14),
            cb["mid"],
            font=small,
            fill=LIGHT,
        )
    d.text((0, 2 * size + 14), cb["lo"], font=small, fill=LIGHT)
    d.text(
        (width - small.getlength(cb["hi"]), 2 * size + 14),
        cb["hi"],
        font=small,
        fill=LIGHT,
    )
    return img


def remove_stamp(im: Image.Image, side: str, gap: float = 0.03) -> Image.Image:
    """White out a vertical margin stamp (arXiv identifier, "Downloaded ..."
    line) along one page edge: the inked columns nearest the edge, up to a wide
    white gap before the body text."""
    a = np.asarray(im).copy()
    if side == "right":
        a = a[:, ::-1]
    h, w = a.shape[:2]
    ink = a.min(axis=2) < 200
    cols = ink.any(axis=0)
    gap_px = int(gap * w)
    lo = hi = i = int(np.argmax(cols))
    while i < w // 2:
        if cols[i]:
            hi = i
        elif i - hi > gap_px:
            break
        i += 1
    rows = np.where(ink[:, lo : hi + 1].any(axis=1))[0]
    if (
        hi - lo + 1 > 0.08 * w
        or rows.size == 0
        or rows.max() - rows.min() + 1 < 0.25 * h
    ):
        raise ValueError(f"no margin stamp found on the {side}")
    a[:, max(lo - 4, 0) : hi + 5] = 255
    if side == "right":
        a = a[:, ::-1]
    return Image.fromarray(np.ascontiguousarray(a))


def page_image(pdf: Path, page: int, crop, stamps=(), masks=()) -> Image.Image:
    """The page at 300 dpi without link boxes, margin stamps whited out, cropped
    to fractions (x0, y0, x1, y1) of the page, or whole when crop is "full".
    ``masks``: rectangles (fractions x0, y0, x1, y1 of the page) whited out
    before cropping, e.g. a corresponding author's e-mail address."""
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            "pdftoppm",
            "-f",
            str(page),
            "-l",
            str(page),
            "-r",
            "300",
            "-png",
            "-hide-annotations",
            "-singlefile",
            str(pdf),
            f"{tmp}/p",
        ]
        subprocess.run(cmd, check=True)
        img = Image.open(f"{tmp}/p.png").convert("RGB")
    for side in stamps:
        img = remove_stamp(img, side)
    for x0, y0, x1, y1 in masks:
        ImageDraw.Draw(img).rectangle(
            (x0 * img.width, y0 * img.height, x1 * img.width, y1 * img.height),
            fill=(255, 255, 255),
        )
    if crop == "full":
        return img
    x0, y0, x1, y1 = crop
    return img.crop(
        (
            int(x0 * img.width),
            int(y0 * img.height),
            int(x1 * img.width),
            int(y1 * img.height),
        )
    )


def rounded(img: Image.Image, radius: int) -> tuple[Image.Image, Image.Image]:
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, img.width - 1, img.height - 1), radius=radius, fill=255
    )
    return img, mask


class Door:
    def __init__(self, spec_file: str, fmt: str):
        self.base = Path(spec_file).resolve().parent
        self.spec = yaml.safe_load(Path(spec_file).read_text())
        self.fmt = fmt
        self.W, self.H = SIZES[fmt]
        self.portrait = fmt == "4x5"
        self.clip = Clip(self.base / self.spec["panel"]["frames"])
        self.page = page_image(
            self.base / self.spec["paper_pdf"],
            self.spec.get("paper_page", 1),
            self.spec.get("paper_crop", "full"),
            self.spec.get("paper_stamps", []),
            self.spec.get("paper_mask", []),
        )
        self.all_cards = self.spec["cards"]  # carousel: every card
        self.cards = [
            c for c in self.all_cards if c.get("video", True)
        ]  # video: not the carousel-only ones
        self._clips = {}
        self._eq_cache = {}
        self._fit_cache = {}
        self.starts = np.cumsum([0.0] + [c["dur"] for c in self.cards])
        self.duration = float(self.starts[-1])

    # --- card renderers: (card, local time in s) -> PIL image ---------------
    def text(self, card, t):
        img = Image.new("RGB", (self.W, self.H))
        size = card.get("size", 64 if card.get("bold") else 56) - (
            0 if self.portrait else 4
        )
        width = self.W - (160 if self.portrait else 480)
        h = text_height(card["text"], size, width, card.get("bold", False))
        src = card.get("source")  # e.g. a quote's reference, small and grey below
        src_size, gap = 30, 44
        if src:
            h_src = text_height(src, src_size, width)
            top = (self.H - h - gap - h_src) // 2
        else:
            top = (self.H - h) // 2
        color = WHITE if card.get("bold") else LIGHT
        draw_text(
            img,
            ((self.W - width) // 2, top),
            card["text"],
            size,
            color,
            width,
            card.get("bold", False),
            align="center",
        )
        if src:
            draw_text(
                img,
                ((self.W - width) // 2, top + h + gap),
                src,
                src_size,
                GREY,
                width,
                align="center",
            )
        return img

    def equations_image(self, card) -> Image.Image:
        key = id(card)
        if key not in self._eq_cache:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.rcParams.update(
                {"mathtext.fontset": "dejavusans", "font.family": "DejaVu Sans"}
            )
            # eq_tex: a LaTeX preamble; the rows are then typeset by LaTeX
            # (display style, aligned blocks allowed) and so are labels with
            # $...$ in them, each label placed just below its equations
            pre = card.get("eq_tex")
            if pre:
                plt.rcParams["text.latex.preamble"] = pre
            fig = plt.figure(figsize=(P / 100, P / 100), dpi=100, facecolor="black")
            rows = card["equations"]
            n = len(rows)
            groups = []
            for j, (tex, label) in enumerate(rows):
                y = 1 - (j + 0.5) / n
                t = fig.text(
                    0.5,
                    y + 0.035,
                    f"$\\displaystyle {tex}$" if pre else f"${tex}$",
                    color="white",
                    fontsize=card.get("eq_size", 40),
                    ha="center",
                    va="center",
                    usetex=bool(pre),
                )
                lab = None
                if label:
                    if pre and "\\\\" in label:  # LaTeX line breaks, centred
                        label = "\\begin{tabular}{c}" + label + "\\end{tabular}"
                    lab = fig.text(
                        0.5,
                        y - 0.06,
                        label,
                        color="#bbbbbb",
                        fontsize=21,
                        ha="center",
                        va="center",
                        usetex=bool(pre) and ("$" in label or "\\" in label),
                    )
                groups.append((t, lab))
            if pre:  # measured blocks, spaced evenly down the panel
                r = fig.canvas.get_renderer()
                h = [
                    (
                        t.get_window_extent(r).height / P,
                        lab.get_window_extent(r).height / P if lab else 0.0,
                    )
                    for t, lab in groups
                ]
                inner = 0.035  # between equations and their label
                used = sum(he + (inner + hl if hl else 0.0) for he, hl in h)
                gap = (1 - used) / (n + 1)
                y = 1 - gap
                if card.get("eq_anchor") == "top":  # opt-in: from the panel top,
                    gap = card.get("eq_gap", 0.07)  # an even gap between groups
                    y = 1 - card.get("eq_top", 0.03)
                for (t, lab), (he, hl) in zip(groups, h):
                    t.set_y(y - he / 2)
                    y -= he
                    if lab:
                        y -= inner
                        lab.set_y(y - hl / 2)
                        y -= hl
                    y -= gap
            with tempfile.TemporaryDirectory() as tmp:
                fig.savefig(f"{tmp}/eq.png", facecolor="black")
                self._eq_cache[key] = (
                    Image.open(f"{tmp}/eq.png").convert("RGB").resize((P, P))
                )
            plt.close(fig)
        return self._eq_cache[key]

    def overlay_image(self, card) -> Image.Image:
        """``overlay``: rows of [tex, label] drawn over the bottom of a visual
        panel (RGBA, on a soft dark band so the scene behind stays visible)."""
        key = ("overlay", id(card))
        if key not in self._eq_cache:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.rcParams.update(
                {"mathtext.fontset": "dejavusans", "font.family": "DejaVu Sans"}
            )
            pre = card.get("eq_tex")  # as in equations_image: typeset by LaTeX
            if pre:
                plt.rcParams["text.latex.preamble"] = pre
            rows = card["overlay"]
            row_h = card.get("row_h", 110 if any(label for _, label in rows) else 80)
            h = row_h * len(rows) + 50
            fig = plt.figure(figsize=(P / 100, h / 100), dpi=100)
            fig.patch.set_alpha(0.0)
            for j, (tex, label) in enumerate(rows):
                y = 1 - (25 + (j + 0.4) * row_h) / h
                fig.text(
                    0.5,
                    y,
                    (f"$\\displaystyle {tex}$" if pre else f"${tex}$") if tex else "",
                    color="white",
                    fontsize=card.get("eq_size", 34),
                    ha="center",
                    va="center",
                    usetex=bool(pre and tex),
                )
                if label:
                    fig.text(
                        0.5,
                        y - 0.42 * row_h / h,
                        label,
                        color="#bbbbbb",
                        fontsize=19,
                        ha="center",
                        va="center",
                        usetex=bool(pre) and "$" in label,
                    )
            with tempfile.TemporaryDirectory() as tmp:
                fig.savefig(f"{tmp}/ov.png", transparent=True)
                text = Image.open(f"{tmp}/ov.png").convert("RGBA").resize((P, h))
            plt.close(fig)
            # dark band fading in from the top, under the text
            ramp = np.clip(np.linspace(0, 1.6, h), 0, 1) ** 1.5 * 0.82
            band = Image.new("RGBA", (P, h), (0, 0, 0, 0))
            band.putalpha(
                Image.fromarray(
                    np.repeat((255 * ramp)[:, None], P, axis=1).astype(np.uint8)
                )
            )
            self._eq_cache[key] = Image.alpha_composite(band, text)
        return self._eq_cache[key]

    def traces_image(self, card, frac: float) -> Image.Image:
        """Stacked time traces on one time axis, drawn up to the fraction frac
        of the time span (so they unfold over the card)."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        tr = card["traces"]
        if "_data" not in tr:
            tr["_data"] = json.loads((self.base / tr["file"]).read_text())
        data = tr["_data"]
        x = np.array(data[tr["x"]])
        series = tr["series"]
        plt.rcParams.update(
            {"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"}
        )
        fig, axes = plt.subplots(
            len(series),
            1,
            figsize=(P / 100, P / 100),
            dpi=100,
            sharex=True,
            facecolor="black",
            squeeze=False,
        )
        axes = axes[:, 0]
        top = 0.90 if tr.get("legend") else 0.95  # room for the legend line
        fig.subplots_adjust(left=0.08, right=0.80, top=top, bottom=0.10, hspace=0.55)
        x_now = x[0] + frac * (x[-1] - x[0])

        # shared_y: one vertical scale for all panels (magnitudes comparable),
        # with a zero line. A series may pair keys and colours (lists): its
        # lines share the panel, each labelled with its final value.
        def keys(k):
            return k if isinstance(k, list) else [k]

        ys = [
            (np.array(data[k]) + o) * sc
            for key, _, _, _, sc, o in series
            for k in keys(key)
        ]
        lo_all, hi_all = min(y.min() for y in ys), max(y.max() for y in ys)
        for ax, (key, label, unit, color, scale, offset) in zip(axes, series):
            lines = [(np.array(data[k]) + offset) * scale for k in keys(key)]
            colors = color if isinstance(color, list) else [color] * len(lines)
            lo = min(y.min() for y in lines)
            hi = max(y.max() for y in lines)
            lo, hi = (lo_all, hi_all) if tr.get("shared_y") else (lo, hi)
            pad = 0.12 * (hi - lo or 1.0)
            ax.set_facecolor("black")
            ax.set_xlim(x[0], x[-1])
            ax.set_ylim(lo - pad, hi + pad)
            if tr.get("shared_y") and lo < 0 < hi:
                ax.axhline(0.0, color="#555555", lw=1, ls="--")
            for y, c in zip(lines, colors):
                xf, yf = x, y
                if tr.get("smooth"):  # a cubic spline through the samples, drawn only
                    from scipy.interpolate import CubicSpline

                    xf = np.linspace(x[0], x[-1], 16 * len(x))
                    yf = CubicSpline(x, y)(xf)
                sel = xf <= x_now
                ax.plot(xf[sel], yf[sel], color=c, lw=3, solid_capstyle="round")
                if sel.any():
                    ax.plot(xf[sel][-1], yf[sel][-1], "o", color=c, ms=8)
            ax.set_title(label, color="#dddddd", fontsize=17, loc="left", pad=6)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#555555")
            ax.set_yticks([])
            ax.tick_params(colors="#999999", labelsize=13, length=0)
            digits = tr.get("digits", {}).get(
                key if isinstance(key, str) else key[0], 2
            )
            if len(lines) == 1:  # its range
                marks = [(v, colors[0]) for v in (lines[0].min(), lines[0].max())]
            else:  # each line's final value, nudged apart where they crowd
                marks = sorted(
                    ((y[-1], c) for y, c in zip(lines, colors)), key=lambda m: m[0]
                )
            pos = [(v - (lo - pad)) / (hi - lo + 2 * pad) for v, _ in marks]
            if len(lines) > 1:
                for i in range(1, len(pos)):
                    pos[i] = max(pos[i], pos[i - 1] + 0.16)
            if not tr.get("values", True):  # values: false hides the numbers
                marks = []
            for (v, c), py in zip(marks, pos):
                ax.text(
                    1.02,
                    py,
                    fmt_value(v, digits, unit).strip(),
                    transform=ax.transAxes,
                    color=c,
                    fontsize=13,
                    va="center",
                )
        for i, (text, c) in enumerate(tr.get("legend", [])):  # e.g. the runs
            fig.text(0.08 + 0.30 * i, 0.975, text, color=c, fontsize=17, va="center")
        axes[-1].set_xlabel(tr.get("xlabel", ""), color="#999999", fontsize=14)
        with tempfile.TemporaryDirectory() as tmp:
            # drawn at twice the size and scaled down: smoother lines
            fig.savefig(f"{tmp}/tr.png", facecolor="black", dpi=200)
            img = (
                Image.open(f"{tmp}/tr.png").convert("RGB").resize((P, P), Image.LANCZOS)
            )
        plt.close(fig)
        return img

    def card_clip(self, card) -> "Clip":
        """The door's clip, or the card's own frames (``frames: <dir>``)."""
        if "frames" not in card:
            return self.clip
        if card["frames"] not in self._clips:
            self._clips[card["frames"]] = Clip(self.base / card["frames"])
        return self._clips[card["frames"]]

    def panel_frame(self, card, t):
        if "traces" in card:
            frac = (
                1.0
                if not card["traces"].get("reveal", True)
                else min(1.0, t / (0.85 * card["dur"]))
            )
            return self.traces_image(card, frac), {"t_ms": 0.0}
        if "equations" in card:
            return self.equations_image(card), {"t_ms": 0.0}
        if "phase" in card:
            clip = self.card_clip(card)
            # ``at``: hold one frame of the phase (0..1) instead of playing it;
            # ``span``: play only the part [a, b] of the phase
            a, b = card.get("span", (0.0, 1.0))
            i = clip.at(card["phase"], card.get("at", a + (b - a) * t / card["dur"]))
            return clip.image(i), clip.info[i]
        if len(card["stills_ms"]) == 1:  # one still held for the whole card
            i = self.clip.at_ms(card["stills_ms"][0])
            return self.clip.image(i), self.clip.info[i]
        a, b = (self.clip.at_ms(ms) for ms in card["stills_ms"])
        w = float(
            np.clip((t / card["dur"] - 0.4) / 0.2, 0, 1)
        )  # cross-fade in the middle
        img = (
            Image.blend(self.clip.image(a), self.clip.image(b), w)
            if w > 0
            else self.clip.image(a)
        )
        return img, self.clip.info[b if w > 0.5 else a]

    def card_frame_ids(self, card) -> list[int]:
        """The frame indices a phase card plays (its span), or holds (``at``)."""
        clip = self.card_clip(card)
        idx = clip.phase[card["phase"]]
        if "at" in card:
            return [clip.at(card["phase"], card["at"])]
        a, b = card.get("span", (0.0, 1.0))
        lo, hi = clip.at(card["phase"], a), clip.at(card["phase"], b)
        return [i for i in idx if lo <= i <= hi]

    def fit_transform(self, card):
        """``fit: top`` (opt-in): one crop box over all of the card's frames
        (their union, so nothing jumps between frames), scaled to fill the
        panel (at most ``fit_max``) and placed right under the headline.
        Framing only: the frames' content is unchanged. Returns (box, scale,
        (ox, oy)) in panel pixels. ``fit_group: <name>`` (opt-in): the cards
        of one group share one box and transform (the union over all their
        frames; the first card's fit options), so content drawn at the same
        place in their frames stays aligned from card to card."""
        group = card.get("fit_group")
        key = ("group", group) if group else id(card)
        if key not in self._fit_cache:
            members = (
                [
                    c
                    for c in self.spec["cards"]
                    if c.get("fit_group") == group and "phase" in c
                ]
                if group
                else [card]
            )
            pairs = []
            for c in members:
                ids = self.card_frame_ids(c)
                if len(ids) > 24:  # evenly spaced, both ends included
                    ids = [ids[round(k * (len(ids) - 1) / 23)] for k in range(24)]
                pairs += [(self.card_clip(c), i) for i in ids]
            box = None
            for clip, i in pairs:
                a = np.asarray(Image.open(clip.files[i]).convert("RGB")).max(axis=2)
                ys, xs = np.nonzero(a > card.get("fit_threshold", 18))
                if xs.size == 0:
                    continue
                b = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
                box = (
                    b
                    if box is None
                    else (
                        min(box[0], b[0]),
                        min(box[1], b[1]),
                        max(box[2], b[2]),
                        max(box[3], b[3]),
                    )
                )
            if box is None:
                box = (0, 0, P, P)
            pad = card.get("fit_pad", 6)  # keep soft edges
            box = (
                max(0, box[0] - pad),
                max(0, box[1] - pad),
                min(P, box[2] + pad),
                min(P, box[3] + pad),
            )
            bw, bh = box[2] - box[0], box[3] - box[1]
            low = card.get("caption") or (
                card.get("colorbar") and not card.get("cb_at")
            )
            top = card.get("fit_top", 130 if card.get("stamp") else 30)
            bottom = card.get("fit_bottom", 150 if low else 40)
            side = card.get("fit_side", 40)
            s = min(
                (P - 2 * side) / bw, (P - top - bottom) / bh, card.get("fit_max", 1.3)
            )
            ox, oy = (P - bw * s) / 2, top
            self._fit_cache[key] = (box, s, (ox, oy))
        return self._fit_cache[key]

    def fit_panel(self, card, panel, info):
        box, s, (ox, oy) = self.fit_transform(card)
        bw, bh = box[2] - box[0], box[3] - box[1]
        out = Image.new("RGB", (P, P))
        out.paste(
            panel.crop(box).resize((round(bw * s), round(bh * s)), Image.LANCZOS),
            (round(ox), round(oy)),
        )

        def move(xy):
            return [(xy[0] - box[0]) * s + ox, (xy[1] - box[1]) * s + oy]

        info = dict(info)
        if info.get("scalebar"):  # the bar is drawn in the frame and scales with
            info["scalebar"] = dict(info["scalebar"], xy=move(info["scalebar"]["xy"]))
        if info.get("labels"):  # it; its label and the scene labels move along
            info["labels"] = [dict(lab, xy=move(lab["xy"])) for lab in info["labels"]]
        return out, info

    def visual(self, card, t):
        img = Image.new("RGB", (self.W, self.H))
        panel, info = self.panel_frame(card, t)
        if card.get("fit") == "top" and "phase" in card and self.portrait:
            panel, info = self.fit_panel(card, panel, info)
        head = card.get("headline")
        if self.portrait:
            px, py = 0, 270 if head else (self.H - P) // 2
            if head:
                width = self.W - 120
                h = text_height(head, 44, width)
                draw_text(img, (60, (270 - h) // 2 + 8), head, 44, WHITE, width)
        else:
            px, py = (self.W - P if head else (self.W - P) // 2), 0
            if head:
                width = px - 160
                h = text_height(head, 44, width)
                draw_text(img, (90, (self.H - h) // 2), head, 44, WHITE, width)
        img.paste(panel, (px, py))
        sb = info.get("scalebar")
        if sb and 0 <= sb["xy"][0] <= P and 0 <= sb["xy"][1] <= P - 20:
            f = font(22)  # small and light: the bar is a reference, not a feature
            x = px + sb["xy"][0] - f.getlength(sb["label"]) / 2
            y = py + sb["xy"][1] - 11
            d = ImageDraw.Draw(img)
            d.text((x + 1, y + 1), sb["label"], font=f, fill=(0, 0, 0))
            d.text((x, y), sb["label"], font=f, fill=LIGHT)
        # labels attached to points in the 3D scene (projected by the frame
        # script): {"text" ("\n": a second line), "xy" (panel pixels, centre),
        # optional "size", "alpha", "color"}
        for lab in info.get("labels", []):
            f = font(lab.get("size", 34))
            a = float(lab.get("alpha", 1.0))
            if a <= 0 or not (0 <= lab["xy"][0] <= P and 0 <= lab["xy"][1] <= P):
                continue
            x = px + lab["xy"][0]  # centred on the point, "\n" for more lines
            y = py + lab["xy"][1] - lab.get("size", 34) * 0.6
            color = lab.get("color", WHITE)
            draw_label(img, (x, y), lab["text"], f, color, a, centre=True)
        if card.get("overlay"):  # equations over the bottom of the panel
            ov = self.overlay_image(card)
            img.paste(ov, (px, py + P - ov.height), ov)
        o = 28 if self.portrait else 24
        if card.get("stamp"):
            d = ImageDraw.Draw(img)
            sx, sy = (60, 26) if (self.portrait and not head) else (px + 40, py + 30)
            if not self.portrait and not head:
                sx, sy = 90, 120
            stamp = info.get("stamp", f"{info.get('t_ms', 0.0):.1f} ms")
            d.text((sx, sy), stamp, font=font(46), fill=WHITE)
            if card.get("slowdown"):
                d.text((sx, sy + 60), card["slowdown"], font=font(o - 2), fill=LIGHT)
        if card.get("colorbar"):
            cb = colorbar(  # cb_width: a narrower bar for a tight slot
                card.get("cb") or self.spec["colorbar"], o, card.get("cb_width", 420)
            )
            if self.portrait and not head:
                cx, cy = 60, self.H - cb.height - 24
            elif not self.portrait and not head:
                cx, cy = 90, self.H - cb.height - 120
            else:  # clear of a video player's controls along the bottom edge
                cx, cy = px + 40, py + P - cb.height - 90
            if card.get("cb_at"):  # panel pixels, e.g. to clear a larger panel
                cx, cy = px + card["cb_at"][0], py + card["cb_at"][1]
            img.paste(cb, (cx, cy))
            key = card.get("key", self.spec.get("key"))  # the card's own, if any
            if key:
                kf = font(o - 2)
                kx = cx + cb.width + 40 if self.portrait else cx
                ky = cy + cb.height - o - 4 if self.portrait else cy - 2 * o
                ImageDraw.Draw(img).text((kx, ky), key, font=kf, fill=LIGHT)
        if card.get("caption"):
            width = card.get("caption_width", P - 80)  # narrower: beside a colour bar
            h = text_height(card["caption"], o + 2, width)
            draw_text(  # clear of a video player's controls along the bottom edge
                img, (px + 40, py + P - h - 90), card["caption"], o + 2, LIGHT, width
            )
        return img

    def paper(self, card, t):
        """The front page as a still close-up: page tile with a faint halo, and
        the reference below it (4:5) or beside it (16:9), centred as a group."""
        img = Image.new("RGB", (self.W, self.H))
        ref, link = self.spec["reference"], self.spec["link"]
        funding = card.get("funding", "")
        if self.portrait:
            box_w = self.W - 160
            box_h = int(box_w * self.page.height / self.page.width)
            ref_h = (
                text_height(ref, 44, self.W - 160, True)
                + 16
                + text_height(link, 32, self.W - 160)
                + (28 + text_height(funding, 23, self.W - 160) if funding else 0)
            )
            if box_h > self.H - 140 - 70 - ref_h:  # a whole page: fit by height
                box_h = self.H - 140 - 70 - ref_h
                box_w = int(box_h * self.page.width / self.page.height)
            box_y = max(60, (self.H - (box_h + 70 + ref_h)) // 2)
            bx = (self.W - box_w) // 2
        else:
            box_h = self.H - 260
            box_w = int(box_h * self.page.width / self.page.height)
            # a wide crop (title and abstract) leaves a narrow column: shrink
            # the tile so that the link stays on one line beside it
            need = int(font(30).getlength(link)) + 1
            if self.W - box_w - 330 < need:
                box_w = self.W - 330 - need
                box_h = int(box_w * self.page.height / self.page.width)
            bx, box_y = 130, (self.H - box_h) // 2
        tile, mask = rounded(self.page.resize((box_w, box_h), Image.LANCZOS), 14)
        halo = Image.new("L", (self.W, self.H), 0)
        ImageDraw.Draw(halo).rounded_rectangle(
            (bx - 6, box_y - 6, bx + box_w + 6, box_y + box_h + 6), radius=20, fill=70
        )
        halo = halo.filter(ImageFilter.GaussianBlur(22))
        img.paste(Image.new("RGB", img.size, (255, 255, 255)), (0, 0), halo)
        img.paste(tile, (bx, box_y), mask)
        if self.portrait:
            y = box_y + box_h + 70
            y += draw_text(img, (80, y), ref, 44, WHITE, self.W - 160, bold=True) + 16
            y += draw_text(img, (80, y), link, 32, LIGHT, self.W - 160) + 28
            if funding:
                draw_text(img, (80, y), funding, 23, GREY, self.W - 160)
        else:
            x = bx + box_w + 100
            width = self.W - x - 100
            y = self.H // 2 - 90
            y += draw_text(img, (x, y), ref, 42, WHITE, width, bold=True) + 20
            y += draw_text(img, (x, y), link, 30, LIGHT, width) + 36
            if funding:
                draw_text(img, (x, y), funding, 22, GREY, width)
        return img

    def code(self, card, t):
        """A short listing: monospace lines, comments grey, marked substrings
        (``mark``) in champagne; headline above, caption below."""
        img = Image.new("RGB", (self.W, self.H))
        d = ImageDraw.Draw(img)
        x0 = 90 if self.portrait else 200
        width = self.W - 2 * x0
        lines = card["code"].rstrip("\n").split("\n")
        size = card.get("size", 40)
        f = ImageFont.truetype(MONO, size)
        while size > 24 and max(f.getlength(line) for line in lines) > width - 60:
            size -= 2
            f = ImageFont.truetype(MONO, size)
        fb = ImageFont.truetype(MONO_BOLD, size)
        line_h = int(size * 1.5)
        head, cap = card.get("headline"), card.get("caption")
        head_h = text_height(head, 44, width) + 60 if head else 0
        cap_h = text_height(cap, 28, width) + 40 if cap else 0
        box_h = line_h * len(lines) + 60
        y = (self.H - head_h - box_h - cap_h) // 2
        if head:
            draw_text(img, (x0, y), head, 44, WHITE, width)
            y += head_h
        d.rounded_rectangle((x0, y, x0 + width, y + box_h), 18, fill=(16, 16, 16))
        ty = y + 30
        for line in lines:
            x = x0 + 30
            if line.lstrip().startswith("#"):
                d.text((x, ty), line, font=f, fill=GREY)
                ty += line_h
                continue
            parts = [(line, WHITE)]
            for m in card.get("mark", []):
                # a mark is a substring (bold champagne) or [substring, "#rrggbb"]
                m, mc = (m, CHAMPAGNE) if isinstance(m, str) else (m[0], hex_rgb(m[1]))
                k = line.find(m)
                if k >= 0:
                    parts = [
                        (line[:k], WHITE),
                        (m, mc),
                        (line[k + len(m) :], WHITE),
                    ]
                    break
            for text, color in parts:
                g = fb if color != WHITE else f  # marked text: bold, in its colour
                d.text((x, ty), text, font=g, fill=color)
                x += g.getlength(text)
            ty += line_h
        if cap:
            draw_text(img, (x0, y + box_h + 40), cap, 28, LIGHT, width)
        return img

    def check(self, card, t):
        """Re-run numbers next to the published ones, one row per quantity."""
        img = Image.new("RGB", (self.W, self.H))
        x0 = 90 if self.portrait else 200
        width = self.W - 2 * x0
        rows = card["rows"]
        row_h = 150 if self.portrait else 130
        title_h = text_height(card["title"], 50, width, True)
        total = title_h + 60 + row_h * len(rows)
        y = (self.H - total) // 2
        y += draw_text(img, (x0, y), card["title"], 50, WHITE, width, bold=True) + 60
        d = ImageDraw.Draw(img)
        for quantity, ours, published in rows:
            d.text((x0, y), quantity, font=font(30), fill=GREY)
            d.text((x0, y + 44), ours, font=font(46, True), fill=WHITE)
            vx = x0 + int(font(46, True).getlength(ours)) + 40
            ref = card.get("ref_word", "paper")  # e.g. "book"
            d.text((vx, y + 56), f"{ref}: {published}", font=font(34), fill=LIGHT)
            y += row_h
        if card.get("note"):
            draw_text(img, (x0, y + 10), card["note"], 26, GREY, width)
        return img

    def tools(self, card, t):
        img = Image.new("RGB", (self.W, self.H))
        d = ImageDraw.Draw(img)
        tools = self.spec["tools"]
        x0, y = (90, 110) if self.portrait else (140, 90)
        d.text((x0, y), card.get("title", "Made with"), font=font(36), fill=GREY)
        y += 80
        cols = 1 if self.portrait else 2
        per_col = int(np.ceil(len(tools) / cols))
        col_w = (self.W - 2 * x0) // cols
        row_h = 104 if self.portrait else 112
        for k, (name, url) in enumerate(tools):
            cx = x0 + (k // per_col) * col_w
            cy = y + (k % per_col) * row_h
            d.text((cx, cy), name, font=font(44, True), fill=WHITE)
            d.text((cx, cy + 54), url, font=font(28), fill=LIGHT)
        y += per_col * row_h + 30
        if self.spec.get("rerun"):
            y += (
                draw_text(img, (x0, y), self.spec["rerun"], 32, WHITE, self.W - 2 * x0)
                + 16
            )
        if card.get("note"):  # e.g. "Legacy code: use FEniCSx instead now."
            y += (
                draw_text(img, (x0, y), card["note"], 32, CHAMPAGNE, self.W - 2 * x0)
                + 16
            )
        links = self.spec.get("links", [])
        # the value column clears the longest label (at least 120 px)
        col = max([120] + [int(font(28).getlength(lab)) + 28 for lab, _ in links])
        for label, value in links:
            d.text((x0, y), label, font=font(28), fill=GREY)
            d.text((x0 + col, y), value, font=font(28), fill=LIGHT)
            y += 50
        return img

    # --- sequencing ---------------------------------------------------------
    def frame(self, t: float) -> Image.Image:
        k = int(np.searchsorted(self.starts, t, side="right") - 1)
        k = min(k, len(self.cards) - 1)
        card, local = self.cards[k], t - self.starts[k]
        img = getattr(self, card["type"])(card, local)
        # fade through black between cards, except into a ``join`` card
        nxt = self.cards[k + 1] if k < len(self.cards) - 1 else None
        fade = min(
            1.0,
            local / FADE if k > 0 and not card.get("join") else 1.0,
            (card["dur"] - local) / FADE if nxt and not nxt.get("join") else 1.0,
        )
        if fade < 1.0:
            f = max(fade, 0.0)
            img = img.point(lambda v: int(v * f))
        return img

    def slides(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for old in out_dir.glob("slide*.png"):  # none left from a longer build
            old.unlink()
        pages = []
        for card in self.all_cards:
            if not card.get("slide", True):  # video only
                continue
            t = card.get("slide_at", 1.0) * card["dur"] * 0.999
            if "phase" in card and card["phase"] == "fire" and "slide_ms" in card:
                frac = self.clip.phase["fire"].index(
                    self.clip.at_ms(card["slide_ms"])
                ) / (len(self.clip.phase["fire"]) - 1)
                t = frac * card["dur"]
            img = getattr(self, card["type"])(card, t)
            img.save(out_dir / f"slide{len(pages) + 1:02d}.png")
            pages.append(img)
        pages[0].save(
            out_dir / "slides.pdf",
            save_all=True,
            append_images=pages[1:],
            resolution=150,
        )

    def encode(self, frames, out, audio: bool = True) -> None:
        """Encode RGB frames (an iterable of images) as H.264 at FPS, with a
        silent AAC track unless ``audio`` is False (a cached segment)."""
        W, H = self.W, self.H
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo"]
        cmd += ["-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"]
        if audio:
            cmd += [
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
            ]
            cmd += ["-map", "0:v", "-map", "1:a", "-shortest"]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"]
        cmd += ["-profile:v", "high"]
        if audio:
            cmd += ["-c:a", "aac", "-b:a", "96k"]
        cmd += ["-movflags", "+faststart", str(out)]
        enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for img in frames:
            enc.stdin.write(img.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError(f"ffmpeg failed for {out}")

    def render(self, out: str, cache=None, cards=None) -> None:
        """The video in one pass, or (``cache``, ``cards``) card by card: see
        the module docstring."""
        thumb = self.spec.get("thumbnail_t")
        if cache is None and cards is None:

            def frames():
                for k in range(round(self.duration * FPS)):
                    img = self.frame(k / FPS)
                    if thumb is not None and k == int(thumb * FPS):
                        img.save(Path(out).with_suffix(".thumb.jpg"), quality=90)
                    yield img

            self.encode(frames(), out)
            return
        spans = self.card_spans()
        chosen = self.pick_cards(cards) if cards else range(len(self.cards))
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(cache) if cache else Path(tmp)
            store.mkdir(parents=True, exist_ok=True)
            segments, made = [], 0
            for k in chosen:
                seg = store / f"card-{self.card_key(k, spans[k])}.mp4"
                if not seg.exists():
                    part = seg.with_name(seg.stem + ".part.mp4")
                    frames = (self.frame(n / FPS) for n in spans[k])
                    self.encode(frames, part, audio=False)
                    part.rename(seg)
                    made += 1
                segments.append(seg)
            listing = Path(tmp) / "segments.txt"
            listing.write_text(
                "".join(
                    "file '" + str(p.resolve()).replace("'", "'\\''") + "'\n"
                    for p in segments
                )
            )
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0"]
            cmd += ["-i", str(listing), "-f", "lavfi"]
            cmd += ["-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
            cmd += ["-map", "0:v", "-map", "1:a", "-shortest", "-c:v", "copy"]
            cmd += ["-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(out)]
            subprocess.run(cmd, check=True)
        print(f"cards: {made} encoded, {len(segments) - made} from the cache")
        shown = [n for k in chosen for n in spans[k]]
        if thumb is not None and not cards and int(thumb * FPS) in shown:
            self.frame(int(thumb * FPS) / FPS).save(
                Path(out).with_suffix(".thumb.jpg"), quality=90
            )

    def card_spans(self) -> list[range]:
        """Each video card's frames on the video's FPS grid (as frame())."""
        n = round(self.duration * FPS)
        ks = np.searchsorted(self.starts, np.arange(n) / FPS, side="right") - 1
        ks = np.minimum(ks, len(self.cards) - 1)
        return [
            range(
                int(np.searchsorted(ks, k, side="left")),
                int(np.searchsorted(ks, k, side="right")),
            )
            for k in range(len(self.cards))
        ]

    def pick_cards(self, cards: str) -> list[int]:
        """``--cards``: 1-based positions in the video and/or phase names."""
        chosen = []
        for item in cards.split(","):
            item = item.strip()
            if item.isdigit():
                ks = [int(item) - 1]
            else:
                ks = [k for k, c in enumerate(self.cards) if c.get("phase") == item]
            if not ks or not all(0 <= k < len(self.cards) for k in ks):
                raise SystemExit(f"--cards: no video card {item!r}")
            chosen += [k for k in ks if k not in chosen]
        return sorted(chosen)

    def card_inputs(self, card) -> list[Path]:
        """The files a card is made from: every file its spec (or the door's
        spec outside ``cards``) names, and the panel frames it may show."""
        found = set()

        def scan(v):
            if isinstance(v, dict):
                for x in v.values():
                    scan(x)
            elif isinstance(v, list):
                for x in v:
                    scan(x)
            elif isinstance(v, str) and len(v) < 300:
                p = self.base / v
                if p.is_file():
                    found.add(p)

        scan(self.door_settings(card))
        scan(card)
        group = card.get("fit_group")
        members = [c for c in self.all_cards if group and c.get("fit_group") == group]
        for c in members or [card]:
            if "phase" in c or "stills_ms" in c:
                clip = self.card_clip(c)
                idx = clip.phase.get(c.get("phase"), range(len(clip.files)))
                found.update(clip.files[i] for i in idx)
                # only the frames.json of the folders holding these frames
                found.update(clip.files[i].parent / "frames.json" for i in idx)
        return sorted(found)

    def door_settings(self, card) -> dict:
        """The door-level settings this card's type reads (SPEC_KEYS)."""
        keys = SPEC_KEYS.get(card["type"])
        if keys is None:
            return {k: v for k, v in self.spec.items() if k != "cards"}
        return {k: self.spec[k] for k in keys if k in self.spec}

    def card_key(self, k: int, span: range) -> str:
        """What card k's segment depends on, hashed."""
        card = self.cards[k]
        nxt = self.cards[k + 1] if k + 1 < len(self.cards) else None
        group = card.get("fit_group")
        h = hashlib.sha256(Path(__file__).read_bytes())
        h.update(
            json.dumps(
                [
                    self.fmt,
                    self.door_settings(card),
                    card,
                    [
                        c
                        for c in self.all_cards
                        if group and c.get("fit_group") == group
                    ],
                    k > 0,
                    bool(nxt),
                    bool(nxt and nxt.get("join")),
                    round(span.start / FPS - float(self.starts[k]), 6),
                    len(span),
                ],
                sort_keys=True,
                default=str,
            ).encode()
        )
        for p in self.card_inputs(card):
            st = p.stat()
            h.update(f"{p}:{st.st_size}:{st.st_mtime_ns}".encode())
        return h.hexdigest()[:20]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Compose one calendar door.")
    ap.add_argument("spec")
    ap.add_argument("out")
    ap.add_argument("fmt", nargs="?", default="4x5", choices=sorted(SIZES))
    ap.add_argument(
        "--cache", help="keep each card's segment here (rebuild only changed cards)"
    )
    ap.add_argument(
        "--cards", help="preview only these video cards: positions and/or phases"
    )
    ap.add_argument("--no-slides", action="store_true", help="skip the carousel slides")
    a = ap.parse_args(argv)
    door = Door(a.spec, a.fmt)
    door.render(a.out, cache=a.cache, cards=a.cards)
    if a.cards:
        n = len(door.pick_cards(a.cards))
        print(f"wrote {a.out} (preview: {n} of {len(door.cards)} cards)")
        return
    if not a.no_slides:
        door.slides(Path(a.out).with_suffix("").parent / (Path(a.out).stem + "-slides"))
    print(
        f"wrote {a.out} ({door.duration:.1f} s, {door.W}x{door.H}, {len(door.cards)} cards)"
        + ("" if a.no_slides else ", thumbnail and slides")
    )


if __name__ == "__main__":
    main()

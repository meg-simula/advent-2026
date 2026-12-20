"""A numbers card before the checks, the peak water speeds in
the astrocyte network and in the extracellular space (speed within each
space, the paper's Table 1 "intrinsic" velocity), with and without osmosis
between astrocytes, read from our runs (results/M2.npz, M1.npz) at 200 s.

Superficial flow / volume fraction = the speed of the water within that
space: alpha_i = 0.4 at rest for the astrocytes, alpha_e = 0.6 - alpha_i for
the extracellular space. Colours as the flow card (card_chain2.py MAKO_DIV):
mint for the astrocytes, lilac for the extracellular space.

Usage: python card_numbers.py <results dir> <out dir>   (f0000.png, frames.json)
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

P, SS = 1080, 2
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FG, MUTED = (236, 239, 233), (154, 166, 159)
MINT, LILAC = (222, 245, 229), (195, 162, 240)  # MAKO_DIV's ends


def peaks(res, m, t=200):
    d = np.load(Path(res) / f"{m}.npz")
    ai = d["alpha_i"][t].astype(float)
    ui = np.abs(d["ui_tot"][t].astype(float)) / ai
    ue = np.abs(d["ue_tot"][t].astype(float)) / (0.6 - ai)
    return float(ui.max()), float(ue.max())


def fmt(v):
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}" if v >= 1 else f"{v:.2f}"


def main():
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    (i2, e2), (i1, e1) = peaks(res, "M2"), peaks(res, "M1")
    im = Image.new("RGB", (P * SS, P * SS), "black")
    d = ImageDraw.Draw(im)

    def font(size, bold=False):
        return ImageFont.truetype(BOLD if bold else FONT, size * SS)

    def text(xy, s, size, col, bold=False, anchor="ls"):
        d.text(
            (xy[0] * SS, xy[1] * SS), s, font=font(size, bold), fill=col, anchor=anchor
        )

    x0 = 120
    text((x0, 330), "peak water speed, within each space", 26, MUTED)
    rows = (
        ("astrocyte network", i2, i1, MINT),
        ("extracellular space", e2, e1, LILAC),
    )
    y = 440
    for name, v2, v1, col in rows:
        d.rectangle([x0 * SS, (y - 46) * SS, (x0 + 14) * SS, (y + 96) * SS], fill=col)
        text((x0 + 44, y - 12), name, 30, FG)
        text((x0 + 44, y + 58), f"{fmt(v2)} µm/min", 64, col, bold=True)
        text(
            (x0 + 44, y + 96),
            f"{fmt(v1)} µm/min without osmosis between astrocytes",
            22,
            MUTED,
        )
        y += 230
    text(
        (x0, y + 4),
        "The same volume moves each way; the extracellular space is",
        22,
        MUTED,
    )
    text((x0, y + 36), "narrower, so its water moves faster. At 200 s.", 22, MUTED)
    im.resize((P, P), Image.LANCZOS).save(out / "f0000.png")
    (out / "frames.json").write_text(
        json.dumps({"fps": 30, "frames": [{"phase": "numbers"}]})
    )
    print(
        f"[numbers] astrocytes {i2:.1f} / {i1:.2f}, extracellular {e2:.1f} / {e1:.2f} um/min -> {out}"
    )


if __name__ == "__main__":
    main()

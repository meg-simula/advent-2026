"""The six Braak-stage cohort-level clearance rates of the reference cohort
(k_out, h^-1), read from Fig. 3B of the v2 preprint (page 6).

Neither the text, the supplement nor the Zenodo package tabulates all six:
the text gives stage I (0.068 h^-1, 95% CrI 0.056-0.082) and stage VI
(0.046 h^-1); the figure draws each stage's cohort-level estimate as a
diamond with its 95% credible interval. The figure is vector graphics, so the
diamonds are read from the PDF's drawing (mutool trace), calibrated on the
panel's own y-axis tick marks (0.02 and 0.10 h^-1). Cohort-level, published
values only: no subject data.

Usage: python fig3b_values.py <paper.pdf> <out.csv>
"""

import csv
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

PAGE = "6"
PANEL = (248.0, 345.0, 195.0, 315.0)  # x0, x1, y0, y1 of panel B (pt, y down)
TICKS = {0.02: 311.785, 0.10: 205.883}  # the panel's tick marks (pt)
REFERENCE = ".08 .2658824 .4211765"  # the reference cohort's diamonds
STAGES = ("I", "II", "III", "IV", "V", "VI")
TEXT = {  # stated in the text (Results), for the source column and the check
    "I": "text: 0.068 h-1, 95% CrI 0.056-0.082",
    "VI": "text: 0.046 h-1",
}


def value(y):
    (v0, y0), (v1, y1) = sorted(TICKS.items())
    return v0 + (y0 - y) * (v1 - v0) / (y0 - y1)


def shapes(pdf):
    xml = subprocess.run(
        ["mutool", "trace", pdf, PAGE], capture_output=True, text=True, check=True
    ).stdout
    for el in ET.fromstring(xml).iter():
        if el.tag not in ("fill_path", "stroke_path"):
            continue
        a, b, c, d, e, f = (float(v) for v in el.get("transform").split())
        pts = np.array(
            [
                (
                    a * float(p.get("x")) + c * float(p.get("y")) + e,
                    b * float(p.get("x")) + d * float(p.get("y")) + f,
                )
                for p in el
                if p.tag in ("moveto", "lineto")
            ]
        )
        if len(pts):
            yield el.tag, el.get("color"), pts


def inside(P):
    x0, x1, y0, y1 = PANEL
    return (
        x0 < P[:, 0].min()
        and P[:, 0].max() < x1
        and y0 < P[:, 1].min()
        and P[:, 1].max() < y1
    )


def main():
    pdf, out = sys.argv[1], sys.argv[2]
    all_shapes = list(shapes(pdf))
    diamonds = sorted(
        tuple((P.min(0) + P.max(0)) / 2)  # the diamond's centre
        for tag, col, P in all_shapes
        if tag == "fill_path" and col == REFERENCE and len(P) == 4 and inside(P)
    )
    if len(diamonds) != 6:
        sys.exit(f"expected 6 reference diamonds in Fig. 3B, found {len(diamonds)}")
    bars = {}
    for tag, col, P in all_shapes:
        if (
            tag == "stroke_path"
            and col == REFERENCE
            and len(P) == 2
            and inside(P)
            and abs(P[0, 0] - P[1, 0]) < 0.01
            and abs(P[0, 1] - P[1, 1]) > 3
        ):
            bars[round(P[0, 0], 1)] = (value(P[:, 1].max()), value(P[:, 1].min()))
    rows = []
    for s, (x, y) in zip(STAGES, diamonds):
        lo, hi = bars[round(x, 1)]
        src = "Fig. 3B (vector drawing)"
        if s in TEXT:
            src += "; " + TEXT[s]
        rows.append([s, f"{value(y):.4f}", f"{lo:.4f}", f"{hi:.4f}", src])
        print(f"Braak {s:>3}: {value(y):.4f} h-1 (95% CrI {lo:.4f}-{hi:.4f})  {src}")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "k_out_per_h", "cri95_lo", "cri95_hi", "source"])
        w.writerows(rows)


if __name__ == "__main__":
    main()

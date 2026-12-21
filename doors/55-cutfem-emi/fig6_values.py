"""The paper's Fig. 6b and 6d read from the PDF's vector drawing (mutool
trace), calibrated on each axis's own tick marks, next to our re-runs.

Fig. 6 is drawn by matplotlib with broken y axes: an upper and a lower axes
box per panel, each curve drawn in both and clipped to each. A tick mark is a
short horizontal stroke on an axes box's left edge; the labels are glyph
paths, so the decades below are read from the figure (and the two axes of a
panel cross-check each other: a curve drawn in both must give the same
values in both calibrations).

  6d (multi-dimensional PDE step): upper ticks 10^17, 10^13, 10^9; lower
     ticks 10^4, 10^0
  6b (ODE step): upper ticks 10^18, 10^16; lower ticks 10^4, 10^0

Usage: python fig6_values.py <paper.pdf> [results dir]
"""

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

PAGE = "17"
BLUE = ".12156863 .46666668 .7058824"  # matplotlib C0: not stabilised
ORANGE = "1 .49803923 .05490196"  # C1: stabilised (6d), s1h (6b)
GREEN = ".17254903 .627451 .17254903"  # C2: s2h (6b)
# the decade at each tick, top to bottom, per axes box (read from the figure)
DECADES = {
    "d_upper": [17, 13, 9],
    "d_lower": [4, 0],
    "b_upper": [18, 16],
    "b_lower": [4, 0],
}


def points(el):
    a, b, c, d, e, f = (float(v) for v in el.get("transform").split())
    return np.array(
        [
            (
                a * float(p.get("x")) + c * float(p.get("y")) + e,
                b * float(p.get("x")) + d * float(p.get("y")) + f,
            )
            for p in el
            if p.tag in ("moveto", "lineto")
        ]
    )


def shapes(pdf):
    """The page's stroked paths (colour, points in pt with y down, and the
    innermost clip rectangle they are drawn under)."""
    xml = subprocess.run(
        ["mutool", "trace", pdf, PAGE], capture_output=True, text=True, check=True
    ).stdout
    clips = []
    for el in ET.fromstring(xml).iter():
        if el.tag == "clip_path":
            P = points(el)
            clips.append((*P.min(0), *P.max(0)) if len(P) else None)
        elif el.tag == "pop_clip":
            clips.pop()
        elif el.tag == "stroke_path":
            P = points(el)
            if len(P):
                c = clips[-1] if clips else None
                # as (x0, x1, y0, y1), like the axes boxes
                yield el.get("color"), P, (c[0], c[2], c[1], c[3]) if c else None


def boxes(all_shapes):
    """Axes boxes: a vertical left spine (black, 2 points) with a matching
    right spine; returned as (x0, x1, y0, y1), y down."""
    spines = [  # vertical black strokes longer than any tick mark
        P
        for col, P, _ in all_shapes
        if col == "0"
        and len(P) == 2
        and abs(P[0, 0] - P[1, 0]) < 1e-3
        and np.ptp(P[:, 1]) > 15
    ]
    out = []
    for L in spines:
        for R in spines:
            if 100 < R[0, 0] - L[0, 0] < 140 and np.allclose(
                sorted(L[:, 1]), sorted(R[:, 1]), atol=1e-2
            ):
                out.append((L[0, 0], R[0, 0], L[:, 1].min(), L[:, 1].max()))
    return out


def ticks(all_shapes, box, axis):
    x0, x1, y0, y1 = box
    if axis == "y":  # short strokes ending on the left spine
        return sorted(
            P[0, 1]
            for col, P, _ in all_shapes
            if col == "0"
            and len(P) == 2
            and abs(P[0, 1] - P[1, 1]) < 1e-3
            and abs(P[:, 0].max() - x0) < 0.05
            and 0.5 < np.ptp(P[:, 0]) < 3
            and y0 - 0.05 <= P[0, 1] <= y1 + 0.05
        )
    return sorted(  # x ticks: short vertical strokes below the bottom spine
        P[0, 0]
        for col, P, _ in all_shapes
        if col == "0"
        and len(P) == 2
        and abs(P[0, 0] - P[1, 0]) < 1e-3
        and abs(P[:, 1].min() - y1) < 0.05
        and 0.5 < np.ptp(P[:, 1]) < 3
        and x0 <= P[0, 0] <= x1
    )


def curve(all_shapes, col, box):
    """The curve drawn in this axes box: the path of that colour clipped to
    the box (each curve is drawn in both boxes of a panel)."""
    found = [
        P
        for c, P, clip in all_shapes
        if c == col and len(P) > 2 and clip and np.allclose(clip, box, atol=0.05)
    ]
    if len(found) != 1:
        sys.exit(f"{len(found)} paths of colour {col} clipped to {np.round(box, 2)}")
    return found[0]


def calib(ty, decades):
    """y (pt, down) -> log10 value: a straight line through the ticks."""
    k, m = np.polyfit(ty, decades, 1)
    return lambda y: k * np.asarray(y) + m


def main():
    pdf = sys.argv[1]
    res = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "results"
    S = list(shapes(pdf))
    B = sorted(boxes(S), key=lambda b: (b[2], b[0]))
    # the four axes boxes of the right column (6b upper/lower, 6d upper/lower)
    right = [b for b in B if b[0] > 250]
    if len(right) != 4:
        sys.exit(f"expected four axes boxes in the right column, found {len(right)}")
    named = dict(zip(["b_upper", "b_lower", "d_upper", "d_lower"], right))
    cal, xcal = {}, {}
    for name, box in named.items():
        ty = ticks(S, box, "y")
        if len(ty) != len(DECADES[name]):
            sys.exit(f"{name}: {len(ty)} y ticks, expected {len(DECADES[name])}")
        cal[name] = calib(ty, DECADES[name])
        # delta: the x ticks 0.0, 0.2, ..., 1.0 under the panel's lower box
        tx = ticks(S, named[name[0] + "_lower"], "x")
        if len(tx) != 6:
            sys.exit(f"{name}: {len(tx)} x ticks, expected 6")
        xcal[name] = lambda x, tx=tx: (np.asarray(x) - tx[0]) / (tx[-1] - tx[0])
        print(f"{name}: box {np.round(box, 2)}, y ticks {np.round(ty, 2)}")

    def read(col, panel, which):
        box = named[f"{panel}_{which}"]
        P = curve(S, col, box)
        keep = (P[:, 1] >= box[2]) & (P[:, 1] <= box[3])  # what the box shows
        return xcal[f"{panel}_{which}"](P[:, 0]), cal[f"{panel}_{which}"](P[:, 1]), keep

    def ours(name):
        a = np.loadtxt(res / name, delimiter=",", skiprows=1)
        return a[:, 0], a[:, 1]

    print(
        "\nFig. 6d, stabilised (orange), from both axes (log10 of the condition number):"
    )
    for which in ("lower", "upper"):
        x, v, _ = read(ORANGE, "d", which)
        print(
            f"  {which} calibration: 10^{v.min():.3f} … 10^{v.max():.3f}"
            f" = {10 ** v.min():.3g} … {10 ** v.max():.3g}"
        )
    x, v, _ = read(ORANGE, "d", "lower")
    d1, c1 = ours("sensitivitymulti1csv")
    r = 10 ** np.interp(d1, x, v) / c1
    print(
        f"  ours (M = 500, gamma = 1): {c1.min():.3g} … {c1.max():.3g};"
        f" paper / ours = {r.min():.2f} … {r.max():.2f} (median {np.median(r):.2f})"
    )
    for g, f in (
        ("M = 500, gamma = 0.1", "sensitivitymulti0.1csv"),  # ..._M500_g01.jl
        ("M = 50, gamma = 0.1", "M50_sensitivitymulti0.1csv"),  # ..._M50_gx.jl
        ("M = 50, gamma = 10", "M50_sensitivitymulti10csv"),
    ):
        if (res / f).exists():
            dg, cg = ours(f)
            r = 10 ** np.interp(dg, x, v) / cg
            print(
                f"  ours ({g}): {cg.min():.3g} … {cg.max():.3g};"
                f" paper / ours = {r.min():.2f} … {r.max():.2f}"
                f" (median {np.median(r):.2f})"
            )

    x, v, keep = read(BLUE, "d", "upper")
    d0, c0 = ours("sensitivitymulti0csv")
    print("\nFig. 6d, not stabilised (blue), upper axes:")
    lo_box, hi_box = (
        cal["d_upper"](named["d_upper"][3]),
        cal["d_upper"](named["d_upper"][2]),
    )
    print(f"  the box shows 10^{lo_box:.2f} … 10^{hi_box:.2f}")
    print(
        f"  drawn: 10^{v[keep].min():.2f} … 10^{v[keep].max():.2f} inside the box;"
        f" the path reaches 10^{v.max():.2f} (clipped)"
    )
    print(
        f"  ours (gamma = 0): 10^{np.log10(c0.min()):.2f} … 10^{np.log10(c0.max()):.2f}"
    )
    top = np.argsort(v)[-3:]
    print(
        "  the paper's highest points (delta, log10):",
        [(round(float(x[i]), 3), round(float(v[i]), 2)) for i in top],
    )
    top0 = np.argsort(c0)[-3:]
    print(
        "  ours, highest (delta, log10):",
        [(round(float(d0[i]), 3), round(float(np.log10(c0[i])), 2)) for i in top0],
    )

    print("\nFig. 6b (ODE step):")
    for col, name, f in (
        (BLUE, "none", "sensitivitynostab.csv"),
        (ORANGE, "s1h", "sensitivity_sh1.csv"),
        (GREEN, "s2h", "sensitivity_sh2.csv"),
    ):
        which = "upper" if col == BLUE else "lower"
        x, v, keep = read(col, "b", which)
        _, c = ours(f)
        print(
            f"  {name}: paper 10^{v[keep].min():.2f} … 10^{v[keep].max():.2f}"
            f" ({10 ** v[keep].min():.2g} … {10 ** v[keep].max():.2g});"
            f" ours {c.min():.2g} … {c.max():.2g}"
        )


if __name__ == "__main__":
    main()

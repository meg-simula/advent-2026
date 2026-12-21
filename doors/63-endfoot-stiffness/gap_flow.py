"""Close-up of an endfoot gap (Causemann et al., PNAS 2026):
the computed flow itself, in the plane of the paper's Fig. 2H close-up
(x = 14.1 um), over the last heartbeat of a run.

Data: the video region of a run (results/video_region/<case>/region.npz): per
cell the Darcy flux q (Raviart-Thomas 1, linear on each cell, given at its four
vertices, um/s) at every output; q^n holds on (t_{n-1}, t_n] (backward Euler).

Drawn as a flat image of the plane, in the style of card 2 (streamlines3d.py):
every pixel is located in its cell once, and q is evaluated there exactly
(linear in the cell); streamlines of the in-plane flux (q_y, q_z), traced
from fixed seeds (a grid over the fluid) up to
LINE_PX each way and stopped at tissue, coloured by flow speed |q| (mako,
0-1 um/s, as Fig. 2H and card 2; faster saturates); small arrowheads at each
seed and every ARROW_PX along its line show the direction (outlined, so they
show on the saturated gap; none where the flow is slower than ARROW_MIN, or
crowding another);
fluid (PVS and ECS) dark, endfeet green, other cells grey. Nothing is exaggerated; the tissue is drawn at rest
(its motion is a few nanometres).

Usage: python gap_flow.py <case> <out dir> [outputs ...]   (default: the last beat)
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
import seaborn  # noqa: F401  (registers the 'mako' colour map)
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

ENDFEET = (460, 465, 467, 470, 471, 472)
PLANE_X = 14.1  # um, the paper's Fig. 2H close-up plane
GAP = (1.86, 23.40)  # y, z of the gap: the fastest ECS flow near the plane at the peak
HALF = (1.25, 2.0)  # half width (y) and height (z) of the window, um
PX_PER_UM = 144  # 360 x 576 px
BEAT = range(61, 91)  # the outputs of the last heartbeat
CLIM, CMAP = (0.0, 1.0), "mako"  # flow speed, um/s, as card 2 (and Fig. 2H)
SEED_STEP = 40  # px between grid seeds (~0.28 um at 144 px/um)
LINE_PX = 150  # streamline length each way from its seed, px
ARROW_PX = 70  # arrowhead spacing along a line, px
ARROW_MIN = 0.03  # um/s: no arrowhead where the flow is slower (no direction)
FLUID_RGB = np.array([0x14, 0x16, 0x1C])
ENDFEET_RGB = np.array([0x1F, 0x7A, 0x68])
CELLS_RGB = np.array([0x9D, 0xA2, 0xA5])
BG = np.array([0, 0, 0])


class Plane:
    """Pixels of the window, their cells and barycentric weights (fixed)."""

    def __init__(self, npz, px_per_um=PX_PER_UM):
        z = np.load(npz)
        self.scale = px_per_um / PX_PER_UM
        self.q, self.times = z["q"], z["times"]
        pts, tets, sub = z["points"], z["tets"], z["subdomain"]
        grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, pts)
        self.W, self.H = round(2 * HALF[0] * px_per_um), round(2 * HALF[1] * px_per_um)
        y = GAP[0] - HALF[0] + (np.arange(self.W) + 0.5) / px_per_um
        zz = (
            GAP[1] + HALF[1] - (np.arange(self.H) + 0.5) / px_per_um
        )  # image rows top-down
        Y, Z = np.meshgrid(y, zz)
        p = np.column_stack([np.full(Y.size, PLANE_X), Y.ravel(), Z.ravel()])
        cells = grid.find_containing_cell(p)
        self.cells = cells
        ok = cells >= 0
        c = np.maximum(cells, 0)
        v = pts[tets[c]]
        T = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], axis=2)
        lam = np.einsum("nij,nj->ni", np.linalg.inv(T), p - v[:, 0])
        self.lam = np.column_stack([1 - lam.sum(axis=1), lam])
        s = np.where(ok, sub[c], -1)
        self.kind = np.select(
            [s == 0, s == 1, np.isin(s, ENDFEET), s >= 2],
            ["pvs", "ecs", "endfeet", "cell"],
            "out",
        ).reshape(self.H, self.W)
        self.fluid = np.isin(self.kind, ("pvs", "ecs"))

    def flux(self, n):
        """q at output n, or between outputs (n fractional: linear in time)."""
        n0 = int(np.floor(n))
        w = n - n0
        qn = self.q[n0] if w == 0 else (1 - w) * self.q[n0] + w * self.q[n0 + 1]
        q = np.einsum("ni,nij->nj", self.lam, qn[np.maximum(self.cells, 0)])
        return q.reshape(self.H, self.W, 3)

    def seeds(self):
        """Fixed streamline seeds (row, column): a grid over the fluid (the
        lines through the gap come from the seeds around it)."""
        W, H, st = self.W, self.H, round(SEED_STEP * self.scale)
        pts = [
            (r, c)
            for r in range(st // 2, H, st)
            for c in range(st // 2, W, st)
            if self.fluid[r, c]
        ]
        return np.array(pts, float)

    def trace(self, q, h=1.5):
        """Streamlines of the in-plane flux from the seeds, both ways: per
        seed a (n, 2) array of (row, column) along the flow and the index of
        the seed in it."""
        u, v = q[..., 1], -q[..., 2]  # columns right, rows down
        fluid = self.fluid.astype(float)

        def at(a, p):
            return map_coordinates(a, p.T, order=1, mode="nearest")

        def direction(p):
            d = np.column_stack([at(v, p), at(u, p)])
            n = np.linalg.norm(d, axis=1)
            return d / np.maximum(n, 1e-12)[:, None], n

        if not hasattr(self, "_seeds"):
            self._seeds = self.seeds()
        halves = []
        for sign in (1.0, -1.0):
            p = self._seeds.copy()
            alive = np.ones(len(p), bool)
            path = [p.copy()]
            for _ in range(round(LINE_PX * self.scale / h)):
                d1, n1 = direction(p)
                d2, _ = direction(p + 0.5 * h * sign * d1)
                new = p + h * sign * d2
                alive &= (n1 > 1e-9) & (at(fluid, new) > 0.5)
                p = np.where(alive[:, None], new, p)
                path.append(p.copy())
            halves.append(np.stack(path, axis=1))  # (seeds, steps, 2)
        lines = []
        for fw, bw in zip(*halves):
            fw = fw[np.r_[True, np.any(np.diff(fw, axis=0) != 0, axis=1)]]
            bw = bw[np.r_[True, np.any(np.diff(bw, axis=0) != 0, axis=1)]]
            lines.append((np.concatenate([bw[::-1], fw[1:]]), len(bw) - 1))
        return lines

    def image(self, n, ss=3):
        q = self.flux(n)
        W, H = self.W, self.H
        rgb = np.zeros((H, W, 3))
        rgb[self.fluid] = FLUID_RGB
        rgb[self.kind == "endfeet"] = ENDFEET_RGB
        rgb[self.kind == "cell"] = CELLS_RGB
        img = Image.fromarray(rgb.astype(np.uint8)).resize(
            (W * ss, H * ss), Image.NEAREST
        )
        d = ImageDraw.Draw(img)
        speed = np.linalg.norm(q, axis=2)
        cmap = plt.get_cmap(CMAP)

        def colour(sp):
            c = cmap(np.clip((sp - CLIM[0]) / (CLIM[1] - CLIM[0]), 0, 1))
            return tuple(int(255 * x) for x in c[:3])

        lw = max(1, round(1.3 * ss * self.scale))
        heads = []
        for line, k0 in self.trace(q):
            if len(line) < 2:
                continue
            sp = map_coordinates(speed, line.T, order=1, mode="nearest")
            xy = line[:, ::-1] * ss + ss / 2  # (x, y) in the supersampled image
            for i in range(len(line) - 1):
                d.line(
                    [tuple(xy[i]), tuple(xy[i + 1])],
                    fill=colour(0.5 * (sp[i] + sp[i + 1])),
                    width=lw,
                )
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            arc -= arc[k0]  # measured from the seed
            step = ARROW_PX * self.scale
            for m in np.arange(np.ceil(arc[0] / step), np.floor(arc[-1] / step) + 1):
                i = min(int(np.searchsorted(arc, m * step)), len(line) - 2)
                if sp[i] >= ARROW_MIN:
                    heads.append((xy[i], xy[i + 1] - xy[i], colour(sp[i])))
        L, wd = 8 * ss * self.scale, 3.5 * ss * self.scale
        drawn = []
        for p, t, c in heads:  # on top of every line, none crowding another
            if any(np.linalg.norm(p - o) < 14 * ss * self.scale for o in drawn):
                continue
            drawn.append(p)
            e = t / max(np.linalg.norm(t), 1e-9)
            nrm = np.array([-e[1], e[0]])
            tip, base = p + 0.6 * L * e, p - 0.4 * L * e
            tri = [tuple(tip), tuple(base + wd * nrm), tuple(base - wd * nrm)]
            d.polygon(tri, fill=c, outline=(11, 15, 20), width=max(1, ss // 2))
        return img.resize((W, H), Image.LANCZOS)


CASES = [
    ("cardiac-closed", "baseline"),
    ("cardiac-closed-stiff-PVSx4", "4× stiffer"),
    ("cardiac-closed-stiff-PVSx8", "8× stiffer"),
]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def pulse(img, x0, y0, w, h, frac, ss=4):
    """The prescribed vessel motion over one beat: dilation ~ sin(2 pi f t),
    peak at a quarter of the beat; a dot marks the moment. Drawn at ss times
    the size and scaled down, so the curve is smooth."""
    from PIL import ImageFont

    pad = 12
    W, H = w + 2 * pad, h + 2 * pad
    big = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    b = ImageDraw.Draw(big)
    mid = (pad + h / 2) * ss
    b.line([(pad * ss, mid), ((pad + w) * ss, mid)], fill=(80, 80, 80, 255), width=ss)
    t = np.linspace(0, 1, 600)
    xs = (pad + w * t) * ss
    ys = mid - (h / 2) * ss * np.sin(2 * np.pi * t)
    b.line(list(zip(xs, ys)), fill=(205, 205, 205, 255), width=3 * ss, joint="curve")
    fx = (pad + w * frac) * ss
    fy = mid - (h / 2) * ss * np.sin(2 * np.pi * frac)
    r = 8 * ss
    b.ellipse((fx - r, fy - r, fx + r, fy + r), fill=(255, 255, 255, 255))
    small = big.resize((W, H), Image.LANCZOS)
    img.paste(small, (x0 - pad, y0 - pad), small)
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(FONT, 22)
    d.text((x0 + w + 16, y0 - 4), "arteriole dilates", font=f, fill=(200, 200, 200))
    d.text((x0 + w + 16, y0 + h - 22), "constricts", font=f, fill=(200, 200, 200))


OUT_RGB, IN_RGB = (242, 158, 76), (111, 195, 255)  # big arrows: out warm, in cool
Q_FULL = 28.0  # um^3/s: a full-length arrow (the largest gap flow, baseline)


def net_arrow(d, cx, top, h, q, f):
    """The total flow through the endfoot gaps at this moment (the paper's
    measure, gap_traces.json): up = out of the PVS, down = into it; length
    in proportion to the flow, value beside it."""
    col = OUT_RGB if q > 0 else IN_RGB
    length = h * min(abs(q) / Q_FULL, 1.0)
    mid = top + h / 2
    if length >= 14:
        up = q > 0
        tip = mid - length / 2 if up else mid + length / 2
        tail = mid + length / 2 if up else mid - length / 2
        head = min(36.0, 0.55 * length)
        base = tip + head if up else tip - head
        d.line((cx, tail, cx, base), fill=col, width=14)
        d.polygon([(cx, tip), (cx - 24, base), (cx + 24, base)], fill=col)
    if abs(q) < 0.5:
        text, col = "≈ 0", (200, 200, 200)
    else:
        text = f"{'out' if q > 0 else 'in'} {abs(q):.0f} µm³/s"
    d.text((cx + 42, mid - 16), text, font=f, fill=col)


def composite(planes, frac, size=1080, gap=None):
    """One frame: the pulse above, three panels (normal, 4x, 8x) at the same
    moment, frac of the last beat; below each panel, a big arrow for the total
    flow through the endfoot gaps at that moment (gap: case -> um^3/s; it
    reverses within each beat)."""
    from PIL import ImageFont

    img = Image.new("RGB", (size, size))
    d = ImageDraw.Draw(img)
    pulse(img, 60, 40, 640, 70, frac)
    n = BEAT[0] - 1 + frac * len(BEAT)  # outputs 60..90 span the beat
    f = ImageFont.truetype(FONT, 28)
    for k, (case, label) in enumerate(CASES):
        x = k * 360
        d.text(
            (x + (360 - f.getlength(label)) / 2, 150),
            label,
            font=f,
            fill=(235, 235, 235),
        )
        if planes.get(case) is None:
            d.text((x + 110, 450), "(running)", font=f, fill=(120, 120, 120))
            continue
        img.paste(planes[case].image(max(n, BEAT[0])), (x, 200))
        if gap is not None and case in gap:
            net_arrow(d, x + 90, 800, 130, gap[case], ImageFont.truetype(FONT, 26))
    if gap is not None:
        f2 = ImageFont.truetype(FONT, 24)
        d.text(
            (520, 960),
            "big arrows: total flow through all",
            font=f2,
            fill=(200, 200, 200),
        )
        d.text(
            (520, 992), "the endfoot gaps at this moment", font=f2, fill=(200, 200, 200)
        )
    return img


def gap_traces(out):
    """The paper's endfeet_gap_flow over the last beat (outputs 60..90), sign
    flipped so that out of the PVS is positive, in um^3/s (the traces card);
    t in ms from the start of the beat."""
    import yaml

    data = {"t_ms": (np.arange(31) * 100.0 / 30).round(3).tolist()}
    for case, key in (
        ("cardiac-closed", "baseline"),
        ("cardiac-closed-stiff-PVSx4", "x4"),
        ("cardiac-closed-stiff-PVSx8", "x8"),
    ):
        f = Path(f"results/artnew_{case}_flow_metrics.yml")
        if f.exists():
            g = np.array(yaml.safe_load(f.read_text())["endfeet_gap_flow"])
            data[key] = (-1e18 * g[59:90]).round(3).tolist()  # outputs 60..90
    Path(out).write_text(json.dumps(data))


def frames(out, n_frames):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    planes = {}
    for case, _ in CASES:
        npz = Path(f"results/video_region/{case}/region.npz")
        planes[case] = Plane(npz) if npz.exists() else None
    gap_traces(out / "gap_traces.json")
    tr = json.loads((out / "gap_traces.json").read_text())
    keys = {"cardiac-closed": "baseline", "cardiac-closed-stiff-PVSx4": "x4"}
    keys["cardiac-closed-stiff-PVSx8"] = "x8"
    info = []
    for i, frac in enumerate(np.linspace(0, 1, n_frames)):
        gap = {
            c: float(np.interp(100 * frac, tr["t_ms"], tr[k]))
            for c, k in keys.items()
            if k in tr
        }
        composite(planes, frac, gap=gap).save(out / f"f{i:04d}.png")
        info.append(
            {
                "phase": "gap",
                "t_ms": round(100 * frac, 2),
                "stamp": f"{100 * frac:.0f} ms",
            }
        )
    (out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
    print(
        "wrote",
        n_frames,
        "frames;",
        "missing:",
        [c for c, p in planes.items() if p is None],
    )


def main(case, out, outputs=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plane = Plane(f"results/video_region/{case}/region.npz")
    outputs = outputs or list(BEAT)
    for i, n in enumerate(outputs):
        plane.image(n).save(out / f"g{i:04d}.png")
    gap = (plane.kind == "ecs") & (
        np.abs(np.arange(plane.W)[None, :] - plane.W / 2) < 12
    )
    qz = [float(plane.flux(n)[..., 2][gap].mean()) for n in outputs]
    (out / "frames.json").write_text(
        json.dumps({"case": case, "outputs": outputs, "gap_qz": qz})
    )
    print(case, "gap q_z (um/s):", np.round(qz, 2))


if __name__ == "__main__":
    if sys.argv[1] == "--frames":  # gap_flow.py --frames <out dir> <n frames>
        frames(sys.argv[2], int(sys.argv[3]))
    else:
        main(sys.argv[1], sys.argv[2], [int(n) for n in sys.argv[3:]] or None)

"""Card 1: brain tissue between two blood vessels, on real anatomy.

The paper's 1D domain is 300 um of tissue "between two blood vessels, e.g.,
an arteriole and a venule". This card starts from door 12's image-based
network of about 1 mm^3 of mouse cortex (Goirand, Le Borgne & Lorthois, Nat
Commun 2021, Harvard Dataverse doi 10.7910/DVN/QJDUUA, CC0; from Blinder et
al. 2013), as loaded for the door on 12 Dec (results/cortex/cortex_labels.npz there; the
dataset's own labels: type 3 arterioles, 2 venules, 0 capillaries; one
straight segment per graph edge, radius r1 per edge). It picks a penetrating
arteriole and a penetrating venule whose trunks are about 300 um apart over
300 um of depth, highlights them, draws the 300 um line between them and
moves the camera to look straight at the plane through both trunks (depth
down), where they stand at the left and right edges of a 300 x 300 um square
as in view A (view_top.py), then fades into view A at rest.

The pair (found by `pair()`; printed): of the penetrating trunks (one
connected component of one vessel type, from within 0.1 mm of the surface to
at least 0.3 mm deeper; the trunk is the shortest path from its top node to
its deepest node), the arteriole whose top node is 3 and the venule whose top
node is 154: 303 um apart on average over depths 0.20-0.50 mm.

Everything drawn is the dataset's geometry at its own radii (tubes of radius
r1); the capillaries are faint context and fade out during the move in (they
are not part of the 1D model).

Usage: python card1_vessels.py [out dir]   (frames, key stills, sheet.png,
       card1.mp4; run under render/with_lock.sh)
"""

import subprocess
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pyvista as pv
from matplotlib.colors import to_rgb
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
NET = HERE.parent / "58-graph-pvs-flow/results/cortex/cortex_labels.npz"
VIEW_A = HERE / "results/options_d2/A/A_clean_000s.png"  # view_top.py, clean
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
P, FPS = 1080, 30
ART_COL = "#b0525a"  # arterioles, a muted brick
VEN_COL = "#6f8fb0"  # venules, a muted steel blue
CAP_COL = "#9a9a9a"
TOP = {"art": 3, "ven": 154}  # top nodes of the chosen trunks
Z_BAND = (0.20, 0.50)  # mm, the square's depths
Z_MID = 0.35
# view A's layout (view_top.py): vessel band centres at x = 233 and 847 px,
# the square's centre at y = 525 px
A_VESSEL_X = (233.0, 847.0)
A_CY = 525.0
CREDIT = (
    "Vessels: Goirand, Le Borgne & Lorthois, Nat Commun 2021,",
    "after Blinder et al., 2013",
)
# timeline (s)
T_END = 3.5
T_HI = (0.5, 0.9)  # the pair highlighted, the others dimmed
T_MOVE = (0.9, 2.7)  # the camera moves in
T_LINE = (1.5, 2.0)  # the 300 um line drawn
T_SQ = (2.5, 2.8)  # the square's outline
T_FADE = (2.85, 3.35)  # into view A (clean for the last frames, held by the pause)


def ease(t, a, b):
    s = np.clip((t - a) / (b - a), 0.0, 1.0)
    return s * s * (3 - 2 * s)


def load():
    d = np.load(NET)
    return d["pos"].astype(float), d["edges"], d["etype"], d["r1"].astype(float)


def trunk(pos, E, et, ty, top):
    """The component of vessel type ty containing node top: its edge indices,
    and its trunk (shortest path from top to its deepest node) as points."""
    G = nx.Graph()
    for k, ((a, b), t) in enumerate(zip(E, et)):
        if t == ty:
            G.add_edge(int(a), int(b), w=float(np.linalg.norm(pos[a] - pos[b])), k=k)
    comp = nx.node_connected_component(G, top)
    S = G.subgraph(comp)
    bot = max(comp, key=lambda n: pos[n, 2])
    path = nx.shortest_path(S, top, bot, weight="w")
    ks = [S[a][b]["k"] for a, b in S.edges()]
    return np.array(ks), pos[path]


def xy_at(P_, z):
    """The trunk's horizontal position at depth z (linear along the path)."""
    for k in range(len(P_) - 1):
        z0, z1 = P_[k, 2], P_[k + 1, 2]
        if (z0 - z) * (z1 - z) <= 0 and z0 != z1:
            w = (z - z0) / (z1 - z0)
            return (1 - w) * P_[k, :2] + w * P_[k + 1, :2]
    raise ValueError(z)


def pair():
    pos, E, et, r1 = load()
    ka, Pa = trunk(pos, E, et, 3, TOP["art"])
    kv, Pv = trunk(pos, E, et, 2, TOP["ven"])
    zs = np.linspace(*Z_BAND, 61)
    ds = np.array([np.linalg.norm(xy_at(Pa, z) - xy_at(Pv, z)) for z in zs])
    # the line's depth: where the trunks are closest to 300 um apart, near
    # the band's middle
    zl = float(zs[np.argmin(np.abs(ds - 0.300) + 0.05 * np.abs(zs - Z_MID))])
    a, v = xy_at(Pa, zl), xy_at(Pv, zl)
    print(
        f"[card1] arteriole top node {TOP['art']} (z {Pa[0, 2] * 1e3:.0f}-{Pa[-1, 2] * 1e3:.0f} um), "
        f"venule top node {TOP['ven']} (z {Pv[0, 2] * 1e3:.0f}-{Pv[-1, 2] * 1e3:.0f} um); "
        f"apart over {Z_BAND[0] * 1e3:.0f}-{Z_BAND[1] * 1e3:.0f} um depth: mean {np.mean(ds) * 1e3:.0f} um "
        f"(range {min(ds) * 1e3:.0f}-{max(ds) * 1e3:.0f}); the line at {zl * 1e3:.0f} um depth: "
        f"{np.linalg.norm(a - v) * 1e3:.0f} um",
        flush=True,
    )
    return pos, E, et, r1, ka, kv, Pa, Pv, a, v, zl


def tubes(pos, E, r1, ks, sides=14):
    """Each edge as a straight open tube at its radius (mm), with a sphere at
    every node as wide as its widest edge, so the joints are smooth."""
    if len(ks) == 0:
        return pv.PolyData()
    pts = pos[E[ks]].reshape(-1, 3)
    n = len(ks)
    lines = np.c_[np.full(n, 2), 2 * np.arange(n), 2 * np.arange(n) + 1].ravel()
    poly = pv.PolyData(pts, lines=lines)
    poly.point_data["r"] = np.repeat(r1[ks], 2)
    tube = poly.tube(scalars="r", absolute=True, n_sides=sides, capping=False)
    rn = {}
    for k in ks:
        for j in E[k]:
            rn[int(j)] = max(rn.get(int(j), 0.0), float(r1[k]))
    nodes = pv.PolyData(pos[list(rn)])
    nodes.point_data["r"] = np.array(list(rn.values()))
    ball = pv.Sphere(radius=1.0, theta_resolution=sides, phi_resolution=sides)
    joints = nodes.glyph(scale="r", factor=1.0, orient=False, geom=ball)
    return tube.merge(joints)


def screen(pl, xyz):
    from vtkmodules.vtkRenderingCore import vtkCoordinate

    c = vtkCoordinate()
    c.SetCoordinateSystemToWorld()
    c.SetValue(*map(float, xyz))
    x, y = c.GetComputedDoubleDisplayValue(pl.renderer)
    return x, pl.window_size[1] - y


def overlay(img, texts=(), lines=(), polys=()):
    """Labels, straight lines and outlines, 3x supersampled (lines ~3 px)."""
    ss = 3
    ov = Image.new("RGBA", (img.width * ss, img.height * ss), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    for pts, col, w in polys:
        q = [(x * ss, y * ss) for x, y in pts]
        dr.line(q + [q[0]], fill=col, width=int(w * ss), joint="curve")
    for (x0, y0), (x1, y1), col in lines:
        dr.line([(x0 * ss, y0 * ss), (x1 * ss, y1 * ss)], fill=col, width=3 * ss)
    for text, (x, y), anchor, col, size in texts:
        ft = ImageFont.truetype(FONT, int(size * ss))
        dr.text((x * ss, y * ss), text, font=ft, fill=col, anchor=anchor)
    ov = ov.resize(img.size, Image.LANCZOS)
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def rgba(hexcol, a):
    h = hexcol.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4)) + (int(255 * a),)


def unit(v):
    return v / np.linalg.norm(v)


def slerp(u, v, s):
    u, v = unit(u), unit(v)
    om = np.arccos(np.clip(u @ v, -1, 1))
    if om < 1e-6:
        return u
    return (np.sin((1 - s) * om) * u + np.sin(s * om) * v) / np.sin(om)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results/options_d2/card1"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    pos, E, et, r1, ka, kv, Pa, Pv, a, v, zl = pair()

    # cameras: start as the 12 Dec door's view (from the side, a little above the
    # surface; depth runs down), end looking straight at the plane through
    # both trunks, horizontally
    f0 = 0.5 * (pos.min(axis=0) + pos.max(axis=0))
    az, el = np.radians(-58.0), np.radians(22.0)
    w0 = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), -np.sin(el)])
    D0, va0 = 2.55, 30.0
    A3, V3 = np.r_[a, zl], np.r_[v, zl]
    u = unit(np.r_[V3[:2] - A3[:2], 0.0])  # along the line, horizontal
    n = np.array([-u[1], u[0], 0.0])  # horizontal normal of the plane
    w1 = n if n @ w0 > 0 else -n  # the side nearer the start view
    d_line = float(np.linalg.norm(V3 - A3))
    va1 = 20.0
    # scale: the trunks' centres at view A's vessel bands
    H1 = P * d_line / (A_VESSEL_X[1] - A_VESSEL_X[0])  # visible height (mm)
    D1 = H1 / (2 * np.tan(np.radians(va1 / 2)))
    c3 = np.r_[0.5 * (a + v), Z_MID]  # the square's centre
    f1 = c3 + np.array([0, 0, 1.0]) * (P / 2 - A_CY) * H1 / P  # centre at y = A_CY
    up = (0.0, 0.0, -1.0)

    # the other arterioles and venules: those between the plane and the
    # final camera are cut away during the move in (a cut-away); the rest
    # are darkened
    pair_set = set(ka) | set(kv)
    mid = pos[E].mean(axis=1)
    front = (mid - c3) @ w1 > 0.03
    groups = {}
    for ty in (3, 2):
        m = (et == ty) & ~np.isin(np.arange(len(et)), list(pair_set))
        groups[(ty, "back")] = np.flatnonzero(m & ~front)
        groups[(ty, "front")] = np.flatnonzero(m & front)
    caps = np.flatnonzero(et == 0)

    pl = pv.Plotter(off_screen=True, window_size=(P, P), border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    pl.enable_depth_peeling(number_of_peels=6)
    cap_lines = pv.PolyData(pos, lines=np.c_[np.full(len(caps), 2), E[caps]].ravel())
    act_cap = pl.add_mesh(cap_lines, color=CAP_COL, line_width=1.3, opacity=0.22)
    base = {3: np.array(to_rgb(ART_COL)), 2: np.array(to_rgb(VEN_COL))}
    act_oth = {
        key: pl.add_mesh(
            tubes(pos, E, r1, ks, sides=10),
            color=base[key[0]],
            smooth_shading=True,
        )
        for key, ks in groups.items()
        if len(ks)
    }
    pl.add_mesh(tubes(pos, E, r1, ka), color=ART_COL, smooth_shading=True)
    pl.add_mesh(tubes(pos, E, r1, kv), color=VEN_COL, smooth_shading=True)

    corners = [
        np.r_[a, Z_BAND[0]],
        np.r_[v, Z_BAND[0]],
        np.r_[v, Z_BAND[1]],
        np.r_[a, Z_BAND[1]],
    ]
    view_a = Image.open(VIEW_A).convert("RGB").resize((P, P))
    nfr = round(T_END * FPS)
    keys = {0: 0.3, 1: 0.9, 2: 1.7, 3: 2.3, 4: 2.85, 5: 3.45}
    stills = {}
    for i in range(nfr):
        t = (i + 0.5) / FPS
        s = ease(t, *T_MOVE)
        hi = ease(t, *T_HI)
        f = (1 - s) * f0 + s * f1
        w = slerp(w0, w1, s)
        D = np.exp((1 - s) * np.log(D0) + s * np.log(D1))
        pl.camera.focal_point = tuple(f)
        pl.camera.position = tuple(f + D * w)
        pl.camera.up = up
        pl.camera.view_angle = (1 - s) * va0 + s * va1
        pl.renderer.ResetCameraClippingRange()
        act_cap.prop.opacity = 0.22 * (1 - ease(t, 1.0, 2.2))
        dim = 1.0 - 0.62 * hi - 0.13 * s  # darker, not transparent
        cut = 1.0 - ease(t, 1.0, 1.9)
        for (ty, where), act in act_oth.items():
            act.prop.color = tuple(base[ty] * dim)
            if where == "front":
                act.prop.opacity = cut
                act.visibility = cut > 0.01
        pl.render()
        img = Image.fromarray(pl.screenshot(None, return_img=True))

        texts, lines, polys = [], [], []
        # labels on the two trunks, near the top, each on its outer side
        if hi > 0:
            z = 0.12 if s < 0.5 else Z_BAND[0] - 0.05
            xs = {
                name: screen(pl, np.r_[xy_at(P_, z), z])
                for P_, name in ((Pa, "arteriole"), (Pv, "venule"))
            }
            left = min(xs, key=lambda k: xs[k][0])
            for name, col in (("arteriole", ART_COL), ("venule", VEN_COL)):
                x, y = xs[name]
                side = -1 if name == left else 1
                lc = rgba("#e6e6e6", hi)
                lx = x + side * 60
                lines.append(((x + side * 14, y), (lx, y), lc))
                texts.append(
                    (
                        name,
                        (lx + side * 8, y),
                        "lm" if side > 0 else "rm",
                        rgba(col, 1.0)[:3] + (int(255 * hi),),
                        24,
                    )
                )
        # the line between the trunks, at the depth where they are ~300 um apart
        sl = ease(t, *T_LINE)
        if sl > 0:
            pa, pv_ = np.array(screen(pl, A3)), np.array(screen(pl, V3))
            pe = pa + sl * (pv_ - pa)
            lines.append((tuple(pa), tuple(pe), (255, 255, 255, 255)))
            for p_ in (pa, pe):
                lines.append(
                    ((p_[0], p_[1] - 9), (p_[0], p_[1] + 9), (255, 255, 255, 255))
                )
            if sl > 0.6:
                al = ease(sl, 0.6, 1.0)
                mid = 0.5 * (pa + pv_)
                texts.append(
                    (
                        f"{round(d_line * 1e3, -1):.0f} µm",
                        (mid[0], mid[1] - 16),
                        "md",
                        (255, 255, 255, int(255 * al)),
                        26,
                    )
                )
        # the square in the plane (depths 0.20-0.50 mm)
        sq = ease(t, *T_SQ)
        if sq > 0:
            polys.append(
                ([screen(pl, c) for c in corners], (150, 150, 150, int(255 * sq)), 2.2)
            )
        # scale bar (200 um at the focal depth) and the credit, while zoomed out
        sb = 1 - ease(t, *T_MOVE)
        if sb > 0.02:
            right = unit(np.cross(np.array(up), w))
            p0, p1 = np.array(screen(pl, f)), np.array(screen(pl, f + 0.2 * right))
            nb = float(np.linalg.norm(p1 - p0))
            yb = P - 60
            col = (220, 220, 220, int(255 * sb))
            lines.append(((P - 60 - nb, yb), (P - 60, yb), col))
            texts.append(("200 µm", (P - 60 - nb / 2, yb + 12), "ma", col, 22))
        for j, line in enumerate(CREDIT):
            texts.append(
                (
                    line,
                    (40, P - 70 + 24 * j),
                    "lm",
                    (165, 165, 165, int(255 * (1 - ease(t, *T_FADE)))),
                    18,
                )
            )
        img = overlay(img, texts, lines, polys)
        fa = ease(t, *T_FADE)
        if fa > 0:
            img = Image.blend(img, view_a, fa)
        img.save(out / "frames" / f"{i:04d}.png")
        for kk, tk in keys.items():
            if abs(t - tk) < 0.5 / FPS:
                stills[kk] = (t, img)
    pl.close()

    for kk, (t, img) in sorted(stills.items()):
        img.save(out / f"key{kk}_{t:.2f}s.png")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(FPS),
            "-i",
            str(out / "frames/%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(out / "card1.mp4"),
        ],
        check=True,
    )
    # contact sheet
    tw = 540
    sheet = Image.new("RGB", (3 * tw + 40, 2 * (tw + 40) + 20), "black")
    dr = ImageDraw.Draw(sheet)
    ft = ImageFont.truetype(FONT, 22)
    for j, (kk, (t, img)) in enumerate(sorted(stills.items())):
        x, y = 10 + (j % 3) * (tw + 10), 10 + (j // 3) * (tw + 40)
        dr.text((x, y), f"{t:.2f} s", font=ft, fill="white")
        sheet.paste(img.resize((tw, tw), Image.LANCZOS), (x, y + 30))
    sheet.save(out / "sheet.png")
    print(f"[card1] {nfr} frames, {T_END} s -> {out}", flush=True)


if __name__ == "__main__":
    main()

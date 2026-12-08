"""Daversin-Catty et al., ACM Trans Math Softw 2021, use cases (the frames3
set): where codimension-one coupling is needed, from the computed results of
two other doors.

- SMART (Francis et al., Nat Comput Sci 2024; the door on 9 Dec): calcium in
  a dendritic spine, the cytosol (a volume) coupled to its plasma membrane (a
  surface). The computed cytosolic Ca2+ at one saved time, volume-rendered
  with that door's colour map, and the plasma membrane's triangle mesh in
  gold; the spine apparatus (its own volume and membrane) with its computed
  Ca2+. Data and helpers: doors/60-smart-spine/smart_frames.py. SMART builds
  every compartment and membrane as a MeshView of one parent mesh and solves
  with MixedFunctionSpace, the mixed-dimensional FEniCS of this paper (which
  the SMART paper cites for it, its ref. 8).
- Networks (Gjerde et al., J Math Biol 2024; the door on 12 Dec): the paper's
  Fig. 3 tree as a network of lines, coloured by the computed flux at one time
  (doors/58-graph-pvs-flow/results/flux/flux.npz), its junction vertices
  (where three lines meet) marked. In that model
  (graphnics HydraulicNetwork) the lines are coupled at the junctions through
  a pressure that is continuous across them; no Lagrange multipliers are
  drawn, because that run uses none.

Usage: python md_uses_frames.py frames <out_dir>    phases uses_smart, uses_net
       python md_uses_frames.py versions <out_dir>  layouts A, B, C as stills
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "doors" / "60-smart-spine"))
import smart_frames as SF

P = 1080
GOLD = (232, 215, 171)
LIGHT = (215, 215, 215)
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
CA_T = 0.009  # s: the saved time shown (9 ms, calcium high in the head)
N = {"uses_smart": 60, "uses_net": 60}


def font(size):
    return ImageFont.truetype(str(FONT), size)


def smart_image(size, az, dist=None):
    d = SF.data()
    t = d["t"]
    k = int(np.argmin(np.abs(t - CA_T)))
    cyto, app = d["cyto"].copy(), d["apparatus"].copy()
    cyto.point_data["ca"] = d["ca"][k]
    app.point_data["sa"] = d["sa"][k]
    pl = SF.plotter(size)
    vol = pl.add_volume(
        cyto,
        scalars="ca",
        cmap=SF.CA_CMAP,
        clim=SF.CA_CLIM,
        opacity=SF.VOL_OPACITY,
        show_scalar_bar=False,
    )
    vol.prop.SetScalarOpacityUnitDistance(SF.VOL_UNIT)
    pl.add_mesh(
        app.extract_surface(),
        scalars="sa",
        cmap=SF.SA_CMAP,
        clim=SF.SA_CLIM,
        show_scalar_bar=False,
        smooth_shading=True,
    )
    pm = d["pm"]
    pl.add_mesh(pm, color=GOLD, opacity=0.06)
    pl.add_mesh(pm.extract_all_edges(), color=GOLD, opacity=0.55, line_width=1.0)
    SF.camera(pl, az, 18.0, dist=dist or SF.DIST, focal=SF.FOCAL)
    img = Image.fromarray(pl.screenshot(return_img=True)).convert("RGB")
    head = SF.screen(pl, np.asarray(pm.points)[np.argmax(np.asarray(pm.points)[:, 2])])
    pl.close()
    return img, head, float(1000 * t[k])


def net_image(size):
    """The computed flux of the door on 12 Dec on the Fig. 3 tree, at one
    time, as lines."""
    f = np.load(ROOT / "doors" / "58-graph-pvs-flow" / "results" / "flux" / "flux.npz")
    pos, edges, q = f["pos"][:, :2], f["edges"], f["q"]
    mx, mc, ce = f["mesh_x"][:, :2], f["mesh_cells"], f["cell_edge"]
    r1, r2 = f["r1"], f["r2"]
    k = int(0.62 * (len(q) - 1))  # one saved step late in the run
    area = np.pi * (r2**2 - r1**2)
    speed = np.abs(q[k]) / area[ce]
    w, h = size
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=200, facecolor="black")
    ax = fig.add_axes((0.04, 0.04, 0.92, 0.92))
    ax.set_facecolor("black")
    cmap = plt.get_cmap("viridis")
    vmax = np.percentile(speed, 95)
    for c, (a, b) in enumerate(mc):
        ax.plot(
            *mx[[a, b]].T,
            color=cmap(min(speed[c] / vmax, 1)),
            lw=3.2,
            solid_capstyle="round",
        )
    deg = np.bincount(edges.ravel(), minlength=len(pos))
    junc = np.flatnonzero(deg >= 3)
    ax.scatter(*pos[junc].T, s=70, color=np.array(GOLD) / 255, zorder=5, linewidths=0)
    ax.set_aspect("equal")
    ax.axis("off")
    pad = 0.08 * np.ptp(pos, axis=0).max()
    ax.set_xlim(pos[:, 0].min() - pad, pos[:, 0].max() + pad)
    # root at the top, as in the door on 12 Dec
    ax.set_ylim(pos[:, 1].max() + pad, pos[:, 1].min() - pad)
    fig.canvas.draw()
    sx = [ax.transData.transform(pos[j]) for j in junc]
    img = Image.frombuffer(
        "RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()
    )
    img = img.convert("RGB").resize(size, Image.LANCZOS)
    H = fig.canvas.get_width_height()[1]
    scale = size[0] / fig.canvas.get_width_height()[0]
    plt.close(fig)
    pts = [(x * scale, (H - y) * scale) for x, y in sx]
    return img, pts, len(junc)


def leader(img, text, anchor, at, color, size=28, ss=3):
    """A label with a straight ~3 px leader line, drawn supersampled."""
    W, H = img.size
    big = Image.new("RGBA", (W * ss, H * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    f = font(size * ss)
    tx, ty = at
    w = f.getlength(text) / ss
    ax, ay = anchor
    end = (tx + w + 10, ty + size * 0.6) if tx < ax else (tx - 10, ty + size * 0.6)
    d.line(
        [(end[0] * ss, end[1] * ss), (ax * ss, ay * ss)],
        fill=color + (255,),
        width=3 * ss,
    )
    d.ellipse(
        [(ax - 5) * ss, (ay - 5) * ss, (ax + 5) * ss, (ay + 5) * ss],
        fill=color + (255,),
    )
    d.text((tx * ss, ty * ss), text, font=f, fill=color + (255,))
    big = big.resize((W, H), Image.LANCZOS)
    img.paste(big, (0, 0), big)


def caption(img, xy, text, size=24, color=LIGHT):
    ImageDraw.Draw(img).text(xy, text, font=font(size), fill=color)


def panel_smart(size, az, cap=True, labels=True):
    img, head, ms = smart_image(size, az)
    if labels:
        w = size[0]
        leader(img, "membrane", (head[0] + 30, head[1] + 60), (w - 230, 70), GOLD)
        leader(img, "cytosol", (head[0] - 10, head[1] + 150), (40, 70), (125, 210, 150))
    if cap:
        caption(
            img,
            (40, size[1] - 50),
            f"9 Dec · SMART, built on this mixed-dimensional FEniCS · {ms:.0f} ms",
        )
    return img


def panel_net(size, cap=True, labels=True):
    img, pts, _ = net_image(size)
    if labels:  # the junction nearest the label, so the leader stays clear
        at = (size[0] - 220, 70)
        j = min(pts, key=lambda p: (p[0] - at[0]) ** 2 + (p[1] - at[1]) ** 2)
        leader(img, "junctions", j, at, GOLD)
    if cap:
        caption(
            img,
            (40, size[1] - 50),
            "12 Dec · perivascular network, lines meeting at points",
        )
    return img


def layout(style, az=-95.0):
    out = Image.new("RGB", (P, P))
    if style == "A":  # side by side
        a = panel_smart((540, 1000), az, cap=False)
        b = panel_net((540, 1000), cap=False)
        out.paste(a, (0, 20))
        out.paste(b, (540, 20))
        caption(out, (30, 1030), "9 Dec · SMART", 24)
        caption(out, (570, 1030), "12 Dec · perivascular network", 24)
    elif style == "C":  # stacked
        a = panel_smart((1080, 540), az, cap=False)
        b = panel_net((1080, 520), cap=False)
        out.paste(a, (0, 0))
        out.paste(b, (0, 545))
        caption(out, (30, 500), "9 Dec · SMART", 24)
        caption(out, (30, 1040), "12 Dec · perivascular network", 24)
    return out


def main():
    mode, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if mode == "versions":
        layout("A").save(out / "uses-A.png")
        panel_smart((P, P), -95.0).save(out / "uses-B1.png")
        panel_net((P, P)).save(out / "uses-B2.png")
        layout("C").save(out / "uses-C.png")
        return
    for f in out.glob("u*.png"):
        f.unlink()
    info = []
    for i in range(N["uses_smart"]):
        az = -102.0 + 14.0 * i / (N["uses_smart"] - 1)
        panel_smart((P, P), az).save(out / f"u{len(info):04d}.png")
        info.append({"phase": "uses_smart"})
    net = panel_net((P, P))
    for i in range(N["uses_net"]):
        net.save(out / f"u{len(info):04d}.png")
        info.append({"phase": "uses_net"})
    (out / "uses.json").write_text(json.dumps({"frames": info}))
    print(f"wrote {len(info)} frames to {out}")


if __name__ == "__main__":
    main()

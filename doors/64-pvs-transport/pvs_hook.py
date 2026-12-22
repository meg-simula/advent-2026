"""The hook card. The perivascular networks of the calendar as
plain 1D lines, coloured by their computed net flow (N1 navy -> ice, log
0.1-60 um/s, as the pvsflow card; no colour bar, no flow numbers on the
card; below each network its paper's year and its number of branch points,
counted from the network itself: 1, 31, and 609 for the brain, 145 arterial
and 464 venous branch points, of which 3 venous ones split in three),
building up: one bifurcation, a simplified tree, then the brain's arteries
and veins.

  10 Dec (Daversin-Catty et al., Front Phys 2022, model C12): a
      bifurcation as a network of lines (the reduced model, re-run for four
      heartbeats: doors/41-reduced-pvs-flow/results/results_C12_1D4), driven
      by a static pressure gradient of 0.1995 Pa/mm (1.5 mmHg/m) and the
      travelling heartbeat wave (the paper's Table 2). Net speed per vertex:
      the flux averaged over the 2nd and 3rd heartbeats (0.1-0.3 s, 40 saved
      steps of 5 ms, whole periods) over the annulus area averaged over the
      same steps, pi (R_pv^2 - R_a^2), R_pv = 2.95 R_a (the published
      pvs1D.py): branch means 31.5, 26.8 and 18.4 um/s.
  16 Dec (Gjerde et al., J Appl Phys 2023, Sect. IV C): the
      six-generation tree with vasomotion (eps 0.1, 0.1 Hz, lambda 4 mm); net
      flux per vessel from the network simulation over whole forcing periods
      (net_compare.py -> results/net_compare.npz) over the PVS area
      pi (r_e^2 - r_o^2), as that door's net-speed card: 0.86 um/s at the
      root, 0.07 in the smallest vessels (the paper's estimate 0.3 % off at
      the root, within 10 % in every vessel).
  23 Dec (this door: Causemann et al., Nat Commun 2026, Figs. 1E-F and 4): the
      surface periarterial network coloured by the net velocity the paper
      estimates for strong vasomotion (up to 60 um/s; per vertex 59.6), "using
      the theoretical framework introduced by Gjerde et al." (the 16 Dec
      paper); the perivenous network (the repository's
      mesh/networks/venes_smooth.vtk) drawn plainly, without a flow.

Usage: python pvs_hook.py numbers
       python pvs_hook.py frames <root>     (writes <root>/pvshook)
       python pvs_hook.py preview <frac> <out.png>
"""

import json
import re
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pyvista as pv
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import finale_frames as F
import transport_frames as T

D41 = ROOT / "doors/41-reduced-pvs-flow/results/results_C12_1D4/1D"
D53 = ROOT / "doors/53-peristalsis-sleep/results"
VEINS = ROOT / "external/brain-PVS-SAS-transport/mesh/networks/venes_smooth.vtk"
CACHE = HERE / "results/finale_cache"
P = T.P
SS = T.SS
N_HOOK = 195  # 6.5 s at 30 fps
VEIN = (
    0.55,
    0.51,
    0.47,
)  # warm grey: the veins, no flow drawn (apart from the blue net-flow map)
# panel layout: each network's render (x0, y0, w, h); its label below (moved
# up 60 px, so the brain's label clears the bottom edge)
BOX = {
    "bif": (45, 0, 450, 330),
    "tree": (585, 0, 450, 330),
    "brain": (0, 410, 1080, 560),
}
WIDTH = {"bif": 7.0, "tree": 4.0, "brain": 2.2}  # line widths, final px
YEAR = {"bif": 2022, "tree": 2023, "brain": 2026}  # the papers' years
LABEL_SIZE = 26


# --- the data -----------------------------------------------------------------
def bifurcation():
    """The reduced model of the door on 10 Dec: per branch the centreline (mm, from the junction)
    and the net speed (um/s) per vertex, the parent first; the junction."""
    xdmf = (D41 / "XDMF/q1D0.xdmf").read_text()
    t = np.array([float(x) for x in re.findall(r'<Time Value="([^"]+)"', xdmf)])
    keep = (t > 0.1 + 1e-9) & (t < 0.3 + 1e-9)  # the 2nd and 3rd heartbeats
    assert keep.sum() == 40, keep.sum()
    with h5py.File(D41 / "XDMF/mesh1D.h5") as h:
        X, top = h["Mesh/mesh/geometry"][:], h["Mesh/mesh/topology"][:]
    with h5py.File(D41 / "HDF5/radius_a.h5") as h:
        cd, cells = h["function/cell_dofs"][:], h["function/cells"][:]
        Ra = np.array([h[f"function/vector_{k}"][:] for k in range(len(t))])
    vert = np.empty(len(X), int)  # CG1: dof -> vertex of the whole network
    for c, cell in enumerate(cells):
        vert[cd[2 * c : 2 * c + 2]] = top[cell]
    R = np.empty_like(Ra)
    R[:, vert] = Ra
    out = []
    for b in range(3):
        with h5py.File(D41 / f"XDMF/q1D{b}.h5") as h:
            pts = h["Mesh/0/mesh/geometry"][:]
            seg = h["Mesh/0/mesh/topology"][:]
            q = np.array(
                [h[f"VisualisationVector/{k}"][:].ravel() for k in range(len(t))]
            )  # uL/s = mm^3/s
        idx = np.argmin(((pts[:, None] - X[None]) ** 2).sum(-1), axis=1)
        assert np.allclose(pts, X[idx])
        area = np.pi * (2.95**2 - 1.0) * R[:, idx] ** 2  # mm^2
        u = np.abs(1e3 * q[keep].mean(0) / area[keep].mean(0))  # um/s
        nb = {}
        for a, c in seg:
            nb.setdefault(a, []).append(c)
            nb.setdefault(c, []).append(a)
        order = [next(k for k, n in nb.items() if len(n) == 1)]
        while len(order) < len(nb):
            order.append(next(n for n in nb[order[-1]] if n not in order[-2:]))
        out.append([pts[order], u[order], R[keep][:, idx].mean(0)[order]])
    # each branch from the junction (its end closest to the other branches)
    ends = []
    for k, (pts, _, _) in enumerate(out):
        others = np.vstack([o[0] for j, o in enumerate(out) if j != k])
        d0 = np.min(np.linalg.norm(others - pts[0], axis=1))
        d1 = np.min(np.linalg.norm(others - pts[-1], axis=1))
        if d1 < d0:
            out[k] = [a[::-1] for a in out[k]]
        ends.append(out[k][0][0])
    junction = np.mean(ends, axis=0)
    flux = [np.mean(r**2 * u) for _, u, r in out]  # the parent carries the most
    out = [out[k][:2] for k in np.argsort(flux)[::-1]]
    return out, junction


def tree53():
    """The tree of the door on 16 Dec: node positions (mm), edges, the simulated and estimated
    net speed per vessel (um/s)."""
    d = np.load(D53 / "tree_20cycles_fixed/tree_dofs.npz", allow_pickle=True)
    z = np.load(D53 / "net_compare.npz")
    area = np.pi * (d["radius2"] ** 2 - d["radius"] ** 2)
    return (
        d["pos"].astype(float),
        d["edges"],
        1e3 * z["sim_vasomotion"] / area,
        1e3 * z["est_vasomotion"] / area,
    )


def branch_points(mesh):
    """The vertices where three or more segments meet in a line network
    (coincident points merged first)."""
    m = mesh.clean(tolerance=1e-9)
    deg = np.zeros(m.n_points, int)
    lines, i = m.lines, 0
    while i < len(lines):
        ids = lines[i + 1 : i + 1 + lines[i]]
        np.add.at(deg, ids[:-1], 1)
        np.add.at(deg, ids[1:], 1)
        i += lines[i] + 1
    return int((deg >= 3).sum())


_BIF = {}


def bifurcations():
    """The number of bifurcations per network: the one junction of the 10 Dec
    model, the tree's branch points, the brain's arterial and venous ones."""
    if not _BIF:
        _, edges, _, _ = tree53()
        d = F.data()
        veins = pv.read(VEINS)
        _BIF["bif"] = 1
        _BIF["tree"] = int((np.bincount(edges.ravel()) >= 3).sum())
        _BIF["arteries"] = branch_points(pv.PolyData(d["pts"], lines=d["lines"]))
        _BIF["veins"] = branch_points(
            pv.PolyData(np.asarray(veins.points, float), lines=np.asarray(veins.cells))
        )
        _BIF["brain"] = _BIF["arteries"] + _BIF["veins"]
    return _BIF


def label(key):
    n = bifurcations()[key]
    return f"{YEAR[key]} · {n} branch point{'' if n == 1 else 's'}"


def numbers():
    b, _ = bifurcation()
    _, _, u, est = tree53()
    d = F.data()
    rel = np.abs(est / u - 1)
    return {
        "bifurcation_branch_means_um_s": [round(float(v.mean()), 1) for _, v in b],
        "tree_root_um_s": round(float(u[0]), 2),
        "tree_range_um_s": [round(float(u.min()), 3), round(float(u.max()), 3)],
        "tree_estimate_vs_simulation": {
            "root": round(float(rel[0]), 4),
            "max": round(float(rel.max()), 4),
        },
        "brain_vaso_max_um_s": round(1e6 * float(d["u"]["vasomotion"].max()), 2),
        "veins": {
            "points": int(pv.read(VEINS).n_points)
        },  # line cells, as the arteries
        "bifurcations": bifurcations(),
    }


# --- the renders: lines, still -------------------------------------------------
def rgb_um(u_um):
    return F.rgb_u(np.asarray(u_um) * 1e-6)


def smooth(a, n=7):
    """A moving average along a branch (ends kept), for the drawing only."""
    if len(a) < n:
        return a
    k = np.ones(n) / n
    pad = np.pad(a, [(n // 2, n // 2)] + [(0, 0)] * (a.ndim - 1), mode="edge")
    if a.ndim == 1:
        return np.convolve(pad, k, mode="valid")
    cols = [np.convolve(pad[:, j], k, mode="valid") for j in range(a.shape[1])]
    return np.column_stack(cols)


def polyline(pts):
    return pv.PolyData(pts, lines=np.hstack([[len(pts)], np.arange(len(pts))]))


def add_lines(pl, mesh, width, rgb=None, color=None):
    kw = {"scalars": "rgb", "rgb": True} if rgb is not None else {"color": color}
    if rgb is not None:
        mesh.point_data["rgb"] = rgb
    pl.add_mesh(
        mesh, line_width=width * SS, render_lines_as_tubes=True, lighting=True, **kw
    )


def look(pl, pts, normal, up, w, h, fill=0.88):
    """An orthographic view along normal, up on screen, the points filling
    `fill` of a w x h window."""
    c = 0.5 * (pts.min(0) + pts.max(0))
    up = up - (up @ normal) * normal
    up /= np.linalg.norm(up)
    right = np.cross(up, normal)
    q = pts - c
    half_w, half_h = np.ptp(q @ right) / 2, np.ptp(q @ up) / 2
    pl.enable_parallel_projection()
    pl.camera.focal_point = tuple(c)
    pl.camera.position = tuple(c + 10.0 * normal)
    pl.camera.up = tuple(up)
    pl.camera.parallel_scale = max(half_h, half_w * h / w) / fill
    pl.renderer.ResetCameraClippingRange()


def render_bif(w, h):
    """The parent below, the daughters above (as the tree grows from its
    root), in the bifurcation's own plane."""
    b, junction = bifurcation()
    pts = np.vstack([p for p, _ in b])
    _, _, vt = np.linalg.svd(pts - pts.mean(0))
    normal = vt[2] / np.linalg.norm(vt[2])
    up = junction - b[0][0][-1]
    pl = T.plotter(w, h)
    for p, u in b:
        p = np.vstack([junction, smooth(p)[1:]])
        add_lines(pl, polyline(p), WIDTH["bif"], rgb=rgb_um(smooth(u)))
    look(pl, pts, normal, up / np.linalg.norm(up), w, h)
    return T.shot(pl)


def render_tree(w, h):
    pos, edges, u, _ = tree53()
    lines = np.hstack([np.full((len(edges), 1), 2), edges]).ravel()
    net = pv.PolyData(pos, lines=lines)
    net.cell_data["rgb"] = rgb_um(u)
    pl = T.plotter(w, h)
    pl.add_mesh(
        net,
        scalars="rgb",
        rgb=True,
        line_width=WIDTH["tree"] * SS,
        render_lines_as_tubes=True,
    )
    look(pl, pos, np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), w, h)
    return T.shot(pl)


def render_brain(w, h):
    """The arteries coloured by the strong-vasomotion net velocity, the veins
    plainly, both as lines; the paper's view (as the pvsflow card)."""
    d = F.data()
    veins = pv.read(VEINS)
    pl = T.plotter(w, h)
    art = pv.PolyData(d["pts"], lines=d["lines"])
    add_lines(pl, art, WIDTH["brain"], rgb=F.rgb_u(d["u"]["vasomotion"]))
    vn = pv.PolyData(np.asarray(veins.points, float), lines=np.asarray(veins.cells))
    add_lines(pl, vn, WIDTH["brain"] * 0.7, color=VEIN)
    allp = np.vstack([d["pts"], vn.points])
    focal, dist = F.fit(allp, [(T.AZ0, 12.0)], w - 60, h - 30, w, h)
    F.camera(pl, focal, dist, T.AZ0, 12.0)
    return T.shot(pl)


def stills():
    """The three renders, cached (the frames only fade them in)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, fn in (
        ("bif", render_bif),
        ("tree", render_tree),
        ("brain", render_brain),
    ):
        w, h = BOX[name][2:]
        path = CACHE / f"hook7_{name}_{w}x{h}.png"
        if not path.exists():
            fn(w, h).save(path)
        out[name] = Image.open(path).convert("RGB")
    return out


# --- the frames -------------------------------------------------------------------
def hook_frame(i, still):
    """The bifurcation, the tree and the brain fade in one after another,
    then hold; the labels (year, bifurcations) fade with them."""
    x = i / (N_HOOK - 1)
    a = {
        "bif": T.ease(x / 0.12),
        "tree": T.ease((x - 0.18) / 0.12),
        "brain": T.ease((x - 0.36) / 0.14),
    }
    img = Image.new("RGB", (P, P))
    labels = []
    for key, (x0, y0, w, h) in BOX.items():
        if a[key] <= 0:
            continue
        img.paste(Image.blend(Image.new("RGB", (w, h)), still[key], a[key]), (x0, y0))
        labels.append(
            {
                "text": label(key),
                "xy": [x0 + w // 2, y0 + h + 22],
                "size": LABEL_SIZE,
                "alpha": a[key],
                "color": [200, 200, 200],
            }
        )
    return img, {"phase": "pvshook", "labels": labels}


def frames(root):
    """Write <root>/pvshook/ via a temporary folder (frames.json last, then
    renamed), so a compose running meanwhile never sees a half-written phase."""
    root = Path(root)
    tmp, final = root / "pvshook.tmp", root / "pvshook"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    still = stills()
    info = []
    for i in range(N_HOOK):
        img, inf = hook_frame(i, still)
        img.save(tmp / f"f{i:04d}.png")
        info.append(inf)
    (tmp / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    print(f"wrote {N_HOOK} frames to {final}")


if __name__ == "__main__":
    pv.OFF_SCREEN = True
    if sys.argv[1] == "numbers":
        print(json.dumps(numbers(), indent=1))
    elif sys.argv[1] == "frames":
        frames(sys.argv[2])
    elif sys.argv[1] == "preview":
        img, _ = hook_frame(round(float(sys.argv[2]) * (N_HOOK - 1)), stills())
        img.save(sys.argv[3])

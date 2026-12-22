"""Compact extracts of the two transport runs for the video (run on eX3).

Reads the runs' XDMF/HDF5 checkpoints directly (h5py) and writes, per model,
``extract/<model>.npz`` (a few tens of MB instead of 79 GB):

- the periarterial concentration on the artery network at every saved step
  (CG1 on the network's 12,709 vertices; every 120 s for 24 h);
- the concentration on three slices through the paper's overview origin
  (sagittal, coronal, axial; 0.4 mm pixels), sampled exactly from the DG1
  field (barycentric weights in the containing tetrahedron), with the
  subdomain label of each pixel;
- the concentration on the pial surface (the CSF/parenchyma interface), from
  the CSF side and the parenchyma side, per surface vertex (mean of the
  adjacent cells' DG1 values at that vertex);
  slices and surface every 10 min for 0-12 h, then hourly to 24 h.

Then ``extract/metrics.json``: the scalar entries of each model's
``mean_concentrations.yml`` (the repo's own first-time arrival, peak times,
lags, totals) and its concentration traces at the labelled artery points.

A self-check compares a few sampled slice values with DOLFIN's own
``read_checkpoint`` + point evaluation of the same step.

Usage (in the repo's root, its Snakemake-built conda env):
    python extract.py <out dir> modelA modelA-strongVM
"""

import json
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pyvista as pv

CSF_IDS = (1, 3, 4, 5)  # CSF, lateral ventricles, V3/V4, CSF (no flow)
PAR_ID = 2
ORIGIN = np.array([0.0836, 0.092, 0.1])  # the paper's overview slices (m)
PIX = 4e-4  # slice pixel (m)
SLICE_STEPS = list(range(0, 361, 5)) + list(range(390, 721, 30))  # step = 120 s


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def xdmf_times(xdmf: Path) -> np.ndarray:
    return np.array(
        [float(v) for v in re.findall(r'Time Value="([^"]+)"', xdmf.read_text())]
    )


def vertex_values(g, n_vertices: int) -> np.ndarray:
    """CG1 checkpoint group -> values at the mesh vertices."""
    topo = g["mesh/topology"][:]
    dofs = g["cell_dofs"][:, 0]
    x = g["x_cell_dofs"][:, 0]
    k = topo.shape[1]
    assert np.all(np.diff(x) == k)
    out = np.empty(n_vertices)
    out[topo.ravel()] = g["vector"][:, 0][dofs.reshape(-1, k).ravel()]
    return out


def barycentric(pts, tets, cells, xyz):
    v = pts[tets[cells]]  # (n, 4, 3)
    T = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], axis=2)
    lam = np.linalg.solve(T, (xyz - v[:, 0])[..., None])[..., 0]
    return np.column_stack([1 - lam.sum(1), lam])


def slice_grids(lo, hi):
    """Pixel centres of three planes through ORIGIN, inside the mesh's box."""
    grids = {}
    for name, (a, b, n) in {
        "sagittal": (1, 2, 0),
        "coronal": (0, 2, 1),
        "axial": (0, 1, 2),
    }.items():
        ua = np.arange(lo[a] + PIX / 2, hi[a], PIX)
        ub = np.arange(lo[b] + PIX / 2, hi[b], PIX)
        A, B = np.meshgrid(ua, ub)  # rows: b (up), cols: a
        xyz = np.zeros((A.size, 3))
        xyz[:, a], xyz[:, b], xyz[:, n] = A.ravel(), B.ravel(), ORIGIN[n]
        grids[name] = {
            "xyz": xyz,
            "shape": A.shape,
            "axes": (a, b),
            "u0": (ua[0], ub[0]),
        }
    return grids


def pial_faces(tets, label):
    """Faces between a parenchyma cell and a CSF cell: vertices, the two
    cells and the faces' local vertex indices in each cell."""
    local = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    nc = len(tets)
    f = tets[:, local].reshape(-1, 3)
    cell = np.repeat(np.arange(nc), 4)
    loc = np.tile(local, (nc, 1))
    order = np.argsort(f, axis=1)
    fs = np.take_along_axis(f, order, 1)
    loc = np.take_along_axis(loc, order, 1)  # local indices in sorted-vertex order
    key = np.lexsort(fs.T[::-1])
    fs, cell, loc = fs[key], cell[key], loc[key]
    same = np.all(fs[1:] == fs[:-1], axis=1)
    i = np.where(same)[0]  # interior faces: rows i and i+1
    la, lb = label[cell[i]], label[cell[i + 1]]
    csf_a, csf_b = np.isin(la, CSF_IDS), np.isin(lb, CSF_IDS)
    pa = (la == PAR_ID) & csf_b
    pb = (lb == PAR_ID) & csf_a
    par_row = np.concatenate([i[pa], i[pb] + 1])
    csf_row = np.concatenate([i[pa] + 1, i[pb]])
    return fs[par_row], (cell[par_row], loc[par_row]), (cell[csf_row], loc[csf_row])


def surface_means(vec, dofs4, side, faces_v, nv_surf, inv):
    cells, loc = side
    vals = vec[dofs4[cells[:, None], loc]]  # (m, 3)
    s = np.bincount(inv, weights=vals.ravel(), minlength=nv_surf)
    n = np.bincount(inv, minlength=nv_surf)
    return s / n


def extract(model: str, out: Path, check: bool):
    res = Path("results") / model
    t0 = time.time()
    # --- arteries: every saved step
    art_t = xdmf_times(res / f"{model}_artery.xdmf")
    with h5py.File(res / f"{model}_artery.h5", "r") as h:
        g0 = h["c/c_0"]
        art_pts = g0["mesh/geometry"][:]
        art_lines = g0["mesh/topology"][:]
        n = len(art_pts)
        c_art = np.empty((len(art_t), n), np.float32)
        for i in range(len(art_t)):
            c_art[i] = vertex_values(h[f"c/c_{i}"], n)
    log(
        model,
        "arteries",
        c_art.shape,
        f"max {c_art.max():.3f}",
        f"{time.time() - t0:.0f} s",
    )

    # --- SAS: mesh, labels, slices, pial surface
    sas_t = xdmf_times(res / f"{model}_sas.xdmf")
    with h5py.File("mesh/standard/standard.h5", "r") as hm:
        label = hm["MeshFunction/0/values"][:, 0].astype(np.int8)
        mtopo = hm["MeshFunction/0/mesh/topology"][:]
    with h5py.File(res / f"{model}_sas.h5", "r") as h:
        g0 = h["c/c_0"]
        pts = g0["mesh/geometry"][:]
        tets = g0["mesh/topology"][:].astype(np.int64)
        assert np.array_equal(tets, mtopo), (
            "labels and results on different cell orders"
        )
        assert np.array_equal(g0["cells"][:, 0], np.arange(len(tets)))
        x = g0["x_cell_dofs"][:, 0]
        assert np.all(np.diff(x) == 4)
        dofs4 = g0["cell_dofs"][:, 0].reshape(-1, 4).astype(np.int64)
        lo, hi = pts.min(0), pts.max(0)
        grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, pts)
        grids = slice_grids(lo, hi)
        for name, s in grids.items():
            cells = grid.find_containing_cell(s["xyz"])
            inside = cells >= 0
            s["cells"] = cells[inside]
            s["inside"] = inside
            s["w"] = barycentric(pts, tets, s["cells"], s["xyz"][inside])
            lab = np.zeros(len(cells), np.int8)
            lab[inside] = label[s["cells"]]
            s["label"] = lab.reshape(s["shape"])
            s["c"] = np.full((len(SLICE_STEPS),) + s["shape"], np.nan, np.float16)
        log(model, "slice grids", {k: v["shape"] for k, v in grids.items()})
        fv, par_side, csf_side = pial_faces(tets, label)
        surf_v, inv = np.unique(fv, return_inverse=True)
        inv = inv.ravel()
        faces = inv.reshape(-1, 3).astype(np.int32)
        c_pial_csf = np.empty((len(SLICE_STEPS), len(surf_v)), np.float16)
        c_pial_par = np.empty_like(c_pial_csf)
        log(model, "pial surface", len(surf_v), "vertices", len(faces), "faces")
        for j, step in enumerate(SLICE_STEPS):
            vec = h[f"c/c_{step}/vector"][:, 0]
            for s in grids.values():
                vals = (vec[dofs4[s["cells"]]] * s["w"]).sum(1)
                flat = np.full(s["inside"].size, np.nan)
                flat[s["inside"]] = vals
                s["c"][j] = flat.reshape(s["shape"])
            c_pial_csf[j] = surface_means(vec, dofs4, csf_side, fv, len(surf_v), inv)
            c_pial_par[j] = surface_means(vec, dofs4, par_side, fv, len(surf_v), inv)
            if j % 10 == 0:
                log(
                    model,
                    f"step {step} ({sas_t[step] / 3600:.2f} h)",
                    f"{time.time() - t0:.0f} s",
                )
    payload = {
        "art_t": art_t,
        "art_points": art_pts.astype(np.float32),
        "art_lines": art_lines.astype(np.int32),
        "c_art": c_art,
        "slice_t": sas_t[SLICE_STEPS],
        "origin": ORIGIN,
        "pix": PIX,
        "pial_points": pts[surf_v].astype(np.float32),
        "pial_faces": faces,
        "c_pial_csf": c_pial_csf,
        "c_pial_par": c_pial_par,
        "bounds": np.array([lo, hi]),
    }
    for name, s in grids.items():
        payload[f"{name}_c"] = s["c"]
        payload[f"{name}_label"] = s["label"]
        payload[f"{name}_axes"] = np.array(s["axes"])
        payload[f"{name}_u0"] = np.array(s["u0"])
    np.savez_compressed(out / f"{model}.npz", **payload)
    log(model, "saved", f"{(out / f'{model}.npz').stat().st_size / 1e6:.0f} MB")

    if check:  # DOLFIN's own reading of one step vs our sampling
        sys.path.insert(0, "scripts")
        from fenics import Point
        from plotting_utils import get_result_fenics

        j = SLICE_STEPS.index(180)  # 6 h
        (c6,), _ = get_result_fenics(model, "sas", [int(sas_t[180])])
        s = grids["coronal"]
        rng = np.random.default_rng(0)
        idx = rng.choice(np.where(s["inside"])[0], 25, replace=False)
        ours = s["c"][j].ravel()[idx].astype(float)
        ref = np.array([c6(Point(*s["xyz"][k])) for k in idx])
        err = np.abs(ours - ref).max()
        log(
            model,
            "check vs DOLFIN at 6 h: max |diff|",
            f"{err:.2e}",
            "max value",
            f"{np.abs(ref).max():.3f}",
        )
        payload_check = {
            "model": model,
            "max_abs_diff": float(err),
            "max_value": float(np.abs(ref).max()),
        }
        (out / f"check-{model}.json").write_text(json.dumps(payload_check))


def metrics(models, out: Path):
    import yaml

    m = {}
    for model in models:
        with open(Path("results") / model / "mean_concentrations.yml") as f:
            d = yaml.load(f, Loader=yaml.UnsafeLoader)
        keep = {}
        for k, v in d.items():
            if isinstance(v, (int, float, np.generic)) or v is None:
                keep[k] = None if v is None else float(v)
            elif k in (
                "conc_at_point",
                "avg_conc_around_point",
                "avg_conc_nearby_point",
            ):
                keep[k] = {n: [float(x) for x in vals] for n, vals in v.items()}
        m[model] = keep
        log(model, "metrics", len(keep))
    (out / "metrics.json").write_text(json.dumps(m))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    models = sys.argv[2:]
    for i, model in enumerate(models):
        extract(model, out, check=(i == 0))
    metrics(models, out)
    log("done")

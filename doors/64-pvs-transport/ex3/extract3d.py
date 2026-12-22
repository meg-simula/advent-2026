"""Compact 3D extracts of the finished runs (run on eX3).

Reads the runs' DOLFIN checkpoints (h5py) and writes ``<out>/``:

- ``<model>_3d.npz``: the tracer concentration at the mesh vertices of the
  whole intracranial mesh (1.29 M cells, 233,592 vertices), separately as the
  mean over adjacent CSF cells and over adjacent parenchyma cells (DG1 dofs
  at each vertex), every 10 min to 12 h, then hourly to 24 h; float16;
- ``compartments.json``: the repo's own compartment means and totals
  (``cmean_*``, ``ctot_*`` in mean_concentrations.yml, every 120 s) per model;
- ``csf_flow.npz``: the CSF production flow (``csf_flow/sas_flow``, P2 vector
  on the CSF mesh) at the CSF mesh vertices, and the cardiac and respiratory
  dispersion factors R (P1) at the same vertices, with the CSF mesh;
- ``pvs_flow.npz``: the net periarterial velocity per network segment
  (DG0) for the cardiac pulse wave and strong vasomotion, with the network.

Usage (repo root, its env): python extract3d.py <out dir> modelA modelA-strongVM
"""

import json
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np

CSF_IDS = (1, 3, 4, 5)
PAR_ID = 2
STEPS = list(range(0, 361, 5)) + list(range(390, 721, 30))  # step = 120 s


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def xdmf_times(xdmf: Path) -> np.ndarray:
    return np.array(
        [float(v) for v in re.findall(r'Time Value="([^"]+)"', xdmf.read_text())]
    )


def concentration_3d(model: str, out: Path):
    res = Path("results") / model
    t = xdmf_times(res / f"{model}_sas.xdmf")
    with h5py.File("mesh/standard/standard.h5", "r") as hm:
        label = hm["MeshFunction/0/values"][:, 0].astype(np.int8)
    with h5py.File(res / f"{model}_sas.h5", "r") as h:
        g0 = h["c/c_0"]
        pts = g0["mesh/geometry"][:]
        tets = g0["mesh/topology"][:].astype(np.int64)
        dofs4 = g0["cell_dofs"][:, 0].reshape(-1, 4).astype(np.int64)
        nv = len(pts)
        regions = {
            "csf": np.isin(label, CSF_IDS),
            "par": label == PAR_ID,
        }
        cnt = {
            k: np.bincount(tets[m].ravel(), minlength=nv) for k, m in regions.items()
        }
        arr = {k: np.full((len(STEPS), nv), np.nan, np.float16) for k in regions}
        for j, s in enumerate(STEPS):
            vec = h[f"c/c_{s}/vector"][:, 0]
            for k, m in regions.items():
                tot = np.bincount(
                    tets[m].ravel(), weights=vec[dofs4[m]].ravel(), minlength=nv
                )
                with np.errstate(invalid="ignore", divide="ignore"):
                    arr[k][j] = np.where(
                        cnt[k] > 0, tot / np.maximum(cnt[k], 1), np.nan
                    )
            if j % 10 == 0:
                log(model, f"step {s} ({t[s] / 3600:.2f} h)")
    np.savez_compressed(
        out / f"{model}_3d.npz",
        t=t[STEPS],
        points=pts.astype(np.float32),
        c_csf=arr["csf"],
        c_par=arr["par"],
        has_csf=cnt["csf"] > 0,
        has_par=cnt["par"] > 0,
    )
    log(model, "3d saved", f"{(out / f'{model}_3d.npz').stat().st_size / 1e6:.0f} MB")


def compartments(models, out: Path):
    import yaml

    res = {}
    for model in models:
        with open(Path("results") / model / "mean_concentrations.yml") as f:
            d = yaml.load(f, Loader=yaml.UnsafeLoader)
        series = {}
        for k, v in d.items():
            m = re.match(r"^(cmean|ctot)_(.+)_(\d+)$", str(k))
            if m:
                series.setdefault(f"{m.group(1)}_{m.group(2)}", {})[int(m.group(3))] = (
                    float(v)
                )
        res[model] = {
            name: {"t": sorted(s), "v": [s[k] for k in sorted(s)]}
            for name, s in series.items()
        }
        log(model, "compartments", sorted(res[model]))
    (out / "compartments.json").write_text(json.dumps(res))


def vertex_from_cells(g, nv, ncomp, per_comp):
    """Vertex values of a P1 (per_comp=4) or P2 (per_comp=10) field from a
    DOLFIN checkpoint group: the first 4 local dofs of each component are the
    cell's vertices, in topology order."""
    topo = g["mesh/topology"][:].astype(np.int64)
    dofs = g["cell_dofs"][:, 0].reshape(len(topo), ncomp * per_comp).astype(np.int64)
    vec = g["vector"][:, 0]
    out = np.zeros((nv, ncomp))
    for c in range(ncomp):
        out[topo.ravel(), c] = vec[dofs[:, c * per_comp : c * per_comp + 4]].ravel()
    return out


def csf_flow(out: Path):
    base = Path("results/csf_flow")
    with h5py.File(base / "sas_flow/csf_v.h5", "r") as h:
        g = h["velocity/velocity_0"]
        pts = g["mesh/geometry"][:]
        topo = g["mesh/topology"][:]
        v = vertex_from_cells(g, len(pts), 3, 10)
    R = {}
    for name in ("cardiac_sas_flow", "respiratory_sas_flow"):
        with h5py.File(base / name / "R.h5", "r") as h:
            R[name] = vertex_from_cells(h["R/R_0"], len(pts), 1, 4)[:, 0]
    np.savez_compressed(
        out / "csf_flow.npz",
        points=pts.astype(np.float32),
        tets=topo.astype(np.int32),
        v=v.astype(np.float32),
        R_cardiac=R["cardiac_sas_flow"].astype(np.float32),
        R_respiratory=R["respiratory_sas_flow"].astype(np.float32),
    )
    sp = np.linalg.norm(v, axis=1)
    log(
        "csf flow",
        f"max {sp.max() * 1e3:.3f} mm/s",
        f"median {np.median(sp) * 1e6:.2f} um/s",
    )


def pvs_flow(out: Path):
    base = Path("results/pvs_flow_peristaltic")
    payload = {}
    for name in ("cardiac_pvs_oscillation", "vasomotion-strong"):
        with h5py.File(base / name / "pvs_u.h5", "r") as h:
            g = h["u/u_0"]
            payload["points"] = g["mesh/geometry"][:].astype(np.float32)
            payload["lines"] = g["mesh/topology"][:].astype(np.int32)
            cells = g["cells"][:, 0].astype(np.int64)
            u = np.empty(len(cells))
            u[cells] = g["vector"][:, 0][g["cell_dofs"][:, 0]]
            payload[name.replace("-", "_")] = u.astype(np.float32)
            log(
                name,
                f"mean |u| {np.abs(u).mean() * 1e6:.2f} um/s",
                f"max {np.abs(u).max() * 1e6:.2f}",
            )
    np.savez_compressed(out / "pvs_flow.npz", **payload)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    models = sys.argv[2:]
    pvs_flow(out)
    csf_flow(out)
    for m in models:
        concentration_3d(m, out)
    compartments(models, out)
    log("done")

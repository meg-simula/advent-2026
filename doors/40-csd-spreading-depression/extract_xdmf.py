"""Read a Model A run in progress from its per-field XDMF time series
(results/data/stim_excitatory_fluxes/PDE/_PDE_<n>.xdmf/.h5, one file per
field, one vector per saved second) and write the same fields.npz as
extract.py. The run's PDE/results.h5 (what the authors' Plotter reads) stays
open for writing until the run ends, so a copy taken while it runs cannot be
opened; the XDMF series are flushed every second and can.

Field n is the n-th sub-function of the solution, in the Plotter's order:
0 alpha_N, 1 alpha_G, 2-4 Na_N/G/E, 5-7 K_N/G/E, 8-10 Cl_N/G/E,
11-13 Glu_N/G/E, 14-16 phi_N/G/E (V). Volume fractions are cell values (DG0),
the rest vertex values. x in mm, as extract.py.

Usage: python extract_xdmf.py <PDE dir> <out.npz> [n_seconds]
"""

import re
import sys
from pathlib import Path

import h5py
import numpy as np

KEEP = {
    "alpha_N": 0,
    "alpha_G": 1,
    "Na_N": 2,
    "Na_G": 3,
    "K_N": 5,
    "K_G": 6,
    "Cl_N": 8,
    "Cl_G": 9,
    "Na_E": 4,
    "K_E": 7,
    "Cl_E": 10,
    "Glu_E": 13,
    "phi_N": 14,
    "phi_G": 15,
    "phi_E": 16,
}


def series(pde, n):
    """(times, [vectors]) of field n, only the steps listed in its .xdmf whose
    data is complete in the .h5."""
    xdmf = (pde / f"_PDE_{n}.xdmf").read_text()
    times = [float(t) for t in re.findall(r'<Time Value="([^"]+)"', xdmf)]
    with h5py.File(pde / f"_PDE_{n}.h5", "r") as f:
        geo = f["Mesh/0/mesh/geometry"][:, 0]
        top = f["Mesh/0/mesh/topology"][:]
        vv = f["VisualisationVector"]
        vecs = []
        for k in range(len(times)):
            if str(k) not in vv:
                break
            vecs.append(vv[str(k)][:, 0].astype(np.float32))
    return np.array(times[: len(vecs)]), vecs, geo, top


def main():
    pde = Path(sys.argv[1])
    out = sys.argv[2]
    n_max = int(sys.argv[3]) if len(sys.argv) > 3 else None
    arr, t_all = {}, []
    geo = top = None
    for k, n in KEEP.items():
        t, vecs, geo, top = series(pde, n)
        t_all.append(len(t))
        arr[k] = vecs
    n_t = min(t_all) if n_max is None else min(min(t_all), n_max + 1)
    scale = 1e3 if geo.max() < 0.1 else 1.0  # m -> mm
    xv = geo * scale
    xc = xv[top].mean(axis=1)
    vorder, corder = np.argsort(xv), np.argsort(xc)
    res = {}
    for k, n in KEEP.items():
        a = np.array(arr[k][:n_t])
        res[k] = a[:, corder] if n < 2 else a[:, vorder]
    np.savez_compressed(
        out,
        t=np.arange(n_t, dtype=float),
        x_vertex=xv[vorder],
        x_cell=xc[corder],
        alpha_N_init=0.5,  # problems.py: alpha_N_init, alpha_G_init
        alpha_G_init=0.3,
        **res,
    )
    print(f"[extract_xdmf] {n_t} seconds (0-{n_t - 1} s) -> {out}", flush=True)


if __name__ == "__main__":
    main()

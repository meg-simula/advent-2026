"""EMIx Model B: where the injected potassium goes. Per saved step, the amount
of K+ (and Na+) in the astrocyte and in the extracellular space, each split at
the source boundary x = 330 um (the script's source region x < 330 um): the
volume integral of the piecewise-linear field (tetrahedron volume times the
mean of its four vertex values). Amounts in attomol (1e-18 mol; mM * um^3 =
1e-18 mol).

Usage: python k_budget.py <run dir> <out.npz>   (h5py, numpy)
"""

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_membrane import steps

X_SRC = 330.0  # um


def main(run, out):
    run = Path(run)
    with h5py.File(run / "subdomains.h5", "r") as f:
        tags = f["MeshFunction/0/values"][:].ravel().astype(np.int64)
    with h5py.File(run / "solution.h5", "r") as f:
        tets = f["Mesh/0/mesh/topology"][:].astype(np.int64)
        xyz = 1e6 * f["Mesh/0/mesh/geometry"][:]  # um
    p = xyz[tets]
    vol = (
        np.abs(
            np.einsum(
                "ij,ij->i",
                p[:, 1] - p[:, 0],
                np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]),
            )
        )
        / 6
    )
    left = p[:, :, 0].mean(axis=1) < X_SRC
    masks = {
        "astro_left": (tags != 1) & left,
        "astro_right": (tags != 1) & ~left,
        "ecs_left": (tags == 1) & left,
        "ecs_right": (tags == 1) & ~left,
    }
    for k, m in masks.items():
        print(f"{k}: volume {vol[m].sum():.0f} um^3 ({m.sum()} tets)")
    res = {f"vol_{k}": vol[m].sum() for k, m in masks.items()}
    amounts = {f"{ion}_{k}": [] for ion in ("K", "Na") for k in masks}
    times = []
    with h5py.File(run / "solution.h5", "r") as f:
        for t, attrs in steps(run / "solution.xdmf"):
            times.append(t)
            for ion, j in (("K", 1), ("Na", 0)):
                ci = f[attrs[f"intra_ion-{j}"]][:].ravel()[tets].mean(axis=1)
                ce = f[attrs[f"extra_ion-{j}"]][:].ravel()[tets].mean(axis=1)
                for k, m in masks.items():
                    c = ci if k.startswith("astro") else ce
                    amounts[f"{ion}_{k}"].append((vol[m] * c[m]).sum())
            print(f"\r  t = {1000 * t:.1f} ms", end="", flush=True)
    print()
    res["t"] = np.array(times)
    res.update({k: np.array(v) for k, v in amounts.items()})
    np.savez(out, **res)
    for i in (0, 1, 2, 5, 10, 25, 50, 100):
        if i < len(times):
            print(
                f"t={1000 * times[i]:6.1f} ms  "
                + "  ".join(
                    f"{k} {amounts[k][i] - amounts[k][0]:+9.1f}"
                    for k in amounts
                    if k.startswith("K")
                )
            )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

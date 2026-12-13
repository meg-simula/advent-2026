"""The twin's data in numbers: the brain's total tracer in each snapshot (the
integral of c over the mesh, in units of the surface peak times mm^3) and how
much snapshots 1 and 2 differ (L2, relative to snapshot 1); and the tracer in
the brain over time, in total and per region (1 grey matter, 2 white matter,
3 brain stem), from the snapshots and every hourly state (c_data_<k>.h5,
k hours after snapshot 1).

Usage (in the twin's container): SCRIPT=snap_stats.py run.sh <run dir name>
"""

import argparse
import json
import os
from glob import glob

from dolfin import (
    Function,
    FunctionSpace,
    HDF5File,
    Measure,
    Mesh,
    MeshFunction,
    assemble,
    dx,
    sqrt,
)

T1 = 6.0  # h after injection: snapshot 1 (twin.py)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", default="/meshes/4/parenchyma32_with_DTI.h5")
    p.add_argument("--out", default="/out")
    args = p.parse_args()
    mesh = Mesh()
    f = HDF5File(mesh.mpi_comm(), args.mesh, "r")
    f.read(mesh, "/mesh", False)
    sub = MeshFunction("size_t", mesh, mesh.topology().dim())
    f.read(sub, "/subdomains")
    f.close()
    dxs = Measure("dx", domain=mesh, subdomain_data=sub)
    C = FunctionSpace(mesh, "CG", 1)

    def load(path):
        u = Function(C)
        h = HDF5File(mesh.mpi_comm(), path, "r")
        h.read(u, "/function")
        h.close()
        return u

    c = {}
    for name in ("c0_obs", "c1_obs", "c2_obs"):
        path = os.path.join(args.out, f"{name}.h5")
        if os.path.exists(path):
            c[name] = load(path)
    volume = assemble(1.0 * dx(mesh))
    total = {k: assemble(v * dx) for k, v in c.items()}
    change = sqrt(assemble((c["c1_obs"] - c["c0_obs"]) ** 2 * dx))
    norm0 = sqrt(assemble(c["c0_obs"] ** 2 * dx))
    stats = {
        "volume_mm3": volume,
        "total_6h": total["c0_obs"],
        "total_24h": total["c1_obs"],
        "total_ratio_24h_to_6h": total["c1_obs"] / total["c0_obs"],
        "mean_6h": total["c0_obs"] / volume,
        "mean_24h": total["c1_obs"] / volume,
        "relative_change_L2": change / norm0,
    }
    if "c2_obs" in total:
        stats["total_48h"] = total["c2_obs"]
        stats["total_ratio_48h_to_24h"] = total["c2_obs"] / total["c1_obs"]

    # the tracer in the brain over time (the raw states, not clipped)
    states = {T1: c["c0_obs"]}
    for path in glob(os.path.join(args.out, "c_data_*.h5")):
        k = float(os.path.basename(path)[len("c_data_") : -len(".h5")])
        states[T1 + k] = path
    rows = [{"t": 0.0, "total": 0.0, "grey": 0.0, "white": 0.0, "stem": 0.0}]
    for t in sorted(states):
        u = load(states[t]) if isinstance(states[t], str) else states[t]
        rows.append(
            {
                "t": t,
                "total": assemble(u * dx),
                "grey": assemble(u * dxs(1)),
                "white": assemble(u * dxs(2)),
                "stem": assemble(u * dxs(3)),
            }
        )
    stats["amounts"] = rows
    with open(os.path.join(args.out, "snap_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "amounts"}, indent=2))


if __name__ == "__main__":
    main()

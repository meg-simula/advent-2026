"""Forward runs for the door's cards, with the paper's first model as
optimal_ra.py (--dti) writes it: Crank-Nicolson in seconds, diffusion
D_scale * MD enhanced by alpha in grey matter (1), D_scale * DTI in white
matter (2), D_scale * MD in the brain stem (3), clearance r everywhere, and at
the brain's surface the scans interpolated linearly in time (from zero at
injection), as interpolate_bc_guess() does. One LU factorisation per run
(optimal_ra.py also projects every step for its output files, which costs a
fresh factorisation each time but does not change the solution).

  ra         the alpha/r fit's iterates (fit_ra.py: evaluations.csv,
             iterations.csv): from no tracer at injection to 48 h in the
             script's 1 h steps (fit_ra.py --iter-k 48), the tracer at 6, 24
             and 48 h for each iterate (ra_it<k>_<h>h.h5); with --check, the
             final iterate is compared with the script's own states
             (finalstate.hdf)
  diffusion  diffusion alone (alpha 1, no clearance) from one scan to the next
             (6 -> 24 h and 24 -> 48 h), in 30 min steps, every step saved
             (diff_<from>_<hours after injection>h.h5) for the frames
  flow       the flow fit's iterates (twin.py, the paper's compute_ocd_reduced):
             its forward model, one implicit step from the 6 h scan to 24 h
             with the flow and the 24 h scan at the surface (twin.flow_model),
             the prediction for each saved iterate (flow_ev<evaluation>.h5;
             evaluation 0 = no flow) and how far it is from the 24 h scan

Usage (in the twin's container: run.sh <name> with SCRIPT=forward_d2.py):
    forward_d2.py --out /out ra --data <dir> --ra <dir> [--its 0,1,2] [--check]
    forward_d2.py --out /out diffusion --data <dir>
    forward_d2.py --out /out flow --data <dir> --phis <dir> --evs 0,3,1261
"""

import argparse
import csv
import json
import os
import time

import numpy as np
from dolfin import *

MESH = "/meshes/4/parenchyma32_with_DTI.h5"
D_SCALE = 3.8e-4 / 3e-3  # optimal_ra.py: MD_gadovist / MD_water
SCANS = {6: "c0_obs", 24: "c1_obs", 48: "c2_obs"}  # hours after injection
H = 3600.0


def setup():
    mesh = Mesh()
    hdf = HDF5File(mesh.mpi_comm(), MESH, "r")
    hdf.read(mesh, "/mesh", False)
    sd = MeshFunction("size_t", mesh, mesh.topology().dim())
    hdf.read(sd, "/subdomains")
    MD = Function(FunctionSpace(mesh, "DG", 0))
    hdf.read(MD, "/MD")
    Kt = Function(TensorFunctionSpace(mesh, "DG", 0))
    hdf.read(Kt, "/DTI")
    hdf.close()
    V = FunctionSpace(mesh, "CG", 1)
    return mesh, V, MD, Kt, Measure("dx", domain=mesh, subdomain_data=sd)


def read(V, path):
    f = Function(V)
    h = HDF5File(V.mesh().mpi_comm(), path, "r")
    h.read(f, "/function")
    h.close()
    return f


def save(f, path):
    h = HDF5File(f.function_space().mesh().mpi_comm(), path, "w")
    h.write(f, "/function")
    h.close()


def run(V, MD, Kt, dxs, alpha, r, scans, t0, t1, dt, u0=None, every=None):
    """Crank-Nicolson from t0 to t1 (seconds) with step dt; scans: {seconds:
    Function}, interpolated linearly in time for the surface (as
    interpolate_bc_guess); returns {seconds: state} at the scans' times, and
    calls every(t, u) after each step."""
    u, v = TrialFunction(V), TestFunction(V)

    def form(w):
        return (
            Constant(alpha) * D_SCALE * MD * inner(grad(w), grad(v)) * dxs(1)
            + D_SCALE * inner(dot(Kt, grad(w)), grad(v)) * dxs(2)
            + D_SCALE * MD * inner(grad(w), grad(v)) * dxs(3)
            + Constant(r) * w * v * dxs
        )

    k = Constant(dt)
    u_prev = Function(V)
    if u0 is not None:
        u_prev.assign(u0)
    a = u * v * dxs + 0.5 * k * form(u)
    L = u_prev * v * dxs - 0.5 * k * form(u_prev)
    g = Function(V)
    bc = DirichletBC(V, g, "on_boundary")
    A = assemble(a)
    bc.apply(A)
    solver = LUSolver(A, "mumps")
    times = sorted(scans)
    out = {}
    U = Function(V)
    n = round((t1 - t0) / dt)
    for i in range(1, n + 1):
        t = t0 + i * dt
        j = max(m for m in range(len(times)) if times[m] <= t - 1e-6)
        ta, tb = times[j], times[min(j + 1, len(times) - 1)]
        w = 0.0 if tb == ta else (t - ta) / (tb - ta)
        g.vector()[:] = (1 - w) * scans[ta].vector()[:] + w * scans[tb].vector()[:]
        b = assemble(L)
        bc.apply(b)
        solver.solve(U.vector(), b)
        u_prev.assign(U)
        for ts in scans:
            if ts > 0 and abs(t - ts) < dt / 2:
                out[ts] = U.copy(deepcopy=True)
        if every:
            every(t, U)
    return out


def misfit(c, c0, c1):
    """L2 distance to the later scan, relative to the change between the scans."""
    return float(np.sqrt(assemble((c - c1) ** 2 * dx) / assemble((c1 - c0) ** 2 * dx)))


def mean(c):
    return float(
        assemble(c * dx) / assemble(Constant(1.0) * dx(c.function_space().mesh()))
    )


def flow(args, tau=18.0):
    """The flow model's prediction of the 24 h scan for each chosen iterate:
    the mismatch (L2 distance to the scan relative to the scan's L2 norm, as
    the alpha/r objective) and the misfit (relative to the change since 6 h,
    as twin.py --evaluate-only)."""
    import twin  # the flow model as the fit uses it (needs the paper's code)

    twin.pause_annotation()
    mesh, _sd, D = twin.read_mesh_and_D(MESH)
    C = FunctionSpace(mesh, "CG", 1)
    W = VectorFunctionSpace(mesh, "CG", 1)
    c0 = twin.read(Function(C), os.path.join(args.data, "c0_obs.h5"))
    c1 = twin.read(Function(C), os.path.join(args.data, "c1_obs.h5"))
    norm2 = assemble(c1**2 * dx)
    metrics = {}
    for ev in [int(k) for k in args.evs.split(",")]:
        t = time.time()
        phi = Function(W)
        if ev:
            twin.read(phi, os.path.join(args.phis, f"opt_phi_{ev}.h5"))
        c = twin.flow_model(c0, c1, phi, D, tau)
        save(c, os.path.join(args.out, f"flow_ev{ev}.h5"))
        d2 = assemble((c - c1) ** 2 * dx)
        metrics[f"ev{ev}"] = m = {
            "mismatch": float(np.sqrt(d2 / norm2)),
            "misfit": twin.misfit(c, c0, c1),
            "seconds": round(time.time() - t, 1),
        }
        print(ev, json.dumps(m), flush=True)
    name = f"forward_flow_{args.evs.split(',')[0]}.json"
    with open(os.path.join(args.out, name), "w") as f:
        json.dump(metrics, f, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    p.add_argument("mode", choices=("ra", "diffusion", "flow"))
    p.add_argument("--data", required=True, help="the twin's scans (c0/c1/c2_obs.h5)")
    p.add_argument("--ra", help="the alpha/r fit (evaluations.csv, iterations.csv)")
    p.add_argument("--its", help="iterations to run (default: all; 0 = the start)")
    p.add_argument("--check", action="store_true")
    p.add_argument("--phis", help="the flow fit's iterates (opt_phi_<evaluation>.h5)")
    p.add_argument("--evs", help="the flow fit's evaluations to run (0 = no flow)")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.mode == "flow":
        flow(args)
        return
    mesh, V, MD, Kt, dxs = setup()
    scans = {
        h * H: read(V, os.path.join(args.data, n + ".h5")) for h, n in SCANS.items()
    }
    metrics = {}
    if args.mode == "ra":
        with open(os.path.join(args.ra, "evaluations.csv")) as f:
            e0 = next(csv.DictReader(f))
        its = {0: (float(e0["alpha"]), float(e0["r_per_s"]))}
        with open(os.path.join(args.ra, "iterations.csv")) as f:
            for row in csv.DictReader(f):
                its[int(row["iteration"])] = (
                    float(row["alpha"]),
                    float(row["r_per_s"]),
                )
        chosen = sorted(its) if not args.its else [int(k) for k in args.its.split(",")]
        bc_scans = {0.0: Function(V), **scans}  # zero at injection
        for k in chosen:
            t = time.time()
            alpha, r = its[k]
            states = run(V, MD, Kt, dxs, alpha, r, bc_scans, 0.0, 48 * H, H)
            m = {"alpha": alpha, "r_per_h": r * H}
            for ts, st in sorted(states.items()):
                h = round(ts / H)
                save(st, os.path.join(args.out, f"ra_it{k}_{h}h.h5"))
                m[f"mean_{h}h"] = mean(st)
            m["J"] = sum(
                assemble((st - scans[ts]) ** 2 * dx) for ts, st in states.items()
            ) / sum(assemble(scans[ts] ** 2 * dx) for ts in states)
            m["seconds"] = round(time.time() - t, 1)
            metrics[f"it{k}"] = m
            print(k, json.dumps(m), flush=True)
        if args.check:
            k = max(its)
            ref = HDF5File(
                mesh.mpi_comm(), os.path.join(args.ra, "finalstate.hdf"), "r"
            )
            for j, h in enumerate(sorted(SCANS)):
                s = Function(V)
                ref.read(s, f"state{j}")
                mine = read(V, os.path.join(args.out, f"ra_it{k}_{h}h.h5"))
                rel = sqrt(assemble((mine - s) ** 2 * dx) / assemble(s**2 * dx))
                metrics[f"check_{h}h_rel_l2"] = float(rel)
                print(f"check {h} h: relative L2 difference {rel:.2e}", flush=True)
            ref.close()
    else:
        for ta, tb in ((6, 24), (24, 48)):
            t = time.time()
            pair = {ta * H: scans[ta * H], tb * H: scans[tb * H]}

            def every(ts, U, ta=ta):
                save(U, os.path.join(args.out, f"diff_{ta}_{ts / H:g}h.h5"))

            st = run(
                V,
                MD,
                Kt,
                dxs,
                1.0,
                0.0,
                pair,
                ta * H,
                tb * H,
                H / 2,
                u0=scans[ta * H],
                every=every,
            )[tb * H]
            metrics[f"{ta}-{tb}"] = {
                "misfit": misfit(st, scans[ta * H], scans[tb * H]),
                "mean_model": mean(st),
                "mean_data": mean(scans[tb * H]),
                "mean_start": mean(scans[ta * H]),
                "seconds": round(time.time() - t, 1),
            }
            print(ta, tb, json.dumps(metrics[f"{ta}-{tb}"]), flush=True)
    with open(os.path.join(args.out, f"forward_{args.mode}.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

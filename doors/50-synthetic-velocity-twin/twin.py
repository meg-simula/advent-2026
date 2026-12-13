"""Vinje et al., Fluids Barriers CNS 2023: a synthetic twin of the paper's
two explanations for brain-wide tracer transport.

The paper explains its MRI tracer data either by an effective diffusion 3.5x
that of extracellular diffusion together with local clearance, or by
extracellular diffusion together with a flow. This twin makes two tracer
snapshots with the first explanation and asks the paper's velocity
identification (braintransport/optimal_velocity/compute_ocd_reduced.py:
compute_ocd_reduced, unchanged) for the second: the flow that, with
extracellular diffusion, carries snapshot 1 into snapshot 2.

No patient images are used: only the paper's public example mesh with DTI
(Zenodo 8036492, CC-BY). Mesh, subdomains and the diffusion tensor are read and
assembled as in map_patient() of compute_ocd_reduced.py (use_dti=True).

The data: one run of the first explanation from no tracer in the brain, the
tracer at the brain's surface rising over ~4.5 h and falling over ~36 h,
g(t) ~ exp(-t/36) - exp(-t/4.5), scaled to a peak of 1 at 10.7 h after
injection (0.90 at 6 h, 0.78 at 24 h, 0.41 at 48 h). Calibrated (calibrate.py,
eX3 data runs) so that the brain's total tracer matches the paper's measured
amounts relative to 24 h (all subjects: 0.93 at ~6 h, 0.54 at ~48 h; the twin:
0.92 and 0.53); the CSF around the brain peaks at about 4-8 h at the convexity
(Ringstad et al., Brain 2017, reference subjects) and near 10 h in Watts et
al. as the paper discusses. Snapshot 1 at 6 h and snapshot 2
at 24 h, the paper's ~6-24 h interval (tau = 18 h), and a third at 48 h for
the estimation of the enhancement and clearance (fit_ra.py). As in the paper's
model (optimal_ra.py, --dti), the enhancement acts in grey matter only and the
clearance everywhere.

With --known-flow in|out the data are made with the second explanation instead,
exactly as the flow model has it (extracellular diffusion, no clearance) plus a
known smooth flow normal to the brain's surfaces (known_flow), so that the
recovered flow can be compared with the true one (compare).

Units: mm and hours throughout. tau is in hours (as read_image_pair() gives it)
and the flow in mm/h, so the diffusion coefficients, which the mesh file holds
in mm^2/s, are converted to mm^2/h.
"""

import argparse
import csv
import json
import os
import time

import compute_ocd_reduced as ocd
import numpy as np
from compute_ocd_reduced import compute_ocd_reduced
from compute_ocdr import diffusion, non_negativize
from dolfin import *
from dolfin_adjoint import *  # overloaded types, as in compute_ocd_reduced.py

UM_PER_MIN = 0.06  # 1 um/min in mm/h
S_PER_H = 3600.0


def read_mesh_and_D(meshfile):
    """As map_patient() in compute_ocd_reduced.py with use_dti=True, with the
    diffusion in mm^2/h: the mesh's MD and DTI (water, mm^2/s) scaled to
    gadobutrol by D_gad / D_H2O and converted from per second to per hour."""
    mesh = Mesh()
    hdf = HDF5File(mesh.mpi_comm(), meshfile, "r")
    hdf.read(mesh, "/mesh", False)
    subdomains = MeshFunction("size_t", mesh, mesh.topology().dim())
    hdf.read(subdomains, "/subdomains")
    Q = FunctionSpace(mesh, "DG", 0)
    MD = Function(Q)
    hdf.read(MD, "/MD")
    W = TensorFunctionSpace(mesh, "DG", 0)
    K = Function(W)
    hdf.read(K, "/DTI")
    hdf.close()
    D_H20 = 0.001049  # mm^2/s
    D_gad = 0.000130  # mm^2/s
    Dstar = D_gad / D_H20
    D1 = S_PER_H * (Dstar * MD)  # gray matter (1), mm^2/h
    D3 = D1  # brain stem (3)
    D2 = S_PER_H * (Dstar * K)  # white matter (2), mm^2/h
    return mesh, subdomains, ((D1, D2, D3), subdomains)


# The first explanation as the paper fitted it (optimal_ra.py) scales water's
# diffusivity to gadobutrol by 3.8e-4 / 3e-3; map_patient(), for the flow, by
# 0.000130 / 0.001049 (read_mesh_and_D)
RA_OVER_OCD = (3.8e-4 / 3e-3) / (0.000130 / 0.001049)


def enhanced_in_grey(D, factor):
    """The paper's first explanation (optimal_ra.py with --dti): gadobutrol's
    diffusivity as that code scales it, enhanced by factor in grey matter (1)
    only; white matter (2, DTI) and the brain stem (3, MD) keep the
    extracellular values (Methods: "we fix alpha = 1 in the white matter")."""
    ((D1, D2, D3), subdomains) = D
    k = RA_OVER_OCD
    return ((factor * k * D1, k * D2, k * D3), subdomains)


def surface(t, rise, fall):
    """The tracer at the brain's surface, t hours after injection: rising over
    about `rise` hours and falling over about `fall` hours,
    exp(-t/fall) - exp(-t/rise), scaled to a peak of 1."""
    peak = np.log(fall / rise) * rise * fall / (fall - rise)
    top = np.exp(-peak / fall) - np.exp(-peak / rise)
    return (np.exp(-t / fall) - np.exp(-t / rise)) / top


def known_flow(mesh, direction, speed, depth, mean=None):
    """A smooth flow normal to every surface of the brain (outer and
    ventricular), inward or outward, fastest at the surface and fading with
    depth: phi = -/+ speed * depth * grad w, with -depth^2 lap w + w = 0 and
    w = 1 on the boundary (w ~ exp(-distance/depth)), so |phi| is about speed
    (um/min) at a flat surface and lower in thin gyri; with mean, the same
    field scaled to that volume-mean speed (um/min) instead. In mm/h, CG1."""
    C = FunctionSpace(mesh, "CG", 1)
    u, v = TrialFunction(C), TestFunction(C)
    w = Function(C)
    solve(
        (depth**2 * inner(grad(u), grad(v)) + u * v) * dx == Constant(0.0) * v * dx,
        w,
        DirichletBC(C, Constant(1.0), "on_boundary"),
        solver_parameters={"linear_solver": "mumps"},
    )
    sign = -1.0 if direction == "in" else 1.0  # grad w points out of the brain
    V = VectorFunctionSpace(mesh, "CG", 1)
    phi = project(
        sign * speed * UM_PER_MIN * depth * grad(w),
        V,
        solver_type="cg",
        preconditioner_type="jacobi",
    )
    if mean is not None:
        now = flow_metrics(phi)["mean_speed_um_min"]
        phi.vector()[:] *= mean / now
        info(f"known flow scaled by {mean / now:.4f} to a mean of {mean} um/min")
    return phi


def advance(
    c0, D, r, t_start, t_end, nsteps, g, out=None, since=None, prefix="c_data", phi=None
):
    """The first explanation: diffusion D and local clearance r c (r per hour),
    nsteps implicit Euler steps from t_start to t_end (hours), the surface
    concentration g(t) at each new time; with phi, the second explanation's
    transport by a flow too, div(c phi), as the flow model writes it. With
    out, every step's tracer is saved (<prefix>_<hours since `since`, default
    t_start>.h5, for the frames)."""
    C = c0.function_space()
    c, d = TrialFunction(C), TestFunction(C)
    c_ = Function(C)
    c_.assign(c0)
    dt = (t_end - t_start) / nsteps
    k = Constant(dt)
    F = (1.0 / k * (c - c_) * d + Constant(r) * c * d) * dx() + diffusion(D, c, d)
    if phi is not None:
        F += div(c * phi) * d * dx()
    a, L = system(F)
    g_now = Constant(g(t_start))
    bc = DirichletBC(C, g_now, "on_boundary")
    c1 = Function(C)
    for n in range(nsteps):
        g_now.assign(g(t_start + (n + 1) * dt))
        solve(a == L, c1, bc, solver_parameters={"linear_solver": "mumps"})
        c_.assign(c1)
        if out:
            hours = t_start + (n + 1) * dt - (t_start if since is None else since)
            save(c1, f"{prefix}_{hours:g}", out, xdmf=False)
    return c1


def last_row(path):
    """The last row of a CSV file, as text fields."""
    with open(path) as f:
        rows = [r for r in csv.reader(f) if r]
    return rows[-1]


def record_iterations(out, maxiter):
    """The paper's optimiser, compute_ocd_reduced unchanged, with two additions
    made from outside it: an iteration limit of maxiter (the paper's code says
    80) and a log of every accepted iterate, iterations.csv: the iteration, the
    evaluation that produced it (its flow is opts/opt_phi_<evaluation>.h5, which
    the paper's code writes at every evaluation, with the objective in
    opts/optimization_values.csv), the objective and the time. A run stopped at
    any point thus keeps its last accepted flow and the whole history."""
    published = ocd.minimize
    log = os.path.join(out, "iterations.csv")
    t0 = time.time()
    with open(log, "w") as f:
        csv.writer(f).writerow(
            ("iteration", "evaluation", "j", "max_phi_mm_per_h", "seconds")
        )
    done = {"n": 0}

    def callback(_xk):
        done["n"] += 1
        evaluation = int(last_row(os.path.join(out, "counter.csv"))[0])
        j, max_phi = last_row(os.path.join(out, "opts", "optimization_values.csv"))
        with open(log, "a") as f:
            csv.writer(f).writerow(
                (done["n"], evaluation, j, max_phi, round(time.time() - t0, 1))
            )

    def minimize(*a, **kw):
        kw["options"] = dict(kw.get("options", {}), maxiter=maxiter)
        kw["callback"] = callback
        return published(*a, **kw)

    ocd.minimize = minimize


def mri_like(c, noise, blur, rng):
    """Add Gaussian noise (fraction of max) and blur with a Helmholtz filter of
    width blur (mm); with neither, an L2 projection. Then non-negative, as
    read_image_pair() makes the images."""
    C = c.function_space()
    noisy = Function(C)
    vals = c.vector().get_local()
    noisy.vector().set_local(vals + noise * vals.max() * rng.standard_normal(vals.size))
    noisy.vector().apply("insert")
    u, v = TrialFunction(C), TestFunction(C)
    blurred = Function(C)
    solve(
        (blur**2 * inner(grad(u), grad(v)) + u * v) * dx == noisy * v * dx,
        blurred,
        solver_parameters={"linear_solver": "mumps"},
    )
    return non_negativize(blurred)


def flow_metrics(phi):
    """Mean speed (volume mean) and the spread of the vertex speeds, um/min."""
    mesh = phi.function_space().mesh()
    vol = assemble(1.0 * dx(domain=mesh))
    speeds = (
        np.linalg.norm(phi.compute_vertex_values().reshape(3, -1), axis=0) / UM_PER_MIN
    )
    return {
        "mean_speed_um_min": assemble(sqrt(inner(phi, phi)) * dx(domain=mesh))
        / vol
        / UM_PER_MIN,
        "speed_p50_um_min": float(np.percentile(speeds, 50)),
        "speed_p90_um_min": float(np.percentile(speeds, 90)),
        "speed_max_um_min": float(speeds.max()),
    }


def flow_model(c0, c1, phi, D, tau):
    """The solver's forward model: one implicit step over tau with the flow phi
    and diffusion D, the boundary taken from snapshot 2 (as compute_ocd_reduced)."""
    C = c0.function_space()
    c, d = TrialFunction(C), TestFunction(C)
    F = (1.0 / tau * (c - c0) * d + div(c * phi) * d) * dx() + diffusion(D, c, d)
    a, L = system(F)
    c = Function(C)
    solve(
        a == L,
        c,
        DirichletBC(C, c1, "on_boundary"),
        solver_parameters={"linear_solver": "mumps"},
    )
    return c


def compare(phi_true, phi_rec, c1):
    """The recovered flow against the known one. A flow is only visible where
    the tracer has a gradient, so the comparison is weighted by |grad c1|:
    relative L2 error, cosine, and the share (weighted) where the two point
    the same way (positive inner product)."""
    mesh = phi_true.function_space().mesh()
    vol = assemble(1.0 * dx(domain=mesh))
    w = sqrt(inner(grad(c1), grad(c1)))
    d = phi_rec - phi_true
    ref, wref = (
        assemble(inner(phi_true, phi_true) * dx(domain=mesh)),
        assemble(w * inner(phi_true, phi_true) * dx(domain=mesh)),
    )
    wrec = assemble(w * inner(phi_rec, phi_rec) * dx(domain=mesh))
    Q = FunctionSpace(mesh, "DG", 0)
    agree = project(conditional(gt(inner(phi_rec, phi_true), 0.0), 1.0, 0.0), Q)
    return {
        "mean_speed_true_um_min": assemble(sqrt(inner(phi_true, phi_true)) * dx)
        / vol
        / UM_PER_MIN,
        "rel_L2_error": float(np.sqrt(assemble(inner(d, d) * dx) / ref)),
        "rel_L2_error_weighted": float(np.sqrt(assemble(w * inner(d, d) * dx) / wref)),
        "cosine_weighted": float(
            assemble(w * inner(phi_rec, phi_true) * dx) / np.sqrt(wref * wrec)
        ),
        "same_direction_share_weighted": float(
            assemble(w * agree * dx) / assemble(w * dx(domain=mesh))
        ),
    }


def misfit(c, c0, c1):
    """L2 distance to snapshot 2, relative to the change between the snapshots."""
    return float(np.sqrt(assemble((c - c1) ** 2 * dx) / assemble((c1 - c0) ** 2 * dx)))


def save(fn, name, out, xdmf=True):
    """HDF5 for reading back, XDMF for viewing."""
    fn.rename(name, name)
    comm = fn.function_space().mesh().mpi_comm()
    if xdmf:
        with XDMFFile(comm, os.path.join(out, name + ".xdmf")) as xf:
            xf.write(fn)
    h5 = HDF5File(comm, os.path.join(out, name + ".h5"), "w")
    h5.write(fn, "/function")
    h5.close()


def read(fn, path):
    h5 = HDF5File(fn.function_space().mesh().mpi_comm(), path, "r")
    h5.read(fn, "/function")
    h5.close()
    return fn


def pair_names(args):
    """The snapshot pair the flow is identified from, and the hours between."""
    if args.pair == "24-48":
        return "c1_obs", "c2_obs", args.t_last - args.t1 - args.tau
    return "c0_obs", "c1_obs", args.tau


def evaluate(args):
    """The flow at the latest saved optimisation iterate (or at --iterate):
    its speeds, the solver's objective, and how well the flow model (and
    extracellular diffusion alone, without a flow) reproduces snapshot 2."""
    pause_annotation()
    mesh, _subdomains, D = read_mesh_and_D(args.mesh)
    V = VectorFunctionSpace(mesh, "CG", 1)
    C = FunctionSpace(mesh, "CG", 1)
    first, second, tau = pair_names(args)
    c0 = read(Function(C), os.path.join(args.out, first + ".h5"))
    c1 = read(Function(C), os.path.join(args.out, second + ".h5"))
    k = args.iterate
    if k is None:  # the last accepted iterate (else the last evaluation)
        log = os.path.join(args.out, "iterations.csv")
        rows = []
        if os.path.isfile(log):
            with open(log) as f:
                rows = [r for r in csv.reader(f) if r][1:]
        if rows:
            k = int(rows[-1][1])
        else:
            k = int(last_row(os.path.join(args.out, "counter.csv"))[0])
    phi = read(Function(V), os.path.join(args.out, "opts", f"opt_phi_{k}.h5"))
    metrics = {"iterate": k, **flow_metrics(phi)}
    true = os.path.join(args.out, "phi_true.h5")
    if os.path.isfile(true):  # data made with a known flow
        metrics.update(compare(read(Function(V), true), phi, c1))
    c = flow_model(c0, c1, phi, D, tau)
    save(c, f"c_model_iterate{k}", args.out, xdmf=False)  # for the frames
    reg = 0.5 * args.alpha * (inner(phi, phi) + inner(grad(phi), grad(phi))) * dx
    metrics["J"] = assemble(0.5 * (c - c1) ** 2 * dx + reg)
    metrics["misfit_flow_model"] = misfit(c, c0, c1)
    metrics["misfit_diffusion_only"] = misfit(
        flow_model(c0, c1, Function(V), D, tau), c0, c1
    )
    with open(os.path.join(args.out, f"twin_metrics_iterate{k}.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    info(json.dumps(metrics, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mesh", default="/meshes/4/parenchyma32_with_DTI.h5")
    p.add_argument("--out", default="/out")
    p.add_argument(
        "--t1",
        type=float,
        default=6.0,
        help="snapshot 1, hours after injection",
    )
    p.add_argument("--tau", type=float, default=18.0, help="time between snapshots (h)")
    p.add_argument(
        "--rise", type=float, default=4.5, help="the surface tracer's rise (h)"
    )
    p.add_argument(
        "--fall", type=float, default=36.0, help="the surface tracer's fall (h)"
    )
    p.add_argument(
        "--steps1", type=int, default=12, help="implicit steps up to snapshot 1"
    )
    p.add_argument(
        "--t-last", type=float, default=48.0, help="snapshot 3, hours after injection"
    )
    p.add_argument(
        "--steps3", type=int, help="implicit steps to snapshot 3 (default: 1 h each)"
    )
    p.add_argument("--noise", type=float, default=0.0, help="MRI-like noise (off)")
    p.add_argument("--blur", type=float, default=0.0, help="MRI-like blur, mm (off)")
    p.add_argument(
        "--alpha", type=float, default=1.0e-4, help="regularisation (paper: 1e-3..1e-5)"
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument(
        "--maxiter",
        type=int,
        default=80,
        help="optimiser iterations (the paper's code: 80; more to converge)",
    )
    p.add_argument(
        "--data-alpha",
        type=float,
        default=3.5,
        help="diffusion enhancement for the synthetic data (paper: 3.5 +- 1.5)",
    )
    p.add_argument(
        "--data-r",
        type=float,
        default=0.186,
        help="local clearance for the synthetic data, per hour (paper: 31e-4/min)",
    )
    p.add_argument(
        "--substeps", type=int, default=18, help="implicit steps, snapshot 2"
    )
    p.add_argument(
        "--known-flow",
        choices=("none", "in", "out"),
        default="none",
        help="make the data with the second explanation instead: extracellular "
        "diffusion as the flow model has it, no clearance, and a known flow "
        "(known_flow), inward or outward",
    )
    p.add_argument(
        "--flow-speed",
        type=float,
        default=2.0,
        help="known flow at the surface, um/min",
    )
    p.add_argument(
        "--flow-depth", type=float, default=5.0, help="known flow's fading depth, mm"
    )
    p.add_argument(
        "--flow-mean",
        type=float,
        help="scale the known flow to this volume-mean speed, um/min (instead of "
        "--flow-speed at a flat surface)",
    )
    p.add_argument(
        "--data-only",
        action="store_true",
        help="write the snapshots (and every step's tracer) and stop",
    )
    p.add_argument(
        "--early",
        action="store_true",
        help="with --data-only, also write every step from injection to snapshot 1 "
        "(c_early_<hours after injection>.h5)",
    )
    p.add_argument(
        "--evaluate-only",
        action="store_true",
        help="evaluate a saved optimisation iterate (opts/opt_phi_<k>.h5)",
    )
    p.add_argument(
        "--iterate",
        type=int,
        help="the evaluation to evaluate (default: the last accepted iterate)",
    )
    p.add_argument(
        "--pair",
        choices=("6-24", "24-48"),
        default="6-24",
        help="the snapshots the flow is identified from: 1 and 2 (the paper's "
        "~6-24 h, tau = --tau) or 2 and 3 (~24-48 h, tau = --t-last - t1 - tau)",
    )
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    if args.evaluate_only:
        evaluate(args)
        return

    # Synthetic data (the first explanation, or with --known-flow the second),
    # not on the adjoint tape
    pause_annotation()
    mesh, _subdomains, D = read_mesh_and_D(args.mesh)
    info(f"Mesh: {mesh.num_vertices()} vertices, {mesh.num_cells()} cells")
    C = FunctionSpace(mesh, "CG", 1)
    D_data = enhanced_in_grey(D, args.data_alpha)
    phi_true = None
    if args.known_flow != "none":
        phi_true = known_flow(
            mesh, args.known_flow, args.flow_speed, args.flow_depth, args.flow_mean
        )
        save(phi_true, "phi_true", args.out)
        D_data, args.data_r, args.data_alpha = D, 0.0, None  # exactly the flow model's

    def g(t):
        return surface(t, args.rise, args.fall)

    # one run from no tracer: snapshot 1 at t1, snapshot 2 tau hours later
    c0 = advance(
        Function(C),
        D_data,
        args.data_r,
        0.0,
        args.t1,
        args.steps1,
        g,
        out=args.out if args.data_only and args.early else None,
        prefix="c_early",  # hours after injection
        phi=phi_true,
    )
    c1 = advance(
        c0,
        D_data,
        args.data_r,
        args.t1,
        args.t1 + args.tau,
        args.substeps,
        g,
        out=args.out if args.data_only else None,
        phi=phi_true,
    )
    # and a third snapshot at t_last (the paper's ~48 h scan), for the
    # estimation of the enhancement and the clearance (fit_ra.py)
    t2 = args.t1 + args.tau
    c2 = advance(
        c1,
        D_data,
        args.data_r,
        t2,
        args.t_last,
        args.steps3 or round(args.t_last - t2),
        g,
        out=args.out if args.data_only else None,
        since=args.t1,
        phi=phi_true,
    )
    rng = np.random.default_rng(args.seed)
    c0_obs = mri_like(c0, args.noise, args.blur, rng)
    c1_obs = mri_like(c1, args.noise, args.blur, rng)
    c2_obs = mri_like(c2, args.noise, args.blur, rng)
    t_data = time.time() - t0
    save(c0_obs, "c0_obs", args.out)
    save(c1_obs, "c1_obs", args.out)
    save(c2_obs, "c2_obs", args.out)
    if args.data_only:
        info(f"data written in {t_data:.0f} s")
        return

    # The second explanation: the paper's velocity identification, unchanged
    # (writes opts/ per optimisation iteration), with extracellular diffusion
    with open(os.path.join(args.out, "counter.csv"), "w") as f:
        csv.writer(f).writerow((0,))
    record_iterations(args.out, args.maxiter)
    set_working_tape(Tape())
    continue_annotation()
    obs = {"c0_obs": c0_obs, "c1_obs": c1_obs, "c2_obs": c2_obs}
    first, second, tau = pair_names(args)
    c_rec, phi_rec = compute_ocd_reduced(
        obs[first], obs[second], tau, D, args.alpha, args.out
    )
    pause_annotation()
    t_total = time.time() - t0

    metrics = flow_metrics(phi_rec)
    metrics["misfit_flow_model"] = misfit(c_rec, obs[first], obs[second])
    if phi_true is not None:
        metrics.update(compare(phi_true, phi_rec, c1_obs))
    metrics.update(vars(args))
    metrics.update(seconds_data=t_data, seconds_total=t_total)
    with open(os.path.join(args.out, "twin_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    info(json.dumps(metrics, indent=2))

    save(phi_rec, "phi_recovered", args.out)
    save(c_rec, "c_recovered", args.out)


if __name__ == "__main__":
    main()

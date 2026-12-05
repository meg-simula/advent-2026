"""Williamson test case 5 (flow over a mountain) for the nonlinear shallow water
equations on the sphere, ported from FEniCS 1.2 to legacy FEniCS 2019.

Origin: examples/williamson5/w5.py in the supplement of Rognes et al., Geosci.
Model Dev. 6, 2099-2119 (2013), doi:10.5194/gmd-6-2099-2013 ("Copyright (C)
2013 Andrew McRae, with code borrowed from Rognes/Cotter").

The discretisation and time stepping are unchanged. Port changes (API only):
- Python 3; Expressions get an explicit degree.
- The C++ outward-normal Expression (boost::shared_ptr, FEniCS 1.2) is replaced
  by UFL's CellNormal, oriented by the same mesh.init_cell_orientations call.
- MixedFunctionSpace -> MixedElement; enriched BDFM space via element sum.
- LUSolver reuse parameters (removed in later DOLFIN) dropped; each solver is
  built once and reused.
- One case per run (family, order, mesh) instead of looping over all 16, and
  optional time-series output (XDMF) for visualisation.

Usage (inside a legacy FEniCS container):
    python3 w5.py --family BDM --order 1 --mesh 4 --days 15 --output-hours 1
"""

import argparse
import time

from dolfin import (
    Constant,
    Expression,
    FiniteElement,
    Function,
    FunctionSpace,
    LogLevel,
    LUSolver,
    Mesh,
    MixedElement,
    TestFunction,
    TestFunctions,
    TrialFunction,
    TrialFunctions,
    XDMFFile,
    assemble,
    cross,
    div,
    dot,
    dx,
    grad,
    interpolate,
    parameters,
    project,
    set_log_level,
    solve,
)
from ufl import CellNormal

parameters["form_compiler"]["cpp_optimize"] = True
parameters["form_compiler"]["optimize"] = True
set_log_level(LogLevel.WARNING)

RADIUS = "6.37122e6"
MOUNTAIN = (
    "2000 * (1 - sqrt(min(pow(pi/9.0,2),"
    f"pow(atan2(x[1]/{RADIUS},x[0]/{RADIUS})+1.0*pi/2.0,2)"
    f"+pow(asin(x[2]/{RADIUS})-pi/6.0,2)))/(pi/9.0))"
)


def create_function_spaces(mesh, family, order):
    cell = mesh.ufl_cell()
    if family == "BDM":
        E = FunctionSpace(mesh, "CG", order + 1)
    elif family == "RT":
        E = FunctionSpace(mesh, "CG", order)
    elif family == "BDFM":
        E = FunctionSpace(
            mesh,
            FiniteElement("CG", cell, order) + FiniteElement("B", cell, order + 1),
        )
    else:
        raise ValueError(f"unknown family {family}")
    V = FunctionSpace(mesh, family, order)
    Q = FunctionSpace(mesh, "DG", order - 1)
    VQ = FunctionSpace(mesh, MixedElement([V.ufl_element(), Q.ufl_element()]))
    return E, V, Q, VQ


def initial_conditions(V, Q):
    uexpr = Expression((f"-20.0*x[1]/{RADIUS}", f"20.0*x[0]/{RADIUS}", "0.0"), degree=2)
    Dexpr = Expression(
        f"5960 - ((6.37122e6 * 7.292e-5 * 20.0 + pow(20.0,2)/2.0)"
        f"*(x[2]*x[2]/({RADIUS}*{RADIUS})))/9.80616 - ({MOUNTAIN})",
        degree=3,
    )
    bexpr = Expression(MOUNTAIN, degree=3)
    return project(uexpr, V), project(Dexpr, Q), project(bexpr, Q)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", default="BDM", choices=["RT", "BDM", "BDFM"])
    parser.add_argument("--order", type=int, default=1)
    parser.add_argument("--mesh", type=int, default=4, choices=[3, 4, 5, 6])
    parser.add_argument("--days", type=float, default=15.0)  # paper: T = 1296000 s
    parser.add_argument("--dt", type=float, default=180.0)
    parser.add_argument("--maxiter", type=int, default=3)
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--output-hours", type=float, default=0.0)
    parser.add_argument("--meshdir", default="meshes")
    parser.add_argument("--outdir", default="results")
    args = parser.parse_args()

    f = Expression(f"2*7.292e-5*x[2]/{RADIUS}", degree=2)  # Coriolis (1/s)
    g = Constant(9.80616)
    T = args.days * 86400.0
    dt = Constant(args.dt)
    theta = Constant(args.theta)

    mesh = Mesh(f"{args.meshdir}/sphere_ico{args.mesh}_earth.xml.gz")
    global_normal = Expression(("x[0]", "x[1]", "x[2]"), degree=1)
    mesh.init_cell_orientations(global_normal)
    E, V, Q, VQ = create_function_spaces(mesh, args.family, args.order)

    n = CellNormal(mesh)

    def myperp(u):
        return cross(n, u)

    def gradperp(psi):
        return cross(n, grad(psi))

    u, D, b = initial_conditions(V, Q)

    temp = interpolate(Constant(1.0), Q)
    H = assemble(D * dx) / assemble(temp * dx)

    du = Function(V)
    dD = Function(Q)
    u_i = u + (1 - theta) * du
    D_i = D + (1 - theta) * dD
    Db_i = D + b + (1 - theta) * dD

    # 'Best guess' mass flux F (matrix assembled once, LU reused)
    F_ = TrialFunction(V)
    w_ = TestFunction(V)
    A_8 = assemble(dot(w_, F_) * dx)
    L_8 = dot(w_, D_i * u_i) * dx
    F = Function(V)
    solver_8 = LUSolver(A_8)
    b_8 = assemble(L_8)

    # Potential vorticity q
    q_ = TrialFunction(E)
    gamma = TestFunction(E)
    a_9 = gamma * q_ * D_i * dx
    L_9 = gamma * f * dx - dot(gradperp(gamma), u_i) * dx
    q = Function(E, name="potential_vorticity")

    # Newton update for (u, D) with the linear shallow water Jacobian
    (deltadu, deltadD) = TrialFunctions(VQ)
    (w, phi) = TestFunctions(VQ)
    a1 = (
        dot(w, deltadu)
        + (1 - theta) * dt * f * dot(w, myperp(deltadu))
        - (1 - theta) * dt * g * div(w) * deltadD
    ) * dx
    a2 = (deltadD * phi + (1 - theta) * dt * H * phi * div(deltadu)) * dx
    L1 = (
        -dot(w, du)
        - dt * (q - (dt / 2) * dot(u, grad(q))) * dot(w, myperp(F))
        + dt * div(w) * (g * Db_i + 0.5 * dot(u_i, u_i))
    ) * dx
    L2 = (-phi * dD - dt * phi * div(F)) * dx
    A = assemble(a1 + a2)
    deltaduD = Function(VQ)
    solver = LUSolver(A)
    b1 = assemble(L1 + L2)

    tag = f"{args.family}{args.order}_ico{args.mesh}"
    out = None
    if args.output_hours > 0:
        out = XDMFFile(f"{args.outdir}/w5_{tag}.xdmf")
        out.parameters["functions_share_mesh"] = True
        out.parameters["rewrite_function_mesh"] = False
        surface = Function(Q, name="surface_height")
        every = max(1, round(args.output_hours * 3600.0 / args.dt))

        def write(t):
            surface.assign(D)
            surface.vector().axpy(1.0, b.vector())
            solve(a_9 == L_9, q)
            out.write(surface, t)
            out.write(q, t)

        write(0.0)

    mass0 = assemble(D * dx)
    t = 0.0
    step = 0
    dtf = float(dt)
    t0 = time.time()
    while t < (T - dtf / 2):
        du.vector().zero()
        dD.vector().zero()
        for _ in range(args.maxiter):
            assemble(L_8, tensor=b_8)
            solver_8.solve(F.vector(), b_8)
            solve(a_9 == L_9, q)
            assemble(L1 + L2, tensor=b1)
            solver.solve(deltaduD.vector(), b1)
            ddu, ddD = deltaduD.split(deepcopy=True)
            du.vector().axpy(1, ddu.vector())
            dD.vector().axpy(1, ddD.vector())
        u.vector().axpy(1, du.vector())
        D.vector().axpy(1, dD.vector())
        t += dtf
        step += 1
        if out is not None and step % every == 0:
            write(t)
        if step % 80 == 0:
            # Diagnostics: mass should be conserved to round-off; the free
            # surface (D + b) should stay within roughly 5000-6000 m.
            mass = assemble(D * dx)
            h = D.vector().get_local() + b.vector().get_local()
            print(
                f"t = {t / 86400:6.2f} days, step {step:5d}, "
                f"mass rel. change {(mass - mass0) / mass0:+.2e}, "
                f"surface height {h.min():7.1f}..{h.max():7.1f} m, "
                f"{(time.time() - t0) / step:.3f} s/step",
                flush=True,
            )

    D_end = Function(Q, name="surface_height")
    D_end.assign(D)
    D_end.vector().axpy(1.0, b.vector())
    with XDMFFile(f"{args.outdir}/w5_{tag}_final.xdmf") as xf:
        xf.write(D_end)
    print(f"done: {step} steps in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

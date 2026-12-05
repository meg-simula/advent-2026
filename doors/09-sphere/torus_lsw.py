"""Linear shallow water on a torus (Rognes et al., Geosci Model Dev 2013,
Sect. 5.3), ported from FEniCS 1.2 to legacy FEniCS 2019.

Origin: examples/torus/linear_shallow_water.py and torus_mesh.py in the
paper's supplement ("Copyright (C) 2013 Andrew McRae and Imperial College
London; written by Andrew McRae and Colin J. Cotter; modified by Marie E.
Rognes and David A. Ham"; the mesh by David Ham).

The equations, mesh (TorusMesh(100, 50), R = 1, r = 0.25), spaces (RT1, DG0),
initial data, Coriolis parameter f = z, H = g = 1, implicit midpoint rule,
dt = 0.05 and T = 10 are unchanged. Port changes (API only):
- Python 3; Expressions get an explicit degree.
- TorusMesh: MeshEditor.open(mesh, "triangle", 2, 3) instead of the old
  open(mesh, 2, 3); the same vertices and cells.
- The Python Expression subclass for polar coordinates becomes a
  UserExpression with the same eval (and the same transform of vector values).
- The cell orientation uses the same global normal (the torus's outward
  normal, polar (0, 0, 1)) as a C++ Expression, since init_cell_orientations
  takes a compiled Expression.
- S * V -> MixedElement; LUSolver reuse parameters dropped (one solver, reused).
- Output: XDMF time series of D and of u projected to CG1 vectors (as the
  original's PlottingMesh), instead of PVD and per-step XML files; energies
  printed as before.

Usage (legacy FEniCS container): python3 torus_lsw.py [--every 2]
"""

import argparse
import time

import numpy as np
from dolfin import (
    Constant,
    Expression,
    Function,
    FunctionSpace,
    LUSolver,
    Mesh,
    MeshEditor,
    MixedElement,
    TestFunctions,
    TrialFunctions,
    UserExpression,
    Vector,
    VectorFunctionSpace,
    XDMFFile,
    assemble,
    div,
    dot,
    dx,
    inner,
    project,
    system,
)
from numpy import cos, sin


def torus_mesh(major_resolution, minor_resolution, R=1.0, r=0.25):
    """TorusMesh of the supplement: structured triangular mesh of a torus."""
    mesh = Mesh()
    e = MeshEditor()
    e.open(mesh, "triangle", 2, 3)
    Mr, mr = major_resolution, minor_resolution
    e.init_vertices(Mr * mr)
    e.init_cells(2 * Mr * mr)
    for i, theta in enumerate(np.linspace(0, 2 * np.pi, Mr, endpoint=False)):
        for j, phi in enumerate(np.linspace(0, 2 * np.pi, mr, endpoint=False)):
            e.add_vertex(
                i * mr + j,
                np.array(
                    [
                        (R + r * cos(phi)) * cos(theta),
                        (R + r * cos(phi)) * sin(theta),
                        r * sin(phi),
                    ]
                ),
            )
            e.add_cell(
                2 * (i * mr + j),
                np.array(
                    sorted(
                        [i * mr + j, i * mr + (j + 1) % mr, ((i + 1) % Mr) * mr + j]
                    ),
                    dtype=np.uintp,
                ),
            )
            e.add_cell(
                2 * (i * mr + j) + 1,
                np.array(
                    sorted(
                        [
                            i * mr + (j + 1) % mr,
                            ((i + 1) % Mr) * mr + j,
                            ((i + 1) % Mr) * mr + (j + 1) % mr,
                        ]
                    ),
                    dtype=np.uintp,
                ),
            )
    e.close()
    # the global normal of the original, polar (0, 0, 1): the torus's outward
    # normal (cos phi cos theta, cos phi sin theta, sin phi)
    normal = Expression(
        (
            "cos(atan2(x[2], sqrt(x[0]*x[0] + x[1]*x[1]) - R)) * cos(atan2(x[1], x[0]))",
            "cos(atan2(x[2], sqrt(x[0]*x[0] + x[1]*x[1]) - R)) * sin(atan2(x[1], x[0]))",
            "sin(atan2(x[2], sqrt(x[0]*x[0] + x[1]*x[1]) - R))",
        ),
        R=R,
        degree=2,
    )
    mesh.init_cell_orientations(normal)
    return mesh


class Polar(UserExpression):
    """The supplement's polar_expression: f(theta, phi, r) evaluated at a point,
    vector values transformed from the polar basis to Cartesian components."""

    def __init__(self, f, shape, R=1.0, r=0.25, **kwargs):
        self.f, self.shape, self.R, self.r = (
            f,
            shape,
            R,
            r,
        )  # before: value_shape() is called
        super().__init__(**kwargs)

    def eval(self, value, x):
        R, r = self.R, self.r
        rhat = (x[0] ** 2 + x[1] ** 2) ** 0.5
        theta = np.arctan2(x[1], x[0])
        phi = np.arctan2(x[2], rhat - R)
        v = np.atleast_1d(self.f(theta, phi, r))
        if self.shape == ():
            value[0] = v[0]
            return
        T = np.array(
            [
                [
                    -(r * cos(phi) + R) * sin(theta),
                    -r * sin(phi) * cos(theta),
                    cos(phi) * cos(theta),
                ],
                [
                    (r * cos(phi) + R) * cos(theta),
                    -r * sin(phi) * sin(theta),
                    sin(theta) * cos(phi),
                ],
                [0, r * cos(phi), sin(phi)],
            ]
        )
        value[:] = T @ v

    def value_shape(self):
        return self.shape


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--T", type=float, default=10.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--every", type=int, default=1, help="output every k steps")
    p.add_argument("--outdir", default="results")
    args = p.parse_args()

    mesh = torus_mesh(100, 50)
    S = FunctionSpace(mesh, "RT", 1)
    V = FunctionSpace(mesh, "DG", 0)
    P = VectorFunctionSpace(mesh, "CG", 1)
    W = FunctionSpace(mesh, MixedElement([S.ufl_element(), V.ufl_element()]))

    # initial conditions, as in the supplement (polar coordinates theta, phi, r)
    u0 = Polar(
        lambda th, ph, r: [0.0, 4.0 * -0.1 * (1 - 0.25 * cos(ph)) * cos(ph), 0.0],
        (3,),
        degree=2,
    )
    D0 = Polar(lambda th, ph, r: 0.1 * (1 - 0.25 * cos(ph)) * cos(ph), (), degree=2)
    u_ = project(u0, S)
    D_ = project(D0, V)

    dt = Constant(args.dt)
    f = Expression("x[2]", degree=1)  # noqa: F841  (defined, as in the original, but unused there too)
    H, g = 1.0, 1.0
    (u, D) = TrialFunctions(W)
    (w, phi) = TestFunctions(W)
    u_mid = 0.5 * (u + u_)
    D_mid = 0.5 * (D + D_)
    F = (
        inner(u - u_, w)
        - dt * div(w) * g * D_mid
        + inner(D - D_, phi)
        + dt * H * div(u_mid) * phi
    ) * dx
    a, L = system(F)
    A = assemble(a)
    solver = LUSolver(A)
    uD = Function(W)
    b = Vector(mesh.mpi_comm(), W.dim())

    def energies():
        return assemble(0.5 * H * dot(u_, u_) * dx), assemble(0.5 * g * D_ * D_ * dx)

    out = XDMFFile(f"{args.outdir}/torus_RT1.xdmf")
    out.parameters["functions_share_mesh"] = True
    out.parameters["rewrite_function_mesh"] = False
    Dout = Function(V, name="depth_perturbation")
    uout = Function(P, name="velocity")

    def write(t):
        Dout.assign(D_)
        uout.assign(project(u_, P))
        out.write(Dout, t)
        out.write(uout, t)

    t, k, T, dtf = 0.0, 0, args.T, float(dt)
    Ek, Ep = energies()
    E0 = Ek + Ep
    print(
        f"t = {t:6.2f}  Ek {Ek:.6e}  Ep {Ep:.6e}  E {E0:.12e}  D {D_.vector().min():+.4f}..{D_.vector().max():+.4f}",
        flush=True,
    )
    write(t)
    t0 = time.time()
    while t < T - 0.5 * dtf:
        assemble(L, tensor=b)
        solver.solve(uD.vector(), b)
        u, D = uD.split(deepcopy=True)
        u_.assign(u)
        D_.assign(D)
        t += dtf
        k += 1
        Ek, Ep = energies()
        if k % args.every == 0:
            write(t)
        if k % 20 == 0:
            print(
                f"t = {t:6.2f}  Ek {Ek:.6e}  Ep {Ep:.6e}  E rel. change {(Ek + Ep - E0) / E0:+.2e}  "
                f"D {D_.vector().min():+.4f}..{D_.vector().max():+.4f}",
                flush=True,
            )
    print(f"done: {k} steps in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

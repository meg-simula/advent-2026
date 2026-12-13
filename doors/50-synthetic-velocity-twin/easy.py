"""Easy test cases: the test cases of the MRI2FEM II chapter on identifying
velocity fields from contrast imaging (Ch. 9; meg-simula/optimal-transport-
fenics @ v1.0.1, cases.py, unchanged) on the unit square, solved by the
paper's velocity identification (braintransport @ 870c7ee,
compute_ocd_reduced, unchanged: 80 iterations) and by the chapter's
(optimalflow_adjoint.compute_reduced_ocd: up to 500).

Each case makes two snapshots with one time step (tau = 1) of
c_t + div(phi c) - D lap c + r c = 0, the solver's own model; the solver is
always given D = 0.01 (the chapter's value) and alpha = 1e-3 (its run_case.py).
  bump        the chapter's case: a bump carried by phi = (g, g), g = 0.02
  edge        tracer entering from the left and lower edges, phi = (g, 0)
  edge_fast   the same edges, no flow, diffusion 3.5x (D = 0.035)
  edge_clear  the same edges, no flow, clearance r = 3.35 (the brain twin's
              0.186/h over its 18 h)
  edge_both   no flow, diffusion 3.5x and clearance
Writes <out>/<case>/<solver>/fields.npz and metrics.json, and <out>/metrics.json;
each run in its own process.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, "/ot")  # the chapter's code
from cases import generate_data_bdry, generate_data_bump
from compute_ocd_reduced import compute_ocd_reduced
from dolfin import *
from dolfin_adjoint import *
from optimalflow_adjoint import compute_reduced_ocd

D = 0.01
G = 0.02
R = 3.35
CASES = {  # generator, g, D for the data, r for the data
    "bump": (generate_data_bump, G, D, 0.0),
    "edge": (generate_data_bdry, G, D, 0.0),
    "edge_fast": (generate_data_bdry, 0.0, 3.5 * D, 0.0),
    "edge_clear": (generate_data_bdry, 0.0, D, R),
    "edge_both": (generate_data_bdry, 0.0, 3.5 * D, R),
}


def solve_case(case, solver, out, n, alpha):
    gen, g, Dd, r = CASES[case]
    pause_annotation()
    mesh = UnitSquareMesh(n, n)
    c0, c1, phi_e, tau = gen(mesh, g, D=Dd, r=r)
    tau = float(tau)  # the edge generator returns a Constant, made off the tape
    res = os.path.join(out, case, solver)
    os.makedirs(res, exist_ok=True)
    with open(os.path.join(res, "counter.csv"), "w") as f:
        f.write("0\n")
    set_working_tape(Tape())
    continue_annotation()
    if solver == "paper":  # its diffusion() takes the region-wise form
        regions = MeshFunction("size_t", mesh, mesh.topology().dim(), 1)
        Dr = ((Constant(D), Constant(D), Constant(D)), regions)
        c, phi = compute_ocd_reduced(c0, c1, tau, Dr, alpha, res)
    else:
        c, phi = compute_reduced_ocd(c0, c1, tau, Constant(D), alpha, res)
    pause_annotation()
    with open(os.path.join(res, "counter.csv")) as f:
        evals = int(f.read().split()[-1])
    w = sqrt(inner(grad(c1), grad(c1)))  # the flow is only seen where c varies

    def wmean(f):
        return assemble(w * f * dx) / assemble(w * dx)

    def model(f):  # the solver's forward model at the flow f
        u, v = TrialFunction(c0.function_space()), TestFunction(c0.function_space())
        F = (1.0 / tau * (u - c0) * v + div(u * f) * v) * dx
        F += D * inner(grad(u), grad(v)) * dx
        a, L = system(F)
        out = Function(c0.function_space())
        solve(a == L, out, DirichletBC(c0.function_space(), c1, "on_boundary"))
        return out

    def J(f):  # the solver's objective
        reg = 0.5 * alpha * (inner(f, f) + inner(grad(f), grad(f))) * dx
        return assemble(0.5 * (model(f) - c1) ** 2 * dx + reg)

    zero = Function(phi.function_space())
    m = {
        "evaluations": evals,
        "true_flow": [g, 0.0] if gen is generate_data_bdry else [g, g],
        "mean_flow_where_gradient": [wmean(phi[0]), wmean(phi[1])],
        "mean_speed": assemble(sqrt(inner(phi, phi)) * dx),
        "J_no_flow": J(zero),
        "J_found": J(phi),
        "misfit_vs_no_flow": float(
            np.sqrt(
                assemble((c - c1) ** 2 * dx) / assemble((model(zero) - c1) ** 2 * dx)
            )
        ),
    }
    if g:
        e = phi - phi_e
        m["J_true_flow"] = J(phi_e)
        m["rel_error_where_gradient"] = float(
            np.sqrt(
                assemble(w * inner(e, e) * dx) / assemble(w * inner(phi_e, phi_e) * dx)
            )
        )
    np.savez_compressed(
        os.path.join(res, "fields.npz"),
        xy=mesh.coordinates(),
        tri=mesh.cells(),
        c0=c0.compute_vertex_values(),
        c1=c1.compute_vertex_values(),
        c=c.compute_vertex_values(),
        phi_true=phi_e.compute_vertex_values().reshape(2, -1).T,
        phi=phi.compute_vertex_values().reshape(2, -1).T,
    )
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="/out")
    p.add_argument("--n", type=int, default=32, help="cells per side (chapter: 32)")
    p.add_argument("--alpha", type=float, default=1.0e-3)
    p.add_argument("--one", nargs=2, metavar=("CASE", "SOLVER"))
    p.add_argument("cases", nargs="*", default=list(CASES))
    args = p.parse_args()
    if args.one:  # a single run, in its own process
        case, solver = args.one
        m = solve_case(case, solver, args.out, args.n, args.alpha)
        with open(os.path.join(args.out, case, solver, "metrics.json"), "w") as f:
            json.dump(m, f, indent=1)
        return
    metrics = {}
    for case in args.cases:
        for solver in ("paper", "chapter"):
            cmd = [
                sys.executable,
                "-u",
                __file__,
                "--out",
                args.out,
                "--n",
                str(args.n),
            ]
            cmd += ["--alpha", str(args.alpha), "--one", case, solver]
            subprocess.run(cmd, check=True)
            with open(os.path.join(args.out, case, solver, "metrics.json")) as f:
                metrics[f"{case}/{solver}"] = json.load(f)
            print(
                "RESULT",
                case,
                solver,
                json.dumps(metrics[f"{case}/{solver}"]),
                flush=True,
            )
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)


if __name__ == "__main__":
    main()

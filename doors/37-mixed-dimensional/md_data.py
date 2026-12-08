"""Daversin-Catty et al., ACM Trans Math Softw 2021: the data behind the
assembly cards, from FEniCS's mixed-dimensional branch in the image the paper
cites (run inside it; see run_data.sh).

The paper's Example 1 (Sect. 1, Fig. 1) on the mesh of its Figs. 2 and 4: the
unit square as UnitSquareMesh(2, 2), the interior line x = 0.5 as a MeshView
submesh, P1 for u on the square and P1 for the Lagrange multiplier on the
line, the bilinear form of the published Poisson example
(Poisson/poisson_lm_3D.py) in 2D:
    a = inner(grad(u), grad(v))*dV + v*l*dL + u*e*dL.
Written out, all from DOLFIN: the meshes (vertices, facets, cells), the
submesh-to-parent maps (vertex and cell maps), facet-to-cell connectivity,
both dof maps, every local element tensor as DOLFIN assembles it (one cell or
one submesh cell at a time, marked by a mesh function), and the assembled
blocks A (u, v), B (l, v) and B^T (u, e), before boundary conditions.

Usage (in the image): python3 md_data.py <out.json> [n]
"""

import json
import sys

import dolfin as d
import numpy as np


def dense(M):
    return (
        M.array().tolist()
        if hasattr(M, "array")
        else d.as_backend_type(M).array().tolist()
    )


def main():
    out = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    mesh = d.UnitSquareMesh(n, n)
    marker = d.MeshFunction("size_t", mesh, 1, 0)
    for f in d.facets(mesh):
        marker[f] = abs(f.midpoint().x() - 0.5) < 1e-10
    sub = d.MeshView.create(marker, 1)
    mp = sub.topology().mapping()[mesh.id()]
    mesh.init(1, 2)
    mesh.init(2, 1)

    V = d.FunctionSpace(mesh, "CG", 1)
    LM = d.FunctionSpace(sub, "CG", 1)
    W = d.MixedFunctionSpace(V, LM)
    (u, l) = d.TrialFunctions(W)
    (v, e) = d.TestFunctions(W)

    # one-cell measures: a mesh function marking a single cell
    cmark = d.MeshFunction("size_t", mesh, 2, 0)
    smark = d.MeshFunction("size_t", sub, 1, 0)
    dV = d.Measure("dx", domain=W.sub_space(0).mesh(), subdomain_data=cmark)
    dL = d.Measure("dx", domain=W.sub_space(1).mesh(), subdomain_data=smark)

    def block(form):
        M = d.assemble_mixed(form)
        return np.array(d.as_backend_type(M).array())

    A_loc, B_loc = [], []
    for c in range(mesh.num_cells()):
        cmark.set_all(0)
        cmark[c] = 1
        full = block(d.inner(d.grad(u), d.grad(v)) * dV(1))
        dofs = V.dofmap().cell_dofs(c).tolist()
        A_loc.append(
            {
                "cell": c,
                "dofs": dofs,
                "tensor": full[np.ix_(dofs, dofs)].tolist(),
                "nnz_rows_cols": np.argwhere(np.abs(full) > 0).tolist(),
            }
        )
    cmark.set_all(1)
    for k in range(sub.num_cells()):
        smark.set_all(0)
        smark[k] = 1
        full = block(v * l * dL(1))  # rows: V dofs (test v), cols: LM dofs (trial l)
        nz = np.argwhere(np.abs(full) > 1e-15)
        facet = int(mp.cell_map()[k])
        cells = [int(c.index()) for c in d.cells(d.Facet(mesh, facet))]
        star_dofs = sorted({int(x) for c in cells for x in V.dofmap().cell_dofs(c)})
        lm_dofs = LM.dofmap().cell_dofs(k).tolist()
        B_loc.append(
            {
                "subcell": k,
                "facet": facet,
                "cells": cells,
                "lm_dofs": lm_dofs,
                "parent_dofs": [V.dofmap().cell_dofs(c).tolist() for c in cells],
                "star_dofs": star_dofs,
                "tensor_star": full[np.ix_(star_dofs, lm_dofs)].tolist(),
                "nnz": nz.tolist(),
            }
        )
    smark.set_all(1)
    A = block(d.inner(d.grad(u), d.grad(v)) * dV(1))
    B = block(v * l * dL(1))
    BT = block(u * e * dL(1))

    data = {
        "n": n,
        "vertices": mesh.coordinates().tolist(),
        "cells": mesh.cells().tolist(),
        "facets": [[int(x) for x in f.entities(0)] for f in d.facets(mesh)],
        "facet_cells": [[int(c.index()) for c in d.cells(f)] for f in d.facets(mesh)],
        "sub_vertices": sub.coordinates().tolist(),
        "sub_cells": sub.cells().tolist(),
        "vertex_map": [int(x) for x in mp.vertex_map()],
        "cell_map": [int(x) for x in mp.cell_map()],
        "V_dofs": [V.dofmap().cell_dofs(c).tolist() for c in range(mesh.num_cells())],
        "LM_dofs": [LM.dofmap().cell_dofs(k).tolist() for k in range(sub.num_cells())],
        "V_dof_coords": V.tabulate_dof_coordinates().tolist(),
        "LM_dof_coords": LM.tabulate_dof_coordinates().tolist(),
        "A_local": A_loc,
        "B_local": B_loc,
        "A": A.tolist(),
        "B": B.tolist(),
        "BT": BT.tolist(),
    }
    # the local tensors summed at their dofs give the assembled blocks
    S = np.zeros_like(A)
    for t in A_loc:
        S[np.ix_(t["dofs"], t["dofs"])] += np.array(t["tensor"])
    SB = np.zeros_like(B)
    for t in B_loc:
        SB[np.ix_(t["star_dofs"], t["lm_dofs"])] += np.array(t["tensor_star"])
    data["check"] = {
        "A_sum_minus_A": float(np.abs(S - A).max()),
        "B_sum_minus_B": float(np.abs(SB - B).max()),
        "BT_minus_B_T": float(np.abs(BT - B.T).max()),
    }
    with open(out, "w") as fh:
        json.dump(data, fh)
    print(
        "cells",
        mesh.num_cells(),
        "facets",
        mesh.num_facets(),
        "vertices",
        mesh.num_vertices(),
    )
    print(
        "submesh cells",
        sub.num_cells(),
        "cell_map",
        data["cell_map"],
        "vertex_map",
        data["vertex_map"],
    )
    print("V dofs", V.dim(), "LM dofs", LM.dim(), "checks", data["check"])


if __name__ == "__main__":
    main()

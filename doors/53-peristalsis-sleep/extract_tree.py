"""The tree run's mesh, as the frames need it, from inside the code's
image (graphnics, DOLFIN): rebuilds the network mesh exactly as the run did
(the saved graph, G.make_mesh(4)) and writes, per degree of freedom of the
flux (DG1, as saved in sols/q_*.h5), its position, its edge and its distance
from the root (graphnics' DistFromSource, as the run's wave uses), plus the
tree's nodes, edges and radii. Checks that the saved flux reads back in the
same order through DOLFIN and through plain HDF5.

Usage (in the image): python3 extract_tree.py <run dir> <out.npz>
"""

import sys

import h5py
import networkx as nx
import numpy as np
from dolfin import (
    Function,
    FunctionSpace,
    HDF5File,
    cells,
    interpolate,
)
from graphnics import FenicsGraph
from graphnics.graph_utils import DistFromSource

run, out = sys.argv[1], sys.argv[2]
G0 = nx.read_gpickle(f"{run}/G.gpickle")
G = FenicsGraph()
G.add_nodes_from(G0.nodes(data=True))
for u, v, d in G0.edges(data=True):
    G.add_edge(u, v, **{k: d[k] for k in ("radius", "radius1", "radius2", "beta")})
G.make_mesh(4)
G.compute_edge_lengths()
V = FunctionSpace(G.mesh, "DG", 1)
X = V.tabulate_dof_coordinates()
dm = V.dofmap()
mf = G.mf.array()
dof_edge = np.empty(V.dim(), int)
for c in cells(G.mesh):
    dof_edge[dm.cell_dofs(c.index())] = mf[c.index()]
s = interpolate(DistFromSource(G, 0), FunctionSpace(G.mesh, "CG", 1))
s_dof = np.array([s(x) for x in X])

# the saved flux, read both ways
qfile = next(f for f in __import__("os").listdir(f"{run}/sols") if f.startswith("q_"))
q = Function(V)
h = HDF5File(G.mesh.mpi_comm(), f"{run}/sols/{qfile}", "r")
h.read(q, "q/vector_500")
with h5py.File(f"{run}/sols/{qfile}", "r") as f:
    raw = f["q/vector_500"][:].ravel()
    n_steps = len([k for k in f["q"] if k.startswith("vector_")])
assert np.allclose(q.vector().get_local(), raw), "dof order differs"
edges = list(G.edges())
pos = np.array([G.nodes[n]["pos"] for n in G.nodes()])
np.savez(
    out,
    dof_x=X,
    dof_edge=dof_edge,
    dof_s=s_dof,
    nodes=np.array(list(G.nodes())),
    pos=pos,
    edges=np.array(edges),
    radius=np.array([G.edges[e]["radius"] for e in edges]),
    radius2=np.array([G.edges[e]["radius2"] for e in edges]),
    length=np.array([G.edges[e]["length"] for e in edges]),
    tangent=np.array([G.edges[e]["tangent"] for e in edges]),
    n_steps=n_steps,
    qfile=qfile,
)
print(
    f"{V.dim()} flux dofs on {len(edges)} edges, {n_steps} saved steps; order checked"
)

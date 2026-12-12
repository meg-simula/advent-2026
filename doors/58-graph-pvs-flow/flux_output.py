"""The paper's Fig. 3 run (Gjerde et al., J Math Biol 2024), with
the flux on every branch written out.

Runs the authors' setup exactly as simulation.py does (make_arterial_tree,
radius2 = 3 radius1, uniform wall pulsation, eps = 0.1, 1 Hz,
vasomotion.vasomotion_simulation), but keeps what the script discards: the
computed cross-section flux q (DG0, one value per graph-mesh cell) and pressure
p (CG1) at every time step. No change to the model. Also recomputes the
script's inlet net flow and directionality (Table 2) from the same solution,
plus the same measure at the two leaf nodes nearest the paper's Fig. 3 blue and
green outlets.

Run inside the graphnics image (run_flux.sh). Writes flux.npz to the cwd.
Usage: python3 flux_output.py <Ns> <gamma> <time_steps>
"""

import sys

sys.path.append("../graphnics/data")
import networkx as nx
import numpy as np
import vasomotion as vm
from fenics import vertex_to_dof_map
from generate_arterial_tree import make_arterial_tree

N, GAM, STEPS = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])

# simulation.py's tree (its patched call) and edge attributes
G = make_arterial_tree(N=N, radius0=1, L0=10, directions=[1, 1] * 100, gam=GAM)
nx.set_edge_attributes(G, 3, "type")
for e in G.edges():
    G.edges()[e]["radius1"] = G.edges()[e]["radius"]
    G.edges()[e]["radius2"] = 3 * G.edges()[e]["radius"]
    G.edges()[e]["beta"] = 3
    G.edges()[e]["fixed"] = False

eps, freq = 0.1, 1
qps = vm.vasomotion_simulation(
    G, freq=freq, n_cycles=STEPS, tsteps_per_cycle=STEPS, epsilon=eps, ven_moves=0
)

mesh = G.mesh
nodes = list(G.nodes())
pos = np.array([G.nodes()[n]["pos"] for n in nodes], float)
edges = np.array([(nodes.index(u), nodes.index(v)) for u, v in G.edges()])
r1 = np.array([G.edges()[e]["radius1"] for e in G.edges()])
r2 = np.array([G.edges()[e]["radius2"] for e in G.edges()])

# q is DG0: one dof per cell; p is CG1
Vq, Vp = qps[0][0].function_space(), qps[0][1].function_space()
cell_dof = np.array([Vq.dofmap().cell_dofs(c)[0] for c in range(mesh.num_cells())])
v2d = vertex_to_dof_map(Vp)
q = np.array([s[0].vector().get_local()[cell_dof] for s in qps])
p = np.array([s[1].vector().get_local()[v2d] for s in qps])
cell_edge = G.mf.array().copy()  # the graph edge (branch) of each mesh cell

# the script's net-flow measure (simulation.py), at the inlet and every leaf
T = STEPS / freq
dt = T / len(qps)


def net(xyz):
    out = np.array([s[0](xyz) for s in qps])
    Q = np.cumsum(out[STEPS:]) * dt
    ts = np.linspace(0, T, len(qps))[STEPS:]
    ts -= ts[0]
    T_cycle = ts[-1] - ts[-STEPS]
    avg = (Q[-1] - Q[-STEPS - 1]) / T_cycle
    last = Q[-STEPS:]
    amp = np.max(last) - np.min(last) - avg
    return out, Q, ts, avg, avg / amp * 100


leaves = [i for i, n in enumerate(nodes) if G.degree(n) == 1]
res = {}
for i in leaves:
    out, Q, ts, avg, eta = net(pos[i])
    res[i] = (out, Q, avg, eta)
    print(f"node {i} at {pos[i][:2].round(1)}: <Q> {avg:.3f} uL ({eta:.1f} %)")

np.savez_compressed(
    "flux.npz",
    pos=pos,
    edges=edges,
    r1=r1,
    r2=r2,
    eps=eps,
    freq=freq,
    dt=dt,
    mesh_x=mesh.coordinates(),
    mesh_cells=mesh.cells(),
    cell_edge=cell_edge,
    q=q,
    p=p,
    t=np.arange(len(qps)) * dt,
    leaves=np.array(leaves),
    q_leaf=np.array([res[i][0] for i in leaves]),
    Q_leaf=np.array([res[i][1] for i in leaves]),
    avg_leaf=np.array([res[i][2] for i in leaves]),
    eta_leaf=np.array([res[i][3] for i in leaves]),
    ts=ts,
)
print("wrote flux.npz:", q.shape, "flux values,", p.shape, "pressures")

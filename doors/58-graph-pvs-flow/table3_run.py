"""The paper's Table 3 experiment (Gjerde et al., J Math Biol 2024,
Sect. 3.3): an arterial tree whose leaves join an identical venous tree
through capillary edges, the capillary inner radius a fraction of the
smallest arterial radius; uniform arterial pulsation (eps 0.1, 1 Hz), veins
and capillaries fixed (ven_moves 0), open ends (p = 0) only at the two roots.

simulation.py (--connectome 1 --scaling ...) builds this network with
make_arterial_venous_connectome(), which is in no public graphnics revision
(all branches, up to 2025-03-26) nor in the paper's repository. It is rebuilt
here from the paper's text ("The arterial and venous sides are modelled as
identical vascular trees with N_gen generations, and connected via edges
acting as capillaries"; "we adjust the inner radius R_c^1 of the capillary
vessels to be a given fraction of the minimum arterial inner radius") and
the Table 3 drawing (the venous tree a copy of the arterial one shifted
sideways by about one root radius, ~1.1 mm measured; each arterial leaf
joined to its copy by a short straight capillary):
- the public make_arterial_tree(N, radius0=1, L0=10, directions=[1, 1]*100,
  gam) as simulation.py calls it, type 3 (artery);
- its copy shifted by OFFSET, edges reversed (leaves to root), type 2 (vein);
- one capillary per leaf, arterial leaf -> venous leaf, radius = scaling x the
  smallest arterial radius, type 0.
Then exactly simulation.py's simulation(): radius1 = radius, radius2 =
3 radius, beta = 3, eps 0.1, freq 1, tsteps_per_cycle = n_cycles =
time_steps, ven_moves 0, and its net-flow measure at node 0 (the arterial
root, the inlet). Added here: outputs only, as flux_output.py -- the flux q on
every mesh cell at every step, q at both roots, and the volumes over exact
forcing periods (graphnics advances the forcing time by (T - dt)/(n - 2) per
step; cortex_net.py).

Usage (graphnics image, vasomotion.py on PYTHONPATH, cwd with
../graphnics/data): python3 table3_run.py <Ngen> <gamma> <time_steps> <scaling>...
Writes table3_N<N>_g<gamma>_s<scaling>.npz per scaling.
"""

import sys
import time

sys.path.append("../graphnics/data")
import numpy as np
import vasomotion as vm
from generate_arterial_tree import make_arterial_tree
from graphnics import FenicsGraph

OFFSET = np.array([1.0, 0.0, 0.0])  # mm: one root radius (Table 3 drawing)


def connectome(N, gam, scaling):
    A = make_arterial_tree(N=N, radius0=1, L0=10, directions=[1, 1] * 100, gam=gam)
    n = A.number_of_nodes()
    G = FenicsGraph()
    for v in A.nodes():  # arterial nodes first: node 0 is the arterial root
        G.add_node(v, pos=np.asarray(A.nodes[v]["pos"], float))
    for v in A.nodes():
        G.add_node(v + n, pos=np.asarray(A.nodes[v]["pos"], float) + OFFSET)
    for u, v in A.edges():
        G.add_edge(u, v, radius=A.edges[u, v]["radius"], type=3)
        G.add_edge(v + n, u + n, radius=A.edges[u, v]["radius"], type=2)
    rmin = min(A.edges[e]["radius"] for e in A.edges())
    leaves = [v for v in A.nodes() if A.out_degree(v) == 0]
    for v in leaves:
        G.add_edge(v, v + n, radius=scaling * rmin, type=0)
    return G, n, rmin, len(leaves)


def volumes(qrow, n_cycles, freq):
    """Net and back-and-forth volume over the last forcing period (exact),
    and the script's own window measure (simulation.py)."""
    n = len(qrow)
    T = n_cycles / freq
    dt = T / n
    s = (T - dt) / (n - 2)
    tf = np.r_[0.0, dt, 2 * dt + s * np.arange(n - 2)]
    w = dt / s  # solver time per unit of forcing time

    def cum(r):
        return np.r_[0.0, np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(tf))] * w

    t1 = tf[-1]
    t0 = t1 - 1 / freq
    g = cum(qrow)
    net = np.interp(t1, tf, g) - np.interp(t0, tf, g)
    vin = np.interp(t1, tf, cum(np.clip(qrow, 0, None))) - np.interp(
        t0, tf, cum(np.clip(qrow, 0, None))
    )
    tw = np.r_[t0, tf[tf > t0]]
    Qw = np.interp(tw, tf, g) - np.interp(t0, tf, g)
    amp = Qw.max() - Qw.min() - net
    # simulation.py, verbatim in effect
    tsc = n_cycles
    Qhs = np.cumsum(qrow[tsc:]) * dt
    ts = np.linspace(0, T, n)[tsc:]
    ts -= ts[0]
    T_cycle = ts[-1] - ts[-tsc]
    avg_w = (Qhs[-1] - Qhs[-tsc - 1]) / T_cycle
    amp_w = np.max(Qhs[-tsc:]) - np.min(Qhs[-tsc:]) - avg_w
    return {
        "tf": tf,
        "net": net,
        "vin": vin,
        "amp": amp,
        "eta": 100 * net / amp,
        "net_window": avg_w,
        "eta_window": 100 * avg_w / amp_w,
    }


def main():
    N, gam, steps = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    for scaling in map(float, sys.argv[4:]):
        t0 = time.time()
        G, n, rmin, nleaf = connectome(N, gam, scaling)
        for e in G.edges():  # simulation.py
            G.edges()[e]["radius1"] = G.edges()[e]["radius"]
            G.edges()[e]["radius2"] = 3 * G.edges()[e]["radius"]
            G.edges()[e]["beta"] = 3
            G.edges()[e]["fixed"] = False
        eps, freq = 0.1, 1
        qps = vm.vasomotion_simulation(
            G,
            freq=freq,
            n_cycles=steps,
            tsteps_per_cycle=steps,
            epsilon=eps,
            ven_moves=0,
        )
        nodes = list(G.nodes())
        pos = np.array([G.nodes()[v]["pos"] for v in nodes], float)
        q_in = np.array([s[0](pos[0]) for s in qps])  # the script's measure
        q_out = np.array(
            [s[0](pos[n]) for s in qps]
        )  # venous root (edges point to it): outward +
        mesh = G.mesh
        Vq = qps[0][0].function_space()
        cell_dof = np.array(
            [Vq.dofmap().cell_dofs(c)[0] for c in range(mesh.num_cells())]
        )
        q = np.array([s[0].vector().get_local()[cell_dof] for s in qps], np.float32)
        vi, vo = volumes(q_in, steps, freq), volumes(q_out, steps, freq)
        tag = f"N{N}_g{gam:g}_s{scaling:g}"
        print(
            f"[{tag}] {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
            f"({nleaf} capillaries, radius {scaling * rmin:.4g} mm); {len(qps)} steps "
            f"in {time.time() - t0:.0f} s\n"
            f"[{tag}] inlet, exact period: net {vi['net']:.4f} uL ({vi['eta']:.2f} %), "
            f"volume in per heartbeat {vi['vin']:.3f} uL; window method (simulation.py): "
            f"{vi['net_window']:.4f} uL ({vi['eta_window']:.2f} %)\n"
            f"[{tag}] venous root, exact period: net out {vo['net']:.4f} uL, "
            f"volume out per heartbeat {vo['vin']:.3f} uL",
            flush=True,
        )
        edges = list(G.edges())
        np.savez_compressed(
            f"table3_{tag}.npz",
            pos=pos,
            edges=np.array([(nodes.index(u), nodes.index(v)) for u, v in edges]),
            etype=np.array([G.edges()[e]["type"] for e in edges]),
            r1=np.array([G.edges()[e]["radius1"] for e in edges]),
            mesh_x=mesh.coordinates(),
            mesh_cells=mesh.cells(),
            cell_edge=G.mf.array().astype(np.int64),
            q=q,
            q_in=q_in,
            q_out=q_out,
            tf=vi["tf"],
            n_art=n,
            steps=steps,
            freq=freq,
            eps=eps,
            gamma=gam,
            scaling=scaling,
            net=vi["net"],
            vin=vi["vin"],
            amp=vi["amp"],
            eta=vi["eta"],
            net_window=vi["net_window"],
            eta_window=vi["eta_window"],
        )


if __name__ == "__main__":
    main()

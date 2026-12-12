"""The paper's network model (Gjerde et al., J Math Biol 2024, Sect. 3.3,
Fig. 4 setup) on the image-based cortical network shared by Goirand, Le Borgne
& Lorthois (Nat Commun 2021, Harvard Dataverse doi 10.7910/DVN/QJDUUA; from
Blinder et al. 2013), with the flux on every vessel written out.

The model and its time stepping are the published code, unchanged
(mixed-fem-on-graphs @ 21c09ac vasomotion.vasomotion_simulation; graphnics @
c8ec30e). The conversion of the network into the model's graph is not
published and is done here:
- vertices um -> mm; each vessel a straight edge between its end vertices,
  radius = the dataset's per-vessel thickness (um -> mm);
- a vessel parallel to one already added (same two end vertices), or a loop
  (both ends at one vertex), is split at its own midpoint (the dataset's
  discretisation points), so every vessel is kept;
- 'type' 3 (the model's artery, the only edges that pulsate with ven_moves 0)
  for the dataset's arterioles (label 1), or for its venules (label 2) with
  SWAP=1 (the paper reports 918 arteries / 216 veins, the dataset 216
  arterioles / 922 venules).
Then as simulation.py: radius1 = radius, radius2 = 3 radius, beta = 3,
eps = 0.1, freq = 1, n_cycles = tsteps_per_cycle = STEPS, ven_moves = 0.

Usage: python3 cortex_run.py <Network1_Figure_Data.txt> <steps> <swap 0|1>
Writes cortex_<labels|swapped>.npz in the cwd.
"""

import re
import sys
import time

import networkx as nx
import numpy as np
import vasomotion as vm
from graphnics import FenicsGraph


def read_amira(path):
    sec, cur, defs = {}, None, {}
    with open(path) as fh:
        lines = fh.readlines()
    for line in lines:
        m = re.match(r"define (\w+) (\d+)", line)
        if m:
            defs[m.group(1)] = int(m.group(2))
            continue
        m = re.match(r"@(\d+)\b", line)
        if m:
            cur = int(m.group(1))
            sec[cur] = []
            continue
        if cur is not None and line.strip():
            sec[cur].append(line)
    nv, ne, npt = defs["VERTEX"], defs["EDGE"], defs["POINT"]
    xyz = np.array([[float(v) for v in s.split()] for s in sec[1][:nv]])
    conn = np.array([[int(v) for v in s.split()] for s in sec[2][:ne]])
    npts = np.array([int(s) for s in sec[3][:ne]])
    pts = np.array([[float(v) for v in s.split()] for s in sec[4][:npt]])
    label = np.array([int(float(s)) for s in sec[8][:ne]])
    radius = np.array([float(s) for s in sec[9][:ne]])
    starts = np.concatenate([[0], np.cumsum(npts)[:-1]])
    return xyz, conn, npts, starts, pts, label, radius


def build_graph(path, swap):
    xyz, conn, npts, starts, pts, label, radius = read_amira(path)
    art = 2 if swap else 1
    G = FenicsGraph()
    for i, p in enumerate(xyz * 1e-3):
        G.add_node(i, pos=p)
    nxt = len(xyz)
    split = {"parallel": 0, "loop": 0}
    vessel = []  # graph edges per dataset vessel (for the flux per vessel)
    for k, ((u, v), lab, r) in enumerate(zip(conn, label, radius)):
        attrs = {"radius": r * 1e-3, "type": 3 if lab == art else int(lab)}
        u, v = int(u), int(v)
        if u != v and not G.has_edge(u, v) and not G.has_edge(v, u):
            G.add_edge(u, v, **attrs)
            vessel.append([(u, v)])
            continue
        # split at the vessel's own midpoint(s), keeping its geometry
        seg = pts[starts[k] : starts[k] + npts[k]] * 1e-3
        if u == v:
            split["loop"] += 1
            a, b = seg[len(seg) // 3], seg[2 * len(seg) // 3]
            G.add_node(nxt, pos=a)
            G.add_node(nxt + 1, pos=b)
            chain = [(u, nxt), (nxt, nxt + 1), (nxt + 1, v)]
            nxt += 2
        else:
            split["parallel"] += 1
            G.add_node(nxt, pos=seg[len(seg) // 2])
            chain = [(u, nxt), (nxt, v)]
            nxt += 1
        for e in chain:
            G.add_edge(*e, **attrs)
        vessel.append(chain)
    for e in G.edges():
        G.edges()[e]["radius1"] = G.edges()[e]["radius"]
        G.edges()[e]["radius2"] = 3 * G.edges()[e]["radius"]
        G.edges()[e]["beta"] = 3
        G.edges()[e]["fixed"] = False
    return G, vessel, label, split


def main():
    path, steps, swap = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
    tag = "swapped" if swap else "labels"
    t0 = time.time()
    G, vessel, _label, split = build_graph(path, swap)
    comps = sorted((len(c) for c in nx.weakly_connected_components(G)), reverse=True)
    n_art = sum(1 for e in G.edges() if G.edges()[e]["type"] == 3)
    print(
        f"[{tag}] {G.number_of_nodes()} vertices, {G.number_of_edges()} edges "
        f"({len(vessel)} vessels; split {split}), {n_art} pulsating edges; "
        f"components (vertices) {comps[:10]}",
        flush=True,
    )
    eps, freq = 0.1, 1
    qps = vm.vasomotion_simulation(
        G, freq=freq, n_cycles=steps, tsteps_per_cycle=steps, epsilon=eps, ven_moves=0
    )
    print(f"[{tag}] solved {len(qps)} steps in {time.time() - t0:.0f} s", flush=True)
    mesh = G.mesh
    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    pos = np.array([G.nodes()[n]["pos"] for n in nodes], float)
    edges = list(G.edges())
    eidx = {e: i for i, e in enumerate(edges)}
    Vq = qps[0][0].function_space()
    cell_dof = np.array([Vq.dofmap().cell_dofs(c)[0] for c in range(mesh.num_cells())])
    cell_edge = G.mf.array().astype(np.int64)  # the mesh function is uint64
    q_cell = np.array([s[0].vector().get_local()[cell_dof] for s in qps])
    # keep the raw solution first, so a slip in the post-processing below
    # does not cost the 27-minute solve
    np.savez_compressed(
        f"cortex_{tag}_raw.npz",
        q_cell=q_cell.astype(np.float32),
        cell_edge=cell_edge,
        cell_mid=mesh.coordinates()[mesh.cells()].mean(axis=1),
    )
    # flux per graph edge (mean over its cells), along u -> v
    ne = len(edges)
    cnt = np.bincount(cell_edge, minlength=ne)
    q_edge = np.stack(
        [np.bincount(cell_edge, weights=row, minlength=ne) / cnt for row in q_cell]
    ).astype(np.float32)
    # inflow at every boundary (degree-1) vertex: from its one edge's end cell
    T = steps / freq
    dt = T / len(qps)
    bnd, bnd_type, inflow = [], [], []
    for n in nodes:
        if G.degree(n) != 1:
            continue
        (e,) = list(G.in_edges(n)) + list(G.out_edges(n))
        k = eidx[e]
        cells = np.flatnonzero(cell_edge == k)
        xm = mesh.coordinates()[mesh.cells()[cells]].mean(axis=1)
        end = cells[np.argmin(np.linalg.norm(xm - pos[idx[n]], axis=1))]
        sign = 1.0 if e[0] == n else -1.0  # q along u -> v: out of u
        bnd.append(idx[n])
        bnd_type.append(G.edges()[e]["type"])
        inflow.append(sign * q_cell[:, end])
    inflow = np.array(inflow)  # (boundary vertices, steps)
    last = slice(len(qps) - steps, len(qps))
    # net volume in over exactly the last forcing period: graphnics advances
    # the forcing time by (T - dt) / (n - 2) per step, not dt (cortex_net.py),
    # so `steps` saved steps are slightly more than one period
    n = len(qps)
    s = (T - dt) / (n - 2)
    tf = np.r_[0.0, dt, 2 * dt + s * np.arange(n - 2)]
    g = np.cumsum(0.5 * (inflow[:, 1:] + inflow[:, :-1]) * np.diff(tf), axis=1)
    g = np.hstack([np.zeros((len(g), 1)), g])
    net_last = np.array(
        [np.interp(tf[-1], tf, r) - np.interp(tf[-1] - 1 / freq, tf, r) for r in g]
    ) * (dt / s)
    amp = inflow[:, last].max(axis=1) - inflow[:, last].min(axis=1)
    bt = np.array(bnd_type)
    for t, name in (
        (3, "pulsating (type 3)"),
        (0, "capillary"),
        (1, "label 1"),
        (2, "label 2"),
    ):
        m = bt == t
        if m.any():
            print(
                f"[{tag}] {name} ends: {m.sum()}, net in over the last cycle "
                f"{net_last[m].sum():.3e}, mean |inflow| amplitude {amp[m].mean():.3e}",
                flush=True,
            )
    np.savez_compressed(
        f"cortex_{tag}.npz",
        pos=pos,
        edges=np.array([(idx[u], idx[v]) for u, v in edges]),
        etype=np.array([G.edges()[e]["type"] for e in edges]),
        r1=np.array([G.edges()[e]["radius1"] for e in edges]),
        q_edge=q_edge,
        t=np.arange(len(qps)) * dt,
        t_forcing=tf,
        bnd=np.array(bnd),
        bnd_type=bt,
        inflow=inflow.astype(np.float32),
        net_last=net_last,
        steps=steps,
        eps=eps,
        freq=freq,
    )
    print(f"[{tag}] wrote cortex_{tag}.npz; total {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()

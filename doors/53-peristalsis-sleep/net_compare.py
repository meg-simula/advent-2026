"""Heartbeat vs vasomotion net flow in the paper's arterial tree,
from the network simulations and from the paper's analytical network estimate.

Estimate: Eqs. (34)-(41) of Gjerde, Rognes & Sanchez (J Appl Phys 2023), with
the weights gamma_n = (r_o,n / r_o,1)^2 that the paper's equations carry for
elements of different radius. The published solver
(analytics/pvs_network_netflow.py, solve_bifurcating_tree) is written for
equal inner radii (gamma = 1); its helper functions are used unchanged here,
and with gamma = 1 this solver reproduces the published one exactly (checked
below). Dimensional net flow per element: <Q'_n> = (2 pi eps^2 omega / k)
r_o,n^2 <Q1_n> (the paper's Sect. II D).

Simulations: run_interaction_simulation.py (published, with the tree-radius
fix in patches/) for one wave at a time (run.sh tree_vaso / tree_card100 /
tree_card25). The flux q (DG1) is averaged per edge and integrated over whole
forcing periods: graphnics' time_stepping_stokes advances the forcing time by
(T - dt)/(n - 2) per step (see cortex_net.py in the door on 12 Dec), so windows of saved
steps are not whole periods.

Usage: python3 net_compare.py  (writes results/net_compare.npz, .json)
"""

import json
import sys
from pathlib import Path

import h5py
import networkx as nx  # noqa: F401  (the pickled tree is a networkx graph)
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "external/perivascular-peristalsis/analytics"))
import pvs_network_netflow as pn

DOFS = np.load(HERE / "results/tree_20cycles_fixed/tree_dofs.npz")
WAVES = {  # the paper's Sect. IV C values (Table II)
    "vasomotion": {"eps": 0.1, "f": 0.1, "lam": 4.0},
    "heartbeat": {"eps": 0.01, "f": 10.0, "lam": 100.0},
}
RUNS = {  # run dir, wave, n_cycles (conv_study.py: 100+ steps per heartbeat converged)
    "vasomotion": ("tree_vaso", "vasomotion", 4),
    "heartbeat": ("tree_card_conv400", "heartbeat", 6),
    "heartbeat_long": (
        "tree_card100_long",
        "heartbeat",
        310,
    ),  # eX3 (ex3/run.sbatch), 31 s
}


def tree():
    edges = [tuple(e) for e in DOFS["edges"]]
    r_o, r_e, L = DOFS["radius"], DOFS["radius2"], DOFS["length"]
    children = {}
    for i, (u, v) in enumerate(edges):
        children.setdefault(u, []).append(i)
    junctions = [
        (i, *children[v])
        for i, (u, v) in enumerate(edges)
        if len(children.get(v, [])) == 2
    ]
    leaves = [i for i, (u, v) in enumerate(edges) if v not in children]
    parent = {c: i for i, (u, v) in enumerate(edges) for c in children.get(v, [])}
    paths = []
    for leaf in leaves:
        p = [leaf]
        while p[0] in parent:
            p.insert(0, parent[p[0]])
        paths.append(p)
    return edges, r_o, r_e, L, junctions, paths


def estimate(wave, gamma_on=True):
    """<Q'_n> per element (mm^3/s) for one travelling wave."""
    edges, r_o, r_e, L, junctions, paths = tree()
    w = WAVES[wave]
    k, omega = 2 * np.pi / w["lam"], 2 * np.pi * w["f"]
    ell = k * L
    beta = r_e / r_o
    R = np.array([pn._R(b) for b in beta])
    D = np.array([pn._delta(b) for b in beta])
    g = (r_o / r_o[0]) ** 2 if gamma_on else np.ones(len(r_o))
    n = len(edges)
    z = 1j
    # Eq. (38) at the junctions and Eq. (40) along every root-to-end path
    A = np.zeros((n, n), complex)
    b = np.zeros(n, complex)
    for row, (i, j, kk) in enumerate(junctions):
        A[row, i] = g[i] * np.exp(z * ell[i]) / (R[i] * ell[i])
        A[row, j] = -g[j] / (R[j] * ell[j])
        A[row, kk] = -g[kk] / (R[kk] * ell[kk])
        b[row] = (
            g[i] * pn._xi(ell[i])
            - g[j] * pn._xi(-ell[j])
            - g[kk] * pn._xi(-ell[kk])
            + z * (g[j] + g[kk] - g[i])
        )
    for m, path in enumerate(paths):
        x = 0.0
        for e in path:
            A[len(junctions) + m, e] = np.exp(-z * x) / g[e]
            x += ell[e]
    P = np.linalg.solve(A, b)
    # Eq. (39) at the junctions and Eq. (41) along the paths
    A2 = np.zeros((n, n))
    b2 = np.zeros(n)
    for row, (i, j, kk) in enumerate(junctions):
        A2[row, i] = g[i] / (R[i] * ell[i])
        A2[row, j] = -g[j] / (R[j] * ell[j])
        A2[row, kk] = -g[kk] / (R[kk] * ell[kk])
        b2[row] = (
            g[i] * D[i] * pn._alpha(ell[i], P[i], R[i])
            - g[j] * D[j] * pn._alpha(ell[j], P[j], R[j])
            - g[kk] * D[kk] * pn._alpha(ell[kk], P[kk], R[kk])
        )
    for m, path in enumerate(paths):
        for e in path:
            A2[len(junctions) + m, e] = 1.0 / g[e]
    dP = np.linalg.solve(A2, b2)
    Q1 = np.array([pn.avg_Q_1_n(P[i], dP[i], ell[i], R[i], D[i]) for i in range(n)])
    return (2 * np.pi * w["eps"] ** 2 * omega / k) * r_o**2 * Q1, (
        P,
        dP,
        Q1,
        junctions,
        paths,
        R,
        ell,
    )


def check_published():
    """With gamma = 1 this solver must reproduce the published one."""
    _, _, Q1, junctions, paths, _R, ell = estimate("vasomotion", gamma_on=False)[1]
    beta = DOFS["radius2"] / DOFS["radius"]
    # the published solver numbers junction rows by the mother edge; give it
    # a tree whose internal edges come first (breadth-first, as ours)
    _, _, Q1_pub = pn.solve_bifurcating_tree(junctions, paths, list(beta), list(ell))
    return float(np.max(np.abs(Q1 - Q1_pub)))


def edge_flux(run):
    """Per-edge mean flux (mm^3/s) for every saved step, and the step count."""
    de = DOFS["dof_edge"]
    ne = int(de.max()) + 1
    cnt = np.bincount(de, minlength=ne)
    h5 = next((HERE / "results" / run / "results/interacting/sols").glob("q_*.h5"))
    with h5py.File(h5, "r") as f:
        keys = sorted(
            (k for k in f["q"] if k.startswith("vector_")), key=lambda s: int(s[7:])
        )
        Q = np.array(
            [
                np.bincount(de, weights=f[f"q/{k}"][:].ravel(), minlength=ne) / cnt
                for k in keys
            ]
        )
    return Q


def forcing_times(n_saved, T):
    """Forcing time of every saved solution. graphnics' time_stepping_stokes
    returns t_steps solutions (the zero initial state first); the script
    saves all but that first one (qps[1:]), so t_steps = n_saved + 1. The
    solution of step k sees the forcing at dt (k = 1) or 2 dt + (k - 2) s,
    with dt = T / t_steps and s = (T - dt) / (t_steps - 2)."""
    t_steps = n_saved + 1
    dt = T / t_steps
    s = (T - dt) / (t_steps - 2)
    return np.r_[dt, 2 * dt + s * np.arange(t_steps - 2)], dt, s


def net_over_periods(Q, f, n_cycles, periods):
    """Mean net flux per edge over the last `periods` whole forcing periods."""
    n = Q.shape[0]
    tf, dt, s = forcing_times(n, n_cycles / f)
    g = np.vstack(
        [
            np.zeros(Q.shape[1]),
            np.cumsum(0.5 * (Q[1:] + Q[:-1]) * np.diff(tf)[:, None], axis=0),
        ]
    )
    t1 = tf[-1]
    t0 = t1 - periods / f
    vol = np.array(
        [
            np.interp(t1, tf, g[:, e]) - np.interp(t0, tf, g[:, e])
            for e in range(Q.shape[1])
        ]
    )
    return vol * (dt / s) / (periods / f), tf, g * (dt / s)


def main():
    out = {"check_gamma1_vs_published": check_published()}
    _edges, _r_o, _r_e, _L, _junctions, _paths = tree()
    for wave in WAVES:
        est, _ = estimate(wave)
        out[f"est_{wave}"] = est
    for name, (run, wave, ncyc) in RUNS.items():
        if not list(
            (HERE / "results" / run / "results/interacting").glob("netflow_*.png")
        ):
            continue  # not finished (the script writes this plot last)
        try:
            Q = edge_flux(run)
        except StopIteration:
            continue
        f = WAVES[wave]["f"]
        periods = (
            2 if wave == "vasomotion" else min(10, ncyc - 2)
        )  # skip the start-up transient
        net, tf, cum = net_over_periods(Q, f, ncyc, periods)
        out[f"sim_{name}"] = net
        out[f"t_{name}"] = tf
        out[f"cumroot_{name}"] = cum[:, 0]
        out[f"qroot_{name}"] = Q[:, 0]
        out[f"amp_{name}"] = float(Q[-int(len(Q) / ncyc * periods) :, 0].ptp())
    np.savez_compressed(HERE / "results/net_compare.npz", **out)
    nl = 1e3  # mm^3/s -> nL/s
    print(
        f"gamma = 1 solver vs the published solver: max |dQ1| = {out['check_gamma1_vs_published']:.2e}"
    )
    for wave in WAVES:
        print(f"estimate {wave}: root net flow {nl * out[f'est_{wave}'][0]:.4g} nL/s")
    for name in RUNS:
        if f"sim_{name}" in out:
            wave = RUNS[name][1]
            sim, est = out[f"sim_{name}"], out[f"est_{wave}"]
            rel = np.abs(sim - est) / np.abs(est).max()
            print(
                f"simulation {name}: root {nl * sim[0]:.4g} nL/s (estimate {nl * est[0]:.4g}); "
                f"per edge |sim - est| / max|est|: median {np.median(rel):.3f}, max {rel.max():.3f}; "
                f"root flux peak-to-peak {nl * out[f'amp_{name}']:.4g} nL/s"
            )
    summary = {
        k: (
            v.tolist()
            if isinstance(v, np.ndarray) and v.ndim == 1 and v.size < 100
            else v
        )
        for k, v in out.items()
        if not k.startswith(("t_", "cumroot_", "qroot_"))
    }
    (HERE / "results/net_compare.json").write_text(
        json.dumps(summary, default=float, indent=1)
    )


if __name__ == "__main__":
    main()

"""Curves for the shuffle card: the first N shuffles of
braak_permutation.py (hemispheric units, rng seed 0, the same construction),
re-run with the entorhinal (Braak I) and stage VI mean concentration saved,
plus the clinical pattern and the uniform 0.40 run. Each re-run's Braak I
onset is checked against the stored permutation test
(results/braak_permutation_hemispheric.npz, null[:N, 0]).

Usage: python braak_shuffle_curves.py <graphml> [N]
"""

import sys

import door_run as D
import numpy as np

C = D.C


def main():
    graphml = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    C.GRAPHML = D.closed_copy(graphml, "results")
    C.parse_graphml = D.normalised_parser(C.parse_graphml)
    net = C.build_network()
    reg = list(net["reg"])
    t = np.linspace(0.0, C.T_MAX, C.N_T)
    lam0, _ = D.braak_lambda(net)
    cap = C.capacity()
    stage = net["stage"]

    # the permutation construction of braak_permutation.py, hemispheric units
    uniq = sorted(set(reg), key=str)
    hemi_nodes = {u: {} for u in uniq}
    for i, r in enumerate(reg):
        hemi_nodes[r].setdefault(r[1], []).append(i)
    hemi_nodes = {
        u: {h: np.array(v) for h, v in d.items()} for u, d in hemi_nodes.items()
    }
    val = np.array(
        [lam0[np.concatenate(list(hemi_nodes[u].values()))].mean() for u in uniq]
    )
    hval = {
        u: {h: float(lam0[ix].mean()) for h, ix in hemi_nodes[u].items()} for u in uniq
    }

    def curves(lam):
        P, _ = C.run_full(net, lam, t)
        on = D.stage_onsets(P, net, t)
        return P[stage == 1].mean(0) / cap, P[stage == 6].mean(0) / cap, on[0]

    real = curves(lam0)
    uni = curves(np.full(net["N"], D.REF * C.MU))
    rng = np.random.default_rng(0)
    c1, c6, on1 = [], [], []
    for j in range(n):
        perm = rng.permutation(len(uniq))
        lam_p = np.empty_like(lam0)
        for k, u in enumerate(uniq):
            src = uniq[perm[k]]
            for h, ix in hemi_nodes[u].items():
                lam_p[ix] = hval[src].get(h, val[perm[k]])
        a, b, o = curves(lam_p)
        c1.append(a)
        c6.append(b)
        on1.append(o)
        if (j + 1) % 20 == 0:
            print(f"{j + 1}/{n}", flush=True)
    on1 = np.array(on1)
    ref = np.load("results/braak_permutation_hemispheric.npz")["null"][:n, 0]
    dev = float(np.max(np.abs(on1 - ref)))
    print(
        f"{n} shuffles re-run; Braak I onset vs the stored test: max |diff| "
        f"{dev:.2e} yr; clinical {real[2]:.2f}, uniform {uni[2]:.2f}, "
        f"shuffles {on1.min():.2f}-{on1.max():.2f} (median {np.median(on1):.2f})"
    )
    np.savez_compressed(
        "results/braak_shuffle_curves.npz",
        t=t,
        c1=np.array(c1, dtype=np.float32),
        c6=np.array(c6, dtype=np.float32),
        on1=on1,
        real_c1=real[0],
        real_c6=real[1],
        uni_c1=uni[0],
        uni_c6=uni[1],
        n_total=1000,
    )


if __name__ == "__main__":
    main()

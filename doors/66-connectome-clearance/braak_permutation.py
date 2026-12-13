"""The paper's spatial shuffle test (permutation_test.py, SI S17, Figs.
S10-S11) applied to the door's synthetic Braak-stage pattern (door_run.py:
the published model, the public group-average connectome, the six stage
averages scaled to the reference mean 0.40 lambda_crit).

As in permutation_test.py: the pattern's per-region clearance values are
permuted across regions N times (the same values, only which region holds
which value changes; no rescaling), each permutation is simulated, and the
pattern's Braak-stage onsets are placed within the permutation distribution;
the clearance a permutation puts at the entorhinal seed is related to the
onset it produces.
  hemispheric  every hemispheric region is a unit (Fig. S10)
  bilateral    left and right of a structure move together (Fig. S11)

Paper (reference subjects, measured maps): the permutations advance onset by
a median 2.9 yr (bilateral 2.7); the measured map delays onset more than 98 %
of its permutations at the median subject (bilateral 92 %); seed clearance vs
onset across permutations r = 0.93.

Usage: python braak_permutation.py <graphml> <hemispheric|bilateral> [n]
"""

import sys

import door_run as D
import numpy as np

C = D.C


def main():
    graphml, unit = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    C.GRAPHML = D.closed_copy(graphml, "results")
    C.parse_graphml = D.normalised_parser(C.parse_graphml)
    net = C.build_network()
    reg = list(net["reg"])
    t = np.linspace(0.0, C.T_MAX, C.N_T)
    lam0, _ = D.braak_lambda(net)

    unit_of = (lambda r: r[0]) if unit == "bilateral" else (lambda r: r)
    uniq = sorted({unit_of(r) for r in reg}, key=str)
    hemi_nodes = {u: {} for u in uniq}
    for i, r in enumerate(reg):
        hemi_nodes[unit_of(r)].setdefault(r[1], []).append(i)
    hemi_nodes = {
        u: {h: np.array(v) for h, v in d.items()} for u, d in hemi_nodes.items()
    }
    val = np.array(
        [lam0[np.concatenate(list(hemi_nodes[u].values()))].mean() for u in uniq]
    )
    hval = {
        u: {h: float(lam0[ix].mean()) for h, ix in hemi_nodes[u].items()} for u in uniq
    }
    seeds = [k for k, u in enumerate(uniq) if "entorhinal" in str(u).lower()]

    def onsets(lam):
        P, _ = C.run_full(net, lam, t)
        return D.stage_onsets(P, net, t)

    real = onsets(lam0)
    uni = onsets(np.full(net["N"], D.REF * C.MU))
    rng = np.random.default_rng(0)
    null, seed_val, means = [], [], []
    for j in range(n):
        perm = rng.permutation(len(uniq))
        lam_p = np.empty_like(lam0)
        for k, u in enumerate(uniq):
            src = uniq[perm[k]]
            for h, ix in hemi_nodes[u].items():
                lam_p[ix] = hval[src].get(h, val[perm[k]])
        null.append(onsets(lam_p))
        seed_val.append(np.mean([val[perm[k]] for k in seeds]))
        means.append(lam_p.mean())
        if (j + 1) % 100 == 0:
            print(f"[{unit}] {j + 1}/{n}", flush=True)
    null, seed_val, means = np.array(null), np.array(seed_val), np.array(means)
    n1 = null[:, 0]
    frac = np.mean(n1 < real[0])
    r = np.corrcoef(seed_val, n1)[0, 1]
    print(
        f"[{unit}] {len(uniq)} units, {n} permutations; uniform 0.40: Braak I {uni[0]:.2f} yr; "
        f"synthetic pattern: Braak I {real[0]:.2f} yr"
    )
    print(
        f"[{unit}] permutations: Braak I median {np.median(n1):.2f} yr "
        f"(IQR {np.percentile(n1, 25):.2f}-{np.percentile(n1, 75):.2f}); "
        f"pattern minus permutation median {real[0] - np.median(n1):+.2f} yr; "
        f"pattern delays onset more than {100 * frac:.1f} % of permutations; "
        f"seed clearance vs onset r = {r:.2f}; "
        f"permuted node means {means.min() / C.MU:.3f}-{means.max() / C.MU:.3f} lambda_crit"
    )
    np.savez_compressed(
        f"results/braak_permutation_{unit}.npz",
        real=real,
        uniform=uni,
        null=null,
        seed_val=seed_val,
        means=means,
        units=np.array([str(u) for u in uniq]),
    )


if __name__ == "__main__":
    main()

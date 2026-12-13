"""The clearance field for the decay frames: the
published model's lambda_i(t) (simulation_core.run_full, Eq. 1b: "a
reduction in the local clearance rate in the presence of misfolded
proteins"), for the uniform reference (0.40 lambda_crit at every node) and
the clinical pattern (the six Braak-stage averages at the same mean).

Writes results/decay_runs.npz: t, P and LAM (node x time, float32) per run,
and the entorhinal (stage I) and stage VI means of both.

Usage: python decay_runs.py <graphml>
"""

import sys

import door_run as D
import numpy as np

C = D.C


def main():
    C.GRAPHML = D.closed_copy(sys.argv[1], "results")
    C.parse_graphml = D.normalised_parser(C.parse_graphml)
    net = C.build_network()
    t = np.linspace(0.0, C.T_MAX, C.N_T)
    st = net["stage"]
    lam_b, _ = D.braak_lambda(net)
    out = {"t": t, "capacity": C.capacity(), "stage": st, "coords": net["coords"]}
    for key, lam0 in (("uni", np.full(net["N"], D.REF * C.MU)), ("cli", lam_b)):
        P, LAM = C.run_full(net, lam0, t)
        out[f"P_{key}"] = P.astype(np.float32)
        out[f"LAM_{key}"] = LAM.astype(np.float32)
        for s in (1, 6):
            out[f"lam{s}_{key}"] = LAM[st == s].mean(0)
            out[f"p{s}_{key}"] = P[st == s].mean(0) / C.capacity()
        half = [
            t[np.argmax(LAM[st == s].mean(0) <= 0.5 * LAM[st == s, 0].mean())]
            for s in (1, 6)
        ]
        print(
            f"[decay] {key}: lambda0 {lam0.min():.3f}-{lam0.max():.3f} per year; "
            f"mean clearance halves at {half[0]:.1f} yr (entorhinal), "
            f"{half[1]:.1f} yr (stage VI); whole-brain mean at 20/30/40 yr: "
            + ", ".join(
                f"{LAM[:, np.argmin(abs(t - y))].mean():.3f}" for y in (20, 30, 40)
            )
        )
    np.savez_compressed("results/decay_runs.npz", **out)


if __name__ == "__main__":
    main()

"""Membrane potential traces at x = 200 um (the paper's Fig. 7 position).

Reads a run's membrane_potential.h5 (vertex values on the membrane mesh, one
vector per step) and writes the mean over the membrane of axon A (the central
axon) and of one stimulated neighbour, in the slice of vertices nearest to
x = 200 um, to <out>.npz; prints a summary.

Usage: python traces.py <res_0 dir> <out.npz>
"""

import sys

import h5py
import numpy as np

X0 = 200e-6  # m


def main():
    src, out = sys.argv[1], sys.argv[2]
    with h5py.File(src + "/membrane_potential.h5", "r") as f:
        xyz = f["Mesh/0/mesh/geometry"][:]
        keys = sorted(f["VisualisationVector"].keys(), key=int)
        # the slice of membrane vertices nearest to x = 200 um
        xs = np.unique(np.round(xyz[:, 0], 12))
        xk = xs[np.argmin(abs(xs - X0))]
        sl = np.where(abs(xyz[:, 0] - xk) < 1e-12)[0]
        yz = xyz[sl, 1:]
        c = yz.mean(axis=0)  # bundle centre = centre of axon A
        r = np.max(abs(yz - c), axis=1)  # square "radius" from the centre
        a_idx = sl[r <= np.sort(np.unique(np.round(r, 12)))[0] + 1e-9]
        # a neighbour: the vertices farthest from the centre along +y
        nb = sl[(yz[:, 1] - c[1]) > 0.5 * (yz[:, 1] - c[1]).max()]
        vals_a, vals_n = [], []
        for k in keys:
            v = f["VisualisationVector/" + k][:, 0]
            vals_a.append(v[a_idx].mean())
            vals_n.append(v[nb].mean())
    dt = 1e-4
    t = np.arange(len(keys)) * dt * 1e3  # ms
    a = np.array(vals_a) * 1e3  # mV
    n = np.array(vals_n) * 1e3
    np.savez(out, t_ms=t, axonA_mV=a, neighbour_mV=n, x_um=xk * 1e6)
    print(
        f"slice x = {xk * 1e6:.2f} um, {len(a_idx)} vertices on axon A, "
        f"{len(nb)} on the neighbour"
    )
    print(
        f"axon A: start {a[0]:.2f}, min {a.min():.2f} at {t[a.argmin()]:.2f} ms, max {a.max():.2f} at {t[a.argmax()]:.2f} ms, end {a[-1]:.2f} mV"
    )
    for t0 in (10, 20, 30, 40, 50):
        i = min(round(t0 / (dt * 1e3)), len(t) - 1)
        print(f"  t = {t[i]:4.1f} ms: axon A {a[i]:.2f} mV, neighbour {n[i]:.2f} mV")
    print(
        "neighbour: max {:.2f} mV (spikes at {} ms)".format(
            n.max(),
            np.round(
                t[1:-1][(n[1:-1] > 0) & (n[1:-1] >= n[:-2]) & (n[1:-1] >= n[2:])], 1
            ),
        )
    )


if __name__ == "__main__":
    main()

"""Net and oscillatory flow at every boundary end of the cortical network runs
(cortex_run.py output), integrated over exactly one forcing period.

graphnics' time_stepping_stokes (@ c8ec30e) steps with dt = T / t_steps but
advances the forcing time over np.linspace(dt, T, t_steps - 1), i.e. by
s = (T - dt) / (t_steps - 2) per step (the solution of step k >= 2 sees the
forcing at 2 dt + (k - 2) s). A window of tsteps_per_cycle saved steps is then
slightly more than one forcing period (1 + 1/(t_steps - 2) periods: 0.16 % at
25 x 25 steps), which alone shows up as a net volume of about pi x 0.16 % =
0.5 % of the volume moved in and out, at every end alike. Here each end's
flux is integrated over exactly one period of the forcing time instead.

Usage: python3 cortex_net.py results/cortex/cortex_labels.npz [...swapped.npz]
"""

import sys

import numpy as np


def forcing_times(n, T):
    dt = T / n
    s = (T - dt) / (n - 2)
    return np.r_[0.0, dt, 2 * dt + s * np.arange(n - 2)], dt, s


def period_volume(row, tf, t0, t1):
    g = np.r_[0.0, np.cumsum(0.5 * (row[1:] + row[:-1]) * np.diff(tf))]
    return np.interp(t1, tf, g) - np.interp(t0, tf, g)


def main():
    for path in sys.argv[1:]:
        d = np.load(path)
        q, bt = d["inflow"].astype(float), d["bnd_type"]
        freq, steps = float(d["freq"]), int(d["steps"])
        tf, dt, s = forcing_times(q.shape[1], steps / freq)
        t1 = tf[-1]
        t0 = t1 - 1 / freq
        w = dt / s  # solver time per unit of forcing time
        net = np.array([period_volume(r, tf, t0, t1) for r in q]) * w
        vin = np.array([period_volume(np.clip(r, 0, None), tf, t0, t1) for r in q]) * w
        print(f"{path}: total net over all ends {net.sum():+.2e} mm^3 per period")
        for ty, name in (
            (3, "pulsating"),
            (1, "label 1"),
            (2, "label 2"),
            (0, "capillary"),
        ):
            m = bt == ty
            if not m.any():
                continue
            amp = q[m][:, -steps:].max(axis=1) - q[m][:, -steps:].min(axis=1)
            r = np.abs(net[m]) / np.maximum(vin[m], 1e-30)
            print(
                f"  {name:9s} ends {m.sum():3d}: volume in per period {vin[m].sum():.2e} mm^3, "
                f"net {net[m].sum():+.2e} mm^3, |net| / in median {np.median(r):.1e} "
                f"(max {r.max():.1e}), median peak-to-peak flux {np.median(amp):.2e} mm^3/s"
            )


if __name__ == "__main__":
    main()

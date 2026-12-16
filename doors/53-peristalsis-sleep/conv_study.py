"""The heartbeat net flow's dependence on the time step.

For each heartbeat-only tree run, the root's net flow (nL/s) and every
vessel's, two ways:
  exact   integrated over whole forcing periods (net_compare.py: the forcing
          time graphnics actually applies, saved = qps[1:]);
  window  the last tsteps_per_cycle saved steps times dt, as the script's own
          netflow measure does (t = arange * dt).
The exact value's change with n (steps per heartbeat) separates time-step
error from the window artefact (~pi / (n_total - 2) of the volume moved).

Usage: python conv_study.py
"""

import net_compare as nc
import numpy as np

RUNS = [
    ("tree_card_conv50", 50, 6),
    ("tree_card100", 100, 20),
    ("tree_card_conv200", 200, 6),
    ("tree_card_conv400", 400, 6),
]


def main():
    est = nc.estimate("heartbeat")[0]
    print(f"estimate: root {1e3 * est[0]:.4f} nL/s")
    rows = []
    for run, spc, ncyc in RUNS:
        try:
            Q = nc.edge_flux(run)
        except StopIteration:
            continue
        net, _, _ = nc.net_over_periods(Q, 10.0, ncyc, 2)
        T = ncyc / 10.0
        dt = T / (Q.shape[0] + 1)
        win = Q[-spc:, 0].sum() * dt / 0.1
        rel = np.median(np.abs(net - est) / np.abs(est))
        rows.append((spc, 1e3 * net[0], 1e3 * win, rel))
        print(
            f"{spc:4d} steps/beat: root exact {1e3 * net[0]:+.4f}, window {1e3 * win:+.4f} nL/s; "
            f"per vessel median |sim - est| / est {rel:.2f}"
        )
    np.savez_compressed(
        nc.HERE / "results/conv_study.npz", rows=np.array(rows), est_root=est[0]
    )


if __name__ == "__main__":
    main()

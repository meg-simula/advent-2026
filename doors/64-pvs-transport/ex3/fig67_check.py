"""Figs. 6-7 test job checks (run in the repo's env, repo root):
1. the dilated-PVS peristaltic flows: mean and max net velocity, against the
   paper's 0.19 (cardiac) and 2.30 um/s (strong vasomotion) means, with the
   control fields' values printed beside them (paper 1.05 / 12.87);
2. the output test: xmastest-modelA (modelA's configuration for 3 steps)
   against the first 3 saved steps of the earlier modelA run, artery and SAS.
"""

import h5py
import numpy as np

B = "results/pvs_flow_peristaltic/"
for name in (
    "cardiac_pvs_oscillation",
    "cardiac_pvs_oscillation_enlarged",
    "vasomotion-strong",
    "vasomotion-strong-enlarged",
):
    with h5py.File(B + name + "/pvs_u.h5", "r") as h:
        g = h["u/u_0"]
        u = np.abs(g["vector"][:, 0])
    print(f"{name:36s} mean |u| {u.mean() * 1e6:7.3f} um/s  max {u.max() * 1e6:7.3f}")

worst = 0.0
for part in ("artery", "sas"):
    with (
        h5py.File(f"results/xmastest-modelA/xmastest-modelA_{part}.h5", "r") as a,
        h5py.File(f"results/modelA/modelA_{part}.h5", "r") as b,
    ):
        for s in (1, 2, 3):
            va = a[f"c/c_{s}/vector"][:, 0]
            vb = b[f"c/c_{s}/vector"][:, 0]
            d = np.abs(va - vb).max() / max(np.abs(vb).max(), 1e-30)
            worst = max(worst, d)
            print(f"{part} step {s}: max rel diff {d:.2e} (max {np.abs(vb).max():.3e})")
print("OUTPUT TEST", "PASS" if worst < 1e-6 else "FAIL", f"(worst {worst:.2e})")
if worst >= 1e-6:
    raise SystemExit(1)  # the main job waits on this (afterok)

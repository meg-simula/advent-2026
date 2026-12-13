"""Easy test cases (easy.py): a sheet, one row per case: the two
snapshots, and the flow each solver finds (speed in mako, arrows on a regular
grid, length proportional to speed), with the true flow named.

Usage: python easy_sheet.py <results/easy> <out.png>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import seaborn as sns

GOLD = matplotlib.colors.LinearSegmentedColormap.from_list(
    "gold",
    ["#1a1206", "#4a3112", "#87581c", "#c08a2c", "#e3b955", "#f3dc9a", "#fbf3dc"],
)
MAKO = sns.color_palette("mako", as_cmap=True)
TITLES = {
    "bump": "bump carried by a flow (the chapter's case)",
    "edge": "tracer from two edges, carried by a flow",
    "edge_fast": "tracer from two edges, no flow, diffusion ×3.5",
    "edge_clear": "tracer from two edges, no flow, clearance",
    "edge_both": "tracer from two edges, no flow, diffusion ×3.5 and clearance",
}


def main(root, out):
    root = Path(root)
    metrics = json.loads((root / "metrics.json").read_text())
    cases = [c for c in TITLES if (root / c).exists()]
    fig, axes = plt.subplots(len(cases), 4, figsize=(13, 3.4 * len(cases)))
    fig.patch.set_facecolor("black")
    g = np.linspace(0.04, 0.96, 12)
    gx, gy = np.meshgrid(g, g)
    for i, case in enumerate(cases):
        z = np.load(root / case / "paper" / "fields.npz")
        tri = mtri.Triangulation(z["xy"][:, 0], z["xy"][:, 1], z["tri"])
        true = metrics[f"{case}/paper"]["true_flow"]
        panels = [("snapshot 1", z["c0"], None), ("snapshot 2", z["c1"], None)]
        for solver in ("paper", "chapter"):
            zz = np.load(root / case / solver / "fields.npz")
            m = metrics[f"{case}/{solver}"]
            fx, fy = m["mean_flow_where_gradient"]
            panels.append(
                (
                    (
                        f"{solver}'s solver, {m['evaluations']} evaluations\n"
                        f"mean where c varies ({fx:.3f}, {fy:.3f})"
                    ),
                    None,
                    zz["phi"],
                )
            )
        smax = max(np.linalg.norm(p[2], axis=1).max() for p in panels[2:]) or 1.0
        for j, (title, c, phi) in enumerate(panels):
            ax = axes[i, j]
            ax.set_facecolor("black")
            if c is not None:
                ax.tripcolor(tri, c, cmap=GOLD, vmin=0, vmax=max(1.0, c.max()))
            else:
                sp = np.linalg.norm(phi, axis=1)
                ax.tripcolor(tri, sp, cmap=MAKO, vmin=0, vmax=smax)
                u = mtri.LinearTriInterpolator(tri, phi[:, 0])(gx, gy)
                v = mtri.LinearTriInterpolator(tri, phi[:, 1])(gx, gy)
                ax.quiver(gx, gy, u, v, color="white", scale=smax * 14, width=0.006)
            ax.set_title(title, color="#dddddd", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        flow = "no flow" if not any(true) else f"true flow ({true[0]}, {true[1]})"
        axes[i, 0].set_ylabel(f"{TITLES[case]}\n{flow}", color="#f0f0f0", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=90, facecolor="black")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

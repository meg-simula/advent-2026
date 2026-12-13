"""The twin's tracer in the brain over time: the integral of c over the mesh
(exact for the linear elements: each cell's volume times the mean of its four
vertex values), in total and per region (1 grey matter, 2 white matter,
3 brain stem), from the data run's snapshots and hourly states.

Usage: python amounts.py <data dir> <out.png> [<out.json>]
  <data dir>: twin.py --data-only output (c0_obs.h5 at 6 h, c_data_<k>.h5 at
  6 + k h, c1_obs at 24 h, c2_obs at 48 h)
"""

import json
import sys
from pathlib import Path

import fields
import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

T1 = 6.0  # h, snapshot 1
# the paper's measured tracer in the brain, all subjects (Results: 0.116, 0.125
# and 0.068 mmol at ~6, 24 and 48 h), relative to 24 h
PAPER = {6.0: 0.116 / 0.125, 24.0: 1.0, 48.0: 0.068 / 0.125}
RISE, FALL = 4.5, 36.0  # twin.py's surface curve (h)
EMBER, GOLD = "#ff5802", "#f1b52f"  # tracer in the brain, in the fluid


def surface(t, rise=RISE, fall=FALL):
    peak = np.log(fall / rise) * rise * fall / (fall - rise)
    top = np.exp(-peak / fall) - np.exp(-peak / rise)
    return (np.exp(-t / fall) - np.exp(-t / rise)) / top


def main(data, out_png, out_json=None):
    data = Path(data)
    X, T = fields.mesh()
    P = X[T]
    vol = (
        np.abs(
            np.einsum(
                "ij,ij->i",
                P[:, 1] - P[:, 0],
                np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]),
            )
        )
        / 6.0
    )
    with h5py.File(fields.MESH, "r") as f:
        sub = f["subdomains"]["values"][:]
    files = {T1: data / "c0_obs.h5"}
    for f in data.glob("c_data_*.h5"):
        files[T1 + float(f.stem.split("_")[-1])] = f
    rows = []
    for t in sorted(files):
        c = np.asarray(fields.vertex_values(files[t], T)).reshape(len(X), -1)[:, 0]
        cell = vol * c[T].mean(axis=1)
        rows.append(
            {
                "t": t,
                "total": float(cell.sum()),
                **{f"region_{r}": float(cell[sub == r].sum()) for r in (1, 2, 3)},
            }
        )
    rows.insert(
        0, {"t": 0.0, "total": 0.0, "region_1": 0.0, "region_2": 0.0, "region_3": 0.0}
    )
    t = np.array([r["t"] for r in rows])
    tot = np.array([r["total"] for r in rows])
    ref = float(np.interp(24.0, t, tot))
    if out_json:
        Path(out_json).write_text(json.dumps({"rows": rows, "at_24h": ref}, indent=2))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
    fig, ax = plt.subplots(figsize=(13, 6), facecolor="black")
    ax.set_facecolor("black")
    ts = np.linspace(0, 48, 400)
    ax.plot(
        ts,
        surface(ts),
        color=GOLD,
        lw=2.5,
        label="tracer at the brain's surface (the data's boundary)",
    )
    ax.plot(
        t,
        tot / ref,
        color=EMBER,
        lw=3.5,
        label="tracer in the brain (twin), relative to 24 h",
    )
    for r, ls, name in ((1, "--", "grey matter"), (2, ":", "white matter")):
        v = np.array([row[f"region_{r}"] for row in rows])
        ax.plot(
            t,
            v / ref,
            color=EMBER,
            lw=1.8,
            ls=ls,
            alpha=0.8,
            label=f"  of which {name}",
        )
    ax.plot(
        list(PAPER),
        list(PAPER.values()),
        "o",
        ms=11,
        color="white",
        mec="black",
        label="the paper's data (all subjects), relative to 24 h",
    )
    for x in (6, 24, 48):
        ax.axvline(x, color="#444444", lw=1, zorder=0)
    ax.set_xlim(0, 49)
    ax.set_ylim(0, None)
    ax.set_xticks([0, 6, 12, 18, 24, 30, 36, 42, 48])
    ax.set_xlabel("hours after injection", color="#cccccc")
    ax.set_ylabel("relative amount", color="#cccccc")
    ax.tick_params(colors="#bbbbbb")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("bottom", "left"):
        ax.spines[s].set_color("#666666")
    leg = ax.legend(
        frameon=False, fontsize=12, loc="upper left", bbox_to_anchor=(1.01, 1.0)
    )
    for txt in leg.get_texts():
        txt.set_color("#dddddd")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, facecolor="black")
    print(
        json.dumps(
            {
                "at": {
                    k: round(float(np.interp(k, t, tot / ref)), 3) for k in (6, 24, 48)
                }
            }
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])

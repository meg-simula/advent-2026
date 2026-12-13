"""Calibrating the twin's surface curve: for each candidate (rise, fall), the
tracer in the brain over time (snap_stats.json from a data run, relative to
24 h) against the paper's measured amounts (all subjects: 0.116, 0.125 and
0.068 mmol at ~6, 24 and 48 h), and the misfit at 6 and 48 h.

Usage: python calibrate.py <out.png> <run dir>:<rise>:<fall> [...]
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = {6.0: 0.116 / 0.125, 24.0: 1.0, 48.0: 0.068 / 0.125}
EMBERS = ["#ffb27a", "#ff7a23", "#d75821", "#8f3a20", "#5a2418"]


def surface(t, rise, fall):
    peak = np.log(fall / rise) * rise * fall / (fall - rise)
    top = np.exp(-peak / fall) - np.exp(-peak / rise)
    return (np.exp(-t / fall) - np.exp(-t / rise)) / top


def main(out, cases):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14})
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(12, 9), facecolor="black", sharex=True, height_ratios=(3, 2)
    )
    ts = np.linspace(0, 48, 400)
    report = []
    for (run, rise, fall), col in zip(cases, EMBERS):
        s = json.loads((Path(run) / "snap_stats.json").read_text())
        t = np.array([r["t"] for r in s["amounts"]])
        tot = np.array([r["total"] for r in s["amounts"]])
        ref = float(np.interp(24.0, t, tot))
        rel = {k: float(np.interp(k, t, tot)) / ref for k in PAPER}
        err = float(np.hypot(rel[6.0] - PAPER[6.0], rel[48.0] - PAPER[48.0]))
        peak = float(t[np.argmax(tot)])
        report.append(
            {
                "run": run,
                "rise": rise,
                "fall": fall,
                **{f"at_{k:g}h": round(v, 3) for k, v in rel.items()},
                "misfit": round(err, 3),
                "brain_peak_h": peak,
            }
        )
        lab = f"rise {rise:g} h, fall {fall:g} h: 6 h {rel[6.0]:.2f}, 48 h {rel[48.0]:.2f}"
        ax.plot(t[t >= 6], tot[t >= 6] / ref, color=col, lw=3, label=lab)
        bx.plot(ts, surface(ts, rise, fall), color=col, lw=2.5)
    ax.plot(
        list(PAPER),
        list(PAPER.values()),
        "o",
        ms=12,
        color="white",
        mec="black",
        label="the paper's data: 6 h 0.93, 48 h 0.54",
    )
    for a in (ax, bx):
        a.set_facecolor("black")
        for x in (6, 24, 48):
            a.axvline(x, color="#444444", lw=1, zorder=0)
        a.tick_params(colors="#bbbbbb")
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("bottom", "left"):
            a.spines[side].set_color("#666666")
    ax.set_ylabel("tracer in the brain,\nrelative to 24 h", color="#cccccc")
    bx.set_ylabel("tracer at the surface", color="#cccccc")
    bx.set_xlabel("hours after injection", color="#cccccc")
    bx.set_xticks([0, 6, 12, 18, 24, 30, 36, 42, 48])
    leg = ax.legend(
        frameon=False, fontsize=12, loc="upper left", bbox_to_anchor=(1.01, 1.0)
    )
    for txt in leg.get_texts():
        txt.set_color("#dddddd")
    fig.tight_layout()
    fig.savefig(out, dpi=100, facecolor="black")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    cases = [
        (c.split(":")[0], float(c.split(":")[1]), float(c.split(":")[2]))
        for c in sys.argv[2:]
    ]
    main(sys.argv[1], cases)

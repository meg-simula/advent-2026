"""An illustration (not a simulation) of beating cilia, for the door's
opening card that explains what cilia are. A row of cilia on a wall, each with
the classic two-phase beat: a fast power stroke, straight, sweeping in the
direction the fluid is pushed, and a slower recovery stroke, curled close to
the wall. Neighbours are shifted in phase, so the beat travels along the row
(a metachronal wave). A large arrow above shows the direction the fluid is
pushed. Labelled "illustration" in the frame.

Usage: python cilia_illustration.py <out dir> [n frames]
       (frames f0000.png ... and frames.json, phase "cilia", 1080 x 1080)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WALL = "#9da2a5"  # the ventricle wall grey of the 3D cards
CILIUM = "#e8d7ab"  # champagne, as the dorsal cilia region
FLUID_ARROW = "#79d6ae"  # mako green (the calendar's flow colours)
N_CILIA = 7
PERIOD = 1.2  # s of video per beat
POWER = 0.35  # fraction of the beat in the power stroke


def smooth(u):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(u, 0, 1))


def cilium(phase, n=40):
    """Points (x, y) of one cilium of unit length at beat phase 0..1: the
    angle along it runs from the base angle to the tip angle (degrees from
    the wall, 0 = pointing right)."""
    s = np.linspace(0, 1, n)
    if phase < POWER:  # power stroke: straight, sweeping from left to right
        u = smooth(phase / POWER)
        base = tip = 150 - 125 * u
    else:  # recovery: the base swings back first, the rest trails low
        u = (phase - POWER) / (1 - POWER)
        base = 25 + 125 * smooth(u / 0.8)
        tip = 25 - 17 * np.sin(np.pi * u) + 125 * smooth((u - 0.45) / 0.55)
    ang = np.radians(base + (tip - base) * s**0.8)
    dx, dy = np.cos(ang), np.sin(ang)
    x = np.concatenate([[0], np.cumsum(0.5 * (dx[1:] + dx[:-1]) * np.diff(s))])
    y = np.concatenate([[0], np.cumsum(0.5 * (dy[1:] + dy[:-1]) * np.diff(s))])
    return x, np.maximum(y, 0.0)


def frame(t, png):
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("black")
    ax.set_xlim(-1.5, 16.5)
    ax.set_ylim(-6.0, 12.0)
    ax.set_axis_off()
    # the wall: a band of cells
    ax.fill_between([-2, 17], -6.0, -0.15, color=WALL, alpha=0.55, lw=0)
    for k in range(9):
        ax.add_patch(
            plt.Rectangle(
                (-1.5 + 2.0 * k, -5.8),
                1.9,
                5.5,
                fill=False,
                ec="#6f7377",
                lw=1.5,
            )
        )
    # the cilia: metachronal wave (phase increases to the right)
    for k in range(N_CILIA):
        x0 = 1.6 + k * 2.2
        ph = (t / PERIOD - 0.07 * k) % 1.0
        x, y = cilium(ph)
        ax.plot(x0 + 4.0 * x, 4.0 * y, color=CILIUM, lw=6, solid_capstyle="round")
    # the push on the fluid
    ax.annotate(
        "",
        xy=(13.5, 7.2),
        xytext=(2.0, 7.2),
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 6,
            "color": FLUID_ARROW,
            "mutation_scale": 40,
        },
    )
    ax.text(
        7.75,
        7.9,
        "fluid pushed along the wall",
        color=FLUID_ARROW,
        fontsize=24,
        ha="center",
    )
    ax.text(
        7.75,
        -3.4,
        "cells of the ventricle wall",
        color="#d0d4d6",
        fontsize=22,
        ha="center",
    )
    ax.text(
        16.2, 11.4, "illustration", color="#8a8f93", fontsize=18, ha="right", va="top"
    )
    fig.savefig(png, facecolor="black")
    plt.close(fig)


def frames(out, n=90):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        frame(i / 30, out / f"f{i:04d}.png")
    info = [{"phase": "cilia"} for _ in range(n)]
    (out / "frames.json").write_text(json.dumps({"fps": 30, "frames": info}))
    print("wrote", n, "frames to", out)


if __name__ == "__main__":
    frames(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 90)

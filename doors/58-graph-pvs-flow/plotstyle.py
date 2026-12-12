"""One style for the door's trace plots: the net-volume card,
the three mechanism cards and the cortex card.

All plot text in DejaVu Sans: ticks 17 px, axis labels and direct labels
19 px; ticks light grey, axis labels a shade lighter, direct labels in the
colour of the line they name. Every plot starts at the same left edge
(LEFT) and leaves a right margin for the labels at the end of the lines, so
no label sits on a curve or a tick.
"""

LEFT, WIDTH = 0.14, 0.64  # figure fractions: the plot's left edge and width
TICK, LABEL = 17, 19  # px at 100 dpi
TICK_COL, LABEL_COL, SPINE_COL, ZERO_COL = "#bbbbbb", "#cccccc", "#888888", "#555555"
LEADER_PT = 2.2  # ~3 px label lines at 100 dpi


def style_axes(ax, xlabel, ylabel, xlim, ylim):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(SPINE_COL)
    ax.set_facecolor("black")
    ax.tick_params(colors=TICK_COL, labelsize=TICK)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axhline(0, color=ZERO_COL, lw=1)
    ax.set_xlabel(xlabel, color=LABEL_COL, fontsize=LABEL)
    ax.set_ylabel(ylabel, color=LABEL_COL, fontsize=LABEL)


def end_label(ax, x, y, text, color, alpha=1.0):
    """A direct label just right of a line's end (outside the plot)."""
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(12, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        color=color,
        fontsize=LABEL,
        alpha=alpha,
        annotation_clip=False,
        linespacing=1.15,
    )

"""A scale bar that lives in the 3D scene (so perspective treats it like the
tissue), plus the screen position for its label, which the video template
draws in the house font (DejaVu Sans) from frames.json.
"""

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkCoordinate


def add_scalebar(
    pl,
    start,
    direction,
    up,
    length: float = 1000.0,
    label_gap: float = 230.0,
    width: float = 2.5,
    color: str = "#cfcfcf",
):
    """Draw a plain bar of `length` (mesh units, nm) from `start` along
    `direction` (thin, light grey, no end caps). Returns the world point under
    which the label goes: `label_gap` away from the middle, opposite to `up`."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    u = np.asarray(up, float) / np.linalg.norm(up)
    a = np.asarray(start, float)
    b = a + length * d
    pl.add_mesh(pv.Line(a, b), color=color, line_width=width)
    return 0.5 * (a + b) - label_gap * u


def to_pixels(pl, point, height: int) -> list[float]:
    """World point -> (x, y) in image pixels (origin top left)."""
    c = vtkCoordinate()
    c.SetCoordinateSystemToWorld()
    c.SetValue(*map(float, point))
    x, y = c.GetComputedDoubleDisplayValue(pl.renderer)
    return [round(x, 1), round(height - y, 1)]

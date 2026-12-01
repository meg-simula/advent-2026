"""Check the eX3 render env: headless pyvista, the house fonts, ffmpeg x264."""

import shutil
import subprocess
import sys

import matplotlib
import numpy
import pyvista as pv
import vtk
from PIL import ImageFont

from compose_door import BOLD, FONT, MONO

print(
    "python",
    sys.version.split()[0],
    "pyvista",
    pv.__version__,
    "vtk",
    vtk.vtkVersion.GetVTKVersion(),
)
print("matplotlib", matplotlib.__version__, "numpy", numpy.__version__)
pv.OFF_SCREEN = True
p = pv.Plotter(off_screen=True, window_size=(320, 240))
p.add_mesh(pv.Sphere(), color="white")
img = p.screenshot(return_img=True)
p.close()
print("render", img.shape, "mean", float(img.mean()))
assert img.mean() > 1, "blank render"
for f in (FONT, BOLD, MONO):
    ImageFont.truetype(f, 20)
print("fonts ok")
ff = shutil.which("ffmpeg")
enc = subprocess.run(
    [ff, "-hide_banner", "-encoders"], capture_output=True, text=True, check=True
).stdout
print("ffmpeg", ff, "libx264" in enc)
assert "libx264" in enc

# the paper card (pdftoppm) and the eq_tex cards (LaTeX with arev)
import tempfile

import matplotlib.pyplot as plt

print("pdftoppm", shutil.which("pdftoppm"))
assert shutil.which("pdftoppm")
plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}\usepackage{arev}"
fig = plt.figure(figsize=(3, 1))
fig.text(0.1, 0.4, r"$\nabla \cdot \mathbf{u} = 0$", usetex=True, fontsize=20)
with tempfile.NamedTemporaryFile(suffix=".png") as f:
    fig.savefig(f.name, dpi=100)
print("usetex with arev ok")

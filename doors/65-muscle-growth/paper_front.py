"""The article's first page without the authors' contact e-mail line,
as a one-page PDF for the paper card (the video shows no personal contact
details). The line's box comes from the PDF's own text layout (pdftotext
-bbox): every word on the line holding the "@" addresses is whited out.

Usage: python paper_front.py <publisher pdf> <out.pdf>
"""

import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

pdf, out = sys.argv[1], sys.argv[2]
DPI = 300
xml = subprocess.run(
    ["pdftotext", "-f", "1", "-l", "1", "-bbox", pdf, "-"],
    check=True,
    capture_output=True,
    text=True,
).stdout
page_w = float(re.search(r'<page width="([\d.]+)"', xml).group(1))
words = [
    (float(a), float(b), float(c), float(d), w)
    for a, b, c, d, w in re.findall(
        r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">([^<]*)</word>',
        xml,
    )
]
at = [w for w in words if "@" in w[4]]
assert at, "no e-mail line found"
y0, y1 = min(w[1] for w in at), max(w[3] for w in at)
line = [w for w in words if w[1] >= y0 - 2 and w[3] <= y1 + 2]  # the whole line
x0, x1 = min(w[0] for w in line), max(w[2] for w in line)
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run(
        ["pdftoppm", "-f", "1", "-l", "1", "-r", str(DPI), "-png", "-singlefile"]
        + [pdf, f"{tmp}/p"],
        check=True,
    )
    a = np.asarray(Image.open(f"{tmp}/p.png").convert("RGB")).copy()
s = a.shape[1] / page_w  # pixels per point
a[int((y0 - 2) * s) : int((y1 + 2) * s), int((x0 - 2) * s) : int((x1 + 2) * s)] = 255
Image.fromarray(a).save(out, "PDF", resolution=float(DPI))
print("wrote", out, "without", " ".join(w[4] for w in line))

"""Run the authors' 3D script (script_C0075.py) for one case of the paper.

The script hard-codes five cardiac cycles and no static pressure gradient;
the paper's second case adds a gradient of 1.5 mmHg/m (0.1995 Pa/mm, the
value written in the script's own comments). This driver substitutes those
two lines from the environment and executes the script otherwise unchanged:

    GRADP      static pressure gradient in Pa/mm (default 0)
    NB_CYCLES  number of cardiac cycles (default 5, as published)

Run from the code's 3D/ folder (results go to ./C0075_fine_results*).

Environment shim: the script post-processes with pylab's numpy names; NumPy 2
removed ``trapz`` (renamed ``trapezoid``, same function), so the alias is set.
"""

import os
import re
import sys

import numpy
import pylab

if not hasattr(pylab, "trapz"):
    pylab.trapz = numpy.trapezoid


def main():
    here = os.getcwd()
    script = os.path.join(here, "script_C0075.py")
    with open(script) as f:
        text = f.read()
    gradp = os.environ.get("GRADP", "0")
    cycles = os.environ.get("NB_CYCLES", "5")
    float(gradp), int(cycles)  # fail early on typos
    text, n1 = re.subn(
        r'^params\["nb_cycles"\] = 5$',
        'params["nb_cycles"] = ' + cycles,
        text,
        flags=re.MULTILINE,
    )
    text, n2 = re.subn(
        r"^p_static_gradient = 0$",
        "p_static_gradient = " + gradp,
        text,
        flags=re.MULTILINE,
    )
    if (n1, n2) != (1, 1):
        sys.exit(f"script_C0075.py changed: substitutions {n1}, {n2}")
    sys.path.insert(0, here)
    # exec on purpose: the authors' script with only the two lines substituted
    exec(compile(text, script, "exec"), {"__name__": "__main__", "__file__": script})  # noqa: S102


if __name__ == "__main__":
    main()

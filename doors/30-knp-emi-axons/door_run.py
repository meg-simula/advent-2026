"""Run one of the six experiments of the authors' run_3D_axonbundle.py.

The door needs only (1b) KNP-EMI and (2b) EMI, both with the eight axons
around axon A stimulated (the paper's Fig. 7D). This driver executes the
script's own parameter block unchanged (everything before "Run (1a)"), then
only the requested experiment's block, so no parameter is copied or edited.

Usage (inside the image, cwd = the code's src/):
    python3 door_run.py <1a|1b|2a|2b|3a|3b> [end time in ms, default 50]

Written for the image's Python 3.5 (no f-strings).
"""

import os
import sys
import textwrap

SRC = "/work/src"
SEP = "    " + "#" * 74 + "\n"


def blocks(path):
    with open(path) as f:
        text = f.read()
    parts = text.split(SEP)
    return parts[0], parts[1:]


def main():
    run = sys.argv[1]
    t_end_ms = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
    script = os.path.join(SRC, "run_3D_axonbundle.py")
    head, runs = blocks(script)
    chosen = [b for b in runs if "# Run (" + run + ")" in b]
    if len(chosen) != 1:
        sys.exit("no unique block for run " + run)
    sys.path.insert(0, SRC)
    ns = {"__name__": "__main__", "__file__": script}
    # exec on purpose: the authors' own script, unmodified (see the docstring)
    exec(compile(head, script, "exec"), ns)  # noqa: S102
    ns["params"]["Tstop"] = t_end_ms * 1e-3
    # % formatting: this runs in the 2019 image's Python 3.5 (no f-strings)
    sys.stdout.write("door_run: run %s to %.1f ms\n" % (run, t_end_ms))  # noqa: UP031
    # the low-sigma runs (3a, 3b) depend on params set in their own block;
    # the others only need the head.
    exec(compile(textwrap.dedent(chosen[0]), script, "exec"), ns)  # noqa: S102


if __name__ == "__main__":
    main()

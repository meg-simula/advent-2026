"""The neuron run (EMI_hh_simulate.jl, configs/ copy) reduced to one small
file for the frames.

Gridap writes per step the membrane (the embedded boundary Gamma) with the
membrane potential v_0 (mV), and every 5th step the extracellular domain with
the extracellular potential ue (mV); once, the background cubes the membrane
cuts (cutcells) and the active intracellular mesh. Written: the membrane
surface and v per step; the cut cubes' unique edges; the box; the
extracellular potential on four horizontal slices (constant y, as the paper's
Fig. 7b-c) per saved step; the probe traces (dataframe.csv). Lengths in um,
potentials in mV, time in ms (float32).

Usage: python extract_neuron.py <run dir> <out.npz>   (pyvista)
"""

import re
import sys
from pathlib import Path

import numpy as np
import pyvista as pv


def step_files(run, stem):
    """{step: path} for <stem><step>.vtu (Gridap may double the extension)."""
    out = {}
    for p in Path(run).glob(f"{stem}*.vtu"):
        m = re.match(rf"{stem}(\d+)(\.vtu)?\.vtu$", p.name)
        if m:
            out[int(m.group(1))] = p
    return dict(sorted(out.items()))


def first(run, stem):
    return min(Path(run).glob(f"{stem}*.vtu"))


def main(run, out, dt=0.01):
    run = Path(run)
    res = {}
    surf = step_files(run, "transmembrane")
    g = pv.read(next(iter(surf.values()))).extract_surface().triangulate()
    g = g.clean()
    res["surf_points"] = g.points.astype(np.float32)
    res["surf_faces"] = g.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    vs, ts = [], []
    for k, p in surf.items():
        m = pv.read(p).extract_surface().triangulate().clean()
        assert m.n_points == g.n_points, (k, m.n_points, g.n_points)
        vs.append(np.asarray(m.point_data["v_0"], dtype=np.float32).ravel())
        ts.append(k * dt)
    res["t"] = np.array(ts, dtype=np.float32)
    res["v"] = np.array(vs)
    print(
        f"membrane: {g.n_points} points, {len(ts)} steps, v {res['v'].min():.1f}..{res['v'].max():.1f} mV"
    )

    cut = pv.read(first(run, "cutcells"))
    edges = cut.extract_all_edges().clean()
    res["cut_points"] = edges.points.astype(np.float32)
    res["cut_lines"] = edges.lines.reshape(-1, 3)[:, 1:].astype(np.int32)
    res["n_cut_cells"] = cut.n_cells
    print(f"cut cells: {cut.n_cells}, {edges.n_lines} edges")

    ext = step_files(run, "extracellular")
    e0 = pv.read(next(iter(ext.values())))
    b = np.array(e0.bounds)
    res["box"] = b.astype(np.float32)
    ys = np.linspace(b[2], b[3], 6)[1:-1]  # four heights, as Fig. 7b-c
    res["slice_y"] = ys.astype(np.float32)
    first_slices = [e0.slice(normal="y", origin=(0, y, 0)).triangulate() for y in ys]
    for j, s in enumerate(first_slices):
        res[f"slice{j}_points"] = s.points.astype(np.float32)
        res[f"slice{j}_faces"] = s.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
    ue = {j: [] for j in range(4)}
    te = []
    for k, p in ext.items():
        e = pv.read(p)
        for j, y in enumerate(ys):
            s = e.slice(normal="y", origin=(0, y, 0)).triangulate()
            assert s.n_points == first_slices[j].n_points
            ue[j].append(np.asarray(s.point_data["ue"], dtype=np.float32).ravel())
        te.append(k * dt)
    res["t_ue"] = np.array(te, dtype=np.float32)
    for j in range(4):
        res[f"slice{j}_ue"] = np.array(ue[j])
    allue = np.concatenate([res[f"slice{j}_ue"].ravel() for j in range(4)])
    print(
        f"extracellular: {len(te)} saved steps, ue {allue.min():.4f}..{allue.max():.4f} mV"
    )

    df = np.genfromtxt(run / "dataframe.csv", delimiter=",", names=True)
    for name in df.dtype.names:
        res[f"probe_{name}"] = np.asarray(df[name], dtype=np.float32)
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

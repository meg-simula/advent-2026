"""Particle tracers in the computed flow of the two runs (all five heartbeats).

Two boluses, the same seeds in both runs (pulsation only; pulsation plus the
static gradient of 1.5 mmHg/m):
  A  a 20 um thick slab across the whole perivascular space of the parent
     vessel, near the inlet (where the cross-section 1 of the frames is)
  B  the perivascular space around the bifurcation: 70 particles within
     90 um (volume-weighted, so spread evenly through the space) and 20 in
     the 200 tetrahedra nearest it
Seeds: uniformly random points in the chosen tetrahedra (fixed random seed).

Advection with the computed velocity: explicit midpoint rule (RK2) with
0.25 ms substeps; the velocity linear in time between the saved 1 ms steps
and linear in space in the tetrahedra of the moving mesh (P1 at the
vertices, as written by the solver; barycentric coordinates on the current
vertex positions). A particle's tetrahedron is cached and looked up again
(VTK cell locator on the reference mesh; the mesh moves at most 0.18 um)
only when the particle leaves it; particles that leave the domain stop.

Beyond the five computed heartbeats: beats 6 to
N_BEATS repeat the fifth's saved flow and mesh motion (saved()). The fifth
is not exactly periodic pointwise: at matching phases its vertex velocities
differ from the fourth's by 2.3 % RMS (pulsation only) and 1.6 % (with the
gradient), up to 47 % / 45 % of the peak at single vertices, while the
inlet mean velocity repeats to 1.8e-4 / 4.5e-4 (and the mesh returns to the
same position every beat).

Inputs: results/extract/mesh.npz, results/extract/full_<case>.npz
(ex3/extract_full.py); output: results/extract/particles.npz
(t in s, pos_<case> [T, N, 3] in mm at every saved step, alive_<case>,
bolus [N]: 0 = A, 1 = B).

Usage: python particles.py
"""

from pathlib import Path

import numpy as np
import pyvista as pv
import vtk

HERE = Path(__file__).resolve().parent
EX = HERE / "results/extract"
CASES = ("gradp0", "gradp0.1995")
N_PER = 300  # particles in bolus A
# bolus B: 70 within 90 um of
# the bifurcation, volume-weighted, and 20 in the 200 tetrahedra nearest it
B_WIDE, N_B_WIDE = 0.090, 70
B_CORE, N_B_CORE = 200, 20
SUB = 4  # substeps per saved step (1 ms)
# after the five computed heartbeats, beats 6..N_BEATS repeat the fifth (its
# flow and mesh motion)
N_BEATS = 45
STEPS = 100  # saved steps per heartbeat


def bolus_seeds(x0, tets, art_tri, tag_tri, rng):
    """Seeds of the two boluses (see the module docstring)."""
    import pvs_frames as F  # the same bifurcation and cross-section 1

    F.EX = EX
    d = F.data()
    cen = x0[tets].mean(1)
    c1, a1 = d["sections"][0]
    slab = (np.abs((cen - c1) @ a1) < 0.010) & (np.linalg.norm(cen - c1, axis=1) < 0.12)
    db = np.linalg.norm(cen - d["bif"], axis=1)
    # bolus B sparse over a wide region,
    # volume-weighted (the mesh is finer near the walls), plus a few right at
    # the bifurcation
    V = x0[tets]
    vol = (
        np.abs(
            np.einsum(
                "ni,ni->n",
                V[:, 1] - V[:, 0],
                np.cross(V[:, 2] - V[:, 0], V[:, 3] - V[:, 0]),
            )
        )
        / 6
    )
    # the core: the B_CORE tetrahedra nearest the bifurcation point (it lies at
    # the artery's centre, so none are within a fixed small radius of it)
    core = db <= np.sort(db)[B_CORE]
    seeds, bolus = [], []
    for k, (sel, n) in enumerate(
        ((slab, N_PER), (db < B_WIDE, N_B_WIDE), (core, N_B_CORE))
    ):
        idx = np.where(sel)[0]
        p = vol[idx] / vol[idx].sum() if k else None  # A: unweighted
        cells = rng.choice(idx, n, p=p)
        w = rng.dirichlet(np.ones(4), n)
        seeds.append(np.einsum("nk,nkd->nd", w, x0[tets[cells]]))
        bolus.append(np.full(n, min(k, 1)))
    return np.concatenate(seeds), np.concatenate(bolus)


def saved(k, n):
    """The saved step for global step k: the computed ones (0..n-1), then the
    last computed heartbeat (the fifth: n - STEPS .. n - 1) over again."""
    if k < n:
        return k
    return n - STEPS + (k - n) % STEPS


class Tracer:
    def __init__(self, x0, tets, xs, us):
        self.tets, self.xs, self.us = tets, xs, us
        grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, x0.astype(float))
        self.loc = vtk.vtkStaticCellLocator()
        self.loc.SetDataSet(grid)
        self.loc.BuildLocator()
        self.cell = None

    def find(self, p):
        return np.array([self.loc.FindCell(list(map(float, q))) for q in p])

    def velocity(self, p, s, alive):
        """Velocity (mm/s) at points p at fractional step s; updates cells
        and alive."""
        k = int(np.floor(s))
        w = s - k
        k0, k1 = saved(k, len(self.xs)), saved(k + 1, len(self.xs))
        X = (1 - w) * self.xs[k0] + w * self.xs[k1]
        U = (1 - w) * self.us[k0] + w * self.us[k1]
        if self.cell is None:
            self.cell = self.find(p)
        lam = self.bary(X, p, self.cell)
        out = np.any(lam < -1e-6, axis=1) & alive
        if out.any():
            self.cell[out] = self.find(p[out])
            lam[out] = self.bary(X, p[out], self.cell[out])
        gone = self.cell < 0
        alive &= ~gone
        lam[gone] = 0.0
        c = np.where(gone, 0, self.cell)
        return np.einsum("nk,nkd->nd", lam, U[self.tets[c]])

    def bary(self, X, p, cells):
        c = np.where(cells < 0, 0, cells)
        V = X[self.tets[c]]  # n, 4, 3
        T = np.transpose(V[:, 1:] - V[:, :1], (0, 2, 1))  # columns v1-v0, ...
        l123 = np.linalg.solve(T, (p - V[:, 0])[..., None])[..., 0]
        return np.column_stack([1 - l123.sum(1), l123])


def trace(x0, tets, xs, us, seeds):
    tr = Tracer(x0, tets, xs, us)
    p = seeds.astype(float).copy()
    alive = np.ones(len(p), bool)
    h = 1e-3 / SUB  # s
    out = [p.copy()]
    for k in range(N_BEATS * STEPS - 1):  # beats 6.. repeat the fifth (saved())
        for j in range(SUB):
            s = k + j / SUB
            k1 = tr.velocity(p, s, alive)
            pm = p + 0.5 * h * k1 * alive[:, None]
            k2 = tr.velocity(pm, s + 0.5 / SUB, alive)
            p = p + h * k2 * alive[:, None]
        out.append(p.copy())
    return np.array(out, np.float32), alive


def main():
    m = np.load(EX / "mesh.npz")
    x0, tets = m["x0"], m["tets"]
    rng = np.random.default_rng(33)
    seeds, bolus = bolus_seeds(x0, tets, m["tri"][m["tag"] == 30], m["tag"], rng)
    res = {"bolus": bolus}
    for case in CASES:
        z = np.load(EX / f"full_{case}.npz")
        pos, alive = trace(x0, tets, z["x"], z["u"], seeds)
        res["t"] = np.arange(N_BEATS * STEPS) * 1e-3  # s (beats 6.. repeated)
        res[f"pos_{case}"], res[f"alive_{case}"] = pos, alive
        disp = (pos[-1] - pos[0]) * 1e3  # um
        print(
            f"{case}: {alive.sum()}/{len(alive)} particles stay in the domain; "
            f"net displacement after {N_BEATS} heartbeats, median |d| per bolus: "
            f"A {np.median(np.linalg.norm(disp[bolus == 0], axis=1)):.2f} um, "
            f"B {np.median(np.linalg.norm(disp[bolus == 1], axis=1)):.2f} um"
        )
    np.savez(EX / "particles.npz", **res)


if __name__ == "__main__":
    main()

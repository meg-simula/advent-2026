"""Everything the frames and the check need, from the two eX3 runs
of the authors' run_3D_axonbundle.py (door_run.py): (1b) KNP-EMI and (2b)
EMI, axons B and C (the eight around the centre) stimulated, 0-50 ms.

Reads the runs' XDMF/HDF5 output (vertex values per time step on the
exterior, interior and membrane meshes; coordinates in m) and writes one
npz (coordinates in um, potentials in mV, concentrations in mM):

- the cross-section at x = 200 um (the paper's Fig. 7-8 position): the
  exterior mesh's triangles on that plane with ECS K+ (and Na+) at every
  step; each axon's membrane potential there (mean over its membrane
  vertices in the slice);
- traces at x = 200 um as in Figs. 7D and 8: axon A's membrane potential
  (KNP-EMI and EMI), ECS K+ and Na+ 0.05 um from axon A (the midpoint of
  the mesh edge between A's membrane and its neighbour's), ICS K+ at A's
  centre, and the K+ reversal potential at A's membrane
  E_K = RT/F ln([K]e/[K]i) with the code's T = 300 K;
- a block x in [200 - L, 200] um for a 3D view: its exterior tets with ECS
  K+, its membrane triangles with the membrane potential (every STRIDE-th
  step);
- each axon's membrane potential along its whole length (a mean per
  x position), for a view of the whole bundle;
- the potentials on the section: the extracellular potential
  phi_e in uV and the intracellular potential phi_i in mV, both relative to
  the mean of phi_e over the section at that step (the code fixes the
  potentials' constant by int phi_i = 0 over all axons, so only differences
  mean anything), and the membrane potential at each membrane vertex of the
  section (the rings).

Usage: python bundle_data.py <knpemi res dir> <emi res dir> <out.npz>
"""

import re
import sys
from pathlib import Path

import h5py
import numpy as np

X0 = 200.0  # um
L_BLOCK = 3.75  # um, three mesh cells along the axons
STRIDE = 2  # every 2nd step (0.2 ms) for the 3D block
R, F, T = 8.314, 96485.0, 300.0  # as in run_3D_axonbundle.py
AXON_POS = [0.6, 0.9, 1.2]  # lower corners in y and z (um); 0.2 um wide
EPS = 1e-6  # um


def times_ms(xdmf: Path) -> np.ndarray:
    vals = re.findall(r'<Time Value="([^"]+)"', xdmf.read_text())
    return np.array([float(v) for v in vals]) * 1e3


def load(path: Path):
    with h5py.File(path, "r") as f:
        xyz = f["Mesh/0/mesh/geometry"][:] * 1e6
        top = f["Mesh/0/mesh/topology"][:]
        keys = sorted(f["VisualisationVector"].keys(), key=int)
        vals = np.stack([f["VisualisationVector/" + k][:, 0] for k in keys])
    return xyz, top, vals


def plane_facets(xyz, top, x0):
    """Triangles of the tets' facets lying on the plane x = x0."""
    on = np.abs(xyz[:, 0] - x0) < EPS
    tri = set()
    for cell in top[on[top].sum(axis=1) == 3]:
        tri.add(tuple(sorted(int(v) for v in cell if on[v])))
    return np.array(sorted(tri))


def nearest(xyz, p):
    return int(np.argmin(np.linalg.norm(xyz - np.asarray(p), axis=1)))


def axon_of(yz):
    """Index 0..8 (row-major over y then z) of the axon whose membrane the
    point lies on, or -1."""
    for i, y0 in enumerate(AXON_POS):
        for j, z0 in enumerate(AXON_POS):
            if (
                y0 - EPS <= yz[0] <= y0 + 0.2 + EPS
                and z0 - EPS <= yz[1] <= z0 + 0.2 + EPS
            ):
                return 3 * i + j
    return -1


def main():
    knp, emi, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    t = times_ms(knp / "membrane_potential.xdmf")
    t_emi = times_ms(emi / "membrane_potential.xdmf")

    ex, ex_top, Ke = load(knp / "exterior_K.h5")
    _, _, Nae = load(knp / "exterior_Na.h5")
    ix, ix_top, Ki = load(knp / "interior_K.h5")
    _, _, phie = load(knp / "exterior_phi.h5")
    _, _, phii = load(knp / "interior_phi.h5")
    mx, m_top, Vm = load(knp / "membrane_potential.h5")
    mx_e, _, Vm_e = load(emi / "membrane_potential.h5")
    Vm, Vm_e = Vm * 1e3, Vm_e * 1e3
    xs = np.unique(np.round(ex[:, 0], 6))
    x0 = float(xs[np.argmin(np.abs(xs - X0))])
    print(
        f"steps KNP-EMI {len(t)} ({t[0]:.2f}-{t[-1]:.2f} ms), EMI {len(t_emi)}; "
        f"exterior {len(ex)} vertices, membrane {len(mx)}; slice x = {x0:.3f} um"
    )

    # cross-section at x0: ECS triangles and values; per-axon membrane potential
    tri = plane_facets(ex, ex_top, x0)
    used = np.unique(tri)
    remap = -np.ones(len(ex), int)
    remap[used] = np.arange(len(used))
    sec_yz = ex[used, 1:]
    sec_tri = remap[tri]
    sec_K = Ke[:, used].astype(np.float32)
    sec_Na = Nae[:, used].astype(np.float32)
    itri = plane_facets(ix, ix_top, x0)
    iused = np.unique(itri)
    iremap = -np.ones(len(ix), int)
    iremap[iused] = np.arange(len(iused))

    # potentials on the section, relative to the section's mean phi_e
    ref = phie[:, used].mean(axis=1, keepdims=True)
    sec_phie = (phie[:, used] - ref) * 1e6  # uV
    isec_phii = (phii[:, iused] - ref) * 1e3  # mV
    rs = np.where(np.abs(mx[:, 0] - x0) < EPS)[0]
    ring_axon = np.array([axon_of(p) for p in mx[rs, 1:]])
    ring_yz, ring_V = mx[rs, 1:], Vm[:, rs]
    print(
        f"section: phi_e spread up to {np.ptp(sec_phie, axis=1).max():.2f} uV, "
        f"phi_i {isec_phii.min():.1f}..{isec_phii.max():.1f} mV (rel. to the "
        f"section's mean phi_e); max |phi_i - phi_e - V_m| on the rings checked below"
    )

    def axon_means(xyz, V, xpos):
        sl = np.where(np.abs(xyz[:, 0] - xpos) < EPS)[0]
        lab = np.array([axon_of(p) for p in xyz[sl, 1:]])
        return np.stack([V[:, sl[lab == a]].mean(axis=1) for a in range(9)], axis=1)

    axV = axon_means(mx, Vm, x0)  # (steps, 9)
    axV_e = axon_means(mx_e, Vm_e, x0)

    # traces at axon A (index 4, the centre) as in Figs. 7D and 8
    p_mem = (x0, 1.1, 1.0)  # A's upper face, centre line
    p_nb = (x0, 1.2, 1.0)  # the neighbour's face across the 0.1 um gap
    ia, ib = nearest(ex, p_mem), nearest(ex, p_nb)
    Ke_A = 0.5 * (Ke[:, ia] + Ke[:, ib])  # 0.05 um from A's membrane
    Nae_A = 0.5 * (Nae[:, ia] + Nae[:, ib])
    Ki_A = Ki[:, nearest(ix, (x0, 1.0, 1.0))]  # A's centre
    Ki_mem = Ki[:, nearest(ix, p_mem)]
    E_K = 1e3 * R * T / F * np.log(Ke[:, ia] / Ki_mem)  # mV, at A's membrane

    # 3D block x in [x0 - L, x0]
    inb = (ex[:, 0] >= x0 - L_BLOCK - EPS) & (ex[:, 0] <= x0 + EPS)
    cells = ex_top[inb[ex_top].all(axis=1)]
    bv = np.unique(cells)
    bmap = -np.ones(len(ex), int)
    bmap[bv] = np.arange(len(bv))
    minb = (mx[:, 0] >= x0 - L_BLOCK - EPS) & (mx[:, 0] <= x0 + EPS)
    mtri = m_top[minb[m_top].all(axis=1)]
    mv = np.unique(mtri)
    mmap = -np.ones(len(mx), int)
    mmap[mv] = np.arange(len(mv))
    sel = np.arange(0, len(t), STRIDE)

    # each axon along its length: mean membrane potential per x position
    mxs = np.unique(np.round(mx[:, 0], 6))
    lab_all = np.array([axon_of(p) for p in mx[:, 1:]])
    xi = np.searchsorted(mxs, np.round(mx[:, 0], 6))
    along = np.zeros((len(t), 9, len(mxs)), np.float32)
    cnt = np.zeros((9, len(mxs)))
    np.add.at(cnt, (lab_all, xi), 1)
    for k in range(len(t)):
        acc = np.zeros((9, len(mxs)))
        np.add.at(acc, (lab_all, xi), Vm[k])
        along[k] = acc / np.maximum(cnt, 1)

    np.savez_compressed(
        out,
        t_ms=t,
        t_emi_ms=t_emi,
        x0=x0,
        sec_yz=sec_yz,
        sec_tri=sec_tri,
        sec_K=sec_K,
        sec_Na=sec_Na,
        isec_yz=ix[iused, 1:],
        isec_tri=iremap[itri],
        axV=axV.astype(np.float32),
        axV_emi=axV_e.astype(np.float32),
        VA=axV[:, 4],
        VA_emi=axV_e[:, 4],
        Ke_A=Ke_A,
        Nae_A=Nae_A,
        Ki_A=Ki_A,
        E_K=E_K,
        blk_xyz=ex[bv],
        blk_tet=bmap[cells],
        blk_K=Ke[np.ix_(sel, bv)].astype(np.float32),
        blk_t=t[sel],
        mem_xyz=mx[mv],
        mem_tri=mmap[mtri],
        mem_V=Vm[np.ix_(sel, mv)].astype(np.float32),
        along_x=mxs,
        along_V=along,
        sec_phie=sec_phie.astype(np.float32),
        isec_phii=isec_phii.astype(np.float32),
        ring_yz=ring_yz,
        ring_axon=ring_axon,
        ring_V=ring_V.astype(np.float32),
    )
    # consistency: phi_i - phi_e at the membrane vertices vs the saved V_m
    iy = {tuple(np.round(p, 6)): j for j, p in enumerate(ix[iused, 1:])}
    ey = {tuple(np.round(p, 6)): j for j, p in enumerate(sec_yz)}
    jump = []
    for j, p in enumerate(ring_yz):
        q = tuple(np.round(p, 6))
        if q in iy and q in ey:
            jump.append(isec_phii[:, iy[q]] - 1e-3 * sec_phie[:, ey[q]] - ring_V[:, j])
    jump = np.array(jump)
    print(
        f"max |phi_i - phi_e - V_m| on the section's membrane: {np.abs(jump).max():.3f} mV"
    )
    k = {tt: int(np.argmin(np.abs(t - tt))) for tt in (2.5, 15, 22.5, 35, 42.5, 50)}
    print(
        f"axon A, KNP-EMI: rest {axV[0, 4]:.2f}, max {axV[:, 4].max():.2f} mV at "
        f"{t[axV[:, 4].argmax()]:.1f} ms, min {axV[:, 4].min():.2f}; at 15/35/50 ms "
        + " / ".join(f"{axV[k[s], 4]:.2f}" for s in (15, 35, 50))
    )
    ke = {s: int(np.argmin(np.abs(t_emi - s))) for s in (15, 35, 50)}
    print(
        f"axon A, EMI: max {axV_e[:, 4].max():.2f}, min {axV_e[:, 4].min():.2f}; at "
        "15/35/50 ms " + " / ".join(f"{axV_e[ke[s], 4]:.2f}" for s in (15, 35, 50))
    )
    print(
        "ECS K+ 0.05 um from A at 0/15/35/50 ms: "
        + " / ".join(f"{Ke_A[i]:.3f}" for i in (0, k[15], k[35], k[50]))
        + "; ECS Na+: "
        + " / ".join(f"{Nae_A[i]:.3f}" for i in (0, k[15], k[35], k[50]))
    )
    print(
        "ICS K+ at A's centre: "
        + " / ".join(f"{Ki_A[i]:.2f}" for i in (0, k[15], k[35], k[50]))
        + "; E_K at A: "
        + " / ".join(f"{E_K[i]:.2f}" for i in (0, k[15], k[35], k[50]))
    )
    print(
        f"neighbour spikes (KNP-EMI) peak {axV[:, 1].max():.2f} mV; ECS K+ on the "
        f"section {sec_K.min():.3f}-{sec_K.max():.3f} mM; block {len(cells)} tets, "
        f"{len(mtri)} membrane triangles"
    )


if __name__ == "__main__":
    main()

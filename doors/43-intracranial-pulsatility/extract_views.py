"""What the door's frames show, reduced from a run's output to one small
file, so that the frames stay light whatever the mesh (coarse: 70,719 cells;
fine: 4.5 million).

From results.xdmf (per mesh vertex and saved step: d, the tissue displacement,
and u, the fluid velocity; m and m/s) and the mesh's subdomain labels
(1 parenchyma, 2 subarachnoid space, 3-8 ventricles and passages), for the
last heartbeat (the paper's analysis; steps 2/3..1 of the run):

  brain_*   the brain's outer surface (the head card)
  sas_*     the outer surface of the whole domain: the fluid-filled
            subarachnoid space around the brain, out to the skull
  vent_*    the ventricles' surface (all labels 3-8)
  half_*    the half of the head at x < 0, as surfaces: the brain tissue
            (outer surface and the cut face) with d per step, and the fluid
            spaces (static)
  vcut_*    the cut through the ventricles at the aqueduct's midline with u
            and the speed per step (resolved on fine meshes only)
  pass_*    the three narrow passages: centre and axis, oriented downstream
  hfluid_u  the fluid velocity on the fluid spaces' half surfaces per step
  vvol_*    the ventricles as a volume (points, tetrahedra) with the fluid
            velocity per step
  probe_*   a regular grid on the midline plane in the fluid, with the
            velocity per step (for arrows)
  *_p       the ICP (the paper's: fluid pressure in the fluid spaces, total
            pressure in the tissue) on those surfaces and cuts per step (mmHg)
  t         the times in the beat (s)

Lengths in mm, d in mm, u in mm/s (float32).

Usage: python extract_views.py <run dir> <labels .xdmf> <out.npz>
"""

import sys
from pathlib import Path

import meshio
import numpy as np
import pyvista as pv

VENTRICLES = (3, 4, 5, 6, 7, 8)
# (label, upstream label, downstream label): foramina, aqueduct, median aperture
PASSAGES = [(6, 7, 4), (5, 4, 8), (3, 8, 2)]


def labels_for(lab_file, cells, pts):
    """The mesh's subdomain labels in the results' cell order (same points,
    cells listed in another order: matched by their sorted vertices)."""
    lab = meshio.read(lab_file)
    assert np.allclose(lab.points, pts)
    tags = np.concatenate(lab.cell_data["subdomains"]).ravel().astype(int)
    a = np.sort(lab.cells_dict["tetra"], axis=1)
    b = np.sort(cells, axis=1)
    ka = np.lexsort(a.T[::-1])
    kb = np.lexsort(b.T[::-1])
    assert np.array_equal(a[ka], b[kb])
    out = np.empty(len(cells), int)
    out[kb] = tags[ka]
    return out


def faces(surf, closed=False):
    """Triangles, consistently oriented (the mesh's tetrahedra are not, so
    neither are the surfaces taken from them): outwards when closed."""
    s = surf.triangulate().compute_normals(
        consistent_normals=True,
        auto_orient_normals=closed,
        split_vertices=False,
        cell_normals=False,
    )
    assert s.n_points == surf.n_points
    return s.faces.reshape(-1, 4)[:, 1:].astype(np.int32)


def main(run, lab_file, out):
    r = meshio.xdmf.TimeSeriesReader(str(Path(run) / "results.xdmf"))
    pts, cells = r.read_points_cells()
    tets = cells[0].data
    label = labels_for(lab_file, tets, pts)
    grid = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, 1e3 * pts)
    grid.cell_data["label"] = label
    grid.point_data["gid"] = np.arange(grid.n_points)  # survives the filters
    n = r.num_steps
    steps = range(n - 1 - (n - 1) // 3, n)  # the last of three beats
    print(f"{len(tets)} cells, {len(pts)} vertices; steps {steps[0]}..{steps[-1]}")

    res = {}
    # the brain's outer surface: of the tissue with the ventricles inside it
    # (so no inner walls coincide with the ventricles' own surface)
    inner = np.isin(label, (1,) + VENTRICLES)
    brain = grid.extract_cells(np.flatnonzero(inner)).extract_surface()
    vent = grid.extract_cells(np.flatnonzero(np.isin(label, VENTRICLES)))
    vsurf = vent.extract_surface()
    sas = grid.extract_surface()  # the whole domain's outer surface
    for k, s in (("brain", brain), ("vent", vsurf), ("sas", sas)):
        res[f"{k}_points"] = s.points.astype(np.float32)
        res[f"{k}_faces"] = faces(s, closed=True)
    xa = float(grid.extract_cells(np.flatnonzero(label == 5)).center[0])
    res["xa"] = xa
    for j, (L, up, down) in enumerate(PASSAGES):
        p = grid.points[np.unique(tets[label == L])]
        c = p.mean(axis=0)
        ax = np.linalg.svd(p - c)[2][0]
        cu = grid.points[np.unique(tets[label == up])].mean(axis=0)
        cd = grid.points[np.unique(tets[label == down])].mean(axis=0)
        res[f"pass{j}_centre"] = c
        res[f"pass{j}_axis"] = ax if np.dot(ax, cd - cu) > 0 else -ax

    def half_brain(g):
        h = g.clip(normal=(1, 0, 0), origin=(0, 0, 0), invert=True)
        hl = h.cell_data["label"]
        return h, h.extract_cells(np.flatnonzero(hl == 1)).extract_surface()

    fluid_v = np.zeros(len(pts), bool)  # vertices of the fluid spaces
    fluid_v[np.unique(tets[label != 1])] = True
    vent_ids = np.rint(vsurf.point_data["gid"]).astype(np.int64)
    t, d_half, u_cut, p_half, p_fluid, p_vent, p_cut = [], [], [], [], [], [], []
    u_fluid, u_probe, u_vvol = [], [], []
    # the ventricles as a volume: their own vertices and tetrahedra, with
    # the velocity per step (3D flow inside them)
    vgid = np.rint(vent.point_data["gid"]).astype(np.int64)
    res["vvol_points"] = vent.points.astype(np.float32)
    res["vvol_cells"] = vent.cells_dict[pv.CellType.TETRA].astype(np.int32)
    # arrows: a regular grid on the midline plane, just in front of the cut
    # (x = 0.3 mm), kept where it lies in the fluid spaces
    fluid = grid.extract_cells(np.flatnonzero(label != 1))
    b = fluid.bounds
    yy, zz = np.meshgrid(np.arange(b[2], b[3], 2.5), np.arange(b[4], b[5], 2.5))
    probe = pv.PolyData(np.c_[np.full(yy.size, 0.3), yy.ravel(), zz.ravel()])
    ok = probe.sample(fluid).point_data["vtkValidPointMask"].astype(bool)
    probe = pv.PolyData(probe.points[ok])
    res["probe_points"] = probe.points.astype(np.float32)
    ref = None
    for k in steps:
        tk, pd, _ = r.read_data(k)
        t.append(tk)
        grid.point_data["d"] = 1e3 * pd["d"]
        grid.point_data["u"] = 1e3 * pd["u"]
        # the ICP as the paper defines it: the fluid pressure in the fluid
        # spaces, the total pressure in the tissue (Pa -> mmHg)
        icp = np.where(fluid_v, pd["pF"].ravel(), pd["phi"].ravel()) / 133.322
        grid.point_data["icp"] = icp
        h, hb = half_brain(grid)
        vc = grid.extract_cells(np.flatnonzero(np.isin(label, VENTRICLES)))
        vc = vc.slice(normal="x", origin=(xa + 0.05, 0, 0)).triangulate()
        if ref is None:
            ref = (hb.n_points, vc.n_points)
            res["half_points"] = hb.points.astype(np.float32)
            res["half_faces"] = faces(hb)
            fl = h.extract_cells(np.flatnonzero(h.cell_data["label"] != 1))
            fs = fl.extract_surface().triangulate()
            res["hfluid_points"] = fs.points.astype(np.float32)
            res["hfluid_faces"] = faces(fs)
            res["vcut_points"] = vc.points.astype(np.float32)
            res["vcut_faces"] = faces(vc)
        assert (hb.n_points, vc.n_points) == ref, "the cuts changed between steps"
        d_half.append(hb.point_data["d"].astype(np.float32))
        p_half.append(hb.point_data["icp"].astype(np.float32))
        fl_s = h.extract_cells(np.flatnonzero(h.cell_data["label"] != 1))
        fs_k = fl_s.extract_surface()
        p_fluid.append(fs_k.point_data["icp"].astype(np.float32))
        u_fluid.append(fs_k.point_data["u"].astype(np.float32))
        fluid.point_data["u"] = grid.point_data["u"][
            fluid.point_data["gid"].astype(np.int64)
        ]
        u_probe.append(probe.sample(fluid).point_data["u"].astype(np.float32))
        u_vvol.append(grid.point_data["u"][vgid].astype(np.float32))
        p_vent.append(icp[vent_ids].astype(np.float32))
        p_cut.append(vc.point_data["icp"].astype(np.float32))
        u_cut.append(vc.point_data["u"].astype(np.float32))
        print(f"\r  step {k}", end="", flush=True)
    print()
    t = np.array(t)
    res["t"] = t - t[0]
    res["half_d"] = np.array(d_half)
    res["vcut_u"] = np.array(u_cut)
    res["half_p"] = np.array(p_half)  # mmHg
    res["hfluid_p"] = np.array(p_fluid)
    res["hfluid_u"] = np.array(u_fluid)  # mm/s
    res["probe_u"] = np.array(u_probe)
    res["vvol_u"] = np.array(u_vvol)  # mm/s
    res["vent_p"] = np.array(p_vent)
    res["vcut_p"] = np.array(p_cut)
    dm = np.linalg.norm(res["half_d"], axis=2)
    print(
        f"half: {ref[0]} points, |d| up to {dm.max():.3f} mm; "
        f"ventricle cut: {ref[1]} points, |u| up to "
        f"{np.linalg.norm(res['vcut_u'], axis=2).max():.1f} mm/s"
    )
    np.savez_compressed(out, **res)


if __name__ == "__main__":
    main(*sys.argv[1:4])

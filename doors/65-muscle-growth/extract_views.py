"""A growth run's output reduced to one small file for the door's frames
(run inside the authors' image, which has DOLFINx 0.10 and adios4dolfinx).

From <run>/u_growth_pp.bp (the mesh and the growth displacement u, P2, per
output time; written by the authors' code for their own post-processing) and
output_times.npy, on the mesh's quadratic (P2) nodes:

  points, tets   the mesh (m)
  u              the growth displacement per output time (m)
  a0             the fibre direction: the authors' analytic fusiform fibres
                 (IdealizedFusiform), or for a realistic muscle the shipped
                 fibre field (<mesh>_fibers.bp, as RealisticGeometry reads it)
                 evaluated at these nodes (unit length)
  times          output times (hours)
  csa_center, csa_normal   (realistic muscles only) where the authors' code
                 measures the cross-section area: the midpoint box of
                 RealisticGeometry.setup_csa_surface("box", 30, 1e-3), as in
                 run_coupled_growth.py; its centre and its thin direction

The outer surface and the mid-muscle cross-section (where the CSA is
measured) are taken from the mesh in the frames script.

Usage (in the image): python extract_views.py <run dir> <mesh dir> <out.npz> [realistic]
"""

import sys
from pathlib import Path

import adios4dolfinx
import dolfinx
import dolfinx.geometry
import dolfinx.plot
import numpy as np
from mpi4py import MPI
from musclex.geometry import IdealizedFusiform, RealisticGeometry


def main(run, mesh_dir, out, kind="idealized"):
    run, mesh_dir = Path(run), Path(mesh_dir)
    comm = MPI.COMM_WORLD
    pp = run / "u_growth_pp.bp"
    domain = adios4dolfinx.read_mesh(
        pp, comm, engine="BP4", ghost_mode=dolfinx.mesh.GhostMode.none
    )
    V = dolfinx.fem.functionspace(domain, ("Lagrange", 2, (3,)))
    # the quadratic (P2) nodes and quadratic tetrahedra (VTK order), as the
    # displacement's own space: smooth surfaces without interpolation
    topo, ctypes, pts = dolfinx.plot.vtk_mesh(V)
    nper = topo[0]
    tets = topo.reshape(-1, nper + 1)[:, 1:]
    u = dolfinx.fem.Function(V)
    tfile = run / "output_times.npy"  # written at the end of the run
    times = np.load(tfile) if tfile.exists() else np.zeros(0)
    us = []
    for t in times:
        adios4dolfinx.read_function(pp, u, time=t, name="u_growth")
        us.append(u.x.array.reshape(-1, 3).astype(np.float32))
        print(f"\r  t = {t:.0f} h", end="", flush=True)
    print()
    us = np.array(us) if us else np.zeros((0, len(pts), 3), np.float32)

    a0 = dolfinx.fem.Function(V)
    extra = {}
    if kind == "realistic":
        geom = RealisticGeometry(
            mesh_dir / f"{mesh_dir.stem}.xdmf",
            fibersfile=mesh_dir / f"{mesh_dir.stem}_fibers.bp",
            comm=comm,
        )
        geom.setup_csa_surface(method="box", resolution=30, thickness=1e-3)
        bx = geom.cutting_surface.geometry.x
        c = bx.mean(axis=0)
        _, _, vt = np.linalg.svd(bx - c, full_matrices=False)
        extra = {"csa_center": c, "csa_normal": vt[-1]}
        print("CSA box centre", np.round(c, 4), "normal", np.round(vt[-1], 3))
        # the fibre field lives on the geometry's own copy of the mesh: evaluate
        # it at the displacement's nodes
        dom = geom.domain
        tree = dolfinx.geometry.bb_tree(dom, dom.topology.dim)
        x = np.ascontiguousarray(pts, dtype=np.float64)
        hits = dolfinx.geometry.compute_colliding_cells(
            dom, dolfinx.geometry.compute_collisions_points(tree, x), x
        )
        cells = np.array(
            [hits.links(i)[0] if len(hits.links(i)) else -1 for i in range(len(x))]
        )
        ok = cells >= 0
        f = np.zeros((len(x), 3))
        f[ok] = geom.fibers.eval(x[ok], cells[ok].astype(np.int32))
        f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
        a0.x.array[:] = f.ravel()
        print(f"fibres at {ok.sum()} of {len(x)} nodes")
    else:
        geom = IdealizedFusiform(mesh_dir / f"{mesh_dir.stem}.xdmf", comm=comm)
        a0.interpolate(geom.fibers)
    umax = 1e3 * np.linalg.norm(us, axis=2).max() if len(us) else 0.0
    print(
        f"{len(pts)} points, {len(tets)} tets, {len(times)} times; |u| up to {umax:.3f} mm"
    )
    np.savez_compressed(
        out,
        times=times,
        points=pts.astype(np.float32),
        tets=tets.astype(np.int32),
        cell_type=int(ctypes[0]),
        u=us,
        a0=a0.x.array.reshape(-1, 3).astype(np.float32),
        **extra,
    )


if __name__ == "__main__":
    main(*sys.argv[1:5])

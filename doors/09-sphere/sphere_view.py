"""Shared view of the sphere for the door's renders: the Williamson 5 run
(Rognes et al., Geosci Model Dev 2013, ported to legacy FEniCS 2019) on
the icosahedral mesh, cut open by removing a wedge next to the mountain so
that the sphere reads as a hollow shell: the outside coloured by a field with
contour lines and faint mesh edges, the inside dark grey.
"""

import meshio
import numpy as np
import pyvista as pv

R = 6.37122e6
MOUNTAIN = (-90.0, 30.0)  # lon, lat (deg): Williamson 5's isolated mountain
CUT = {"lon": (-40.0, 55.0), "lat_min": -20.0}  # the wedge removed (deg)


def lonlat(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = points.T
    return np.degrees(np.arctan2(y, x)), np.degrees(
        np.arcsin(np.clip(z / np.linalg.norm(points, axis=1), -1, 1))
    )


def read_series(xdmf: str):
    """Points, triangles, and per-step (t, height, point PV). The height is per
    cell for a DG0 depth (BDM1, RT1) and per vertex otherwise (DOLFIN writes a
    DG1 depth, as for BDFM2, as vertex values)."""
    with meshio.xdmf.TimeSeriesReader(xdmf) as r:
        points, cells = r.read_points_cells()
        steps = []
        for k in range(r.num_steps):
            t, pd, cd = r.read_data(k)
            h = (
                np.concatenate(cd["surface_height"]).ravel()
                if "surface_height" in cd
                else pd["surface_height"].ravel()
            )
            steps.append((t, h, pd["potential_vorticity"].ravel()))
    tris = np.concatenate([c.data for c in cells if c.type == "triangle"])
    return points, tris, steps


def shell(
    points: np.ndarray, tris: np.ndarray, cut: dict | None = CUT
) -> tuple[pv.PolyData, np.ndarray]:
    """The sphere as PolyData with the wedge removed; returns it and the kept cell ids."""
    keep = np.arange(len(tris))
    if cut:
        lon, lat = lonlat(points[tris].mean(axis=1))
        inside = (lon > cut["lon"][0]) & (lon < cut["lon"][1]) & (lat > cut["lat_min"])
        keep = np.flatnonzero(~inside)
    t = tris[keep].copy()
    # Wind every triangle outwards (the mesh file mixes both orientations), so
    # that back-face culling separates the outside from the inside
    a, b, c = (points[t[:, i]] for i in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c) < 0
    t[inward] = t[inward][:, [0, 2, 1]]
    faces = np.hstack([np.full((len(keep), 1), 3), t]).ravel()
    return pv.PolyData(points, faces), keep


def camera_at(lon: float, lat: float, dist: float = 4.3 * R):
    lo, la = np.radians(lon), np.radians(lat)
    d = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    return [tuple(dist * d), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]


def add_shell(
    pl,
    surf: pv.PolyData,
    scalars=None,
    cmap="coolwarm",
    clim=None,
    edge_opacity=0.25,
    contours: int = 0,
    color="#4a4a4a",
):
    """Outside: field (or plain colour) with faint edges; inside: dark grey."""
    kw = {
        "show_edges": True,
        "edge_color": "black",
        "line_width": 0.6,
        "edge_opacity": edge_opacity,
    }
    if scalars is None:
        pl.add_mesh(surf, color=color, culling="back", smooth_shading=False, **kw)
    else:
        pl.add_mesh(
            surf,
            scalars=scalars,
            cmap=cmap,
            clim=clim,
            culling="back",
            show_scalar_bar=False,
            smooth_shading=False,
            **kw,
        )
    pl.add_mesh(surf, color="#1c1c1c", culling="front", **kw)
    if contours and scalars is not None:
        pts = surf.cell_data_to_point_data() if scalars in surf.cell_data else surf
        lines = pts.contour(
            isosurfaces=np.linspace(clim[0], clim[1], contours + 2)[1:-1],
            scalars=scalars,
        )
        if lines.n_points:
            lines.points *= 1.002  # just above the surface
            pl.add_mesh(lines, color="white", line_width=1.6, opacity=0.8)

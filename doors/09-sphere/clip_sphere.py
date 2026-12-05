"""Panel frames for the door on Rognes et al., Geosci Model Dev 2013: 1080x1080
PNGs plus frames.json (phase, stamp, projected labels) for render/compose_door.py.

All frames show the re-run's mesh (the GMD supplement's icosahedral sphere mesh, ico5:
5120 triangles) cut open by a clean wedge so the sphere reads as a hollow
shell: light rim along the cut, mid-grey inside.

Phases:
- open: the meshed sphere, cut open, turning slowly (mesh edges strong);
- torus: the supplement's torus example (linear waves, torus_lsw.py), the
  shell cut open by a wedge so its hollow tube shows, turning slowly;
- zoom: the camera moves in on one triangle T, which lights up;
- map: the flat reference triangle T0 (in the screen plane, axes X1, X2) is
  carried onto T, x = G_T(X), and its legs along the reference axes onto the
  columns of the Jacobian, J1 and J2, along T's edges (the map is affine:
  G_T(X) = x0 + J X);
- flow: Williamson test 5 (flow over a mountain), surface height over 15
  days on the cut-open sphere, with contour lines and the mountain's outline.
  A DG0 height (BDM1) is averaged to the vertices; a DG1 height (BDFM2, the
  paper's Fig. 15 spaces) arrives as vertex values. Either way the colours and
  contours come from the vertex values.

Nothing sticks out of the sphere: arrows are flat and lie in T's plane.
Rendering: supersampled (ssaa) and Gouraud-lit with the exact sphere normals,
so that lines and facets do not shimmer as the camera moves.

Usage (any env with pyvista + meshio):
    python clip_sphere.py results/w5_BDFM2_ico5.xdmf results/frames \
        [phase:frac ...] [--palette=change|coolwarm|spruce|ocean|weather]
        [--flow-cut=none|east|south] [--torus=results/torus_RT1.xdmf]
        (defaults: change-glow, none, torus_RT1.xdmf next to the sphere run)
With phase:frac arguments only those frames are written (previews).
"""

import json
import sys
from pathlib import Path

import meshio
import numpy as np
import pyvista as pv
import vtk

from sphere_view import CUT, MOUNTAIN, R, read_series

FPS = 30
SECONDS = {"open": 2.6, "torus": 3.0, "zoom": 3.0, "map": 4.0, "flow": 8.4}
PANEL = 1080
CHAMPAGNE = np.array([232, 215, 171]) / 255
# the meshed sphere: jade outside,
# pale mint inside; the flow cards use the whole sphere and their own colours
GREY = np.array([0x3A, 0x9A, 0x72]) / 255
INSIDE = "#bfe3cf"
T_LONLAT = (-62.0, 22.0)  # the triangle the method cards zoom in on
OBLIQUE, DIST, FOCAL_UP = 62.0, 5.8, -0.1  # method camera (deg; triangle edges)
T0_SCREEN, T0_DEPTH, T0_SIZE = (
    (-0.80, 0.36),
    0.8,
    0.32,
)  # reference triangle (screen units)
OPEN_LON = (-38.0, -18.0)  # camera longitude over the opening (deg)
OPEN_LAT, OPEN_DIST = 26.0, 4.3 * R
FLOW_LON, FLOW_LAT, FLOW_DIST = (-78.0, -52.0), 24.0, 5.3 * R
# aim below the centre: the sphere sits higher, leaving the panel's bottom
# free for the template's colour bar and key
FLOW_FOCAL = np.array([0.0, 0.0, -0.14 * R])
# where the flow cards cut the sphere open: "none" the whole sphere (the
# default: the opening cards show the cut), "east" the opening cards' wedge (it
# lies in the mountain's wake), "south" a window in the southern hemisphere
FLOW_CUTS = {
    "east": CUT,
    "none": None,
    "south": {"lon": (-110.0, -20.0), "lat": (-70.0, -5.0)},
}


def ease(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0.0, 1.0))


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def direction(lon, lat):
    lo, la = np.radians(lon), np.radians(lat)
    return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def slerp(a, b, t):
    a, b = unit(a), unit(b)
    om = np.arccos(np.clip(a @ b, -1, 1))
    if om < 1e-9:
        return a
    return (np.sin((1 - t) * om) * a + np.sin(t * om) * b) / np.sin(om)


# --- the cut-open shell -------------------------------------------------------
def oriented(points, tris):
    """Wind every triangle outwards (the mesh file mixes both orientations)."""
    t = tris.copy()
    a, b, c = (points[t[:, i]] for i in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), a + b + c) < 0
    t[inward] = t[inward][:, [0, 2, 1]]
    return t


def cut_open(surf: pv.PolyData, cut=CUT) -> pv.PolyData:
    """Remove the wedge lon in cut["lon"], lat > cut["lat_min"] (or lat within
    cut["lat"]) with clean planar cuts; point and cell data are carried
    through. cut=None keeps the whole sphere.

    The wedge is the intersection of three half-spaces (two meridian planes and
    one plane of constant height), so it is where f = min(n0.x, n1.x, z - zc)
    is positive. One clip by f cuts only the cells that the wedge's faces pass
    through. (Clipping the whole sphere by each plane in turn would also
    split the cells along each plane's far half: a seam of extra edges from
    pole to pole, seen inside the shell.)"""
    if cut is None:  # the whole sphere
        return surf.copy()
    lo0, lo1 = np.radians(cut["lon"])
    n0 = np.array([-np.sin(lo0), np.cos(lo0), 0.0])  # n0.x > 0: east of lon0
    n1 = np.array([np.sin(lo1), -np.cos(lo1), 0.0])  # n1.x > 0: west of lon1
    lat_lo, lat_hi = cut.get("lat", (cut.get("lat_min", -90.0), 90.0))
    m = surf.copy()
    p = m.points
    f = [p @ n0, p @ n1]
    if lat_lo > -90.0:  # above a plane of constant height
        f.append(p[:, 2] - R * np.sin(np.radians(lat_lo)))
    if lat_hi < 90.0:  # below one
        f.append(R * np.sin(np.radians(lat_hi)) - p[:, 2])
    m.point_data["wedge"] = np.minimum.reduce(f)
    out = m.clip_scalar(scalars="wedge", value=0.0, invert=True).extract_surface()
    out.point_data.remove("wedge")
    return out.triangulate()


def wedge(surf: pv.PolyData, cut) -> pv.PolyData:
    """The part that cut_open removes (lon range only)."""
    lo0, lo1 = np.radians(cut["lon"])
    n0 = np.array([-np.sin(lo0), np.cos(lo0), 0.0])
    n1 = np.array([np.sin(lo1), -np.cos(lo1), 0.0])
    m = surf.copy()
    m.point_data["wedge"] = np.minimum(m.points @ n0, m.points @ n1)
    return m.clip_scalar(scalars="wedge", value=0.0, invert=False).extract_surface()


def rim(shell: pv.PolyData) -> pv.PolyData:
    return shell.extract_feature_edges(
        boundary_edges=True,
        feature_edges=False,
        manifold_edges=False,
        non_manifold_edges=False,
    )


def vertex_values(points, tris, cell_vals):
    """Area-weighted average of a DG0 field at the vertices (for contours)."""
    a, b, c = (points[tris[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    num = np.zeros(len(points))
    den = np.zeros(len(points))
    for i in range(3):
        np.add.at(num, tris[:, i], area * cell_vals)
        np.add.at(den, tris[:, i], area)
    return num / den


def lonlat_ring(lon, lat, radius_deg, n=180, lift=1.004):
    """A circle of the given radius in the longitude-latitude plane, on the
    sphere: Williamson 5's mountain is b = 2000 m (1 - r/R) with
    r = sqrt((lon - lon_c)^2 + (lat - lat_c)^2) in radians (R = pi/9), so its
    contours are these rings, narrower east-west than circles on the sphere
    (by cos(lat))."""
    s = np.linspace(0, 2 * np.pi, n + 1)
    pts = np.array(
        [
            direction(lon + radius_deg * np.cos(a), lat + radius_deg * np.sin(a))
            for a in s
        ]
    )
    return pv.lines_from_points(R * lift * pts)


def circle_on_sphere(lon, lat, radius_deg, n=180, lift=1.004):
    c = direction(lon, lat)
    e1 = unit(np.cross([0, 0, 1], c))
    e2 = np.cross(c, e1)
    r = np.radians(radius_deg)
    s = np.linspace(0, 2 * np.pi, n + 1)
    pts = (
        (
            np.cos(r) * c[None]
            + np.sin(r) * (np.cos(s)[:, None] * e1 + np.sin(s)[:, None] * e2)
        )
        * R
        * lift
    )
    return pv.lines_from_points(pts)


def flat_arrow(start, vec, normal, width, lift):
    """An arrow drawn as a flat polygon in the plane spanned by vec and normal's
    complement (i.e. lying in the cell's plane), lifted along the normal."""
    L = np.linalg.norm(vec)
    d = vec / L
    w = unit(np.cross(normal, d))
    hl, hw, sw = min(0.3 * L, 2.6 * width), 1.25 * width, 0.42 * width
    o = np.asarray(start) + lift * np.asarray(normal)
    pts = [
        o - sw * w,
        o + (L - hl) * d - sw * w,
        o + (L - hl) * d - hw * w,
        o + L * d,
        o + (L - hl) * d + hw * w,
        o + (L - hl) * d + sw * w,
        o + sw * w,
    ]
    pts = np.array(pts)
    poly = pv.PolyData(pts, faces=np.hstack([[7], np.arange(7)])).triangulate()
    outline = pv.lines_from_points(
        np.vstack([pts, pts[:1]]) + 0.2 * lift * np.asarray(normal)
    )
    return poly, outline


def to_pixels(pl, point):
    c = vtk.vtkCoordinate()
    c.SetCoordinateSystemToWorld()
    c.SetValue(*map(float, point))
    x, y = c.GetComputedDoubleDisplayValue(pl.renderer)
    return [round(x, 1), round(PANEL - y, 1)]


def set_camera(pl, position, focal, up):
    pl.camera.position, pl.camera.focal_point, pl.camera.up = (
        tuple(position),
        tuple(focal),
        tuple(up),
    )
    pl.camera.view_angle = 30
    pl.camera_set = True
    pl.renderer.ResetCameraClippingRange()  # tight near/far: no bleed-through


def snap(pl, path):
    pl.render()
    pl.screenshot(str(path))


# line widths are in supersampled pixels: doubled so that they keep their
# on-screen width under ssaa
LW = 2.0


def plotter():
    """Off-screen panel plotter; supersampled so that mesh edges, contours and
    the rim are smooth lines rather than 1-pixel stair-steps that crawl as the
    camera moves."""
    pl = pv.Plotter(off_screen=True, window_size=(PANEL, PANEL), border=False)
    pl.set_background("black")
    pl.enable_anti_aliasing("ssaa")
    return pl


def radial_normals(mesh: pv.PolyData) -> pv.PolyData:
    """Point normals of the exact sphere, for smooth (Gouraud) lighting: the
    facets are then not lit one by one, while the mesh edges stay visible."""
    mesh.point_data["Normals"] = unit_rows(mesh.points)
    mesh.point_data.active_normals_name = "Normals"
    return mesh


def gouraud(actor):
    actor.prop.interpolation = "gouraud"
    return actor


def ramp(colors):
    """A continuous colour map through the given colours (a plain list would
    give pyvista discrete bands)."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("ramp", colors, N=256)


# colour maps for the flow cards: (colour map, ring colour, contour colour).
# "change*" colour the change since day 0 (lower blue, higher red or
# orange; "change-glow" is the default); the others the height itself
PALETTES = {
    "coolwarm": ("coolwarm", tuple(CHAMPAGNE), "white", "black"),
    "spruce": (
        ramp(["#06231b", "#0e3b2c", "#1d6b4f", "#6fae8a", "#e8d7ab"]),
        "white",
        "white",
        "black",
    ),
    "ocean": (
        ramp(["#081a33", "#123f6b", "#1f7a9a", "#5cc0c4", "#e6f4ee"]),
        tuple(CHAMPAGNE),
        "white",
        "black",
    ),
    "weather": ("RdYlBu_r", "white", "white", "black"),
    "change": (
        ramp(["#1f4e9c", "#6f9fd8", "#dcdcdc", "#e08a5f", "#a3271f"]),
        tuple(CHAMPAGNE),
        "#1a1a1a",
        "black",
    ),
    # dark middle: the unchanged sphere stays dark, the waves glow
    "change-glow": (
        ramp(
            [
                "#7fe3ff",
                "#1f8fd6",
                "#16324f",
                "#1c2229",
                "#5a2a14",
                "#e0561c",
                "#ffc06a",
            ]
        ),
        tuple(CHAMPAGNE),
        "#e8e8e8",
        "#cfe3f0",  # light edges: the mesh stays visible on the dark sphere
    ),
    # white middle, saturated ends
    "change-vivid": (
        ramp(["#08306b", "#2c7fd1", "#f4f4f4", "#e0482a", "#6b0010"]),
        tuple(CHAMPAGNE),
        "#1a1a1a",
        "black",
    ),
    # teal to coral
    "change-teal": (
        ramp(["#0b4f6c", "#24a3a0", "#f2efe6", "#f08a5d", "#b8325a"]),
        tuple(CHAMPAGNE),
        "#1a1a1a",
        "black",
    ),
}


# --- the scenes ---------------------------------------------------------------
class MeshScene:
    """open, zoom, map, grad: the grey meshed shell and the triangle T."""

    def __init__(self, points, tris):
        self.surf = pv.PolyData(points, np.hstack([np.full((len(tris), 1), 3), tris]))
        self.shell = cut_open(self.surf)
        cent = points[tris].mean(axis=1)
        k = int(np.argmax(unit_rows(cent) @ direction(*T_LONLAT)))
        self.T = points[tris[k]]  # outward winding: x0, x1, x2
        self.c = self.T.mean(axis=0)
        self.n = unit(np.cross(self.T[1] - self.T[0], self.T[2] - self.T[0]))
        self.L = np.mean(np.linalg.norm(np.roll(self.T, 1, 0) - self.T, axis=1))
        # local frame at T: east, north (tangent), normal
        self.east = unit(np.cross([0, 0, 1], self.n))
        self.north = np.cross(self.n, self.east)
        # camera on the method cards: oblique, looking towards the horizon (the
        # sphere's limb in view above T), T in the upper middle of the panel
        w = unit(0.8 * self.north - 0.6 * self.east)
        a = np.radians(OBLIQUE)
        self.view_m = unit(self.n * np.cos(a) - w * np.sin(a))  # focal -> camera
        self.up_m = unit(w - (w @ self.view_m) * self.view_m)
        self.right_m = unit(np.cross(self.up_m, self.view_m))  # screen right
        self.dist_m = DIST * self.L
        self.focal_m = self.c + FOCAL_UP * self.L * self.up_m
        # number T's corners like T0's on screen (corner, X1 end, X2 end), so
        # the reference triangle is carried over without flipping
        rel = self.T - self.c
        ref = np.array([[-1, -1], [2, -1], [-1, 2]]) / 3.0

        def mismatch(r):
            return sum(
                np.linalg.norm(
                    unit(
                        [rel[(i + r) % 3] @ self.right_m, rel[(i + r) % 3] @ self.up_m]
                    )
                    - unit(ref[i])
                )
                for i in range(3)
            )

        self.T = np.roll(self.T, -min(range(3), key=mismatch), axis=0)

        self.pl = plotter()
        radial_normals(self.shell)
        kw = {"show_edges": True, "edge_color": "black", "line_width": LW * 1.0}
        self.outside = gouraud(
            self.pl.add_mesh(self.shell, color=GREY, culling="back", **kw)
        )
        self.inside = gouraud(
            self.pl.add_mesh(self.shell, color=INSIDE, culling="front", **kw)
        )
        self.rim = self.pl.add_mesh(
            rim(self.shell), color="#d8d8d8", line_width=LW * 2.0
        )
        lift = 1e-4 * R
        self.tri = pv.PolyData(self.T + lift * self.n, faces=[3, 0, 1, 2])
        self.tri.point_data["phi"] = np.array([1.0, 0.0, 0.0])
        self.t_actor = self.pl.add_mesh(
            self.tri,
            color=GREY,
            show_edges=True,
            edge_color="black",
            line_width=LW * 2.0,
        )
        self.extra = []

    def clear_extra(self):
        for a in self.extra:
            self.pl.remove_actor(a)
        self.extra = []

    def add(self, mesh, **kw):
        self.extra.append(self.pl.add_mesh(mesh, **kw))

    def arrow(self, start, vec, width, lift, color="white", normal=None, edge=2.0):
        """A flat arrow lying in the plane with the given normal (T's plane by
        default)."""
        poly, outline = flat_arrow(
            start, vec, self.n if normal is None else normal, width, lift
        )
        self.add(poly, color=color)
        self.add(outline, color="#202020", line_width=LW * edge)

    def edges(self, opacity):
        for a in (self.outside, self.inside):
            a.prop.edge_opacity = opacity

    def t_color(self, s):
        self.t_actor.prop.color = tuple(GREY + s * (CHAMPAGNE - GREY))

    def open_cam(self, t):
        lon = OPEN_LON[0] + ease(t) * (OPEN_LON[1] - OPEN_LON[0])
        return OPEN_DIST * direction(lon, OPEN_LAT), np.zeros(3), (0, 0, 1)

    def method_cam(self, drift=0.0):
        v = slerp(self.view_m, self.view_m + 0.25 * self.right_m, drift)
        return self.focal_m + self.dist_m * v, self.focal_m, self.up_m

    def reference(self):
        """T0 in a plane parallel to the screen, upper left of T (placed in screen
        coordinates for the method camera): corner, X1 end, X2 end."""
        pos = self.method_cam()[0]
        depth = T0_DEPTH * self.dist_m
        half = depth * np.tan(np.radians(15))
        o = (
            pos
            - depth * self.view_m
            + half * (T0_SCREEN[0] * self.right_m + T0_SCREEN[1] * self.up_m)
        )
        s = T0_SIZE * half
        return np.array([o, o + s * self.right_m, o + s * self.up_m])

    def frame(self, phase, t):
        """Set up the scene for phase at fraction t; returns frame info."""
        pl, info = self.pl, {"phase": phase}
        self.clear_extra()
        labels = []
        if phase == "open":
            self.edges(0.65)
            self.t_color(0.0)
            set_camera(pl, *self.open_cam(t))
        elif phase == "zoom":
            s = ease(t)
            self.edges(0.65 - 0.15 * s)
            self.t_color(ease((t - 0.35) / 0.5))
            p0, f0, _ = self.open_cam(1.0)
            p1, f1, u1 = self.method_cam()
            d0, d1 = unit(p0 - f0), unit(p1 - f1)
            dist = np.exp(
                np.log(np.linalg.norm(p0 - f0)) * (1 - s) + np.log(self.dist_m) * s
            )
            focal = f0 + s * (f1 - f0)
            up = unit(slerp([0, 0, 1], u1, s))
            set_camera(pl, focal + dist * slerp(d0, d1, s), focal, up)
            if t > 0.8:
                labels.append(self.label("T", self.c, (t - 0.8) / 0.2))
        else:
            self.edges(0.5)
            self.t_color(1.0)
            set_camera(pl, *self.method_cam(drift=self.drift(phase, t)))
            getattr(self, phase)(t, labels)
        info["labels"] = [lab for lab in labels if lab]
        return info

    @staticmethod
    def drift(phase, t):
        start = {"map": 0.0}[phase]
        return start + t / 2

    def label(self, text, point, alpha=1.0, size=36, offset=(0.0, 0.0)):
        p = (
            np.asarray(point)
            + offset[0] * self.L * self.right_m
            + offset[1] * self.L * self.up_m
        )
        return {
            "text": text,
            "xy": to_pixels(self.pl, p),
            "size": size,
            "alpha": round(float(np.clip(alpha, 0, 1)), 3),
        }

    def map(self, t, labels):
        T0 = self.reference()
        a_in = ease(t / 0.2)
        ref = pv.PolyData(T0, faces=[3, 0, 1, 2])
        self.add(
            ref,
            color="#9fb3c8",
            opacity=a_in,
            show_edges=True,
            edge_color="white",
            line_width=LW * 2.0,
        )
        for k, name in ((1, "X₁"), (2, "X₂")):
            end = T0[0] + 1.3 * (T0[k] - T0[0])
            self.add(
                pv.Line(T0[0], end), color="#cfcfcf", line_width=LW * 2.0, opacity=a_in
            )
            labels.append(self.label(name, end + 0.18 * (T0[k] - T0[0]), a_in, 30))
        labels.append(self.label("T₀", T0.mean(axis=0), a_in, 34))
        s = ease((t - 0.25) / 0.55)
        if 0 < s:
            moving = (1 - s) * T0 + s * (self.T + 2e-4 * R * self.n)
            self.add(
                pv.PolyData(moving, faces=[3, 0, 1, 2]),
                color=tuple(CHAMPAGNE),
                opacity=0.85,
                show_edges=True,
                edge_color="white",
                line_width=LW * 2.0,
            )
            for k in range(3):  # where each corner goes
                self.add(
                    pv.Line(T0[k], moving[k]),
                    color="#bbbbbb",
                    line_width=LW * 1.2,
                    opacity=0.6 * (1 - ease((t - 0.85) / 0.15)),
                )
        labels.append(self.label("T", self.c, ease((t - 0.7) / 0.2), 36, (0.0, -0.05)))


def unit_rows(a):
    return a / np.linalg.norm(a, axis=1)[:, None]


class FlowScene:
    """flow: surface height on the sphere over the 15 days.

    Smooth in time: frames at evenly spaced times, each linearly interpolated
    between the run's hourly outputs (not every other output, which would step
    2 h or 3 h at random). Smooth in space: colours and contours are drawn on
    a butterfly-subdivided copy of the mesh (16x the cells, through the
    computed vertex values, projected onto the sphere), so contour lines do
    not bend at every cell edge and wriggle as the waves move. The
    computed mesh itself is drawn on top: its edges as arcs on the sphere."""

    def __init__(
        self, points, tris, steps, n_frames, palette="change-glow", cut="none"
    ):
        times = np.array([s[0] for s in steps])
        hs = np.array([s[1] for s in steps])
        per_cell = hs.shape[1] == len(tris)  # DG0 depth; else vertex values (DG1)
        vals = np.array([vertex_values(points, tris, h) if per_cell else h for h in hs])
        tf = np.linspace(times[0], times[-1], n_frames)
        k = np.clip(np.searchsorted(times, tf, side="right") - 1, 0, len(times) - 2)
        w = ((tf - times[k]) / (times[k + 1] - times[k]))[:, None]
        frames = (1 - w) * vals[k] + w * vals[k + 1]
        self.times, self.n = tf, n_frames
        self.change = palette.startswith("change")
        faces = np.hstack([np.full((len(tris), 1), 3), tris])
        surf = pv.PolyData(points, faces)
        for j in range(n_frames):
            surf.point_data[f"p{j}"] = frames[j]  # surface height: the contours
            # coloured: the height itself, or its change since day 0
            surf.point_data[f"c{j}"] = frames[j] - vals[0] if self.change else frames[j]
        hmin, hmax = float(vals.min()), float(vals.max())
        if self.change:  # symmetric, wide enough for every output: no clipping
            top = 50.0 * np.ceil(np.abs(vals - vals[0]).max() / 50.0)
            self.clim = (-top, top)
        else:
            self.clim = (hmin, hmax)
        fine = surf.subdivide(2, subfilter="butterfly")
        fine.points = R * unit_rows(fine.points)
        self.shell = radial_normals(cut_open(fine, FLOW_CUTS[cut]))
        self.shell.point_data["h"] = self.shell.point_data["c0"].copy()
        self.pl = plotter()
        cmap, circle, self.line_color, edges = PALETTES[palette]
        gouraud(
            self.pl.add_mesh(
                self.shell,
                scalars="h",
                cmap=cmap,
                clim=self.clim,
                culling="back",
                show_scalar_bar=False,
            )
        )
        gouraud(self.pl.add_mesh(self.shell, color=INSIDE, culling="front"))
        # the computed mesh: each edge as an arc just above the sphere
        coarse = cut_open(
            pv.PolyData(points, faces), FLOW_CUTS[cut]
        ).extract_all_edges()
        ends = coarse.lines.reshape(-1, 3)[:, 1:]
        s5 = np.linspace(0.0, 1.0, 5)[None, :, None]
        arcs = (1 - s5) * coarse.points[ends[:, 0]][:, None] + s5 * coarse.points[
            ends[:, 1]
        ][:, None]
        arcs = 1.0012 * R * unit_rows(arcs.reshape(-1, 3))
        cells = np.hstack(
            [np.full((len(ends), 1), 5), np.arange(5 * len(ends)).reshape(-1, 5)]
        )
        self.pl.add_mesh(
            pv.PolyData(arcs, lines=cells),
            color=edges,
            line_width=LW * 0.8,
            opacity=0.22 if edges == "black" else 0.12,
        )
        edge = rim(self.shell)
        if edge.n_points:  # no rim when the sphere is whole
            self.pl.add_mesh(edge, color="#d8d8d8", line_width=LW * 2.0)
        # the mountain, drawn as on a map (it lies under the fluid and is 2 km
        # high on a 6371 km sphere): its base and its 500 m contours, from the
        # test's formula (a cone in longitude-latitude, 2000 m at the centre,
        # radius 20 deg), and a flat summit dot
        for r, lw in ((20.0, 3.0), (15.0, 2.0), (10.0, 2.0), (5.0, 2.0)):
            self.pl.add_mesh(
                lonlat_ring(*MOUNTAIN, r), color=circle, line_width=LW * lw
            )
        dot = lonlat_ring(*MOUNTAIN, 1.0, n=24, lift=1.003).points
        self.pl.add_mesh(
            pv.PolyData(dot, faces=[len(dot), *range(len(dot))]), color=circle
        )
        self.levels = np.linspace(hmin, hmax, 16)[1:-1]
        self.lines = None

    def frame(self, t):
        j = round(t * (self.n - 1))
        self.shell.point_data["h"][:] = self.shell.point_data[f"c{j}"]
        self.shell.Modified()
        if self.lines is not None:
            self.pl.remove_actor(self.lines)
        iso = self.shell.contour(isosurfaces=self.levels, scalars=f"p{j}")
        self.lines = None
        if iso.n_points:
            iso.points *= 1.002
            self.lines = self.pl.add_mesh(
                iso, color=self.line_color, line_width=LW * 1.6, opacity=0.75
            )
        lon = FLOW_LON[0] + ease(t) * (FLOW_LON[1] - FLOW_LON[0])
        set_camera(
            self.pl,
            FLOW_FOCAL + FLOW_DIST * direction(lon, FLOW_LAT),
            FLOW_FOCAL,
            (0, 0, 1),
        )
        day = self.times[j] / 86400.0
        below = R * direction(MOUNTAIN[0], MOUNTAIN[1] - 24.0)  # under the base circle
        return {
            "phase": "flow",
            "day": round(day, 3),
            "stamp": f"day {day:.0f}" if day >= 1 or day == 0 else f"day {day:.1f}",
            "labels": [
                {"text": "mountain, 2 km", "xy": to_pixels(self.pl, below), "size": 28}
            ],
        }


# --- the torus (the supplement's examples/torus, ported: torus_lsw.py) -------
TORUS_R = 1.0  # major radius (the tube's centre line); minor radius 0.25
TORUS_CUT = {"lon": (-35.0, 35.0)}  # the wedge removed, around the x axis
TORUS_T_SHOWN = 2.0  # of the run's T = 10, so the waves move 5x slower


def torus_normals(points):
    c = np.column_stack([points[:, 0], points[:, 1], 0 * points[:, 2]])
    c = TORUS_R * unit_rows(c + 1e-30)
    return unit_rows(points - c)


class TorusScene:
    """torus: the depth perturbation of the linear waves on the cut-open torus."""

    def __init__(self, xdmf, n_frames, palette="change-glow", t_shown=TORUS_T_SHOWN):
        with meshio.xdmf.TimeSeriesReader(xdmf) as r:
            points, cells = r.read_points_cells()
            steps = [r.read_data(k) for k in range(r.num_steps)]
        times = np.array([st[0] for st in steps])
        tris = np.concatenate([c.data for c in cells if c.type == "triangle"])
        a, b, c = (points[tris[:, i]] for i in range(3))
        inward = (
            np.einsum(
                "ij,ij->i", np.cross(b - a, c - a), torus_normals((a + b + c) / 3)
            )
            < 0
        )
        tris[inward] = tris[inward][:, [0, 2, 1]]  # wind every cell outwards
        surf = pv.PolyData(points, np.hstack([np.full((len(tris), 1), 3), tris]))
        out = np.array(
            [
                vertex_values(
                    points, tris, np.concatenate(st[2]["depth_perturbation"]).ravel()
                )
                for st in steps
            ]
        )
        # frames at evenly spaced times in [0, t_shown], interpolated linearly
        tf = np.linspace(0.0, t_shown, n_frames)
        k = np.clip(np.searchsorted(times, tf, side="right") - 1, 0, len(times) - 2)
        w = ((tf - times[k]) / (times[k + 1] - times[k]))[:, None]
        vals = list((1 - w) * out[k] + w * out[k + 1])
        top = 0.01 * np.ceil(100 * max(abs(v).max() for v in vals))
        self.clim = (-top, top)
        for j, v in enumerate(vals):
            surf.point_data[f"d{j}"] = v
        self.n = len(vals)
        shell = cut_open(surf, TORUS_CUT)
        shell.point_data["Normals"] = torus_normals(shell.points)
        shell.point_data.active_normals_name = "Normals"
        shell.point_data["d"] = shell.point_data["d0"].copy()
        self.shell = shell
        cmap, _rings, _lines, edges = PALETTES[palette]
        kw = {
            "show_edges": True,
            "edge_color": edges,
            "line_width": LW * 0.8,
            "edge_opacity": 0.14,
        }
        self.pl = plotter()
        gouraud(
            self.pl.add_mesh(
                shell,
                scalars="d",
                cmap=cmap,
                clim=self.clim,
                culling="back",
                show_scalar_bar=False,
                **kw,
            )
        )
        # a dark inside and a bright rim: the cut reads as the opening of a
        # hollow tube, not as a solid end
        gouraud(self.pl.add_mesh(shell, color="#30363c", culling="front", **kw))
        self.pl.add_mesh(rim(shell), color="#f0f0f0", line_width=LW * 2.5)
        # the cut-away wedge as a faint ghost: the whole torus is outlined
        ghost = wedge(surf, TORUS_CUT)
        ghost.point_data["Normals"] = torus_normals(ghost.points)
        ghost.point_data.active_normals_name = "Normals"
        # (its mesh lines, faint, and a whisper of surface: a solid ghost read
        # as a grey band)
        self.pl.add_mesh(
            ghost.extract_all_edges(),
            color="#cfe3f0",
            line_width=LW * 0.8,
            opacity=0.22,
        )
        gouraud(self.pl.add_mesh(ghost, color="#dbe7ee", opacity=0.05))
        self.pl.enable_depth_peeling()

    def frame(self, t):
        j = round(t * (self.n - 1))
        self.shell.point_data["d"][:] = self.shell.point_data[f"d{j}"]
        self.shell.Modified()
        az = np.radians(-70.0 + 40.0 * ease(t))  # the camera swings round the gap
        el = np.radians(38.0)
        pos = 5.0 * np.array(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
        )
        set_camera(self.pl, pos, (0.0, 0.0, -0.08), (0, 0, 1))
        return {"phase": "torus"}


def main(xdmf, out_dir, only=None, palette="change-glow", cut="none", torus_xdmf=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    points, tris, steps = read_series(xdmf)
    tris = oriented(points, tris)
    counts = {p: round(s * FPS) for p, s in SECONDS.items()}
    jobs = [(p, k / (n - 1)) for p, n in counts.items() for k in range(n)]
    if only:
        jobs = [(p, float(f)) for p, f in (a.split(":") for a in only)]
    mesh = MeshScene(points, tris)
    flow = None
    torus = None
    torus_xdmf = torus_xdmf or str(Path(xdmf).with_name("torus_RT1.xdmf"))
    frames = []
    for k, (phase, t) in enumerate(jobs):
        if phase == "flow":
            if flow is None:
                flow = FlowScene(points, tris, steps, counts["flow"], palette, cut)
            info, pl = flow.frame(t), flow.pl
        elif phase == "torus":
            if torus is None:
                torus = TorusScene(torus_xdmf, counts["torus"], palette)
            info, pl = torus.frame(t), torus.pl
        else:
            info, pl = mesh.frame(phase, t), mesh.pl
        name = f"f{k:04d}.png" if not only else f"preview_{phase}_{t:.2f}.png"
        snap(pl, out / name)
        frames.append(info)
    if not only:
        meta = {
            "fps": FPS,
            "frames": frames,
            "clim": list(flow.clim),
            "triangles": len(tris),
        }
        (out / "frames.json").write_text(json.dumps(meta))
    print(
        f"wrote {len(frames)} frames to {out}"
        + (f"; height range {flow.clim}" if flow else "")
    )


if __name__ == "__main__":
    opts = dict(a[2:].split("=", 1) for a in sys.argv[3:] if a.startswith("--"))
    only = [a for a in sys.argv[3:] if not a.startswith("--")]
    main(
        sys.argv[1],
        sys.argv[2],
        only or None,
        opts.get("palette", "change-glow"),
        opts.get("flow-cut", "none"),
        opts.get("torus"),
    )

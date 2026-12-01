"""Locate the KNP-EMI config's point-evaluation coordinates on a mesh.

For each ICS/ECS point: the label of the tetrahedron containing it (1 = ECS).
For each membrane (gamma) point: the nearest membrane facets and their tags.
Used to check that coordinates chosen on the chapter's mesh still land in the
intended cell on the regenerated mesh.

Usage: python locate_points.py <mesh.xdmf> <facets.xdmf> <config.yaml>
"""

import sys

import meshio
import numpy as np
import pyvista as pv
import yaml


def main(mesh_file: str, facet_file: str, config_file: str) -> None:
    # The config uses a custom !range tag (cell tag ranges); not needed here.
    yaml.SafeLoader.add_constructor("!range", lambda loader, node: None)
    with open(config_file) as f:
        cfg = yaml.safe_load(f)
    pts = cfg["point_evaluation"]
    mesh = meshio.read(mesh_file)
    labels = np.concatenate(mesh.cell_data["label"]).ravel()
    grid = pv.UnstructuredGrid(
        {pv.CellType.TETRA: mesh.cells_dict["tetra"]}, mesh.points
    )

    for kind in ("ics_points", "ecs_points"):
        for x in pts[kind]:
            c = grid.find_containing_cell(x)
            lab = labels[c] if c >= 0 else None
            # also the labels within 20 nm, to see how close the point is to a membrane
            near = grid.find_cells_within_bounds(
                np.repeat(x, 2) + np.tile([-20, 20], 3)
            )
            print(
                f"{kind:12s} {x}: in label {lab}; labels within 20 nm {sorted(set(labels[near]))}"
            )

    facets = meshio.read(facet_file)
    tris = facets.cells_dict["triangle"]
    ftags = np.concatenate(next(iter(facets.cell_data.values()))).ravel()
    membrane = (ftags >= 2) & (ftags <= labels.max())
    centroids = mesh.points[tris[membrane]].mean(axis=1)
    for x in pts["gamma_points"]:
        d = np.linalg.norm(centroids - np.asarray(x), axis=1)
        idx = np.argsort(d)[:4]
        near = ", ".join(f"tag {ftags[membrane][i]} at {d[i]:.0f} nm" for i in idx)
        print(f"gamma_point  {x}: nearest membrane facets {near}")
    print(f"glia tags {cfg['glia_tags']}, stimulus tags {cfg['stimulus_tags']}")


if __name__ == "__main__":
    main(*sys.argv[1:4])

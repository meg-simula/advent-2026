"""Stand-in for FreeSurfer's `mris_convert <surf> <out>.stl` (Book I ch. 3, all.sh).

Reads a FreeSurfer surface with nibabel and writes it as STL with the same vertex
coordinates (FreeSurfer surface RAS, mm) and triangles, as mris_convert does.
Usage: python fs_surface_to_stl.py lh.pial lh.pial.stl
"""

import sys

import meshio
import nibabel.freesurfer as fs

coords, faces = fs.read_geometry(sys.argv[1])
meshio.write(sys.argv[2], meshio.Mesh(coords, [("triangle", faces)]), binary=True)
print(f"{sys.argv[1]} -> {sys.argv[2]}: {len(coords)} vertices, {len(faces)} triangles")

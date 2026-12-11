#!/bin/bash
# MRI2FEM Book I ch. 3 (Mardal et al., Springer 2022): the chapter's pipeline
# (github.com/kent-and/mri2fem, commit 3a8facb, mri2fem/mri2fem/chp3/all.sh):
# FreeSurfer pial surface -> STL -> SVMTK volume meshes, remeshing, smoothing,
# repair -> FEniCS mesh -> 72 h tracer diffusion (diffusion.py).
# Environment: envs/mri2fem-twocomp (conda: FEniCS 2019.1.0, SVMTK 1.3.0, meshio,
# nibabel; the environment.yml of github.com/jorgenriseth/mri2fem-multicompartment
# v2.1), memory-capped.
# Differences from all.sh: mris_convert (FreeSurfer, licensed install) is replaced
# by fs_surface_to_stl.py (nibabel); ernie.xdmf is written with the chapter folder's
# own SVMTk-tet-mesh-to-FEniCS-XDMF.py (the repo's 2023 workaround for meshio's
# .mesh -> .xml change), as its README says.
# Input surface: the repo's chp3/lh.pial (= freesurfer/ernie/surf/lh.pial of the
# MRI2FEM dataset, Zenodo 4899120). Work and outputs in ./work/.
# Usage: run.sh [step ...]   steps: stl mesh remesh smooth repair mesh2 xdmf diffusion
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CODE="$ROOT/external/mri2fem-book1"
ENV="$ROOT/envs/mri2fem-twocomp"
[ -d "$CODE/.git" ] || git clone https://github.com/kent-and/mri2fem.git "$CODE"
git -C "$CODE" checkout -q 3a8facb
CHP="$CODE/mri2fem/mri2fem/chp3"
W="$HERE/work"
mkdir -p "$W"
STEPS=${*:-stl mesh remesh smooth repair mesh2 xdmf diffusion}
PY="conda run -p $ENV --no-capture-output python3"
cap() { "$ROOT/smoke/memcap.sh" "${BOOK1_MEM:-12G}" "$@"; }
t() { local t0=$(date +%s); "$@"; echo "[step took $(( $(date +%s) - t0 )) s]"; }
cd "$W"
# The chapter scripts read/write in their own folder: run copies in ./work.
cp --update=none "$CHP"/*.py "$W/"
cp --update=none "$CHP/lh.pial" "$W/"
# smoothing/meshing inputs that all.sh expects from earlier runs are produced below
for s in $STEPS; do
  echo "=== $s"
  case $s in
    stl) t cap $PY "$HERE/fs_surface_to_stl.py" lh.pial lh.pial.stl ;;
    mesh) cp --update=none "$CHP/lh.pial.smooth.stl" . ; t cap $PY surface_to_mesh.py ;;
    remesh) t cap $PY remesh_surface.py ;;
    smooth) t cap $PY smooth_surface.py ;;
    repair) t cap $PY svmtk_repair_utilities.py ;;
    mesh2) t cap $PY surface_to_mesh.py ;;
    xdmf) t cap $PY SVMTk-tet-mesh-to-FEniCS-XDMF.py ernie.mesh
          t cap $PY SVMTk-tet-mesh-to-FEniCS-XDMF.py lh.mesh ;;
    diffusion) t cap $PY diffusion.py ;;
  esac
done

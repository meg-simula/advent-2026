#!/bin/bash
# MRI2FEM I door: the chapter 3 pipeline's meshing and diffusion again, with
# a finer mesh: SVM-Tk's resolution 64 instead
# of the default 16 for the smoothed surface (the book's own higher setting:
# Fig. 3.2 right, lh64.mesh in surface_to_mesh.py). Only that one argument
# differs: work_fine/surface_to_mesh_64.py is surface_to_mesh.py's
# create_volume_mesh, called once as
#   create_volume_mesh("lh.pial.smooth.stl", "ernie.mesh", 64);
# SVMTk-tet-mesh-to-FEniCS-XDMF.py and diffusion.py are the chapter's,
# unchanged (72 h, tau = 3 min, D = 7.2e-3 mm^2/min, the same boundary value).
# Input: work/lh.pial.smooth.stl (run.sh's smoothing step). Memory-capped.
# Usage: run_fine.sh [step ...]   steps: mesh xdmf diffusion
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
ENV="$ROOT/envs/mri2fem-twocomp"
W="$HERE/work_fine"
mkdir -p "$W/results"
STEPS=${*:-mesh xdmf diffusion}
PY="conda run -p $ENV --no-capture-output python3"
cap() { "$ROOT/smoke/memcap.sh" "${FINE_MEM:-8G}" "$@"; }
t() { local t0=$(date +%s); "$@"; echo "[step took $(( $(date +%s) - t0 )) s]"; }
cd "$W"
cp --update=none "$HERE/work/lh.pial.smooth.stl" "$HERE/work/SVMTk-tet-mesh-to-FEniCS-XDMF.py" \
  "$HERE/work/diffusion.py" .
python3 - "$HERE/work/surface_to_mesh.py" <<'PY'
import sys
src = open(sys.argv[1]).read()
head = src[: src.index("# Create mesh")]  # the book's function, unchanged
open("surface_to_mesh_64.py", "w").write(
    head + '# Finer mesh from the smoother surface (resolution 64, as lh64.mesh)\n'
    'create_volume_mesh("lh.pial.smooth.stl", "ernie.mesh", 64)\n'
)
PY
for s in $STEPS; do
  echo "=== $s"
  case $s in
    mesh) t cap $PY surface_to_mesh_64.py ;;
    xdmf) t cap $PY SVMTk-tet-mesh-to-FEniCS-XDMF.py ernie.mesh ;;
    diffusion) t cap $PY diffusion.py ;;
  esac
done

#!/bin/bash
# Daversin-Catty et al., ACM Trans Math Softw 2021: the door video. The paper's
# examples re-run (run.sh), the frames, composed by render/compose_door.py from
# video.yml.
# Usage: make_video.sh [--from STEP] [4x5|16x9]
#   step 0: the re-runs (Poisson, Stokes traction / standard; each < 2 min)
#   step 1: the assembly data (run_data.sh: md_data.py in the cited image) and
#           frames (md_frames.py, md_assembly_frames.py, md_uses_frames.py,
#           md_codim_frames.py, md_builton_frames.py, merged by merge_frames.py);
#   step 2: compose
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
CAP="$ROOT/smoke/memcap.sh"
ENV="$ROOT/envs/knp-emi-cgx"  # pyvista, matplotlib, seaborn
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$HERE"

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { nice "$CAP" "${MEM:-6G}" conda run -p "$ENV" --no-capture-output python "$@"; }

run 0 "$HERE/results/poisson/poisson-lm-3D-0.pvd" "$HERE/run.sh" poisson Poisson/poisson_lm_3D.py 20m
run 0 "$HERE/results/traction/Stokes-TractionBCs-v.pvd" "$HERE/run.sh" traction Stokes-Traction/stokes_traction_bcs.py 10m
run 0 "$HERE/results/traction/Stokes-NoTractionBCs-v.pvd" "$HERE/run.sh" traction Stokes-Traction/stokes_no_traction_bcs.py 10m
run 1 "$HERE/results/assembly/data_n2.json" "$HERE/run_data.sh" 2
run 1 "$HERE/results/frames2/frames.json" py md_assembly_frames.py frames results/frames2
run 1 "$HERE/results/uses_frames/uses.json" py md_uses_frames.py frames results/uses_frames
run 1 "$HERE/results/frames3/frames.json" python3 merge_frames.py results/frames3
run 1 "$HERE/results/codim_frames/codim.json" py md_codim_frames.py frames results/codim_frames  # the opening
run 1 "$HERE/results/built_on/built_on.json" py md_builton_frames.py results/built_on  # the closing clips (the doors on 17 and 9 Dec)
run 1 "$HERE/results/frames/frames.json" py md_frames.py frames results/frames  # the computed Poisson example (meshes, poisson, stokes)
run 1 "$HERE/results/frames4/frames.json" python3 merge_frames.py results/frames4
mkdir -p "$HERE/results/video"
run 2 "$HERE/results/video/37-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/37-$FMT.mp4" "$FMT"
echo "done: results/video/37-$FMT.mp4, its thumbnail and results/video/37-$FMT-slides/"

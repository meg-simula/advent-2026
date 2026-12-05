#!/bin/bash
# Door on Rognes et al., Geosci Model Dev 2013, end to end: meshes -> re-run
# -> 3D frames -> video and carousel. Each step is skipped when its output
# exists, so a rerun only redoes what is missing; `--from N` redoes steps N and
# later.
#
#   1  meshes     get_meshes.sh (icosahedral meshes from the GMD supplement)
#   2  re-run     run.sh: Williamson 5, BDFM2 on ico5 (the paper's Fig. 15 spaces), 15 days, hourly
#                 (ported w5.py, legacy FEniCS container)          ~110 min, <1 GB
#   3  frames     clip_sphere.py -> results/frames/ (618 frames)   ~3 min, 1 GB
#   4  compose    ../../render/compose_door.py video.yml -> results/video/
#
# Usage: make_video.sh [--from N] [4x5|16x9]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99  # default: skip every step whose output exists
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
ENV="$ROOT/envs/knp-emi-cgx"  # pyvista + meshio (the render env shared with the door on 1 Dec)
CAP="$ROOT/smoke/memcap.sh"
cd "$HERE"

run() {  # run <step> <output that marks it done> <command...>
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { "$CAP" "${MEM:-4G}" conda run -p "$ENV" --no-capture-output python "$@"; }

run 1 "$HERE/meshes/sphere_ico5_earth.xml.gz" ./get_meshes.sh
run 2 "$HERE/results/w5_BDFM2_ico5.xdmf" ./run.sh --family BDFM --order 2 --mesh 5 --days 15 --output-hours 1
run 3 "$HERE/results/frames/frames.json" py clip_sphere.py results/w5_BDFM2_ico5.xdmf results/frames "--palette=${PALETTE:-change-glow}" "--flow-cut=${FLOW_CUT:-none}"
mkdir -p "$HERE/results/video"
run 4 "$HERE/results/video/09-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/09-$FMT.mp4" "$FMT"
echo "done: results/video/09-$FMT.mp4, its thumbnail and results/video/09-$FMT-slides/"

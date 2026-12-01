#!/bin/bash
# Ch.11 door, end to end: mesh -> re-run -> checks -> traces -> 3D frames ->
# video and carousel. Each step is skipped when its output exists, so a rerun
# only redoes what is missing; `--from N` redoes steps N and later.
#
#   1  mesh       make_mesh.sh (emimesh @ b81c9155, public MICrONS data)   ~20 min
#   2  re-run     run_knpemi.sh 10 (published KNP-EMI code, 1 AP, 5 ms)    ~90 min, 10 GB
#   3  check      check_checkpoints.py  -> results/1AP/check_checkpoints.txt
#   4  traces     traces.py             -> results/1AP/traces.json
#   5  3D frames  clip_potassium_3d.py  -> results/clip3d/  (cube reveal, firing block)
#   6  glia       clip_glia.py          -> results/clip_glia/ (astrocyte at 2.5 ms)
#   7  compose    ../../render/compose_door.py video.yml -> results/video/
#
# Usage: make_video.sh [--from N] [4x5|16x9]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99  # default: skip every step whose output exists
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
CASE="envelopsize+18_edgelengthr+0.0125"
MESHDIR="$ROOT/external/emimesh/results/cortical_mm3/meshes/size+5000/dx+20_ncells+100/$CASE"
RES="$HERE/results/1AP"
ENV="$ROOT/envs/knp-emi-cgx"
CAP="$ROOT/smoke/memcap.sh"
cd "$HERE"

run() {  # run <step> <output that marks it done> <command...>
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { "$CAP" "${MEM:-8G}" conda run -p "$ENV" --no-capture-output python "$@"; }
check_step() { py check_checkpoints.py "$RES" 0 32 60 120 200 | grep -v -e Warning -e "^memcap" > "$RES/check_checkpoints.txt"; }

run 1 "$MESHDIR/mesh.xdmf" ./make_mesh.sh config_edge0125.yml "$CASE"
run 2 "$RES/checkpoints" "$CAP" 16G ./run_knpemi.sh 10
run 3 "$RES/check_checkpoints.txt" check_step
run 4 "$RES/traces.json" py traces.py "$RES"
run 5 "$HERE/results/clip3d/frames.json" py clip_potassium_3d.py "$RES" "$HERE/results/clip3d"
run 6 "$HERE/results/clip_glia/frames.json" py clip_glia.py "$RES" "$HERE/results/clip_glia" 100
mkdir -p "$HERE/results/video"
MEM=4G run 7 "$HERE/results/video/ch11-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/ch11-$FMT.mp4" "$FMT"
echo "done: results/video/ch11-$FMT.mp4, its thumbnail and results/video/ch11-$FMT-slides/"

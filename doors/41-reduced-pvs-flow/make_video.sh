#!/bin/bash
# Daversin-Catty et al., Front Phys 2022: the door's frames and video from the
# re-run of model C12 (run.sh script_C12.py: the reduced 1D model, then the
# full 3D Stokes-ALE model; ~2 h serial). Each step is skipped when its
# output exists; `--from N` redoes steps N and later.
#
#   2  traces   traces.py -> results/traces.json, results/results_C12/costs.json
#   3  frames   pvs_frames.py -> results/frames/ (flow, sections, line, profile,
#               cost; the network card from door_1d.py's run)
#   4  compose  ../../render/compose_door.py video.yml -> results/video/
#
# Usage: make_video.sh [--from N] [4x5|16x9]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
CAP="$ROOT/smoke/memcap.sh"
ENV="$ROOT/envs/knp-emi-cgx"  # pyvista, h5py, meshio, seaborn
cd "$HERE"

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { "$CAP" "${MEM:-6G}" conda run -p "$ENV" --no-capture-output python "$@"; }

run 2 "$HERE/results/traces.json" py traces.py
run 3 "$HERE/results/frames/frames.json" py pvs_frames.py frames results/frames 3
mkdir -p "$HERE/results/video"
run 4 "$HERE/results/video/41-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/41-$FMT.mp4" "$FMT"
echo "done: results/video/41-$FMT.mp4, its thumbnail and results/video/41-$FMT-slides/"

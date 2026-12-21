#!/bin/bash
# Causemann et al., PNAS 2026: frames and video from the eX3 runs
# (baseline, 4x and 8x stiffer PVS; see README.md and ex3/). Inputs, copied home
# from eX3: results/mesh/ (the paper's artnew mesh), results/video_region/<case>/
# (region.npz), results/video_flux/cardiac-closed/ (fluid_flux.vtu: the
# baseline's flux on the PVS and ECS over the last beat) and
# results/artnew_<case>_flow_metrics.yml. Each step is skipped when its output
# exists; `--from N` redoes steps N and later.
#
#   1  3D frames   opening.py   -> results/frames3d/ (opening, zoom to the gap)  ~15 s
#   2  3D flow     streamlines3d.py -> results/frames_flow3d/ (one beat)        ~3 min
#   3  gap frames  gap_flow.py  -> results/frames_gap/ (three panels, traces)
#   4  compose     ../../render/compose_door.py video.yml -> results/video/
#
# Usage: make_video.sh [--from N] [4x5|16x9]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
ENV="$ROOT/envs/knp-emi-cgx"  # pyvista + meshio
CAP="$ROOT/smoke/memcap.sh"
cd "$HERE"

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { "$CAP" "${MEM:-8G}" conda run -p "$ENV" --no-capture-output python "$@"; }

run 1 "$HERE/results/frames3d/frames.json" py opening.py --frames results/mesh/artnew.xdmf results/frames3d
MEM=16G run 2 "$HERE/results/frames_flow3d/frames.json" py streamlines3d.py frames results/frames_flow3d 4
run 3 "$HERE/results/frames_gap/frames.json" py gap_flow.py --frames results/frames_gap 180
mkdir -p "$HERE/results/video"
MEM=4G run 4 "$HERE/results/video/63-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/63-$FMT.mp4" "$FMT"
echo "done: results/video/63-$FMT.mp4, its thumbnail and results/video/63-$FMT-slides/"

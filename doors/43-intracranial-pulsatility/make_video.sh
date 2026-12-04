#!/bin/bash
# Door on Causemann et al., Fluids Barriers CNS 2022: frames and video from
# the coarse-mesh re-run (run.sh, configs/standardNt240ooc.yml ->
# results/coarseBrainMesh_standardNt240ooc/, with the authors' post-processing,
# postprocess.sh) and the traces (results/traces.json, from the
# post-processing's time series). Each step is skipped when its output exists;
# `--from N` redoes steps N and later.
#
#   0  views    extract_views.py -> $RUN/views.npz (surfaces, cuts, fields
#               of the last beat; any mesh)  ~1 min on the coarse mesh
#   1  frames   cranial_frames.py -> results/frames/ (head, brain, vent)  ~5 min
#   2  compose  ../../render/compose_door.py video.yml -> results/video/
#
# Usage: [RUN=results/<mesh>_<config>] make_video.sh [--from N] [4x5|16x9]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
CAP="$ROOT/smoke/memcap.sh"
ENV="$ROOT/envs/knp-emi-cgx"  # pyvista, meshio
cd "$HERE"

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { "$CAP" "${MEM:-8G}" conda run -p "$ENV" --no-capture-output python "$@"; }

export RUN="${RUN:-results/fineBrainMesh_standardNt240}"  # the paper's mesh, run on eX3 (views.npz extracted there)
MESH="$(basename "$RUN" | cut -d_ -f1)"
LABELS="$ROOT/external/intracranial-pulsation-zenodo/brain-pulsation-release/meshes/$MESH/${MESH}_labels.xdmf"
MEM=16G run 0 "$HERE/$RUN/views.npz" py extract_views.py "$RUN" "$LABELS" "$RUN/views.npz"
MEM=8G run 1 "$HERE/results/frames/frames.json" py cranial_frames.py frames results/frames 4
mkdir -p "$HERE/results/video"
run 2 "$HERE/results/video/43-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/43-$FMT.mp4" "$FMT"
echo "done: results/video/43-$FMT.mp4, its thumbnail and results/video/43-$FMT-slides/"

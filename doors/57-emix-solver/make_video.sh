#!/bin/bash
# Door on Benedusi et al., SIAM J Sci Comput 2024: frames and video from the
# Model D run on eX3 (ex3/run.sbatch, CFG=model_D_video) reduced to the
# membrane potential on the cell surfaces (extract_membrane.py on eX3 ->
# results/model_D_video/model_D_membrane.npz, with the run's log). Each step is
# skipped when its output exists; `--from N` redoes steps N and later.
#
#   1  frames   emix_frames.py -> results/frames/ (cells, fire, plane, fields, chart)  ~15 min
#   2  compose  ../../render/compose_door.py video.yml -> results/video/
#
# Usage: make_video.sh [--from N] [4x5|16x9]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
CAP="$ROOT/smoke/memcap.sh"
ENV="$ROOT/envs/knp-emi-cgx"  # pyvista, matplotlib
cd "$HERE"

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { "$CAP" "${MEM:-8G}" conda run -p "$ENV" --no-capture-output python "$@"; }

MEM=20G run 1 "$HERE/results/frames/frames.json" py emix_frames.py frames results/frames 4
mkdir -p "$HERE/results/video"
run 2 "$HERE/results/video/57-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/57-$FMT.mp4" "$FMT"
echo "done: results/video/57-$FMT.mp4, its thumbnail and results/video/57-$FMT-slides/"

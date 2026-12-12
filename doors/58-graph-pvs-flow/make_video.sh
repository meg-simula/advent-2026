#!/bin/bash
# Gjerde et al., J Math Biol 2024: frames and video from the re-run
# of the paper's Fig. 3 setup with the flux written out (run_flux.sh ->
# results/flux/flux.npz, 83 s serial). Each step is skipped when its output
# exists; `--from N` redoes steps N and later.
#
#   1  frames   tree_frames.py -> results/frames/ (lines, flow, net; cortex via
#               cortex_frames.py from results/cortex/cortex_labels.npz; b1-b3 via
#               table3_frames.py from results/table3/, made by run_table3.sh 5 0.8 50 1 0.1 0.01)
#   2  compose  ../../render/compose_door.py video.yml -> results/video/
#
# Python: $PYTHON if set (e.g. a render env on eX3), else the workstation's
# envs/knp-emi-cgx under smoke/memcap.sh. Workers: $WORKERS (default 3).
# Usage: make_video.sh [--from N] [4x5|16x9]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
cd "$HERE"

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() {
  if [ -n "${PYTHON:-}" ]; then "$PYTHON" "$@"
  else "$ROOT/smoke/memcap.sh" "${MEM:-6G}" conda run -p "$ROOT/envs/knp-emi-cgx" --no-capture-output python "$@"; fi
}

run 1 "$HERE/results/frames/frames.json" py tree_frames.py frames results/frames "${WORKERS:-3}"
mkdir -p "$HERE/results/video"
run 2 "$HERE/results/video/58-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/58-$FMT.mp4" "$FMT"
echo "done: results/video/58-$FMT.mp4, its thumbnail and results/video/58-$FMT-slides/"

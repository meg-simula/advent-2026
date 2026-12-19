#!/bin/bash
# Lee et al., SIAM J Sci Comput 2019: frames and video. Each step is
# skipped when its output exists; `--from N` redoes steps N and later.
#
#   0  views    extract_brain.py -> results/brain_views.npz (both formulations,
#               third cycle; needs run.sh MPET-4networks-colin27.py done)
#   1  frames   mpet_frames.py -> results/frames/ (move, problem, fixed,
#               pressures, traces, darcy, compare)
#   2  compose  ../../render/compose_door.py video.yml -> results/video/
#
# The convergence logs are run_conv.sh's output, saved as logs/conv_standard.log
# and logs/conv_totalpressure.log; the Lean check is `lake build` in lean/.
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
py() { "$CAP" "${MEM:-6G}" conda run -p "$ENV" --no-capture-output python "$@"; }

run 0 "$HERE/results/brain_views.npz" py extract_brain.py results/results_brain_transfer_1e-06 results/brain_views.npz
run 1 "$HERE/results/frames/frames.json" py mpet_frames.py frames results/frames 3
mkdir -p "$HERE/results/video"
run 2 "$HERE/results/video/25-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/25-$FMT.mp4" "$FMT"
echo "done: results/video/25-$FMT.mp4, its thumbnail and results/video/25-$FMT-slides/"

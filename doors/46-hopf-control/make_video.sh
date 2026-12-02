#!/bin/bash
# Door on Boullé et al., SIAM J Sci Comput 2023: frames and video from the
# re-runs in results/ns/ (README.md: main.py for Re 20 and the two
# navier_stokes.py runs of Fig. 8, on the 2023-08 Firedrake image). Each step
# is skipped when its output exists; `--from N` redoes steps N and later.
#
#   1  frames   hopf_frames.py -> results/frames/ (circle, shape, shed)  ~5 min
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
ENV="$ROOT/envs/knp-emi-cgx"  # pyvista, matplotlib, seaborn
cd "$HERE"

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { "$CAP" "${MEM:-8G}" conda run -p "$ENV" --no-capture-output python "$@"; }

MEM=16G run 1 "$HERE/results/frames/frames.json" py hopf_frames.py frames results/frames 6
mkdir -p "$HERE/results/video"
run 2 "$HERE/results/video/46-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/46-$FMT.mp4" "$FMT"
echo "done: results/video/46-$FMT.mp4, its thumbnail and results/video/46-$FMT-slides/"

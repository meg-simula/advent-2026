#!/bin/bash
# Door on Daversin-Catty et al., PLOS ONE 2020: frames and video from our
# eX3 re-run (pulsation only, and with a 1.5 mmHg/m gradient) via the compact
# extracts in results/extract/ (ex3/extract.py). Each step is skipped when its
# output exists; `--from N` redoes steps N and later. Rendered on eX3
# (ex3/render.sbatch, the shared xmas-render env).
#
#   1  frames   pvs_frames.py -> results/frames/ (artery, flow, net)
#   2  compose  ../../render/compose_door.py video.yml -> results/video/
#
# Usage: make_video.sh [--from N] [4x5|16x9]   (WORKERS=8 for 8 render workers)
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

run 1 "$HERE/results/frames/frames.json" python pvs_frames.py frames results/frames "${WORKERS:-3}"
mkdir -p "$HERE/results/video"
run 2 "$HERE/results/video/33-$FMT.mp4" \
  python "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/33-$FMT.mp4" "$FMT"
echo "done: results/video/33-$FMT.mp4, its thumbnail and results/video/33-$FMT-slides/"

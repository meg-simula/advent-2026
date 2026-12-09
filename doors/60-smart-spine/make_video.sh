#!/bin/bash
# Francis et al., Nat Comput Sci 2024 (SMART): the door's frames and video from
# the dendritic spine example run at the script's default time step on the
# published coarser mesh (run.sh 0.0002 coarser -> results/dt0.0002_coarser/).
# Each step is skipped when its output exists; `--from N` redoes steps N and
# later.
#
#   1  frames   smart_frames.py -> results/frames/ (spine, ca, mito, atp) and
#               results/traces.json  ~5 min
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
ENV="$ROOT/envs/knp-emi-cgx"  # pyvista, h5py, matplotlib
cd "$HERE"

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { "$CAP" "${MEM:-6G}" conda run -p "$ENV" --no-capture-output python "$@"; }

[ -f "$HERE/results/dt0.0002_coarser/concVec.npy" ] || { echo "run ./run.sh 0.0002 coarser first"; exit 1; }
run 1 "$HERE/results/frames/frames.json" py smart_frames.py frames results/frames ${WORKERS:-3}
mkdir -p "$HERE/results/video"
run 2 "$HERE/results/video/60-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/60-$FMT.mp4" "$FMT"
echo "done: results/video/60-$FMT.mp4, its thumbnail and results/video/60-$FMT-slides/"

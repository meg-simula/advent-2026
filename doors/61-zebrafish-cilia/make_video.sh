#!/bin/bash
# Door on Herlyng et al., Fluids Barriers CNS 2025: frames and video from the
# flow runs (run_flow.sh 0 and 2: all cilia, no dorsal cilia; output in
# results/output/flow/). Each step is skipped when its output exists;
# `--from N` redoes steps N and later.
#
#   0  cilia    cilia_illustration.py -> results/frames_cilia/ (illustration) ~30 s
#   1  frames   flow_frames.py -> results/frames/ (shell, regions, flow)  ~4 min
#               conc_frames.py -> results/frames/ (concentration, appended) ~1 min;
#               needs results/conc_*.npz (extract_conc.py on the transport
#               runs' concentration.bp, ex3/transport.sbatch) and
#               results/roi_centres_mm.json, results/roi_means.json (roi_means.py)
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
cd "$HERE"
export PYTHONNOUSERSITE=1  # only the envs' own packages

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}

# the opening illustration (cilia_illustration.py, its own frames)
run 0 "$HERE/results/frames_cilia/frames.json" \
  "$CAP" 4G conda run -p "$ROOT/envs/knp-emi-cgx" --no-capture-output \
  python cilia_illustration.py results/frames_cilia 90
# frames: flow_frames.py writes frames.json; conc_frames.py appends to it
run 1 "$HERE/results/frames/frames.json" bash -c "
  '$CAP' 12G '$ROOT/envs/zebrafish/bin/python' flow_frames.py frames results/frames 135 &&
  '$CAP' 8G '$ROOT/envs/zebrafish/bin/python' conc_frames.py frames cloud results/frames 180"
mkdir -p "$HERE/results/video"
run 2 "$HERE/results/video/61-$FMT.mp4" \
  "$CAP" 4G conda run -p "$ROOT/envs/knp-emi-cgx" --no-capture-output \
  python "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/61-$FMT.mp4" "$FMT"
echo "done: results/video/61-$FMT.mp4, its thumbnail and results/video/61-$FMT-slides/"

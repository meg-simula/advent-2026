#!/bin/bash
# Devold et al., PLoS Comput Biol 2026: from the re-run of the
# realistic muscle (eX3: ex3/run.sbatch, PROTO=defreitas, copied to
# results/BFLH_VHF_Left_defreitas/) to the video. Each step is skipped when
# its output exists; `--from N` redoes steps N and later. The idealized
# muscle (run.sh idealized defreitas) is checked in the carousel only;
# MUSCLE=idealized makes the frames from it instead.
#
#   0  views    extract.sh (extract_views.py in the authors' image)
#               -> results/<run>/views.npz
#   1  paper    paper_front.py -> results/paper/65-front.pdf
#      signal   signal_ode.py in the authors' image -> results/signal.json
#               (the signalling model alone on the MWF protocol, the signal card)
#   2  frames   muscle_frames.py -> results/frames/ (muscle ... uneven), traces.json
#   3  compose  ../../render/compose_door.py video.yml -> results/video/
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
py() { "$CAP" "${MEM:-6G}" conda run -p "$ENV" --no-capture-output python "$@"; }

[ -f results/BFLH_VHF_Left_defreitas/growth_results.csv ] || {
  echo "run first on eX3: ex3/run.sbatch (PROTO=defreitas), then copy to results/"; exit 1; }
run 0 "$HERE/results/BFLH_VHF_Left_defreitas/views.npz" ./extract.sh BFLH_VHF_Left_defreitas \
  meshes/VHF_Left_Muscle_BicepsFemorisLong_smooth realistic
if [ -f results/idealized_defreitas/growth_results.csv ]; then
  run 0 "$HERE/results/idealized_defreitas/views.npz" ./extract.sh idealized_defreitas
fi
mkdir -p "$HERE/results/paper"
run 1 "$HERE/results/paper/65-front.pdf" py paper_front.py ../../papers/65-devold2026-ploscb.pdf results/paper/65-front.pdf
run 1 "$HERE/results/signal.json" docker run --rm --network none --memory 2g \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e OMP_NUM_THREADS=1 -v "$HERE:/door" -w /repo \
  --entrypoint "" ghcr.io/ingvilddevold/muscle-growth:v0.1.2 python /door/signal_ode.py /door/results/signal.json
run 2 "$HERE/results/frames/frames.json" py muscle_frames.py frames results/frames 3
mkdir -p "$HERE/results/video"
run 3 "$HERE/results/video/65-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/65-$FMT.mp4" "$FMT"
echo "done: results/video/65-$FMT.mp4, its thumbnail and results/video/65-$FMT-slides/"

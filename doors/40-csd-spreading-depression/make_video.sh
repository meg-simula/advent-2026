#!/bin/bash
# Door video (Ellingsrud et al., eNeuro 2022, Model A): frames and video.
#   0  fields   extract_xdmf.py on the eX3 run's XDMF series (FEniCS env with
#               h5py) -> results/ex3_partial_fields.npz, model time 0-32 s
#               (the video's span; the same values from the finished run)
#   1  frames   csd3d_frames.py frames4 -> results/frames/ (from above, cube, traces,
#               experiments, the carousel cards)
#   2  compose  ../../render/compose_door.py video.yml -> results/video/
# Heavy steps run under ../../render/with_lock.sh. Each step is skipped when
# its output exists; `--from N` redoes steps N and later.
# Usage: make_video.sh [--from N] [4x5|16x9]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
cd "$HERE"
LOCK="$ROOT/render/with_lock.sh"
PY="$ROOT/envs/knp-emi-cgx/bin/python"
FIELDS="${FIELDS:-results/ex3_partial_fields.npz}"
run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
fields() {
  # shellcheck disable=SC1091
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
  conda activate endfoot-fenics
  OPENBLAS_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE python3 -I extract_xdmf.py \
    results/ex3_modelA/results/data/stim_excitatory_fluxes/PDE "$FIELDS" 32
}
run 0 "$FIELDS" fields
run 1 results/frames/frames.json "$LOCK" 40-frames "$PY" csd3d_frames.py "$FIELDS" frames4 results/frames
mkdir -p results/video
run 2 "results/video/40-$FMT.mp4" "$LOCK" 40-compose "$PY" "$ROOT/render/compose_door.py" \
  video.yml "results/video/40-$FMT.mp4" "$FMT"
echo "done: results/video/40-$FMT.mp4, its thumbnail and results/video/40-$FMT-slides/"

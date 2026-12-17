#!/bin/bash
# Ellingsrud et al., Front Neuroinform 2020: data, frames and video
# from the two eX3 runs of run_3D_axonbundle.py (door_run.py; ex3/run.sbatch):
# (1b) KNP-EMI and (2b) EMI, axons B and C stimulated, 0-50 ms, copied to
# results/runs/BC_knpemi and results/runs/BC_emi.
#
#   1  data     bundle_data.py -> results/bundle.npz
#   2  traces   results/traces.json (axon A: KNP-EMI, EMI; ECS K+ beside it)
#   3  frames   bundle_frames.py -> results/frames/ (bundle, cut, sec)
#   4  compose  ../../render/compose_door.py video.yml -> results/video/
#
# Each heavy step runs under ../../render/with_lock.sh (one at a time on the
# workstation, nice, single-threaded BLAS). Python: envs/knp-emi-cgx.
# Usage: make_video.sh [--from N] [4x5|16x9]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
cd "$HERE"
PY="$ROOT/envs/knp-emi-cgx/bin/python"
LOCK="$ROOT/render/with_lock.sh"
run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
run 1 results/bundle.npz "$LOCK" 30-data "$PY" bundle_data.py results/runs/BC_knpemi results/runs/BC_emi results/bundle.npz
run 2 results/traces.json "$PY" -c "
import json, numpy as np
d = np.load('results/bundle.npz')
json.dump({'t_ms': d['t_ms'].round(3).tolist(), 'VA': d['VA'].astype(float).round(3).tolist(),
           'VA_emi': d['VA_emi'].astype(float).round(3).tolist(), 'Ke_A': d['Ke_A'].astype(float).round(4).tolist(),
           'E_K': d['E_K'].astype(float).round(3).tolist()}, open('results/traces.json', 'w'))"
run 3 results/frames/frames.json "$LOCK" 30-frames "$PY" bundle_frames.py results/bundle.npz frames results/frames "${WORKERS:-3}" bundle,cut,pot,sec
mkdir -p results/video
run 4 "results/video/30-$FMT.mp4" "$LOCK" 30-compose "$PY" "$ROOT/render/compose_door.py" video.yml "results/video/30-$FMT.mp4" "$FMT"
echo "done: results/video/30-$FMT.mp4, its thumbnail and results/video/30-$FMT-slides/"

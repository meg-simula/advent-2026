#!/bin/bash
# Door video (Brennan et al., bioRxiv 2026; model computations only): the
# published network model on a public group-average connectome, frames and
# video. Each step is skipped when its output exists; `--from N` redoes steps
# N and later.
#
#   0  values   fig3b_values.py     -> braak_stage_clearance.csv (kept in the repo; Fig. 3B)
#   1  runs     door_run.py         -> results/runs.npz (nine uniform levels, the Braak pattern)
#   2  frames   connectome_frames.py -> results/frames/ (wiring, spread, curves)
#               braak_permutation.py, braak_shuffle_curves.py -> results/ (the shuffle test)
#               braak_frames.py card, shufflecard -> card 6, the shuffle card
#               decay_runs.py, decay_frames.py a1 b -> the decay card, decay curves (carousel)
#   3  compose  ../../render/compose_door.py video.yml -> results/video/
#
# Usage: make_video.sh [--from N] [4x5|16x9]   (WORKERS=4 for render workers)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
GRAPH="$ROOT/external/braingraph-oasis3-avg/Healthy_Averaged_graph_Scale5.graphml"
PY="$ROOT/envs/knp-emi-cgx/bin/python"
CAP="$ROOT/smoke/memcap.sh"
cd "$HERE"
mkdir -p results
[ -f "$GRAPH" ] || { mkdir -p "$(dirname "$GRAPH")"; curl -sSL -o "$GRAPH" https://braingraph.org/static/Healthy_Averaged_graph_Scale5.graphml; }

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}

[ -f braak_stage_clearance.csv ] || "$PY" fig3b_values.py "$ROOT/papers/66-brennan2026-biorxiv.pdf" braak_stage_clearance.csv
run 1 "$HERE/results/runs.npz" nice -n 10 "$CAP" 6G "$PY" -u door_run.py "$GRAPH" results/runs.npz
run 2 "$HERE/results/frames/frames.json" nice -n 10 "$CAP" 6G "$PY" connectome_frames.py "$GRAPH" results/frames "${WORKERS:-4}"
# the shuffle test (the shuffle card's grey cloud): the 1,000 permutations, then the
# first 200 re-run with curves (checked against them); single-threaded BLAS
T1="env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1"
run 2 "$HERE/results/braak_permutation_hemispheric.npz" nice -n 19 $T1 "$PY" -u braak_permutation.py "$GRAPH" hemispheric
run 2 "$HERE/results/braak_shuffle_curves.npz" nice -n 19 $T1 "$PY" -u braak_shuffle_curves.py "$GRAPH" 200
run 2 "$HERE/results/frames_braak_card/frames.json" nice -n 10 "$CAP" 4G "$PY" braak_frames.py card results/frames_braak_card
run 2 "$HERE/results/frames_shufflecard/frames.json" nice -n 19 $T1 "$PY" braak_frames.py shufflecard results/frames_shufflecard
# the decay card: lambda_i(t) of the uniform and clinical runs
run 2 "$HERE/results/decay_runs.npz" nice -n 19 $T1 "$PY" -u decay_runs.py "$GRAPH"
run 2 "$HERE/results/frames_decay_a1/frames.json" nice -n 19 $T1 "$PY" decay_frames.py a1 results/frames_decay_a1 "${WORKERS:-3}"
run 2 "$HERE/results/frames_decay_b/frames.json" nice -n 19 $T1 "$PY" decay_frames.py b results/frames_decay_b
mkdir -p "$HERE/results/video"
run 3 "$HERE/results/video/66-$FMT.mp4" nice -n 10 "$CAP" 4G "$PY" "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/66-$FMT.mp4" "$FMT"
echo "done: results/video/66-$FMT.mp4, its thumbnail and results/video/66-$FMT-slides/"

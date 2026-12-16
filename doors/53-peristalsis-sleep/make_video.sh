#!/bin/bash
# Gjerde et al., J Appl Phys 2023: frames and video from the tree
# run with the tree script's artery radius fixed (run.sh tree_20cycles_fixed
# run_interaction_simulation.py --tree 1: the paper's Sect. IV.C, 20
# vasomotion cycles, ~35 min; patches/perivascular-peristalsis-*.patch) and the sleep estimate
# (analytics/estimate_delta.py for REM sleep and baseline, in the code's
# image). Each step is skipped when its output exists; `--from N` redoes
# steps N and later.
#
#   0  map      extract_tree.py (in the code's image) -> results/tree_20cycles_fixed/tree_dofs.npz
#      sleep    estimate_delta.py, REM and baseline -> results/sleep_estimate/*.txt
#   1  net      tree_frames.py net -> results/net.json (the traces card)
#   2  frames   tree_frames.py -> results/frames/ (tree, beat, vaso, sleep)  ~6 min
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
ENV="$ROOT/envs/knp-emi-cgx"  # pyvista, h5py, seaborn
IMG=ghcr.io/ingeborggjerde/graphnics:v1.0.0@sha256:f931668fbda29db76b906146516584fa942430345ba8314abeb27d2be7d1e0a2
cd "$HERE"

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { "$CAP" "${MEM:-6G}" conda run -p "$ENV" --no-capture-output python "$@"; }
image() {  # the code's image, as run.sh (the patched graphnics copy from run.sh)
  docker run --rm --network none --memory 4g --user "$(id -u):$(id -g)" -e HOME=/cache \
    -e OMP_NUM_THREADS=1 -e PYTHONPATH=/work/graphnics:/work/fenics_ii \
    -v "$HERE/.cache:/cache" -v "$HERE/.graphnics:/work/graphnics:ro" \
    -v "$ROOT/external/fenics_ii-58c41f0:/work/fenics_ii:ro" -v "$HERE:/door" -w /door \
    --entrypoint "" "$IMG" "$@"
}
sleep_estimates() {
  local A="$ROOT/external/perivascular-peristalsis/analytics/estimate_delta.py" S="$HERE/results/sleep_estimate"
  mkdir -p "$S"
  cp "$A" "$S/estimate_delta_rem.py"  # as published: REM sleep (r_o 7, r_e 12 um)
  sed -e 's/^r_o = 7 # micron/r_o = 6 # micron  (baseline, Bojarskaite et al.; Sect. IV.B)/' \
      -e 's/^r_e = 12 # micron/r_e = 13 # micron  (baseline)/' "$A" > "$S/estimate_delta_baseline.py"
  for k in rem baseline; do
    image python3 "results/sleep_estimate/estimate_delta_$k.py" > "$S/$k.txt"
  done
}

TREE=results/tree_20cycles_fixed
run 0 "$HERE/$TREE/tree_dofs.npz" \
  image python3 extract_tree.py $TREE/results/interacting $TREE/tree_dofs.npz
run 0 "$HERE/results/sleep_estimate/baseline.txt" sleep_estimates
mkdir -p "$HERE/results/paper"
run 1 "$HERE/results/net.json" py tree_frames.py net results/net.json
run 2 "$HERE/results/frames/frames.json" py tree_frames.py frames results/frames 3
# one wave at a time on the tree (the paper's Sect. IV C values), the
# analytical network estimate against them, and the panel frames
# (d11_frames.py and d12_frames.py copy the sleep frames from results/frames)
sim() { SIM_MEM=4g "$HERE/run.sh" "$@" > "$HERE/run_$1.log" 2>&1; }
run 2 "$HERE/results/tree_vaso/results/interacting/G.gpickle" \
  sim tree_vaso run_interaction_simulation.py --tree 1 --epsilon 0 0.1 --lambdas 4 4 --freq 0.1 0.1 --n_cycles 4 --tsteps_per_cycle 200
run 2 "$HERE/results/tree_card100/results/interacting/G.gpickle" \
  sim tree_card100 run_interaction_simulation.py --tree 1 --epsilon 0.01 0 --lambdas 100 100 --freq 10 10 --n_cycles 20 --tsteps_per_cycle 100
# the long heartbeat run (300 beats; ~35 min locally, so eX3: ex3/run.sbatch,
# copied to results/tree_card100_long); no card uses it, so only on request
[ -n "${WITH_CARD25:-}" ] && run 2 "$HERE/results/tree_card25/results/interacting/G.gpickle" \
  sim tree_card25 run_interaction_simulation.py --tree 1 --epsilon 0.01 0 --lambdas 100 100 --freq 10 10 --n_cycles 300 --tsteps_per_cycle 25
run 2 "$HERE/results/net_compare.npz" py net_compare.py
run 2 "$HERE/results/frames11/frames.json" py d11_frames.py frames results/frames11 2
# the panels and the card-5 awake estimate
run 2 "$HERE/results/frames12/frames.json" py d12_frames.py frames results/frames12 2
mkdir -p "$HERE/results/video"
run 3 "$HERE/results/video/53-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/53-$FMT.mp4" "$FMT"
echo "done: results/video/53-$FMT.mp4, its thumbnail and results/video/53-$FMT-slides/"

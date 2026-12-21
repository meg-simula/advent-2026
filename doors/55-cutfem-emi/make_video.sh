#!/bin/bash
# Berre et al., SIAM J Sci Comput 2024: frames and video from our
# re-runs of the paper's scripts (run.sh). Each step is skipped when its output
# exists; `--from N` redoes steps N and later.
#
#   0  runs     run.sh configs/sensitivity_pde_M500.jl (Fig. 6d, M = 500,
#               ~23 min, < 1 GB) and configs/EMI_hh_simulate.jl (the neuron,
#               the paper's coarsest refinement 54 x 73 x 18, 0-1.5 ms,
#               dt = 0.01 ms; the published 78 x 106 x 36 and the middle
#               78 x 106 x 26 need more than the 6 GB cap used here)
#   1  extract  extract_neuron.py -> results/neuron/neuron.npz (surface,
#               cut cells, membrane potential per step, extracellular
#               potential on four horizontal slices)
#   2  frames   cutfem_frames.py -> results/frames/ (neuron, slide, ap, lfp)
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
ENV="$ROOT/envs/knp-emi-cgx"  # pyvista, matplotlib
cd "$HERE"

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { "$CAP" "${MEM:-6G}" conda run -p "$ENV" --no-capture-output python "$@"; }
neuron() {
  rm -rf "$HERE/results/neuron/run" && mkdir -p "$HERE/results/neuron/run"
  [ -f "$HERE/results/neuron/14dpi_WT7_S5_2.CNG_post_processed.stl" ] ||
    (cd "$HERE/results/neuron" && unzip -o -q \
      "$ROOT/external/cutfem-emi-zenodo/code/14dpi_WT7_S5_2.CNG_post_processed.stl.zip" \
      14dpi_WT7_S5_2.CNG_post_processed.stl)
  CUTFEM_MEM=6g EMI_T=1.5 EMI_RES=54,73,18 EMI_SURF=1 EMI_VOL=5 \
    "$HERE/run.sh" EMI_hh_simulate.jl 60m
}

run 0 "$HERE/results/sensitivitymulti1csv" env CUTFEM_MEM=3g "$HERE/run.sh" sensitivity_pde_M500.jl 50m
run 0 "$HERE/results/neuron/run/dataframe.csv" neuron
run 1 "$HERE/results/neuron/neuron.npz" py extract_neuron.py results/neuron/run results/neuron/neuron.npz
MEM=8G run 2 "$HERE/results/frames/frames.json" py cutfem_frames.py frames results/frames 3
mkdir -p "$HERE/results/video"
run 3 "$HERE/results/video/55-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/55-$FMT.mp4" "$FMT"
echo "done: results/video/55-$FMT.mp4, its thumbnail and results/video/55-$FMT-slides/"

#!/bin/bash
# Gjerde et al., J Math Biol 2024: the paper's Table 3 experiment
# (artery-capillary-vein network, capillary
# radius scaled) with the connectome rebuilt from the paper's description
# (table3_run.py: make_arterial_venous_connectome is not public) and the
# published model and time stepping unchanged; same image and graphnics revision
# as run.sh. Usage: run_table3.sh <Ngen> <gamma> <time_steps> <scaling>...
# Writes results/table3/table3_*.npz and results/table3/run_N<N>_g<gamma>.log.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CODE="$ROOT/external/mixed-fem-on-graphs"
GN="$ROOT/external/graphnics-c8ec30e"
git -C "$CODE" checkout -q 21c09ac
IMG=ghcr.io/ingeborggjerde/graphnics:v1.0.0@sha256:f931668fbda29db76b906146516584fa942430345ba8314abeb27d2be7d1e0a2
OUT="$HERE/results/table3"
mkdir -p "$OUT" "$HERE/.cache"
MEM="${SIM_MEM:-3g}"
"$HERE/docker_peak.sh" --network none --memory "$MEM" --memory-swap "$MEM" --cpus 1 \
  --user "$(id -u):$(id -g)" -e HOME=/cache -e OMP_NUM_THREADS=1 -e MPLBACKEND=Agg \
  -e PYTHONPATH=/work/graphnics:/code \
  --entrypoint "" -v "$HERE/.cache:/cache" \
  -v "$CODE/section_4_perivascular_simulations:/code:ro" -v "$GN:/work/graphnics:ro" \
  -v "$HERE/table3_run.py:/door/table3_run.py:ro" -v "$OUT:/work/run" -w /work/run "$IMG" \
  python3 -u /door/table3_run.py "$@" 2>&1 \
  | grep --line-buffered -v -E "^\s*$|Calling FFC|UserWarning|warnings.warn|HsMG|it/s\]" \
  | tee "$OUT/run_N${1}_g${2}.log"

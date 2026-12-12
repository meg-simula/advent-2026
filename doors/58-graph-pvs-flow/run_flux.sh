#!/bin/bash
# Gjerde et al., J Math Biol 2024: the paper's Fig. 3 run with the flux on
# every branch written out
# (flux_output.py: the authors' setup and solver, unchanged; it only keeps the
# solution the script discards). Same image and graphnics revision as run.sh.
# Usage: run_flux.sh [Ns gamma time_steps]   (default: 5 1.0 50, Fig. 3)
# Writes results/flux/flux.npz and results/flux/run.log.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CODE="$ROOT/external/mixed-fem-on-graphs"
GN="$ROOT/external/graphnics-c8ec30e"
git -C "$CODE" checkout -q 21c09ac
SRC="$HERE/.src"
rm -rf "$SRC" && mkdir -p "$SRC"
cp -r "$CODE/section_4_perivascular_simulations" "$SRC/"
for P in "$HERE"/patches/*.patch; do patch -s -d "$SRC/section_4_perivascular_simulations" -p1 < "$P"; done
IMG=ghcr.io/ingeborggjerde/graphnics:v1.0.0@sha256:f931668fbda29db76b906146516584fa942430345ba8314abeb27d2be7d1e0a2
OUT="$HERE/results/flux"
mkdir -p "$OUT" "$HERE/.cache"
MEM="${SIM_MEM:-4g}"
"$HERE/docker_peak.sh" --network none --memory "$MEM" --memory-swap "$MEM" \
  --user "$(id -u):$(id -g)" -e HOME=/cache -e OMP_NUM_THREADS=1 -e MPLBACKEND=Agg \
  -e PYTHONPATH=/work/graphnics:/code/section_4_perivascular_simulations \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$SRC:/code:ro" -v "$GN:/work/graphnics:ro" \
  -v "$HERE/flux_output.py:/door/flux_output.py:ro" -v "$OUT:/work/run" -w /work/run "$IMG" \
  python3 -u /door/flux_output.py "${1:-5}" "${2:-1.0}" "${3:-50}" 2>&1 | tee "$OUT/run.log"

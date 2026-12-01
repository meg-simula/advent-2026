#!/bin/bash
# Ch.11 · Herlyng et al., Woudschoten book (Springer) 2026: one action potential
# (5 ms) in the regenerated 5 µm / 100-cell mesh, with the published KNP-EMI
# code (knp-emi-cgx @ f77619d) and the chapter's 5m/100c config, changed only
# in paths, end time, stimulus period and output interval
# (knpemi_5m_100c_1AP.template.yaml).
# Usage: run_knpemi.sh [mpi ranks]   (run inside smoke/memcap.sh for a memory cap)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
MESHDIR="$ROOT/external/emimesh/results/cortical_mm3/meshes/size+5000/dx+20_ncells+100/envelopsize+18_edgelengthr+0.0125"
OUTDIR="$HERE/results/1AP"
mkdir -p "$OUTDIR"
sed -e "s|@MESHDIR@|$MESHDIR|" -e "s|@OUTDIR@|$OUTDIR|" \
  "$HERE/knpemi_5m_100c_1AP.template.yaml" > "$OUTDIR/config.yaml"
cd "$ROOT/external/knp-emi-cgx/src/CGx/KNPEMI"
conda run -p "$ROOT/envs/knp-emi-cgx" --no-capture-output \
  mpirun -np "${1:-10}" python3 main.py --config "$OUTDIR/config.yaml"

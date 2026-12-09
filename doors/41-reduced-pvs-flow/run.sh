#!/bin/bash
# Daversin-Catty et al., Front Phys 2022: model C12 (bifurcating PVS,
# C0075) with the paper's code (Zenodo 5729484, commit 8e1049f): the 1D reduced
# model, then the 3D Stokes-ALE reference model, as in the README.
# Image: README's quay.io/fenicsproject/dev + meshio + h5py (./Dockerfile).
# Usage: run.sh [script, default script_C12.py] [time limit, e.g. 15m; default none]
#        run.sh door_1d.py   (the reduced model only, 4 cycles: see door_1d.py)
# Results: ./results/results_<case>/{1D,3D}/ (XDMF + HDF5 + inflow/outflow txt)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BASE="$ROOT/external/geometrically-reduced-pvs-flow-zenodo"
SRC="$BASE/cdaversin-geometrically-reduced-PVS-flow-8e1049f"
if [ ! -d "$SRC" ]; then
  mkdir -p "$BASE"
  curl -sL -o "$BASE/grpf.zip" \
    "https://zenodo.org/api/records/5729484/files/cdaversin/geometrically-reduced-PVS-flow-latest.zip/content"
  (cd "$BASE" && unzip -q grpf.zip)
fi
IMG=xmas/41-pvs-flow:dev-meshio-h5py
docker image inspect "$IMG" >/dev/null 2>&1 || docker build -t "$IMG" "$HERE"
SCRIPT=${1:-script_C12.py}; LIMIT=${2:-}
TO=""; [ -n "$LIMIT" ] && TO="timeout $LIMIT"
mkdir -p "$HERE/results" "$HERE/.cache"
MEM="${PVS_MEM:-12g}"
"$HERE/docker_peak.sh" --network none --memory "$MEM" --memory-swap "$MEM" --user "$(id -u):$(id -g)" \
  -e HOME=/cache -e OMP_NUM_THREADS=1 -e MPLBACKEND=Agg --entrypoint "" \
  -v "$HERE/.cache:/cache" -v "$SRC:/work" -v "$HERE/results:/work/results" \
  -v "$HERE/door_1d.py:/work/src/3D_to_1D/scripts/door_1d.py:ro" \
  -w /work/src/3D_to_1D/scripts "$IMG" bash -c "$TO python3 -u $SCRIPT"

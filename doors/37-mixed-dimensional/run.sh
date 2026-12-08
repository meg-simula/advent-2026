#!/bin/bash
# Daversin-Catty, Richardson, Ellingsrud & Rognes, ACM Trans Math Softw 2021:
# run one of the paper's example scripts (mixed-dimensional-examples
# v2019.1 = github.com/cdaversin/mixed-dimensional-examples @ d3b0040, the
# code the paper cites as Zenodo 3525001) in the image the paper cites,
# ceciledc/fenics_mixed_dimensional:v2019.1 (pinned digest), network off.
# Usage: run.sh <case> <script relative to the code, e.g. Poisson/poisson_lm_3D.py> [time limit]
# The scripts write their .dat/.pvd files to the cwd: results/<case>/.
# A script in ./configs/ (settings or outputs only, marked xmas:) is used if present.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SRC="$ROOT/external/mixed-dimensional-examples"
CASE=$1; SCRIPT=$2; LIMIT=${3:-}
TO=""; [ -n "$LIMIT" ] && TO="timeout $LIMIT"
IMG=ceciledc/fenics_mixed_dimensional:v2019.1@sha256:8f61ded09874b80b82ff6e9b95adfda58f90fd839d562af49f2fe6dceada3bf8
OUT="$HERE/results/$CASE"
mkdir -p "$OUT" "$HERE/.cache"
RUNPATH=/code/$SCRIPT
CFG=()
if [ -f "$HERE/configs/$(basename "$SCRIPT")" ]; then
  CFG=(-v "$HERE/configs:/configs:ro"); RUNPATH=/configs/$(basename "$SCRIPT")
fi
MEM="${MD_MEM:-6g}"
nice -n 10 "$HERE/docker_peak.sh" --network none --memory "$MEM" --memory-swap "$MEM" --cpus 1 \
  --user "$(id -u):$(id -g)" -e HOME=/cache -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 -e MPLBACKEND=Agg -e PYTHONPATH="/code/$(dirname "$SCRIPT")" \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$SRC:/code:ro" "${CFG[@]}" -v "$OUT:/work" -w /work "$IMG" \
  bash -c "$TO python3 -u $RUNPATH"

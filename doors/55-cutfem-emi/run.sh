#!/bin/bash
# Berre et al., SIAM J Sci Comput 2024: run one of the paper's Julia scripts
# (supplementary code, Zenodo 8068506) in a Julia 1.9.1 image with the package
# versions the code's README lists (./Dockerfile), network disabled.
# Usage: run.sh <script.jl, e.g. sensitivity_ode.jl> [time limit, e.g. 15m]
# A script in ./configs/ (a copy with changed settings only) is used if present.
# The scripts write CSV files to results/ in the code directory; here that is
# ./results/ (mounted). Plot scripts in plotting/ read ../results/.
# The README runs the scripts with include() in one Julia REPL; LinearAlgebra is
# loaded first because sensitivity_pde.jl uses cond() without importing it (in a
# REPL session it is already loaded by an earlier include, e.g. sensitivity_ode.jl).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BASE="$ROOT/external/cutfem-emi-zenodo"
SRC="$BASE/code"
if [ ! -d "$SRC" ]; then
  mkdir -p "$BASE"
  curl -sL -o "$BASE/berre_sup_cutfemforemi.zip" \
    "https://zenodo.org/api/records/8068506/files/berre_sup_cutfemforemi.zip/content"
  (cd "$BASE" && unzip -q berre_sup_cutfemforemi.zip)
fi
SCRIPT=$1; LIMIT=${2:-}
TO=""; [ -n "$LIMIT" ] && TO="timeout $LIMIT"
IMG=xmas/55-cutfem:julia1.9.1-gridap0.17.17
docker image inspect "$IMG" >/dev/null 2>&1 || docker build -t "$IMG" "$HERE"
mkdir -p "$HERE/results"
CFG=()
if [ -f "$HERE/configs/$SCRIPT" ]; then CFG=(-v "$HERE/configs:/configs:ro"); RUNPATH=/configs/$SCRIPT; else RUNPATH=/code/$SCRIPT; fi
MEM="${CUTFEM_MEM:-12g}"
ENVS=()  # settings read by a configs/ copy (EMI_hh_simulate.jl: EMI_T, EMI_SURF, EMI_VOL, EMI_RES)
for v in EMI_T EMI_SURF EMI_VOL EMI_RES; do [ -n "${!v:-}" ] && ENVS+=(-e "$v=${!v}"); done
"$HERE/docker_peak.sh" --network none --memory "$MEM" --memory-swap "$MEM" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e JULIA_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 "${ENVS[@]}" \
  -e JULIA_DEPOT_PATH=/tmp/depot:/opt/julia-depot \
  --entrypoint "" -v "$SRC:/code:ro" "${CFG[@]}" -v "$HERE/results:/work/results" -w /work "$IMG" \
  bash -c "$TO julia -e 'using LinearAlgebra; include(\"$RUNPATH\")'"

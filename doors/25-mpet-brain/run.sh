#!/bin/bash
# Lee et al., SIAM J Sci Comput 2019: the paper's 4-network brain simulation
# (Zenodo 1215636, brain/MPET-4networks-colin27.py) with the mpet module from
# Waterscapes at 5bbeb04 (2018-04-09, the code record's date; github.com/meg-simula/
# waterscapes, the Bitbucket original is gone), in the legacy FEniCS dev image the
# README names ("fenicsproject run dev"), network disabled.
# Usage: run.sh [script, default MPET-4networks-colin27.py] [time limit, e.g. 15m]
#   A script of the same name in ./configs/ (settings changed only) takes precedence.
# Results: ./results/results_brain_transfer_*/ (u.h5, p1-4.h5, pvd/)
# MUMPS out-of-core (exact; needed under the 12 GB cap): MPET_PETSC_OPTIONS='-mat_mumps_icntl_22 1'
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BASE="$ROOT/external/mpet-zenodo"
SRC="$BASE/mpet-robust-formulation-supplementary"
WS="$ROOT/external/waterscapes-5bbeb04"
if [ ! -d "$SRC" ]; then
  mkdir -p "$BASE"
  curl -sL -o "$BASE/mpet.tar.gz" \
    https://zenodo.org/api/records/1215636/files/mpet-robust-formulation-supplementary.tar.gz/content
  (cd "$BASE" && tar xzf mpet.tar.gz)
fi
if [ ! -d "$WS" ]; then
  [ -d "$ROOT/external/waterscapes/.git" ] || git clone https://github.com/meg-simula/waterscapes.git "$ROOT/external/waterscapes"
  git -C "$ROOT/external/waterscapes" worktree add "$WS" 5bbeb04
fi
# mpet copy with the minimal patch in patches/ applied (DOLFIN >= 2018.1 API)
WSP="$HERE/.mpet"
rm -rf "$WSP" && cp -r "$WS/src/MPET" "$WSP"
for P in "$HERE"/patches/waterscapes-*.patch; do patch -s -d "$WSP" -p1 < "$P"; done
SCRIPT=${1:-MPET-4networks-colin27.py}; LIMIT=${2:-}
TO=""; [ -n "$LIMIT" ] && TO="timeout $LIMIT"
SCRIPTDIR="$SRC/brain"; [ -f "$HERE/configs/$SCRIPT" ] && SCRIPTDIR="$HERE/configs"
IMG=quay.io/fenicsproject/dev@sha256:513c2ae09da55e1491bbee8c5f37e397c7ff77767b9ef636eaff95f93bac0f95
mkdir -p "$HERE/results" "$HERE/.cache/mumps_ooc"
MEM="${MPET_MEM:-12g}"
"$HERE/docker_peak.sh" --network none --memory "$MEM" --memory-swap "$MEM" \
  --user "$(id -u):$(id -g)" -e HOME=/cache -e OMP_NUM_THREADS=1 -e PYTHONPATH=/ws \
  -e PETSC_OPTIONS="${MPET_PETSC_OPTIONS:-}" -e MUMPS_OOC_TMPDIR=/cache/mumps_ooc \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$WSP:/ws:ro" -v "$SCRIPTDIR:/script:ro" \
  -v "$SRC/brain/colin27_coarse_boundaries.h5:/work/results/colin27_coarse_boundaries.h5:ro" \
  -v "$HERE/results:/work/results" -w /work/results "$IMG" \
  bash -c "$TO python3 -u /script/$SCRIPT"

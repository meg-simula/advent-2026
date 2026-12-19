#!/bin/bash
# The paper's convergence experiments (Zenodo 1215636, mpet-convergence/), as
# published, in the same image and mpet module as run.sh (network disabled):
#   test_mpetsolver_semidiscrete.py              standard formulation (Table 1)
#   test_mpettotalpressuresolver_semidiscrete.py total pressure formulation (Table 2)
# Usage: run_conv.sh <script>   (stdout: the errors and rates)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SRC="$ROOT/external/mpet-zenodo/mpet-robust-formulation-supplementary"
WS="$ROOT/external/waterscapes-5bbeb04"
WSP="$HERE/.mpet-conv"
rm -rf "$WSP" && cp -r "$WS/src/MPET" "$WSP"
for P in "$HERE"/patches/waterscapes-*.patch; do patch -s -d "$WSP" -p1 < "$P"; done
IMG=quay.io/fenicsproject/dev@sha256:513c2ae09da55e1491bbee8c5f37e397c7ff77767b9ef636eaff95f93bac0f95
mkdir -p "$HERE/.cache"
"$HERE/docker_peak.sh" --network none --memory 4g --memory-swap 4g \
  --user "$(id -u):$(id -g)" -e HOME=/cache -e OMP_NUM_THREADS=1 -e PYTHONPATH=/ws \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$WSP:/ws:ro" -v "$SRC/mpet-convergence:/script:ro" \
  -w /tmp "$IMG" bash -c "python3 -u /script/$1"

#!/bin/bash
# Daversin-Catty et al., ACM Trans Math Softw 2021: run md_data.py in the image the paper cites (pinned), network off.
# Usage: run_data.sh [n]   (default 2: the mesh of the paper's Figs. 2 and 4)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
IMG=ceciledc/fenics_mixed_dimensional:v2019.1@sha256:8f61ded09874b80b82ff6e9b95adfda58f90fd839d562af49f2fe6dceada3bf8
N=${1:-2}
mkdir -p "$HERE/results/assembly" "$HERE/.cache"
nice -n 10 docker run --rm --network none --memory 3g --memory-swap 3g --cpus 1 \
  --user "$(id -u):$(id -g)" -e HOME=/cache -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 --entrypoint "" -v "$HERE/.cache:/cache" \
  -v "$HERE/md_data.py:/work/md_data.py:ro" -v "$HERE/results/assembly:/out" -w /work "$IMG" \
  python3 -u md_data.py "/out/data_n$N.json" "$N"

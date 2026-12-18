#!/bin/bash
# Run extract_views.py in the authors' image on a run's output.
# Usage: extract.sh <run name, e.g. idealized_defreitas> <mesh dir in the image>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN=$1; MESH=${2:-meshes/muscle-idealized}; KIND=${3:-idealized}
docker run --rm --network none --memory 6g --memory-swap 6g \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e OMP_NUM_THREADS=1 \
  -v "$HERE/results:/out" -v "$HERE/extract_views.py:/door/extract_views.py:ro" \
  -w /repo --entrypoint "" ghcr.io/ingvilddevold/muscle-growth:v0.1.2 \
  python /door/extract_views.py "/out/$RUN" "$MESH" "/out/$RUN/views.npz" "$KIND"

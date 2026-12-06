#!/bin/bash
# Benedusi et al., SIAM J Sci Comput 2024: run one of the paper's benchmark
# scripts (EMIx, Zenodo 10790439, commit 8a77492) in the README's FEniCS image
# + multiphenics (./Dockerfile), network disabled.
# Usage: run.sh <model_A|model_B|model_C|model_D|name in ./configs> [mpi ranks, default 4] [time limit, e.g. 10m]
# ./configs/<name>.py (a benchmark script with changed settings only) is mounted into benchmarks/.
# Geometries for B-D come from the record's geometries.zip (mounted as ../data/<name>,
# model_D's "cali" = geometries/neurons). Output: ./results/<model>/ (the code's output/ dir).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BASE="$ROOT/external/emix-knpemi-zenodo"
SRC="$BASE/pietrobe-EMIx-8a77492"
GEO="$BASE/geometries"
if [ ! -d "$SRC" ]; then
  mkdir -p "$BASE"
  curl -sL -o "$BASE/EMIx-KNPEMI0.1.zip" "https://zenodo.org/api/records/10790439/files/pietrobe/EMIx-KNPEMI0.1.zip/content"
  (cd "$BASE" && unzip -q EMIx-KNPEMI0.1.zip)
fi
MODEL=$1; NP=${2:-4}; LIMIT=${3:-}
TO=""; [ -n "$LIMIT" ] && TO="timeout $LIMIT"
IMG=xmas/57-emix:fenics2023-multiphenics7b23c85
docker image inspect "$IMG" >/dev/null 2>&1 || docker build -t "$IMG" "$HERE"
EXTRA=()
case $MODEL in
  model_B) EXTRA=(-v "$GEO/astro_in_ECS:/work/data/astro_in_ECS:ro") ;;
  model_C) EXTRA=(-v "$GEO/dendrite:/work/data/dendrite:ro") ;;
  model_D) EXTRA=(-v "$GEO/neurons:/work/data/cali:ro") ;;
esac
[ -f "$HERE/configs/$MODEL.py" ] && EXTRA+=(-v "$HERE/configs/$MODEL.py:/work/benchmarks/$MODEL.py:ro")
mkdir -p "$HERE/results/$MODEL" "$HERE/.cache"
MEM="${EMIX_MEM:-12g}"
"$HERE/docker_peak.sh" --network none --hostname emix --add-host emix:127.0.0.1 \
  --memory "$MEM" --memory-swap "$MEM" --user "$(id -u):$(id -g)" \
  -e HOME=/cache -e OMP_NUM_THREADS=1 -e MPLBACKEND=Agg -e PYTHONPATH=/work/src \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$SRC:/work" "${EXTRA[@]}" \
  -v "$HERE/results/$MODEL:/work/benchmarks/output" -w /work/benchmarks "$IMG" \
  bash -c "$TO mpirun -n $NP python3 -u $MODEL.py"

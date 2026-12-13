#!/bin/bash
# Vinje et al., Fluids Barriers CNS 2023: synthetic twin of the paper's
# velocity identification (twin.py drives the paper's compute_ocd_reduced, from
# github.com/bzapf/braintransport at 870c7ee, unchanged) on the paper's public
# example mesh with DTI (Zenodo 8036492, CC-BY). No patient data.
# Usage: run.sh <run name> [options] ; time limit TWIN_LIMIT (e.g. 18m); SCRIPT=easy.py
# for the test cases on a square (default twin.py)
# Results: ./results/<run name>/ (twin_metrics.json, XDMF fields, opts/ per iteration)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CODE="$ROOT/external/braintransport"
MESHES="$ROOT/external/braintransport-meshes-zenodo"
OT="$ROOT/external/optimal-transport-fenics"  # the MRI2FEM II chapter's code (easy.py)
[ -d "$OT/.git" ] || git clone -q https://github.com/meg-simula/optimal-transport-fenics.git "$OT"
git -C "$OT" checkout -q v1.0.1
[ -d "$CODE/.git" ] || git clone https://github.com/bzapf/braintransport.git "$CODE"
git -C "$CODE" checkout -q 870c7ee
if [ ! -d "$MESHES/example_meshes/4" ]; then
  mkdir -p "$MESHES"
  [ -f "$MESHES/example_meshes.zip" ] || curl -sL -o "$MESHES/example_meshes.zip" \
    https://zenodo.org/api/records/8036492/files/example_meshes.zip/content
  (cd "$MESHES" && unzip -q -n example_meshes.zip 'example_meshes/4/*')
fi
NAME=$1; shift
IMG=xmas/50-ocd:dev-dolfinadjoint2019.1.0
docker image inspect "$IMG" >/dev/null 2>&1 || docker build -t "$IMG" "$HERE"
OUT="$HERE/results/$NAME"
mkdir -p "$OUT" "$HERE/.cache"
TO=""; [ -n "${TWIN_LIMIT:-}" ] && TO="timeout $TWIN_LIMIT"
MEM="${TWIN_MEM:-12g}"
"$HERE/docker_peak.sh" --network none --memory "$MEM" --memory-swap "$MEM" \
  --user "$(id -u):$(id -g)" -e HOME=/cache -e OMP_NUM_THREADS=1 -e MPLBACKEND=Agg \
  -e PYTHONPATH=/code/optimal_velocity \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$CODE:/code:ro" \
  -v "$MESHES/example_meshes:/meshes:ro" -v "$HERE:/twin:ro" -v "$OT:/ot:ro" -v "$OUT:/out" \
  -w /out "$IMG" bash -c "$TO python3 -u /twin/${SCRIPT:-twin.py} --out /out $*"

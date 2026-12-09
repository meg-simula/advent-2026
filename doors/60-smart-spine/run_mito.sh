#!/bin/bash
# Francis et al., Nat Comput Sci 2024 (SMART): ATP synthesis in a
# realistic mitochondrion (Fig. 5), run with the paper's own example code
# (smart-comp-sci v1.0.0, mito-example) in the same image as run.sh (SMART
# 2.2.1 + the upstream one-line fix). The case of Fig. 5c: ATP synthase and
# ANTs uniform over the inner membrane (--single-compartment-im, the
# notebook's own default when run outside the cluster), D = 15 um^2/s,
# curvature dependence off, dt from 2e-5 s (adapted by SMART), to t = 1 s.
# Mesh: Zenodo 10480304 (mito1_mesh.xml, mito1_curvature.xml).
# Usage: run_mito.sh [time limit, e.g. 4h]
# Results: ./results/mito_uniform/ (XDMF per species and step, tvec, T_cyto)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
REPO="$ROOT/external/smart-comp-sci"
MESHES="$ROOT/external/smart-demo-meshes-zenodo"
LIMIT=${1:-}
TO=""; [ -n "$LIMIT" ] && TO="timeout $LIMIT"
IMG=xmas/60-smart:2.2.1-symexpr
docker image inspect "$IMG" >/dev/null 2>&1 || docker build -t "$IMG" "$HERE"
git -C "$REPO" checkout -q v1.0.0
mkdir -p "$MESHES"
for f in mito1_mesh.xml mito1_curvature.xml; do
  [ -f "$MESHES/$f" ] || curl -sL -o "$MESHES/$f" "https://zenodo.org/api/records/10480304/files/$f/content"
done
"$ROOT/envs/tools/bin/jupytext" --quiet --to py:light -o "$REPO/mito-example/mito_atp_dynamics.py" \
  "$REPO/mito-example/mito_atp_dynamics.ipynb"
OUT=mito_uniform
mkdir -p "$HERE/results/$OUT" "$HERE/mesh" "$HERE/.cache"
MEM="${SMART_MEM:-8g}"
"$HERE/docker_peak.sh" --network none --hostname smart --add-host smart:127.0.0.1 \
  --memory "$MEM" --memory-swap "$MEM" --user "$(id -u):$(id -g)" \
  -e HOME=/cache -e OMP_NUM_THREADS=1 -e MPLBACKEND=Agg \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$REPO:/work" -v "$MESHES:/meshes:ro" -v "$HERE:/door" \
  -w /work/scripts "$IMG" bash -c "set -e
    Xvfb :99 -screen 0 1024x768x24 </dev/null >/dev/null 2>&1 &
    export DISPLAY=:99
    [ -f /door/mesh/mito_mesh.h5 ] || python3 main.py mito-preprocess \
      --input-mesh-file /meshes/mito1_mesh.xml --input-curv-file /meshes/mito1_curvature.xml \
      --output-mesh-file /door/mesh/mito_mesh.h5 --output-curv-file /door/mesh/mito_curv.xdmf \
      --single-compartment-im
    [ -f /door/mesh/mito_mesh.h5 ] || { echo 'mesh preprocessing failed'; exit 1; }
    $TO python3 main.py mito --mesh-file /door/mesh/mito_mesh.h5 --curv-file /door/mesh/mito_curv.xdmf \
      --outdir /door/results/$OUT --single-compartment-im
    [ -f /door/results/$OUT/tvec.txt ] || { echo 'mito run did not finish'; exit 1; }"

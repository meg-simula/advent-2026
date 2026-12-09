#!/bin/bash
# Francis et al., Nat Comput Sci 2024 (SMART): Ca2+ in a realistic
# dendritic spine, run with the paper's own example code
# (smart-comp-sci v1.0.0 = Zenodo 10.5281/zenodo.11268945, 2024-05-23) in the
# authors' image for SMART v2.2.1, the release current at that commit (same day).
# The SMART 2.1.7 image (JOSS-era release) fails on this code's API
# (ParentMesh(extra_keys=...), write_mesh(..., subdomains)); 2.2.1 needs the
# upstream one-line fix in patches/ (./Dockerfile builds it).
# Usage: run.sh [time step, default 0.0002 (scripts/README)] [mesh: coarser|full] [time limit, e.g. 15m]
# Results: ./results/dt<dt>_<mesh>/ (XDMF per species, tvec, concVec, timings)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
REPO="$ROOT/external/smart-comp-sci"
MESHES="$ROOT/external/smart-demo-meshes-zenodo"
DT=${1:-0.0002}; WHICH=${2:-coarser}; LIMIT=${3:-}
TO=""; [ -n "$LIMIT" ] && TO="timeout $LIMIT"
IMG=xmas/60-smart:2.2.1-symexpr
docker image inspect "$IMG" >/dev/null 2>&1 || docker build -t "$IMG" "$HERE"
[ -d "$REPO/.git" ] || git clone https://github.com/RangamaniLabUCSD/smart-comp-sci.git "$REPO"
git -C "$REPO" checkout -q v1.0.0
case $WHICH in
  coarser) MESHXML=1spine_PM10_PSD11_ERM12_cyto1_ER2_coarser.xml ;;
  full) MESHXML=1spine_PM10_PSD11_ERM12_cyto1_ER2.xml ;;
esac
mkdir -p "$MESHES"
[ -f "$MESHES/$MESHXML" ] || curl -sL -o "$MESHES/$MESHXML" "https://zenodo.org/api/records/10480304/files/$MESHXML/content"
# Notebook -> script, as `main.py convert-notebooks` does (jupytext 1.15.2, scripts/requirements-ex3.txt)
"$ROOT/envs/tools/bin/jupytext" --quiet --to py:light -o "$REPO/dendritic-spine-example/dendritic_spine.py" \
  "$REPO/dendritic-spine-example/dendritic_spine.ipynb"
OUT="dt${DT}_${WHICH}"
mkdir -p "$HERE/results/$OUT" "$HERE/mesh" "$HERE/.cache"
MEM="${SMART_MEM:-12g}"
"$HERE/docker_peak.sh" --network none --hostname smart --add-host smart:127.0.0.1 \
  --memory "$MEM" --memory-swap "$MEM" --user "$(id -u):$(id -g)" \
  -e HOME=/cache -e OMP_NUM_THREADS=1 -e MPLBACKEND=Agg \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$REPO:/work" -v "$MESHES:/meshes:ro" -v "$HERE:/door" \
  -w /work/scripts "$IMG" bash -c "set -e
    # SMART's plotting calls pyvista.start_xvfb(); an Xvfb started from inside the MPI
    # job inherits the PMI socket and mpirun then never exits. Start it here instead
    # (pyvista's own Xvfb :99 then exits at once and DISPLAY=:99 is ours).
    Xvfb :99 -screen 0 1024x768x24 </dev/null >/dev/null 2>&1 &
    export DISPLAY=:99
    [ -f /door/mesh/1spine_$WHICH.h5 ] || python3 main.py dendritic-spine-preprocess \
      --input-mesh-file /meshes/$MESHXML --output-mesh-file /door/mesh/1spine_$WHICH.h5 --num-refinements 0
    [ -f /door/mesh/1spine_$WHICH.h5 ] || { echo 'mesh preprocessing failed'; exit 1; }
    $TO python3 main.py dendritic-spine --mesh-file /door/mesh/1spine_$WHICH.h5 --time-step $DT --outdir /door/results/$OUT
    # main.py does not pass on the script's exit code; check the outputs instead
    [ -f /door/results/$OUT/concVec.npy ] || { echo 'spine run did not finish'; exit 1; }"

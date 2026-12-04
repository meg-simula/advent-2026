#!/bin/bash
# The Snakefile's post-processing rules (extractPressureData, makePressurePlots,
# extractFlowData, makeFlowPlots, makeDisplacementPlots) for one finished run, in the
# authors' image, network disabled. Writes results/<mesh>_<config>/*_key_quantities.yml
# and the paper-style plots.
# Usage: postprocess.sh <mesh> <config name> [mpi ranks]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
REL="$ROOT/external/intracranial-pulsation-zenodo/brain-pulsation-release"
MESH=$1; CFG=$2; NP=${3:-4}
MEM="${BRAIN_MEM:-12g}"
"$HERE/docker_peak.sh" --network none --hostname brainsim --add-host brainsim:127.0.0.1 \
  --memory "$MEM" --memory-swap "$MEM" --user "$(id -u):$(id -g)" \
  -e HOME=/cache -e OMP_NUM_THREADS=1 -e MPLBACKEND=Agg \
  -e PYTHONPATH=/work:/usr/local/lib/python3/dist-packages/gmsh-4.6.0-Linux64-sdk/lib/ \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$REL:/work" -v "$HERE/results:/work/results" -w /work \
  mcause/brainsim:openblas \
  bash -c "set -e
    mpirun -n $NP xvfb-run -a python3 scripts/extractPressureData.py $MESH $CFG
    xvfb-run -a python3 scripts/pressurePlots.py $MESH $CFG
    mpirun -n $NP xvfb-run -a python3 scripts/extractFlowData.py $MESH $CFG
    xvfb-run -a python3 scripts/flowPlots.py $MESH $CFG
    python3 scripts/displacementPlots.py $MESH $CFG  # xvfb-run hung at exit here; plots use Agg"

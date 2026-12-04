#!/bin/bash
# Causemann et al., Fluids Barriers CNS 2022: run the published
# fluid-poroelastic brain simulation (Zenodo 6553790, brain-pulsation-release)
# in the authors' image mcause/brainsim:openblas, network disabled.
# Usage: run.sh <mesh> <config name> [mpi ranks]
#   mesh: coarseBrainMesh | midBrainMesh | fineBrainMesh
#   config: a file in the release's config_files/ (e.g. standardNt240) or in
#           ./configs/ (copied into config_files/ first; e.g. smoke10)
# Results: ./results/<mesh>_<config>/results.{xdmf,hdf}
# Memory: capped through Docker (BRAIN_MEM, default 12g); peak reported.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
REL="$ROOT/external/intracranial-pulsation-zenodo/brain-pulsation-release"
if [ ! -d "$REL" ]; then
  mkdir -p "$(dirname "$REL")"
  curl -sL -o "$(dirname "$REL")/intracranial_pulsation.zip" \
    https://zenodo.org/api/records/6553790/files/intracranial_pulsation.zip/content
  (cd "$(dirname "$REL")" && unzip -q intracranial_pulsation.zip)
fi
MESH=$1; CFG=$2; NP=${3:-8}
[ -f "$HERE/configs/$CFG.yml" ] && cp "$HERE/configs/$CFG.yml" "$REL/config_files/$CFG.yml"
OUT="results/${MESH}_${CFG}"
mkdir -p "$HERE/$OUT" "$HERE/.cache/mumps_ooc"
MEM="${BRAIN_MEM:-12g}"
# Same command as the Snakefile's runBrainSim rule (srun -> mpirun, singularity -> docker).
"$HERE/docker_peak.sh" --network none --hostname brainsim --add-host brainsim:127.0.0.1 \
  --memory "$MEM" --memory-swap "$MEM" --user "$(id -u):$(id -g)" \
  -e HOME=/cache -e OMP_NUM_THREADS=1 -e MUMPS_OOC_TMPDIR=/cache/mumps_ooc \
  -e PYTHONPATH=/work:/usr/local/lib/python3/dist-packages/gmsh-4.6.0-Linux64-sdk/lib/ \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$REL:/work" -v "$HERE/results:/work/results" -w /work \
  mcause/brainsim:openblas \
  bash -c "mpirun -n $NP python3 scripts/runFluidPorousBrainSim.py -c config_files/$CFG.yml \
    -m meshes/$MESH/$MESH.xdmf -o $OUT/results.xdmf && cp config_files/$CFG.yml $OUT/config.yml"

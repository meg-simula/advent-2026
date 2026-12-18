#!/bin/bash
# Devold et al., PLoS Comput Biol 2026: one coupled growth simulation
# (signalling ODEs + hyperelastic volumetric growth) as published, in the
# authors' image ghcr.io/ingvilddevold/muscle-growth:v0.1.2 (DOLFINx 0.10),
# network disabled, memory capped through Docker (MEM, default 6g). The
# command is the Snakefiles' runGrowthSimulation rule (scripts/
# Snakefile_idealized.smk, Snakefile_realistic.smk).
# Usage: run.sh <idealized|BFLH_VHF_Left> <protocol: defreitas|weekly|...>
#               [mpi ranks] [output every N growth hours]
# Results: ./results/<mesh>_<protocol>/ (growth_results.csv, u_growth.bp, ...)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MESH=$1; PROTO=$2; NP=${3:-1}; FREQ=${4:-4}
case "$MESH" in
  idealized) MPATH=meshes/muscle-idealized; REAL=--no-is-realistic ;;
  BFLH_VHF_Left) MPATH=meshes/VHF_Left_Muscle_BicepsFemorisLong_smooth; REAL=--is-realistic ;;
  *) echo "unknown mesh $MESH"; exit 1 ;;
esac
OUT="${MESH}_${PROTO}"
mkdir -p "$HERE/results/$OUT"
echo "[$(date)] $MESH, $PROTO, $NP ranks, output every $FREQ h"
docker run --rm --network none --memory "${MEM:-6g}" --memory-swap "${MEM:-6g}" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e OMP_NUM_THREADS=1 -e MPLBACKEND=Agg \
  -v "$HERE/results:/out" -w /repo --entrypoint "" \
  ghcr.io/ingvilddevold/muscle-growth:v0.1.2 \
  bash -c "mpirun -n $NP python scripts/run_coupled_growth.py \
    --exercise-config config_files/exercise_eq_reduced_k1.yml \
    --material-config config_files/material_rohrle.yml \
    --mesh-path $MPATH --protocol-name $PROTO --output-dir /out/$OUT \
    --output-freq $FREQ $REAL"
echo "[$(date)] done"

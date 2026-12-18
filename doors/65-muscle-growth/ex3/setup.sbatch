#!/bin/bash -l
#SBATCH --job-name=xmas-65-setup
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Pull the authors' image (pinned digest of
# ghcr.io/ingvilddevold/muscle-growth:v0.1.2) into an Apptainer image
# $DOOR/muscle-growth-v0.1.2.sif, layer cache and temporary files on
# node-local /work; then a launch check: imports, versions, a writable home,
# and the realistic mesh (female left biceps femoris long head) and its
# fibres read by the authors' RealisticGeometry.
set -eo pipefail
DOOR=$HOME/xmas/65
SIF=$DOOR/muscle-growth-v0.1.2.sif
IMG=docker://ghcr.io/ingvilddevold/muscle-growth@sha256:c37d9fbd530f1ebfbb6bae03140811073f0977681802cdf55f375b3c6bc4205c
WORK=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/cache" "$WORK/tmp" "$WORK/home"
export APPTAINER_CACHEDIR=$WORK/cache APPTAINER_TMPDIR=$WORK/tmp

module load apptainer/1.5.0
echo "[$(date)] host $(hostname), pulling"
[ -f "$SIF" ] || apptainer pull "$SIF" "$IMG"
ls -la "$SIF"
echo "[$(date)] launch check"
timeout 600 apptainer exec --cleanenv --home "$WORK/home" --pwd /repo \
    --env OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MPLBACKEND=Agg "$SIF" \
    python3 -c "
import os, sys, dolfinx, adios4dolfinx
from mpi4py import MPI
from pathlib import Path
from musclex.geometry import RealisticGeometry
print('python', sys.version.split()[0], 'dolfinx', dolfinx.__version__, 'adios4dolfinx', adios4dolfinx.__version__)
print('home', os.environ['HOME'], 'writable', os.access(os.environ['HOME'], os.W_OK))
p = Path('meshes/VHF_Left_Muscle_BicepsFemorisLong_smooth')
g = RealisticGeometry(p / (p.stem + '.xdmf'), fibersfile=p / (p.stem + '_fibers.bp'), comm=MPI.COMM_WORLD)
print('cells', g.domain.topology.index_map(3).size_global)
"
echo "[$(date)] done"

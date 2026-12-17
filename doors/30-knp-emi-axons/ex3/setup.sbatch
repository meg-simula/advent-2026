#!/bin/bash -l
#SBATCH --job-name=xmas-30-setup
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Pull the README's image (pinned digest) into an Apptainer image
# ($DOOR/fenics_mixed_dimensional_20-02-19.sif; by digest alone: Apptainer
# refuses a tag plus a digest), with the layer cache and
# temporary files on node-local /work; then a launch check.
set -eo pipefail
DOOR=$HOME/xmas/30
SIF=$DOOR/fenics_mixed_dimensional_20-02-19.sif
IMG=docker://ceciledc/fenics_mixed_dimensional@sha256:94444a2020570e899b8d3ec95e3894cc4dd457aaf486223cfbd25f2182aa8527
WORK=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/cache" "$WORK/tmp"
export APPTAINER_CACHEDIR=$WORK/cache APPTAINER_TMPDIR=$WORK/tmp

module load apptainer/1.5.0
echo "[$(date)] host $(hostname), pulling"
[ -f "$SIF" ] || apptainer pull "$SIF" "$IMG"
ls -la "$SIF"
echo "[$(date)] launch check"
timeout 120 apptainer exec --cleanenv --no-home --env HOME=/tmp "$SIF" \
    python3 -c "import dolfin, sys; print('dolfin', dolfin.__version__, sys.version.split()[0]); from dolfin import MeshView; print('mixed-dimensional ok')"
echo "[$(date)] done"

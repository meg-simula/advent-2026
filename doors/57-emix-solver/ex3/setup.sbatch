#!/bin/bash -l
#SBATCH --job-name=xmas-57-setup
#SBATCH --partition=milanq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/xmas/57/logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Benedusi et al., SIAM J Sci Comput 2024 on eX3: the same environment
# as the workstation's ../Dockerfile, without Docker. The README's FEniCS
# image (pinned by digest) as an Apptainer image, multiphenics at 7b23c85
# installed next to it (--no-deps, so the image's own packages are used), the
# EMIx code (Zenodo 10790439, commit 8a77492) and the Model D geometry
# ("neurons", mounted as data/cali) from the same record, copied from the
# workstation (Zenodo refuses eX3). A small job: 2 cores,
# downloads and an import check. Image cache on node-local /work, removed at
# the end.
#
# Copied to $D on eX3; submit from there:
#   /cm/shared/apps/slurm/current/bin/sbatch setup.sbatch
set -eo pipefail
D=$HOME/xmas/57
W=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$W"' EXIT
mkdir -p "$W/cache" "$W/tmp"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
module load apptainer
mkdir -p "$D/home"  # the container's home: its own JIT cache (dijitso)
export APPTAINER_CACHEDIR=$W/cache APPTAINER_TMPDIR=$W/tmp
cd "$D"

IMG=docker://ghcr.io/scientificcomputing/fenics@sha256:760719c95f6f67add5dbd36805db10ba09a49a920123c330fb7cedb0cfbf9e2d
[ -f fenics.sif ] || apptainer pull fenics.sif "$IMG"
[ -d pylib/multiphenics ] || apptainer exec fenics.sif pip install --no-cache-dir --no-deps \
    --target "$D/pylib" git+https://github.com/multiphenics/multiphenics.git@7b23c85

# EMIx (Zenodo 10790439, commit 8a77492) and the Model D geometry: Zenodo
# answers eX3 with 403, so both are copied from the workstation's copy of the
# same record (external/emix-knpemi-zenodo/), with rsync, before this job.
for d in pietrobe-EMIx-8a77492 geometries/neurons; do
    [ -d "$d" ] || { echo "ERROR: $D/$d missing (copy it from the workstation)"; exit 1; }
done
du -sh fenics.sif pylib pietrobe-EMIx-8a77492 geometries/neurons

apptainer exec --home "$D/home" --env PYTHONPATH=$D/pietrobe-EMIx-8a77492/src:$D/pylib fenics.sif \
    python3 -c "import dolfin, multiphenics, EMIx; print('dolfin', dolfin.__version__, '| multiphenics', multiphenics.__file__, '| EMIx ok')"
apptainer exec --home "$D/home" fenics.sif bash -c 'which mpirun; mpirun --version 2>&1 | head -2'
echo "[$(date)] setup finished"

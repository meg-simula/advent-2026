#!/bin/bash -l
#SBATCH --job-name=xmas-43-setup
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:45:00
#SBATCH --output=/home/%u/xmas/43/logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Causemann et al. 2022 on eX3: the authors' image as a SIF (the digest run
# locally), checks that it imports DOLFIN, multiphenics and the release's
# brainpulse package and starts MPI, that node-local /work exists on defq, and that the views
# environment (extract_views.py: meshio, pyvista, h5py) imports. The release
# (scripts, data, configs, fine and mid meshes) is copied from the
# workstation to $D/release beforehand.
set -eo pipefail
D=$HOME/xmas/43
W=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$W"' EXIT
mkdir -p "$W/cache" "$W/tmp" "$D/home"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID; /work: $(df -h /work | tail -1)"
df -h "$HOME" | tail -1
module load apptainer
export APPTAINER_CACHEDIR=$W/cache APPTAINER_TMPDIR=$W/tmp
cd "$D"
IMG=docker://mcause/brainsim@sha256:a5923182485b603246693b26a014f9f100948aa10f3905e31fb4548c4fea73e8
[ -f brainsim.sif ] || apptainer pull brainsim.sif "$IMG"
du -sh brainsim.sif release
apptainer exec --home "$D/home" -B "$D/release:/work" --pwd /work --env PYTHONPATH=/work \
    brainsim.sif python3 -c "import dolfin, multiphenics, brainpulse; print('dolfin', dolfin.__version__, '| multiphenics, brainpulse ok')"
timeout 120 apptainer exec --home "$D/home" --env HYDRA_LAUNCHER=fork brainsim.sif \
    mpirun -launcher fork -n 2 python3 -c "from mpi4py import MPI; print('rank', MPI.COMM_WORLD.rank)"
~/conda-envs/endfoot-fenics/bin/python -c "import h5py, meshio, pyvista; print('views env ok: pyvista', pyvista.__version__)"
echo "[$(date)] setup finished"

#!/bin/bash -l
#SBATCH --job-name=xmas-50-setup
#SBATCH --partition=defq,milanq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Vinje et al. (Fluids Barriers CNS 2023), synthetic twin: build the
# Apptainer image from the workstation's Docker image
# xmas/50-ocd:dev-dolfinadjoint2019.1.0 (../Dockerfile: the legacy FEniCS dev
# image + dolfin-adjoint 2019.1.0), copied here as `docker save | gzip`
# (50-ocd.tar.gz, checksum alongside), then an environment test: imports and
# versions, the solver module, the mesh readable, writable work dirs.
# Submit from the door's folder on eX3:  sbatch ex3/setup.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
DOOR=$HOME/xmas/50
WORK=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/tmp" "$WORK/home"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
cd "$DOOR"
sha256sum -c 50-ocd.tar.gz.sha256
gunzip -c 50-ocd.tar.gz > "$WORK/50-ocd.tar"
module load apptainer/1.5.0
export APPTAINER_TMPDIR=$WORK/tmp
apptainer build --force "$DOOR/50-ocd.sif" "docker-archive://$WORK/50-ocd.tar"
ls -la "$DOOR/50-ocd.sif"
echo "[$(date)] environment test"
timeout 600 apptainer exec --cleanenv --home "$WORK/home" \
    --bind "$DOOR/code:/code:ro,$DOOR/meshes:/meshes:ro,$DOOR/twin.py:/twin/twin.py:ro" \
    --env PYTHONPATH=/code/optimal_velocity,OMP_NUM_THREADS=1,MPLBACKEND=Agg \
    "$DOOR/50-ocd.sif" python3 -c "
import dolfin, dolfin_adjoint, scipy, nibabel, pandas
print('dolfin', dolfin.__version__, 'dolfin_adjoint', dolfin_adjoint.__version__, 'scipy', scipy.__version__, 'pandas', pandas.__version__)
from compute_ocd_reduced import compute_ocd_reduced
import sys; sys.path.insert(0, '/code/diffusion_reaction_simulations')
import measurements, parameters
print('optimal_ra.py modules import')
from dolfin import Mesh, HDF5File
m = Mesh(); h = HDF5File(m.mpi_comm(), '/meshes/4/parenchyma32_with_DTI.h5', 'r'); h.read(m, '/mesh', False)
print('mesh', m.num_vertices(), 'vertices', m.num_cells(), 'cells')
"
touch "$DOOR/results/.writable" && rm "$DOOR/results/.writable" && echo "results writable"
df -h "$WORK" "$DOOR" | sed 's/^/  /'
echo "[$(date)] done"

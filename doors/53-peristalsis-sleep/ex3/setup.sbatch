#!/bin/bash -l
#SBATCH --job-name=xmas-53-setup
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Gjerde, Rognes & Sanchez (J Appl Phys 2023): pull the image run.sh
# uses (ghcr.io/ingeborggjerde/graphnics v1.0.0, by digest only) into
# $DOOR/graphnics.sif, then test the environment as run.sbatch will use
# it: the imports (DOLFIN, graphnics, fenics_ii, networkx, h5py), the
# bind points, a writable home and output dir, and the inputs present.
#
# Submit from $DOOR, the door's directory on the cluster:  sbatch ex3/setup.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
DOOR=$HOME/xmas/53
WORK=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/tmp" "$WORK/home" "$WORK/run"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
module load apptainer/1.5.0
export APPTAINER_TMPDIR=$WORK/tmp APPTAINER_CACHEDIR=$WORK/cache
cd "$DOOR"
[ -f graphnics.sif ] || apptainer pull graphnics.sif \
    docker://ghcr.io/ingeborggjerde/graphnics@sha256:f931668fbda29db76b906146516584fa942430345ba8314abeb27d2be7d1e0a2
ls -la graphnics.sif
for d in code simulation graphnics fenics_ii; do
    [ -d "$DOOR/$d" ] || { echo "missing input $DOOR/$d"; exit 2; }
done
echo "[$(date)] environment test"
timeout 600 apptainer exec --cleanenv --home "$WORK/home" \
    -B "$DOOR/code:/code:ro" -B "$DOOR/simulation:/code/simulation:ro" \
    -B "$DOOR/code/analytics:/work/analytics:ro" -B "$DOOR/graphnics:/work/graphnics:ro" \
    -B "$DOOR/fenics_ii:/work/fenics_ii:ro" -B "$WORK/run:/work/run" \
    --env OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MPLBACKEND=Agg,PYTHONPATH=/work/graphnics:/work/fenics_ii \
    --pwd /work/run graphnics.sif \
    python3 -c "
import os, sys
import dolfin, networkx, h5py, xii, graphnics
sys.path.append('../analytics')
import pvs_network_netflow
print('dolfin', dolfin.__version__, 'networkx', networkx.__version__, 'graphnics', graphnics.__file__)
open('/work/run/w.txt', 'w').write('ok'); print('run dir writable', os.path.exists('/work/run/w.txt'))
print('home writable', os.access(os.environ['HOME'], os.W_OK))
print('script present', os.path.exists('/code/simulation/run_interaction_simulation.py'))
"
echo "[$(date)] done"

#!/bin/bash -l
#SBATCH --job-name=xmas-33
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --time=00:20:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Daversin-Catty et al., PLOS ONE 2020: the authors' 3D script
# (script_C0075.py: Stokes flow in the moving perivascular space of the
# Aneurisk C0075 artery, ALE, MUMPS each step) through door_run.py, one case
# per job:
#   CASE=gradp0       GRADP=0       pulsation only
#   CASE=gradp0.1995  GRADP=0.1995  plus a static gradient of 1.5 mmHg/m
# NB_CYCLES (default 5, as published); CHECK=1: one cycle under a 10-minute
# timeout to time the steps (results discarded).
#
# Slurm on eX3 schedules cores only; serial the run needs ~19 GB, so 32 cores
# of a defq node are a fair memory share. I/O on node-local /work; results are
# copied to $DOOR/results/$CASE at the end (also on failure or timeout).
#
# Submit from the door's folder on the cluster ($DOOR):
#   sbatch --export=ALL,CASE=gradp0,GRADP=0,CHECK=1 ex3/run.sbatch
#   sbatch -t 06:00:00 --export=ALL,CASE=gradp0,GRADP=0 ex3/run.sbatch
set -eo pipefail
# OpenMPI 5 detects Slurm and calls srun, which is not on the default PATH.
export PATH=/cm/shared/apps/slurm/current/bin:$PATH

DOOR=$HOME/xmas/33
SRC=$DOOR/mechanisms-behind-pvs-flow
CASE=${CASE:?set CASE}
GRADP=${GRADP:?set GRADP}
export GRADP NB_CYCLES=${NB_CYCLES:-5}
CHECK=${CHECK:-0}
WORK=/work/$USER/$SLURM_JOB_ID
MPI_PID=""

finish() {
    local rc=$?
    echo "[$(date)] job script exiting (code $rc)"
    if [ "$CHECK" != 1 ] && compgen -G "$WORK/run/3D/C0075_fine_results*" >/dev/null; then
        mkdir -p "$DOOR/results/$CASE"
        rsync -a "$WORK"/run/3D/C0075_fine_results* "$DOOR/results/$CASE/"
        du -sh "$DOOR/results/$CASE"
    fi
    rm -rf "$WORK"
    echo "[$(date)] removed $WORK"
}
trap finish EXIT

on_term() {
    echo "[$(date)] TERM received, stopping solver"
    if [ -n "$MPI_PID" ]; then
        kill -TERM "$MPI_PID" 2>/dev/null || true
        wait "$MPI_PID" || true
    fi
    exit 143
}
trap on_term TERM

echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, $SLURM_NTASKS ranks, CASE $CASE GRADP $GRADP NB_CYCLES $NB_CYCLES CHECK $CHECK"
free -g | head -2
if [ "$(ulimit -S -v)" != "unlimited" ]; then
    ulimit -S -v unlimited 2>/dev/null || {
        echo "ERROR: address space capped at $(ulimit -S -v) kB per process"
        exit 1
    }
fi

mkdir -p "$WORK/run" "$WORK/tmp" "$WORK/cache"
rsync -a --exclude .git --exclude 'C0075_fine_results*' "$SRC/" "$WORK/run/"
cp "$DOOR/door_run.py" "$WORK/run/3D/"
cd "$WORK/run/3D"

module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $HOME/conda-envs/endfoot-fenics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
export TMPDIR=$WORK/tmp DIJITSO_CACHE_DIR=$WORK/cache

echo "[$(date)] launch check"
timeout 120 mpirun -n 2 python3 -c "from dolfin import MPI; print('rank', MPI.rank(MPI.comm_world), 'of', MPI.size(MPI.comm_world))"

LIMIT=""
[ "$CHECK" = 1 ] && { export NB_CYCLES=1; LIMIT="timeout 600"; }
echo "[$(date)] starting simulation"
# Timestamped log (step times); the solver runs in the background so the TERM
# trap can fire during the run.
$LIMIT mpirun -n "$SLURM_NTASKS" python3 -u door_run.py \
    > >(awk '{ print strftime("%H:%M:%S"), $0; fflush() }') 2>&1 &
MPI_PID=$!
wait "$MPI_PID" || echo "[$(date)] solver exited with code $?"
echo "[$(date)] simulation finished"
ls C0075_fine_results* 2>/dev/null | head -20

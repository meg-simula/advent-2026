#!/bin/bash -l
#SBATCH --job-name=xmas-63-sim
#SBATCH --partition=milanq
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out
# Don't inherit the login node's ulimits: the login node caps every process at 16 GB
# of address space, and with PropagateResourceLimits=ALL that cap silently
# followed the job to the compute node (ParMETIS malloc failure).
#SBATCH --propagate=NONE
#
# Causemann et al. (PNAS 2026): artnew mesh, the published driver
# unchanged, one cardiac config per job (SIM, default cardiac-closed; the
# stiffness comparison of the paper's Fig. 3 changes only the PVS Young's
# modulus: cardiac-closed-stiff-PVSx2/4/6/8).
#
# Resources: the pilot run of cardiac-closed on this mesh
# (48 ranks, OMP 1) peaked at 596 GB and took 28 min for 90 steps. Slurm on eX3
# schedules cores only (CR_CORE), so memory is protected by the core count
# instead of --exclusive: 48 tasks x 2 cores = 96 threads of a 2 TB / 256-thread
# milanq node, a ~750 GB share, leaving 160 threads to other users.
#
# I/O goes to node-local /work; results are copied to /home at the end (also on
# failure or timeout) and /work is cleaned up.
#
# Submit from the paper's code record on eX3 ($SRC below), with this file
# copied there as xmas_runsim.sbatch:
#   sbatch --export=ALL,SIM=cardiac-closed-stiff-PVSx8 xmas_runsim.sbatch
set -eo pipefail
# OpenMPI 5 detects Slurm and calls srun, which is not on the default PATH.
export PATH=/cm/shared/apps/slurm/current/bin:$PATH

SRC=$HOME/endfoot-mechanics
SIM=${SIM:-cardiac-closed}
MESH=artnew
NAME=${MESH}_${SIM}
WORK=/work/$USER/$SLURM_JOB_ID
MPI_PID=""

finish() {
    local rc=$?
    echo "[$(date)] job script exiting (code $rc); copying results back"
    if [ -d "$WORK/results/$NAME" ]; then
        mkdir -p "$SRC/results"
        rsync -a "$WORK/results/$NAME" "$SRC/results/"
        du -sh "$SRC/results/$NAME"
    fi
    rm -rf "$WORK"
    echo "[$(date)] removed $WORK"
}
trap finish EXIT

# Slurm sends TERM 5 min before the time limit (--signal=B:TERM@300):
# stop the solver and keep whatever has been written so far.
on_term() {
    echo "[$(date)] TERM received, stopping solver"
    if [ -n "$MPI_PID" ]; then
        kill -TERM "$MPI_PID" 2>/dev/null || true
        wait "$MPI_PID" || true
    fi
    exit 143
}
trap on_term TERM

echo "[$(date)] host $(hostname), $(nproc) cores, job $SLURM_JOB_ID, SIM $SIM"
free -g | head -2

# Fail fast (instead of minutes into the run) if a per-process memory cap remains.
echo "address-space limit (ulimit -v): soft $(ulimit -S -v), hard $(ulimit -H -v)"
if [ "$(ulimit -S -v)" != "unlimited" ]; then
    ulimit -S -v unlimited 2>/dev/null || {
        echo "ERROR: address space capped at $(ulimit -S -v) kB per process; aborting."
        exit 1
    }
fi

mkdir -p "$WORK"
rsync -a --exclude results --exclude logs --exclude .git "$SRC/" "$WORK/"
cd "$WORK"

module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $HOME/conda-envs/endfoot-fenics
export OMP_NUM_THREADS=1
export TMPDIR=$WORK/tmp
mkdir -p "$TMPDIR"

echo "[$(date)] starting simulation"
# Run in the background and wait, so the TERM trap can fire during the run.
mpirun -n "$SLURM_NTASKS" python3 runEndfeetSimFlux.py -c "$SIM" -m "$MESH" &
MPI_PID=$!
wait "$MPI_PID"
echo "[$(date)] simulation finished"

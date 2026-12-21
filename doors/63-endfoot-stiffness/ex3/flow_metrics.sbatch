#!/bin/bash -l
#SBATCH --job-name=xmas-63-flow
#SBATCH --partition=milanq
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --array=0-1%1
#SBATCH --output=logs/%x-%A_%a.out
# Don't inherit the login node's 16 GB address-space cap:
#SBATCH --propagate=NONE
#
# Causemann et al. (PNAS 2026): the paper's flow metrics for the two
# stiffness cases (array task 0: cardiac-closed, E = 150 Pa; task 1:
# cardiac-closed-stiff-PVSx8, E = 1200 Pa). flow_metrics.py unchanged, run as
# in the paper's Snakefile (rule runFlowMetrics: 16 MPI tasks, 2 h). Writes
# results/artnew_<SIM>/artnew_<SIM>_flow_metrics.yml next to the run's fields.
#
# One case at a time (%1): the script compiles new forms as it goes, so two
# runs sharing the JIT cache can collide at any point ("Destination file
# should exist at this point!"). Once one case has finished, every form is
# in the cache.
#
# Resources: Slurm on eX3 schedules cores only (CR_CORE), so memory is
# protected by the core count: 16 cores of a 2 TB / 256-thread milanq node is
# a ~125 GB share per task, not exclusive.
#
# Copied into the paper's code record on eX3 ($HOME/endfoot-mechanics below)
# as xmas_flow_metrics.sbatch; submit from there:
#   /cm/shared/apps/slurm/current/bin/sbatch xmas_flow_metrics.sbatch
set -eo pipefail
# OpenMPI 5 detects Slurm and calls srun, which is not on the default PATH.
export PATH=/cm/shared/apps/slurm/current/bin:$PATH

SIMS=(cardiac-closed cardiac-closed-stiff-PVSx8)
# SIM given at submission (sbatch --array=0 --export=ALL,SIM=...) overrides the array
SIM=${SIM:-${SIMS[$SLURM_ARRAY_TASK_ID]}}
cd $HOME/endfoot-mechanics
echo "[$(date)] host $(hostname), job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}, SIM $SIM"

# Fail fast if a per-process memory cap remains.
if [ "$(ulimit -S -v)" != "unlimited" ]; then
    ulimit -S -v unlimited 2>/dev/null || {
        echo "ERROR: address space capped at $(ulimit -S -v) kB per process; aborting."
        exit 1
    }
fi

module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $HOME/conda-envs/endfoot-fenics
export OMP_NUM_THREADS=1

mpirun -n "$SLURM_NTASKS" python3 flow_metrics.py "$SIM" artnew
ls -la "results/artnew_${SIM}/artnew_${SIM}_flow_metrics.yml"
echo "[$(date)] flow metrics finished"

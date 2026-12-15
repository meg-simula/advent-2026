#!/bin/bash -l
#SBATCH --job-name=xmas-40
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=30:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Ellingsrud et al. (eNeuro 2022): the paper's Model A (WT, CSD
# triggered by excitatory fluxes) with the published code (door_run.py: the
# authors' run_CSD_simulation.py setup for that one scenario, then their
# Plotter), in the FEniCS 2019.1.0 conda environment $DOOR/env (DOOR: the
# door's folder on eX3)
# (setup.sbatch: rebuilt from the workstation's explicit package list).
# Serial, 1 core; about 0.5 GB on the workstation (a defq thread has ~16 GB).
#   TEST=1  0-2 s of model time (640 steps), to compare with the workstation
#           smoke run and check every output
#   (default) 0-201 s, as published (64,320 steps)
# I/O on node-local /work; results copied to $DOOR/results/$CASE every
# 10 minutes and at the end (also on failure or timeout).
#
# Submit from the door's folder on eX3:
#   sbatch -t 00:45:00 --export=ALL,TEST=1 ex3/run.sbatch
#   sbatch ex3/run.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
DOOR=$HOME/xmas/40
if [ "${TEST:-0}" = 1 ]; then CASE=test; TSTOP=2; else CASE=modelA; TSTOP=201; fi
WORK=/work/$USER/$SLURM_JOB_ID
SYNC_PID=""
APP_PID=""

sync_back() {
    mkdir -p "$DOOR/results/$CASE"
    rsync -a "$WORK/run/" "$DOOR/results/$CASE/"
}

finish() {
    local rc=$?
    echo "[$(date)] job script exiting (code $rc); copying results back"
    [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null || true
    [ -d "$WORK/run" ] && sync_back && du -sh "$DOOR/results/$CASE"
    rm -rf "$WORK"
    echo "[$(date)] removed $WORK"
}
trap finish EXIT

on_term() {
    echo "[$(date)] TERM received, stopping the run"
    if [ -n "$APP_PID" ]; then
        kill -TERM "$APP_PID" 2>/dev/null || true
        wait "$APP_PID" || true
    fi
    exit 143
}
trap on_term TERM

echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, CASE $CASE, Tstop $TSTOP s"
mkdir -p "$WORK/run" "$WORK/home" "$WORK/cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$DOOR/env"
export HOME=$WORK/home MPLBACKEND=Agg PYTHONPATH=$DOOR/code
export DIJITSO_CACHE_DIR=$WORK/cache/dijitso INSTANT_CACHE_DIR=$WORK/cache/instant
cd "$WORK/run"

echo "[$(date)] launch check"
timeout 600 python3 -c 'import dolfin, problems, solver_BDF2, plotter; print("dolfin", dolfin.__version__, "OK")'

(while sleep 600; do sync_back; done) &
SYNC_PID=$!

echo "[$(date)] starting the run"
/usr/bin/time -v python3 -u "$DOOR/door_run.py" "$TSTOP" &
APP_PID=$!
wait "$APP_PID"
echo "[$(date)] run finished"

#!/bin/bash -l
#SBATCH --job-name=xmas-49
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --propagate=NONE
#
# Sætra et al. (PLoS Comput Biol 2023): one model scenario through the
# authors' own run_model() (door_run.py; their inputs, mesh, dt = 1 ms,
# stimulus 10-210 s), serial, 1 core (1D model, about 0.3 GB; one core of a
# defq node is a ~16 GB share). The authors' solver writes one HDF5 snapshot
# per second. I/O on node-local /work; results copied to
# $DOOR/results/<case>/ every 10 minutes and at the end (also on failure
# or timeout).
#   array index 1/2/3 -> M1/M2/M3, Tstop 250 s
#   TEST=1  M2 to 12 s (stimulus from 10 s), results to results/test
# Submit from $DOOR, the door's directory on the cluster (after setup.sbatch):
#   sbatch -t 00:20:00 --export=ALL,TEST=1 ex3/run.sbatch
#   sbatch --array=1-3 ex3/run.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
DOOR=$HOME/xmas/49
if [ "${TEST:-0}" = 1 ]; then
    MODEL=M2; TSTOP=12; CASE=test
else
    MODEL=$(echo M1 M2 M3 | cut -d" " -f"${SLURM_ARRAY_TASK_ID:?array index 1-3}")
    TSTOP=250; CASE=$MODEL
fi
WORK=/work/$USER/$SLURM_JOB_ID
SYNC_PID=""
APP_PID=""

sync_back() {
    mkdir -p "$DOOR/results/$CASE"
    rsync -a "$WORK/results/" "$DOOR/results/$CASE/"
}
finish() {
    local rc=$?
    echo "[$(date)] job script exiting (code $rc); copying results back"
    [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null || true
    [ -d "$WORK/results" ] && sync_back && du -sh "$DOOR/results/$CASE"
    rm -rf "$WORK"
}
trap finish EXIT
on_term() {
    echo "[$(date)] TERM received"
    [ -n "$APP_PID" ] && kill -TERM "$APP_PID" 2>/dev/null && wait "$APP_PID" || true
    exit 143
}
trap on_term TERM

echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, $MODEL to $TSTOP s, case $CASE"
mkdir -p "$WORK/work" "$WORK/results" "$WORK/home" "$WORK/cache"
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$DOOR/env"
export HOME=$WORK/home XDG_CACHE_HOME=$WORK/cache ANALYSIS_SRC=$DOOR/analysis/src
cd "$WORK/work"

echo "[$(date)] launch check"
timeout 300 python -c "import dolfin, ffian, numpy; print('dolfin', dolfin.__version__, 'numpy', numpy.__version__)"

(while sleep 600; do sync_back; done) &
SYNC_PID=$!

echo "[$(date)] starting $MODEL"
# run_model writes to ../results/data/<model>/ relative to the working dir
( /usr/bin/time -v python -u "$DOOR/door_run.py" "$MODEL" "$TSTOP" 2>&1 \
    | grep -v -E "^Current time|Newton iteration" > "$WORK/results/run_$MODEL.log" ) &
APP_PID=$!
wait "$APP_PID"
echo "[$(date)] run finished"
tail -25 "$WORK/results/run_$MODEL.log"

#!/bin/bash -l
#SBATCH --job-name=xmas-53
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Gjerde, Rognes & Sanchez (J Appl Phys 2023): the tree script
# (run_interaction_simulation.py, the published code with run.sh's patches:
# the tree-radius fix and graphnics' degree forwarding) with the heartbeat
# wave alone, Sect. IV C values (eps 0.01, lambda 100 mm, 10 Hz), exactly as
# run.sh runs it locally (the same image, binds and environment).
#   TEST=1  3 heartbeats at 25 steps each (75 steps), to compare with the
#           same run on the workstation (results/tree_card25_test): the same
#           files, the root's net flow within the run-to-run spread (the
#           solver is not bit-reproducible run to run, even locally)
#   (default) 310 heartbeats (31 s) at 100 steps each, the converged step
#           (conv_study.py: 0.0584 vs 0.0588 nL/s at 400): results/tree_card100_long
# Serial (1 core, ~1 GB). I/O on node-local /work; the run dir is copied to
# $DOOR/results/$CASE every 10 minutes and at exit (also on failure).
#
# Submit from $DOOR, the door's directory on the cluster (after setup.sbatch):
#   sbatch -t 00:20:00 --export=ALL,TEST=1 ex3/run.sbatch
#   sbatch ex3/run.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
DOOR=$HOME/xmas/53
if [ "${TEST:-0}" = 1 ]; then CASE=tree_card25_test; NC=3; SPC=25; else CASE=tree_card100_long; NC=310; SPC=100; fi
ARGS="--tree 1 --epsilon 0.01 0 --lambdas 100 100 --freq 10 10 --n_cycles $NC --tsteps_per_cycle $SPC"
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
}
trap finish EXIT
on_term() {
    echo "[$(date)] TERM received, stopping the run"
    [ -n "$APP_PID" ] && { kill -TERM "$APP_PID" 2>/dev/null || true; wait "$APP_PID" || true; }
    exit 143
}
trap on_term TERM

echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, CASE $CASE: $ARGS"
mkdir -p "$WORK/run/results/interacting/sols" "$WORK/run/results/comparison" "$WORK/home" "$WORK/tmp"
module load apptainer/1.5.0
export APPTAINER_TMPDIR=$WORK/tmp
APP=(apptainer exec --cleanenv --home "$WORK/home"
    -B "$DOOR/code:/code:ro" -B "$DOOR/simulation:/code/simulation:ro"
    -B "$DOOR/code/analytics:/work/analytics:ro" -B "$DOOR/graphnics:/work/graphnics:ro"
    -B "$DOOR/fenics_ii:/work/fenics_ii:ro" -B "$WORK/run:/work/run"
    --env OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MPLBACKEND=Agg,PYTHONPATH=/work/graphnics:/work/fenics_ii
    --pwd /work/run "$DOOR/graphnics.sif")

echo "[$(date)] launch check"
timeout 600 "${APP[@]}" python3 -c "import dolfin, graphnics, xii, networkx, h5py; print('imports ok')"

(while sleep 600; do sync_back; done) &
SYNC_PID=$!
echo "[$(date)] starting the run"
/usr/bin/time -v "${APP[@]}" python3 -u /code/simulation/run_interaction_simulation.py $ARGS &
APP_PID=$!
wait "$APP_PID"
echo "[$(date)] run finished"
ls -la "$WORK/run/results/interacting" "$WORK/run/results/interacting/sols"

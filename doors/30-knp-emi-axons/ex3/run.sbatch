#!/bin/bash -l
#SBATCH --job-name=xmas-30
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=30:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Ellingsrud et al. (Front Neuroinform 2020): one experiment of the
# authors' run_3D_axonbundle.py (door_run.py: the script's own parameters,
# then only that experiment), in the README's image
# ceciledc/fenics_mixed_dimensional:20-02-19 (pinned digest) via Apptainer.
#   RUN=1b  KNP-EMI, axons B and C stimulated (Fig. 7D)
#   RUN=2b  EMI, the same
#   TEND    end time in ms (default 50, as published)
# The code is serial (one core); peak ~6.4 GB during setup, ~1.3 GB after
# (workstation smoke test). I/O on node-local /work, copied to
# $DOOR/results every 10 minutes and at the end, so a run in progress can
# be looked at.
#
# Submit from $DOOR, the door's directory on the cluster (after setup.sbatch has made the .sif):
#   sbatch -J xmas-30-1b --export=ALL,RUN=1b ex3/run.sbatch
set -eo pipefail
DOOR=$HOME/xmas/30
SIF=$DOOR/fenics_mixed_dimensional_20-02-19.sif
RUN=${RUN:?set RUN}
TEND=${TEND:-50}
WORK=/work/$USER/$SLURM_JOB_ID
SYNC_PID=""
APP_PID=""

sync_back() {
    mkdir -p "$DOOR/results"
    rsync -a "$WORK/results/" "$DOOR/results/"
}

finish() {
    local rc=$?
    echo "[$(date)] job script exiting (code $rc); copying results back"
    [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null || true
    [ -d "$WORK/results" ] && sync_back && du -sh "$DOOR/results"
    rm -rf "$WORK"
    echo "[$(date)] removed $WORK"
}
trap finish EXIT

on_term() {
    echo "[$(date)] TERM received, stopping solver"
    if [ -n "$APP_PID" ]; then
        kill -TERM "$APP_PID" 2>/dev/null || true
        wait "$APP_PID" || true
    fi
    exit 143
}
trap on_term TERM

echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, RUN $RUN, TEND $TEND ms"
mkdir -p "$WORK/src" "$WORK/meshes" "$WORK/results" "$WORK/cache"
rsync -a "$DOOR/src/" "$WORK/src/"
rsync -a "$DOOR/meshes/" "$WORK/meshes/"

module load apptainer/1.5.0
# Apptainer won't override HOME; a node-local home holds the JIT caches
# (dijitso, instant). No squashfuse on the nodes: the image is unpacked to a
# temporary sandbox per exec, kept on /work.
export APPTAINER_TMPDIR=$WORK/tmp
mkdir -p "$APPTAINER_TMPDIR"
APP=(apptainer exec --cleanenv --home "$WORK/cache"
    -B "$WORK/src:/work/src" -B "$WORK/meshes:/work/src/meshes"
    -B "$WORK/results:/work/src/results"
    -B "$DOOR/door_run.py:/work/door_run.py:ro"
    --env OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MPLBACKEND=Agg
    --pwd /work/src "$SIF")

echo "[$(date)] launch check"
timeout 300 "${APP[@]}" python3 -c "import os, dolfin; print('dolfin', dolfin.__version__, 'home', os.environ['HOME'], os.access(os.environ['HOME'], os.W_OK))"

(while sleep 600; do sync_back; done) &
SYNC_PID=$!

echo "[$(date)] starting run $RUN"
/usr/bin/time -v "${APP[@]}" python3 -u /work/door_run.py "$RUN" "$TEND" &
APP_PID=$!
wait "$APP_PID"
echo "[$(date)] run finished"

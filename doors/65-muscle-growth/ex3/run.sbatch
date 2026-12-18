#!/bin/bash -l
#SBATCH --job-name=xmas-65
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Devold et al. (PLoS Comput Biol 2026): one coupled growth simulation
# on the paper's representative realistic muscle, the female left biceps
# femoris long head (Fig. 6A), with the published code in the authors' image
# (via Apptainer), exactly the Snakefile_realistic.smk runGrowthSimulation
# rule: serial python, exercise_eq_reduced_k1.yml, material_rohrle.yml,
# --output-freq 10, --is-realistic.
#   PROTO=testing    the code's 27 h test protocol (output test, compared
#                    with the workstation run)
#   PROTO=defreitas  the paper's MWF protocol (1512 growth hours; ~5.4 h here:
#                    the 27 h test took 344 s on defq, 168 s on the workstation)
# One core of a defq node (a ~16 GB memory share; the test run peaked at 1.0 GB).
# I/O on node-local /work, copied to $DOOR/results every 10 minutes and
# at the end (also on failure or timeout).
# Submit from $DOOR, the door's directory on the cluster (after setup.sbatch):
#   sbatch -t 00:45:00 --export=ALL,PROTO=testing ex3/run.sbatch
#   sbatch --export=ALL,PROTO=defreitas ex3/run.sbatch
set -eo pipefail
DOOR=$HOME/xmas/65
SIF=$DOOR/muscle-growth-v0.1.2.sif
PROTO=${PROTO:?set PROTO}
FREQ=${FREQ:-10}
MESH=meshes/VHF_Left_Muscle_BicepsFemorisLong_smooth
OUT=BFLH_VHF_Left_$PROTO
WORK=/work/$USER/$SLURM_JOB_ID
SYNC_PID=""
APP_PID=""

sync_back() { mkdir -p "$DOOR/results"; rsync -a "$WORK/results/" "$DOOR/results/"; }
finish() {
    local rc=$?
    echo "[$(date)] job script exiting (code $rc); copying results back"
    [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null || true
    [ -d "$WORK/results" ] && sync_back && du -sh "$DOOR/results/$OUT"
    rm -rf "$WORK"
    echo "[$(date)] removed $WORK"
}
trap finish EXIT
on_term() {
    echo "[$(date)] TERM received, stopping"
    [ -n "$APP_PID" ] && { kill -TERM "$APP_PID" 2>/dev/null || true; wait "$APP_PID" || true; }
    exit 143
}
trap on_term TERM

echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, $OUT, output every $FREQ h"
mkdir -p "$WORK/results/$OUT" "$WORK/home" "$WORK/tmp"
module load apptainer/1.5.0
export APPTAINER_TMPDIR=$WORK/tmp
APP=(apptainer exec --cleanenv --home "$WORK/home" --pwd /repo
    -B "$WORK/results:/out"
    --env OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MPLBACKEND=Agg "$SIF")

echo "[$(date)] launch check"
timeout 300 "${APP[@]}" python3 -c "import dolfinx, musclex; print('dolfinx', dolfinx.__version__)"

(while sleep 600; do sync_back; done) &
SYNC_PID=$!

echo "[$(date)] starting"
/usr/bin/time -v "${APP[@]}" python3 -u scripts/run_coupled_growth.py \
    --exercise-config config_files/exercise_eq_reduced_k1.yml \
    --material-config config_files/material_rohrle.yml \
    --mesh-path "$MESH" --protocol-name "$PROTO" --output-dir "/out/$OUT" \
    --output-freq "$FREQ" --is-realistic &
APP_PID=$!
wait "$APP_PID"
echo "[$(date)] finished"

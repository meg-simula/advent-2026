#!/bin/bash -l
#SBATCH --job-name=xmas-55
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Berre et al. (SIAM J Sci Comput 2024): the neuron action potential of
# section 6.7 / Fig. 7 on the paper's middle refinement, 78 x 106 x 26
# (h = 1.45; Fig. 7h-j: indistinguishable from h = 1.05), 0-1.5 ms at the
# published 0.01 ms. The configs/ copy of EMI_hh_simulate.jl changes settings
# and outputs only (marked xmas:); serial Julia (1 thread). On the workstation
# this grid was OOM-killed in the LU factorisation at a 6 GB cap; the coarsest
# grid peaked at 4.6 GB. Slurm on eX3 schedules cores only, so the core count
# buys the memory share: a defq node has 2 TB over 128 threads, about 16 GB
# per thread, so 4 threads (~60 GB) cover the estimated 15-25 GB.
#   TEST=1  the same grid for 2 time steps (0.02 ms): setup, factorisation
#           (memory peak) and every output written and copied back
#   (default) the full 1.5 ms
# I/O on node-local /work; results copied to $DOOR/results/$CASE every
# 10 minutes and at the end (also on failure or timeout).
#
# Submit from $DOOR, the door's directory on the cluster (after setup.sbatch has made 55-cutfem.sif):
#   sbatch -t 00:40:00 --export=ALL,TEST=1 ex3/run.sbatch
#   sbatch ex3/run.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
DOOR=$HOME/xmas/55
SIF=$DOOR/55-cutfem.sif
RES=${RES:-78,106,26}
if [ "${TEST:-0}" = 1 ]; then CASE=test; TEND=0.02; else CASE=h145; TEND=1.5; fi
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

echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, CASE $CASE, grid $RES, end $TEND ms"
free -g | head -2
mkdir -p "$WORK/results/neuron/run" "$WORK/home" "$DOOR/depot"
# settings via an env file: apptainer --env splits on commas, and EMI_RES
# (the grid) contains them
cat > "$WORK/env.txt" <<ENV
JULIA_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
JULIA_DEPOT_PATH=$DOOR/depot:/opt/julia-depot
EMI_RES=$RES
EMI_T=$TEND
EMI_SURF=1
EMI_VOL=5
ENV
cat "$WORK/env.txt"
cp "$DOOR/14dpi_WT7_S5_2.CNG_post_processed.stl" "$WORK/results/neuron/"

module load apptainer/1.5.0
# No squashfuse on the nodes: the image is unpacked to a sandbox per exec,
# kept on /work. A node-local home; a persistent writable first depot
# ($DOOR/depot) in front of the image's read-only /opt/julia-depot: the
# image's package caches were compiled for the workstation's CPU, so the
# first job on eX3 recompiles them (~11 min) and later jobs reuse that.
# (Julia 1.9 then reports FilePathsBaseMmapExt failing to load; the
# simulation does not use that extension.)
export APPTAINER_TMPDIR=$WORK/tmp
mkdir -p "$APPTAINER_TMPDIR"
APP=(apptainer exec --cleanenv --home "$WORK/home"
    -B "$WORK/results:/work/results"
    -B "$DOOR/configs:/configs:ro"
    -B "$DOOR/depot:$DOOR/depot"
    --env-file "$WORK/env.txt"
    --pwd /work "$SIF")

echo "[$(date)] launch check"
timeout 900 "${APP[@]}" julia -e 'using Gridap, GridapEmbedded, STLCutters, CSV, DataFrames; println("julia ", VERSION, ", depots ", DEPOT_PATH, ", HOME writable ", isdir(ENV["HOME"]) && (try; touch(joinpath(ENV["HOME"], ".w")); true; catch; false; end), ", STL ", isfile("/work/results/neuron/14dpi_WT7_S5_2.CNG_post_processed.stl"), ", grid ", ENV["EMI_RES"], ", T ", ENV["EMI_T"])'

(while sleep 600; do sync_back; done) &
SYNC_PID=$!

echo "[$(date)] starting the run"
/usr/bin/time -v "${APP[@]}" julia -e 'using LinearAlgebra; include("/configs/EMI_hh_simulate.jl")' &
APP_PID=$!
wait "$APP_PID"
echo "[$(date)] run finished"
ls "$WORK/results/neuron/run" | wc -l
du -sh "$WORK/results/neuron/run"

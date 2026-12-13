#!/bin/bash -l
#SBATCH --job-name=xmas-50
#SBATCH --partition=defq,milanq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Vinje et al. (Fluids Barriers CNS 2023), synthetic twin on the paper's public
# example mesh with DTI (Zenodo 8036492; no personal data). twin.py makes the
# data with the paper's first explanation (diffusion enhanced 3.5x in grey
# matter, clearance 0.186/h everywhere, as optimal_ra.py with --dti): one run
# from no tracer, the tracer at the brain's surface rising over ~3 h and
# falling over ~36 h, snapshots at 6, 24 and 48 h after injection. Serial, one
# core; mm and hours in twin.py. I/O on node-local /work; results copied to
# $DOOR/results/$RUN/ every 10 minutes, on TERM and at the end.
#
# CASE (submit from the door's folder on eX3, with -t to suit):
#   test    the data only, for comparison with the workstation (~15 min)
#   flow    the data, then the paper's flow identification (compute_ocd_reduced,
#           unchanged) from 6 to 24 h, run to convergence: MAXITER (default
#           2000) iterations; every accepted iterate logged in iterations.csv,
#           every evaluation's flow in opts/ (~75 MB each)
#   ra      the data, then the paper's own estimation of alpha and r
#           (optimal_ra.py, unchanged, via fit_ra.py) on the 6/24/48 h
#           snapshots: ITERS (default 100) L-BFGS-B iterations, ITER_K
#           (default 96, 30 min) time steps, from alpha 1 and r 1e-7/s (plain
#           diffusion, no clearance); every evaluation and iterate logged.
#           TRIM=1: fit_ra.py --trim-tape (the same objective and gradient,
#           without replaying the script's output projections and reference
#           run at each evaluation). DATA=<run>: reuse results/<run>/data
#           instead of making the data again
#   ra_fwd  the data, then forward runs of that model at the true alpha and r
#           and at the fit's start (alpha 1, r 1e-7/s): the objective should
#           be clearly lower at the truth
#   cut     as flow, stopped by a short time limit: checks that a stopped run
#           copies its results back and can be evaluated (--evaluate-only)
#   stats   speeds of every saved iterate of a flow run: SRC=flow_cal CASE=stats
#           (iterate_stats.py; reads the run in place, read-only)
#   evaluate  the last accepted iterate of results/$RUN (a stopped or finished
#           flow run), scored against the snapshots: RUN=cut CASE=evaluate
#
#   sbatch -t 00:30:00 --export=ALL,CASE=test ex3/run.sbatch
#   (TWIN_ARGS: extra twin.py arguments, e.g. RUN=cal TWIN_ARGS="--rise 6 --fall 36")
#   sbatch -t 00:40:00 --export=ALL,CASE=cut ex3/run.sbatch
#   sbatch -t 72:00:00 --export=ALL,CASE=flow ex3/run.sbatch
#   sbatch -t 72:00:00 --export=ALL,CASE=ra ex3/run.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
DOOR=$HOME/xmas/50
CASE=${CASE:-flow}
RUN=${RUN:-$CASE}
WORK=/work/$USER/$SLURM_JOB_ID
SYNC_PID=""
APP_PID=""
sync_back() {
    mkdir -p "$DOOR/results/$RUN"
    rsync -a "$WORK/out/" "$DOOR/results/$RUN/"
}
finish() {
    local rc=$?
    echo "[$(date)] job script exiting (code $rc); copying results back"
    [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null || true
    [ -d "$WORK/out" ] && sync_back && du -sh "$DOOR/results/$RUN"
    rm -rf "$WORK"
}
trap finish EXIT
on_term() {
    echo "[$(date)] TERM received"
    [ -n "$APP_PID" ] && pkill -TERM -P "$APP_PID" 2>/dev/null || true
    [ -n "$APP_PID" ] && kill -TERM "$APP_PID" 2>/dev/null && wait "$APP_PID" || true
    exit 143
}
trap on_term TERM

echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, case $CASE, results $DOOR/results/$RUN"
mkdir -p "$WORK/out" "$WORK/home" "$WORK/tmp"
df -h "$WORK" "$DOOR" | sed 's/^/  /'
module load apptainer/1.5.0
export APPTAINER_TMPDIR=$WORK/tmp  # the SIF is unpacked to a sandbox here (no squashfuse)
BINDS=$DOOR/code:/code:ro,$DOOR/meshes:/meshes:ro,$WORK/out:/out
for f in twin.py fit_ra.py snap_stats.py iterate_stats.py fields.py; do BINDS=$BINDS,$DOOR/$f:/twin/$f:ro; done
DATA=${DATA:-}  # ra: reuse results/$DATA/data (read-only) instead of making it
if [ -n "$DATA" ]; then BINDS=$BINDS,$DOOR/results/$DATA/data:/data:ro; fi
SRC=${SRC:-}  # stats: the flow run to summarise (results/$SRC)
if [ -n "$SRC" ]; then BINDS=$BINDS,$DOOR/results/$SRC:/run:ro; fi
APP="apptainer exec --cleanenv --home $WORK/home --bind $BINDS \
  --env PYTHONPATH=/code/optimal_velocity,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MPLBACKEND=Agg \
  $DOOR/50-ocd.sif"
echo "[$(date)] launch check"
timeout 300 $APP python3 -c "import dolfin, dolfin_adjoint, pandas; print('dolfin', dolfin.__version__, 'pandas', pandas.__version__)"

TA=${TWIN_ARGS:-}  # extra twin.py arguments, e.g. "--rise 6 --fall 36"
case $CASE in
    test)   STEPS=("/twin/twin.py --out /out --data-only $TA"
                   "/twin/snap_stats.py --out /out") ;;
    flow)   STEPS=("/twin/twin.py --out /out --maxiter ${MAXITER:-2000} $TA") ;;
    cut)    STEPS=("/twin/twin.py --out /out --maxiter ${MAXITER:-2000} $TA") ;;
    ra)     FIT="--iters ${ITERS:-100} --iter-k ${ITER_K:-96}${TRIM:+ --trim-tape}"
            if [ -n "$DATA" ]; then
                STEPS=("/twin/fit_ra.py --data /data --out /out/ra $FIT")
            else
                STEPS=("/twin/twin.py --out /out/data --data-only $TA"
                       "/twin/fit_ra.py --data /out/data --out /out/ra $FIT")
            fi ;;
    ra_fwd) STEPS=("/twin/twin.py --out /out/data --data-only $TA"
                   "/twin/fit_ra.py --data /out/data --out /out/true --iter-k ${ITER_K:-96} --forward 3.5 5.1667e-5"
                   "/twin/fit_ra.py --data /out/data --out /out/start --iter-k ${ITER_K:-96} --forward 1.0 1e-7") ;;
    stats)  STEPS=("/twin/iterate_stats.py --run /run --mesh /meshes/4/parenchyma32_with_DTI.h5 --out /out") ;;
    evaluate) rsync -a "$DOOR/results/$RUN/" "$WORK/out/"
            STEPS=("/twin/twin.py --out /out --evaluate-only") ;;
    *)      echo "unknown CASE $CASE"; exit 2 ;;
esac

(while sleep 600; do sync_back; done) &
SYNC_PID=$!
for step in "${STEPS[@]}"; do
    echo "[$(date)] starting: $step"
    ( cd "$WORK/out" && /usr/bin/time -v $APP python3 -u $step >> "$WORK/out/run.log" 2>&1 ) &
    APP_PID=$!
    wait "$APP_PID" || { echo "[$(date)] step ended with code $?"; break; }
    APP_PID=""
done
echo "[$(date)] run finished"
tail -30 "$WORK/out/run.log"

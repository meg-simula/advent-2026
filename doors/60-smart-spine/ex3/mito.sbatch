#!/bin/bash -l
#SBATCH --job-name=xmas-60-mito
#SBATCH --partition=defq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=10:00:00
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Francis et al., Nat Comput Sci 2024: the paper's mitochondrion (smart-comp-sci v1.0.0 mito-example, Fig. 5)
# for one arrangement of ATP synthase and ANTs, as run_mito.sh but on eX3:
#   CASE=uniform  over the whole inner membrane (--single-compartment-im)
#   CASE=cristae  in the cristae only (the script's default; Fig. 5d,e)
# Same totals of both proteins (the script scales the densities), D = 15
# um^2/s, curvature dependence off, dt from 2e-5 s adapted by SMART. The only
# change: the script's final_t (1 s) is set to FINAL_T (default 0.1 s, the
# range of Fig. 5c-e) in the job's copy. Serial (SMART's mixed-dimensional
# assembly), ~2-3 min per step. Outputs copied to $DOOR/results/mito_$CASE
# (DOOR: the door's folder on eX3) every 10 minutes and at the end. A private /tmp per job, so the Xvfb
# display the script needs doesn't clash with another job's on the node.
# Submit from the door's folder on eX3: sbatch -J xmas-60-cristae --export=ALL,CASE=cristae ex3/mito.sbatch
set -eo pipefail
DOOR=$HOME/xmas/60
SIF=$DOOR/smart_v2.2.1.sif
CASE=${CASE:?set CASE}
FINAL_T=${FINAL_T:-0.1}
WORK=/work/$USER/$SLURM_JOB_ID
OUT=$DOOR/results/mito_$CASE
SYNC_PID=""; APP_PID=""
sync_back() { mkdir -p "$OUT"; rsync -a "$WORK/out/" "$OUT/"; }
finish() {
    local rc=$?
    echo "[$(date)] exiting (code $rc)"
    [ -n "$SYNC_PID" ] && kill "$SYNC_PID" 2>/dev/null || true
    [ -d "$WORK/out" ] && sync_back && du -sh "$OUT"
    rm -rf "$WORK"
}
trap finish EXIT
on_term() {
    echo "[$(date)] TERM"; [ -n "$APP_PID" ] && { kill -TERM "$APP_PID" 2>/dev/null || true; wait "$APP_PID" || true; }
    exit 143
}
trap on_term TERM

echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, CASE $CASE, FINAL_T $FINAL_T"
mkdir -p "$WORK/out" "$WORK/home" "$WORK/tmp" "$WORK/xtmp"
rsync -a --exclude .git "$DOOR/smart-comp-sci/" "$WORK/code/"
F=$WORK/code/mito-example/mito_atp_dynamics.py
n=$(grep -c '"final_t": 1.0,' "$F")
[ "$n" = 1 ] || { echo "final_t line not found exactly once ($n)"; exit 1; }
sed -i "s/\"final_t\": 1.0,/\"final_t\": $FINAL_T,/" "$F"
FLAG=""; [ "$CASE" = uniform ] && FLAG=--single-compartment-im

module load apptainer/1.5.0
export APPTAINER_TMPDIR=$WORK/tmp
SMART=/usr/lib/python3/dist-packages/smart/model_assembly.py
APP=(apptainer exec --cleanenv --home "$WORK/home" -B "$DOOR/fix/model_assembly.py:$SMART:ro"
    -B "$WORK/code:/work" -B "$DOOR/mesh:/mesh:ro" -B "$WORK/out:/out" -B "$WORK/xtmp:/tmp"
    --env OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MPLBACKEND=Agg --pwd /work/scripts "$SIF")
timeout 300 "${APP[@]}" python3 -c "import smart; print('launch check ok')"

(while sleep 600; do sync_back; done) &
SYNC_PID=$!
echo "[$(date)] starting"
/usr/bin/time -v "${APP[@]}" bash -c "Xvfb :99 -screen 0 1024x768x24 </dev/null >/dev/null 2>&1 &
    export DISPLAY=:99
    python3 main.py mito --mesh-file /mesh/mito_mesh_$CASE.h5 --curv-file /mesh/mito_curv_$CASE.xdmf \
        --outdir /out $FLAG" &
APP_PID=$!
wait "$APP_PID"
echo "[$(date)] finished"

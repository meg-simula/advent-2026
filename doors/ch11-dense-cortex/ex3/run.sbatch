#!/bin/bash -l
#SBATCH --job-name=xmas-ch11
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=10
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Ch.11: the door's run (run_knpemi.sh: knpemi_5m_100c_1AP.template.yaml,
# 10 ranks) on eX3, one case per job:
#   CASE=control    the same with the stimulus off (g_syn_bar: 0), 5 ms:
#                   the glia's drift without any spike, to subtract
#   CASE=stimcheck  the door's config unchanged but 0.5 ms (20 steps), to
#                   compare with the workstation's checkpoints
# Output on node-local /work, copied to $D/results/$CASE at the end.
set -eo pipefail
D=$HOME/xmas/ch11
CASE=${CASE:?set CASE}
WORK=/work/$USER/$SLURM_JOB_ID
OUT=$WORK/out
MPI_PID=""
finish() {
    local rc=$?
    echo "[$(date)] exiting (code $rc)"
    if [ -d "$OUT" ]; then
        mkdir -p "$D/results/$CASE"
        rsync -a "$OUT/" "$D/results/$CASE/"
        du -sh "$D/results/$CASE"
    fi
    rm -rf "$WORK"
}
trap finish EXIT
on_term() {
    [ -n "$MPI_PID" ] && kill -TERM "$MPI_PID" 2>/dev/null && wait "$MPI_PID" || true
    exit 143
}
trap on_term TERM

mkdir -p "$OUT"
MESHDIR=$D/mesh
sed -e "s|@MESHDIR@|$MESHDIR|" -e "s|@OUTDIR@|$OUT|" \
    "$D/proj/doors/ch11-dense-cortex/knpemi_5m_100c_1AP.template.yaml" > "$OUT/config.yaml"
case $CASE in
    control) sed -i -E 's/^(\s*g_syn_bar\s*:\s*)500\b/\10/' "$OUT/config.yaml" ;;
    stimcheck) sed -i -E 's/^(T\s*:\s*)5e-3\b/\15e-4/' "$OUT/config.yaml" ;;
    *) echo "unknown CASE $CASE"; exit 1 ;;
esac
diff "$D/proj/doors/ch11-dense-cortex/knpemi_5m_100c_1AP.template.yaml" "$OUT/config.yaml" || true

module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/conda-envs/xmas-ch11"
export PYTHONPATH=$D/pyuser/site HYDRA_LAUNCHER=fork OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg TMPDIR=$WORK
echo "[$(date)] host $(hostname), CASE $CASE, $SLURM_NTASKS ranks; launch check"
timeout 120 mpirun -np 2 python -c "import dolfinx; from mpi4py import MPI; print(MPI.COMM_WORLD.rank, dolfinx.__version__)"
# The code JIT-compiles into .cache/<config name>/ under the working
# directory: each job runs from its own node-local folder, so no two runs
# ever compile into one cache.
mkdir -p "$WORK/run" && cd "$WORK/run"
/usr/bin/time -v mpirun -np "$SLURM_NTASKS" python3 "$D/knp-emi-cgx/src/CGx/KNPEMI/main.py" --config "$OUT/config.yaml" &
MPI_PID=$!
wait "$MPI_PID"
echo "[$(date)] run finished"

#!/bin/bash -l
#SBATCH --job-name=xmas-57-run
#SBATCH --partition=milanq
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/xmas/57/logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Benedusi et al., SIAM J Sci Comput 2024: a model as published with field
# output for the video (CFG=model_D_video, the default: Model D, 100 steps,
# 5 ms; CFG=model_C_video: Model C, dendrite and astrocytes, 100 steps, 5 ms,
# 1.96 M tets, smaller than D; CFG=model_B_video: Model B does not run as
# published, see README.md); Model D sized from
# the 10-step run (~17 s per step on 32 ranks, 61 GB). Below, the
# sizing notes:
# Model D as published, 10 time
# steps (configs/model_D_10steps.py: time_steps only), to measure memory and
# time per step before the full run. The paper's Table 4: N = 6.7 M, 10 steps
# on 128 cores ≈ 20 s initialisation + 83 s assembly + 21 s AMG solve,
# 4.0 iterations per step. Here 32 ranks (a ~250 GB core share of a 2 TB /
# 256-thread milanq node; the workstation ran out of 12 GB on 8 ranks at
# setup), MPI inside the image on one node. Peak memory: the sum of the
# ranks' RSS, sampled every 5 s.
#
# Copied to $D on eX3; submit after setup.sbatch:
#   /cm/shared/apps/slurm/current/bin/sbatch [--dependency=afterok:<setup job>] sizing.sbatch
set -eo pipefail
D=$HOME/xmas/57
CFG=${CFG:-model_D_video}
OUT=$D/runs/$CFG
mkdir -p "$OUT"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, $SLURM_NTASKS ranks"
module load apptainer
mkdir -p "$D/home"  # the container's home: its own JIT cache (dijitso)
# No squashfuse on the nodes: apptainer would unpack the image for every
# exec. Unpack it once, to node-local /work, and remove it afterwards.
W=/work/$USER/$SLURM_JOB_ID
mkdir -p "$W"
export APPTAINER_TMPDIR=$W
apptainer build --sandbox "$W/image" "$D/fenics.sif" > /dev/null

( peak=0; while sleep 5; do
    kb=$(ps -u "$USER" -o rss=,args= | awk -v c="$CFG" '$0 ~ c && $0 ~ /python3/ {s += $1} END {print s + 0}')
    [ "$kb" -gt "$peak" ] && peak=$kb && echo "$peak" > "$OUT/peak_rss_kb"
  done ) &
MON=$!
trap 'kill $MON 2>/dev/null || true; rm -rf "$W"' EXIT

# MPI inside the image is MPICH (Hydra). Under Slurm it tries to start the
# ranks with srun, which the image lacks, and then hangs instead of failing
# (holding its cores idle until the time limit). Launch the ranks
# directly on this node (-launcher fork), and check that first, briefly.
RUN=(apptainer exec --home "$D/home"
    -B "$D/pietrobe-EMIx-8a77492:/work"
    -B "$D/geometries/neurons:/work/data/cali:ro"
    -B "$D/geometries/astro_in_ECS:/work/data/astro_in_ECS:ro"
    -B "$D/geometries/dendrite:/work/data/dendrite:ro"
    -B "$D/configs/$CFG.py:/work/benchmarks/$CFG.py:ro"
    -B "$OUT:/work/benchmarks/output"
    --pwd /work/benchmarks
    --env PYTHONPATH=/work/src:$D/pylib,OMP_NUM_THREADS=1,MPLBACKEND=Agg,HYDRA_LAUNCHER=fork
    "$W/image")
timeout 120 "${RUN[@]}" mpirun -launcher fork -n 2 python3 -c \
    "from mpi4py import MPI; print('rank', MPI.COMM_WORLD.rank, 'of', MPI.COMM_WORLD.size)" || {
    echo "ERROR: MPI launch check failed or hung; stopping before the run"
    exit 1
}

T0=$(date +%s)
"${RUN[@]}" mpirun -launcher fork -n "$SLURM_NTASKS" python3 -u "$CFG.py"
echo "[$(date)] done in $(( $(date +%s) - T0 )) s; peak RSS (sum over ranks) $(( $(cat "$OUT/peak_rss_kb") / 1024 / 1024 )) GB"

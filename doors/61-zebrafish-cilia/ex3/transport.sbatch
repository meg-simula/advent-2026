#!/bin/bash -l
#SBATCH --job-name=xmas-61-transport
#SBATCH --partition=milanq
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --array=0,2%2
#SBATCH --time=24:00:00
#SBATCH --output=ex3/logs/%x-%A_%a.out
# Login-node ulimits must not follow the job to the compute node:
#SBATCH --propagate=NONE
#
# Herlyng et al., Fluids Barriers CNS 2025: the published transport
# solver (Dendra2, molecule 3; model C; original mesh; 1900 cardiac cycles,
# 20 steps each), unchanged except for output enabled
# (patches/zebrafish-f408e72-transport-output.patch: the mean concentration
# per ROI, and the concentration field at the end of every 10th cycle), on the
# flow checkpoints of the door's flow runs (results/output/flow/checkpoints,
# from ex3/flow.sbatch). Array task = cilia scenario: 0 (all), 2 (no dorsal).
# 32 tasks each: on milanq (CR_CORE, ~7.8 GB per thread) a ~250 GB share for
# the initial diffusion solve on 1.4 M DG2 dofs; the rest of the node stays
# free for other users.
# Submit from the door folder:  sbatch ex3/transport.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
ENV=${ZFISH_ENV:-$HOME/conda-envs/xmas-zebrafish}
DOOR=$SLURM_SUBMIT_DIR
S=$SLURM_ARRAY_TASK_ID
WORK=/work/$USER/${SLURM_ARRAY_JOB_ID}_$S
trap 'mkdir -p "$DOOR/results/output"; cp -r "$WORK"/repo/output/transport "$DOOR/results/output/" 2>/dev/null || true; rm -rf "$WORK"' EXIT

module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"
export OMP_NUM_THREADS=1

mkdir -p "$WORK" && cd "$WORK"
git clone -q https://github.com/hherlyng/zebrafish-cilia-csf.git repo
git -C repo checkout -q f408e72
git -C repo apply "$DOOR/patches/zebrafish-f408e72-transport-output.patch"
mkdir -p repo/output/flow
cp -r "$DOOR/results/output/flow/checkpoints" repo/output/flow/
cd repo/src
echo "[$(date +%T)] host $(hostname); transport, Dendra2, cilia scenario $S, $SLURM_NTASKS ranks"
# per-step max/min lines dropped from the log (kept: time, total concentration)
/usr/bin/time -v mpirun -np "$SLURM_NTASKS" python3 simulate_transport.py 3 0 "$S" 2>&1 \
  | grep -v -e "^\s*$" -e "^Maximum concentration" -e "^Minimum concentration"
du -sh ../output/transport/*
echo "[$(date +%T)] done"

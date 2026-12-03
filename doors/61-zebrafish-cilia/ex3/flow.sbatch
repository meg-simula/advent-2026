#!/bin/bash -l
#SBATCH --job-name=xmas-61-flow
#SBATCH --partition=milanq
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --time=00:45:00
#SBATCH --output=ex3/logs/%x-%j.out
# Login-node ulimits must not follow the job to the compute node:
#SBATCH --propagate=NONE
#
# Herlyng et al., Fluids Barriers CNS 2025: the published flow solver
# (direct MUMPS, one cardiac cycle, model C, original mesh), unchanged except
# for output enabled (patches/), for cilia scenarios 0 (all) and 2 (no dorsal).
# Slurm on eX3 schedules cores only (SelectTypeParameters=CR_CORE), so memory is
# protected by the core count instead of --exclusive: a milanq node has 2 TB over
# 256 threads (~7.8 GB each), so 8 tasks hold a ~62 GB share, above the
# ~25-40 GB MUMPS peak, and leave the other 248 threads to other users.
# Submit from the door folder, after the env job:
#   sbatch --dependency=afterok:<env job id> ex3/flow.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
ENV=${ZFISH_ENV:-$HOME/conda-envs/xmas-zebrafish}
DOOR=$SLURM_SUBMIT_DIR
WORK=/work/$USER/$SLURM_JOB_ID
trap 'mkdir -p "$DOOR/results"; cp -r "$WORK"/repo/output "$DOOR/results/" 2>/dev/null || true; rm -rf "$WORK"' EXIT

module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"
export OMP_NUM_THREADS=1

mkdir -p "$WORK" && cd "$WORK"
git clone -q https://github.com/hherlyng/zebrafish-cilia-csf.git repo
git -C repo checkout -q f408e72
git -C repo apply "$DOOR/patches/zebrafish-f408e72-enable-output.patch"
cd repo/src
for s in 0 2; do
  echo "[$(date +%T)] scenario $s"
  /usr/bin/time -v mpirun -np "$SLURM_NTASKS" python3 simulate_flow.py 0 "$s" 2>&1 | grep -v "^\s*$"
done
cat ../output/flow/*max_and_mean.txt

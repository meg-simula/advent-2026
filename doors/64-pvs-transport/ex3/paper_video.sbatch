#!/bin/bash -l
#SBATCH --job-name=xmas-64-pvideo
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/xmas/64/logs/%x-%j.out
#SBATCH --propagate=NONE
# The paper's own movie of the baseline model, as published
# (scripts/make_video.py unchanged, the Snakefile rule makeVideo's command
# run directly in the rule's conda env, so it can run while Snakemake is busy
# in the repo with other jobs) -> plots/modelA/modelA.mp4, copied to
# $D/paper_video/ (common.sh), the reference for the video's look.
# Sized from paper_video_test.sbatch (5 outputs at 100^3 in 73 s,
# 3.7 s per output read): ~580 outputs read, a 300^3 resample of each
# (~150-200 GB), 529 frames at 1200 px; about 1.5-2 h.
set -eo pipefail
source $HOME/xmas/64/ex3/common.sh
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
cd "$R"
ENV=$(for d in "$R"/.snakemake/conda/*/; do ls -d "$d"lib/python3*/site-packages/k3d >/dev/null 2>&1 && echo "$d"; done | head -1)
export PYTHONPATH="$R/scripts" MPLCONFIGDIR="/tmp/mpl-$SLURM_JOB_ID" LP_NUM_THREADS=16
mkdir -p plots/modelA "$D/paper_video"
( peak=0; while sleep 30; do
    kb=$(ps -u "$USER" -o rss=,args= | awk '/make_video/ && !/awk/ {s += $1} END {print s + 0}')
    [ "$kb" -gt "$peak" ] && peak=$kb && echo "$peak" > "$D/logs/pvideo-peak-rss-kb-$SLURM_JOB_ID"
  done ) &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$D/logs/time-pvideo-$SLURM_JOB_ID.txt" \
  conda run -p "$ENV" --no-capture-output python scripts/make_video.py modelA 2>&1 \
  | grep -v -E "it/s\]$|pkg_resources|UCX"
echo "[$(date)] movie finished; peak RSS (kB): $(cat "$D/logs/pvideo-peak-rss-kb-$SLURM_JOB_ID" 2>/dev/null)"
cp plots/modelA/modelA.mp4 "$D/paper_video/modelA.mp4"
ls -la "$D/paper_video/"

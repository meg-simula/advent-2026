#!/bin/bash -l
#SBATCH --job-name=xmas-58-render
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Gjerde et al., J Math Biol 2024: frames (tree_frames.py) and the video
# (render/compose_door.py) on eX3, in a conda render environment (PyVista on
# OSMesa, ffmpeg, poppler, TeX Live). The door's folder on eX3 (BASE below)
# holds the repository subset in repo/ (same layout as the repository); the
# work runs on node-local /work; only the outputs come back to out/ in BASE.
#   MODE=preview  one still per phase (tree_frames.py preview), ~2 min
#   MODE=full     make_video.sh: all frames and the 4:5 video
# Submit from BASE:  sbatch --export=ALL,MODE=preview repo/doors/58-graph-pvs-flow/ex3/render.sbatch
set -eo pipefail
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/conda-envs/xmas-render"  # also puts TeX Live and poppler on PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR=/work/$USER/$SLURM_JOB_ID/mpl
BASE=$HOME/xmas/58
WORK=/work/$USER/$SLURM_JOB_ID
MODE=${MODE:-preview}
trap 'rm -rf "$WORK"; echo "[$(date)] removed $WORK"' EXIT
mkdir -p "$WORK" "$MPLCONFIGDIR" "$BASE/out"
rsync -a "$BASE/repo/" "$WORK/repo/"
cd "$WORK/repo/doors/58-graph-pvs-flow"
echo "[$(date)] $MODE on $(hostname), $SLURM_CPUS_PER_TASK cores"
if [ "$MODE" = preview ]; then
    mkdir -p previews
    for spec in tree:0.3 graph:0.2 graph:1.0 flow:0.12 flow:0.4 net:1.0 map:1.0; do
        ph=${spec%%:*}; fr=${spec##*:}
        timeout 300 python tree_frames.py preview "$ph" "$fr" "previews/$ph-$fr.png" &
        while [ "$(jobs -rp | wc -l)" -ge "$SLURM_CPUS_PER_TASK" ]; do sleep 1; done
    done
    wait
    rsync -a previews/ "$BASE/out/previews/"
else
    PYTHON=python WORKERS=$SLURM_CPUS_PER_TASK /usr/bin/time -v ./make_video.sh
    mkdir -p "$BASE/out/video"
    rsync -a results/video/ "$BASE/out/video/"
fi
ls -la "$BASE/out"/*
echo "[$(date)] done"

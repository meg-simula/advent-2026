#!/bin/bash -l
#SBATCH --job-name=xmas-ch11-render
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
# Door 1 on eX3: make_video.sh's step 5 (clip_potassium_3d.py: the cube and
# the firing block) in the xmas-ch11 env (the workstation env's
# replica; OSMesa renders match the workstation's to 0.2/255 on average),
# then step 7 (compose_door.py: video, thumbnail, slides) in xmas-render.
# The astrocyte frames (step 6) come from the workstation.
set -eo pipefail
D=$HOME/xmas/ch11
DOOR=$D/proj/doors/ch11-dense-cortex
WORK=/work/$USER/$SLURM_JOB_ID
mkdir -p "$WORK/cache"; trap 'rm -rf "$WORK"' EXIT
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg XDG_CACHE_HOME=$WORK/cache
cd "$DOOR"
rm -rf results/clip3d results/video
conda activate "$HOME/conda-envs/xmas-ch11"
PYTHONPATH=$D/pyuser/site python clip_potassium_3d.py results/1AP results/clip3d
conda deactivate
conda activate "$HOME/conda-envs/xmas-render"
mkdir -p results/video
python "$D/proj/render/compose_door.py" video.yml results/video/ch11-4x5.mp4 4x5
ls -la results/video

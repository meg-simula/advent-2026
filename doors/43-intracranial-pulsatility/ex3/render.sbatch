#!/bin/bash -l
#SBATCH --job-name=xmas-43-render
#SBATCH --partition=defq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/xmas/43/logs/%x-%j.out
#SBATCH --propagate=NONE
# The door's frames and video on eX3 (the shared headless render env,
# render/ex3/README.md), in a copy of the repository on the cluster. Frames on
# node-local /work.
#   sbatch render.sbatch preview [peel|nopeel]   stills -> results/preview/
#   sbatch render.sbatch [4x5]                   frames + traces + video
set -eo pipefail
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $HOME/conda-envs/xmas-render
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-$SLURM_JOB_ID
export RUN=results/fineBrainMesh_standardNt240
DOOR=$HOME/xmas/proj/doors/43-intracranial-pulsatility
cd "$DOOR"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, NO_DEPTH_PEELING=${NO_DEPTH_PEELING:-}"
timeout 120 python -c "import cranial_frames; print('launch check ok')"
if [ "${1:-}" = "preview" ]; then
  [ "${2:-peel}" = nopeel ] && export NO_DEPTH_PEELING=1
  mkdir -p results/preview
  for pf in "head 0.3" "brain 0.247" "brain 0" "press 0.098" "press 0.474"; do
    set -- $pf
    python cranial_frames.py preview "$1" "$2" "results/preview/$1-$2-${NO_DEPTH_PEELING:+nopeel}.png"
  done
  ls results/preview
  exit 0
fi
FMT=${1:-4x5}
W=/work/$USER/xmas43-$SLURM_JOB_ID
mkdir -p "$W/frames"
trap 'rm -rf "$W"' EXIT
python cranial_frames.py frames "$W/frames" 8
rm -rf results/frames && cp -r "$W/frames" results/frames
mkdir -p results/video
python ../../render/compose_door.py video.yml "results/video/43-$FMT.mp4" "$FMT"
echo "[$(date)] render finished"

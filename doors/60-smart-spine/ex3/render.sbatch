#!/bin/bash -l
#SBATCH --job-name=xmas-60-render
#SBATCH --partition=defq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/xmas/60/logs/%x-%j.out
#SBATCH --propagate=NONE
# Francis et al., Nat Comput Sci 2024: the door's video on eX3 (the shared
# headless render env, render/ex3/README.md), in a copy of the project tree on
# eX3 (DOOR below): the atp phase re-rendered (uniform vs
# cristae, compare_frame; NO_DEPTH_PEELING for OSMesa), the other phases' frames
# kept from the workstation build, then the compose.
#   sbatch render.sbatch preview   a few atp stills -> results/preview/
#   sbatch render.sbatch [4x5]     frames (atp) + video
set -eo pipefail
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $HOME/conda-envs/xmas-render
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-$SLURM_JOB_ID NO_DEPTH_PEELING=1
DOOR=$HOME/xmas/proj/doors/60-smart-spine
cd "$DOOR"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
timeout 120 python -c "import pyvista as pv; p=pv.Plotter(off_screen=True); p.add_mesh(pv.Sphere()); p.screenshot(return_img=True); print('launch check ok')"
if [ "${1:-}" = "preview" ]; then
  mkdir -p results/preview
  for f in 0.03 0.2 0.5 1.0; do
    python smart_frames.py preview atp "$f" "results/preview/atp-$f.png"
    echo "[$(date +%T)] preview atp $f"
  done
  exit 0
fi
FMT=${1:-4x5}
python smart_frames.py frames results/frames 6 atp
mkdir -p results/video
python ../../render/compose_door.py video.yml "results/video/60-$FMT.mp4" "$FMT"
echo "[$(date)] render finished"

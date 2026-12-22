#!/bin/bash -l
#SBATCH --job-name=xmas-64-render
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/xmas/64/logs/%x-%j.out
#SBATCH --propagate=NONE
# Frames and video on eX3 (the shared headless render env), in a mirrored
# copy of the project tree on the cluster ($DOOR below). Frames on node-local /work.
#   sbatch render.sbatch preview   a few stills per phase -> results/preview/
#   sbatch render.sbatch            make_video.sh frames all, then final
set -eo pipefail
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $HOME/conda-envs/xmas-render
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-$SLURM_JOB_ID
DOOR=$HOME/xmas/proj/doors/64-pvs-transport
cd "$DOOR"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
timeout 120 python -c "import pyvista as pv; pv.OFF_SCREEN=True; p=pv.Plotter(off_screen=True); p.add_mesh(pv.Sphere()); p.screenshot(return_img=True); print('launch check ok', pv.__version__)"
if [ "${1:-}" = "preview" ]; then
  mkdir -p results/preview
  for pf in "brain 0" "brain 1" "spread 0.2" "spread 0.45" "spread 0.9" "arrival 0" "arrival 0.5"; do
    set -- $pf
    python transport_frames.py preview "$1" "$2" "results/preview/$1-$2.png"
    echo "[$(date +%T)] preview $1 $2"
  done
  exit 0
fi
W=/work/$USER/xmas64-$SLURM_JOB_ID
mkdir -p "$W/frames"
trap 'rm -rf "$W"; rm -f "$DOOR/results/frames"' EXIT
rm -rf results/frames && ln -s "$W/frames" results/frames
PY=python WORKERS=8 ./make_video.sh frames all
PY=python ./make_video.sh final
echo "[$(date)] render finished"

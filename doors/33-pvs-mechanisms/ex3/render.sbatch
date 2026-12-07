#!/bin/bash -l
#SBATCH --job-name=xmas-33-render
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=/home/%u/xmas/33/logs/%x-%j.out
#SBATCH --propagate=NONE
# The door's frames and video on eX3 (the shared headless render env), in a
# copy of the repository on the cluster; frames on node-local /work.
#   sbatch render.sbatch preview        stills of each phase -> results/preview/
#   sbatch render.sbatch [--from N] [4x5|16x9]   make_video.sh
set -eo pipefail
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $HOME/conda-envs/xmas-render
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl-$SLURM_JOB_ID
DOOR=$HOME/xmas/proj/doors/33-pvs-mechanisms
cd "$DOOR"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
timeout 120 python -c "import pyvista as pv; pv.OFF_SCREEN=True; p=pv.Plotter(off_screen=True); p.add_mesh(pv.Sphere()); p.screenshot(return_img=True); print('launch check ok', pv.__version__)"
if [ "${1:-}" = "preview" ]; then
  mkdir -p results/preview
  for pf in "flow3d 0.239" "flow3d 0.741" "sections 0.48" "sections 0.27" "artery 0.5" "net 1.0"; do
    set -- $pf
    python pvs_frames.py preview "$1" "$2" "results/preview/$1-$2.png" || echo "rc $? for $pf"
  done
  echo "[$(date)] preview finished"
  exit 0
fi
W=/work/$USER/xmas33-$SLURM_JOB_ID
mkdir -p "$W/frames"
trap 'rm -rf "$W"; rm -f "$DOOR/results/frames"' EXIT
rm -rf results/frames && ln -s "$W/frames" results/frames
WORKERS=8 ./make_video.sh --from 1 "$@"
echo "[$(date)] render finished"

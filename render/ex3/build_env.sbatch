#!/bin/bash -l
#SBATCH --job-name=xmas-render-env
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Render env for the door template on eX3 (xmas-render): the
# workstation's render versions (pyvista 0.43.4, VTK 9.3.0, matplotlib 3.10,
# numpy 1.26.4, ...) with VTK's OSMesa build for headless nodes, and ffmpeg.
# Then render_check.py (a headless render, the fonts, libx264).
# Submit from the folder on the cluster that holds render_check.py.
set -eo pipefail
ENV=$HOME/conda-envs/xmas-render
WORK=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/pkgs"
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$WORK/pkgs
if [ ! -d "$ENV" ]; then
    conda create -y -q -p "$ENV" -c conda-forge --override-channels \
        python=3.10 "vtk=9.3.0=*osmesa*" pyvista=0.43.4 matplotlib-base=3.10 \
        seaborn-base=0.13.2 pillow numpy=1.26.4 scipy=1.15.2 meshio=5.3.5 \
        h5py pyyaml ffmpeg
fi
conda activate "$ENV"
conda list | grep -E "^(vtk|vtk-base|pyvista|mesalib|osmesa|ffmpeg|pillow) " || true
cd "$HOME/xmas/render"
PYTHONPATH=$HOME/xmas/render python render_check.py

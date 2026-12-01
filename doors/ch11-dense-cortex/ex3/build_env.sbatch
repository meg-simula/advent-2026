#!/bin/bash -l
#SBATCH --job-name=xmas-ch11-env
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Ch.11 on eX3: the workstation's envs/knp-emi-cgx, replicated exactly
# (env-explicit.txt = `conda list --explicit --md5`: dolfinx 0.9.0, mpich,
# PETSc 3.23.5, adios4dolfinx, scifem, ...), plus its pip packages
# (env-pip.txt: gmsh, multiphenicsx v0.3.9 built against this dolfinx, and
# the code knp-emi-cgx @ f77619d). On the workstation pyvista 0.43.4 and
# VTK 9.3.0 come from the user site-packages and shadow the env's own; here
# the same versions go into $PYU/site, put first on PYTHONPATH
# (user site-packages are disabled on eX3), with VTK's OSMesa wheel of 9.3.0
# so the nodes render without a display (the only difference). Then a launch
# check.
# Submit from the working folder on the cluster.
set -eo pipefail
ENV=$HOME/conda-envs/xmas-ch11
PYU=$HOME/xmas/ch11/pyuser
WORK=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/pkgs" "$WORK/pip"
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$WORK/pkgs PIP_CACHE_DIR=$WORK/pip OPENBLAS_NUM_THREADS=1
[ -d "$ENV" ] || conda create -y -q -p "$ENV" --file "$HOME/xmas/ch11/ex3/env-explicit.txt"
conda activate "$ENV"
python -m pip install -q gmsh==4.15.2
python -m pip install -q --no-build-isolation \
    "multiphenicsx@git+https://github.com/multiphenics/multiphenicsx.git@v0.3.9"
python -m pip install -q --no-deps --no-build-isolation "$HOME/xmas/ch11/knp-emi-cgx"
python -m pip install -q --no-deps --target "$PYU/site" \
    --extra-index-url https://wheels.vtk.org vtk-osmesa==9.3.0 pyvista==0.43.4

export PYTHONPATH=$PYU/site HYDRA_LAUNCHER=fork
python - <<'EOF'
import adios4dolfinx, dolfinx, multiphenicsx, pyvista as pv, vtk
import CGx
print("dolfinx", dolfinx.__version__, "adios4dolfinx", adios4dolfinx.__version__,
      "pyvista", pv.__version__, pv.__file__, "vtk", vtk.vtkVersion.GetVTKVersion())
p = pv.Plotter(off_screen=True, window_size=(64, 64))
p.add_mesh(pv.Sphere())
print("render mean", p.screenshot(return_img=True).mean())
EOF
timeout 120 mpirun -np 2 python -c "from mpi4py import MPI; print('rank', MPI.COMM_WORLD.rank, 'of', MPI.COMM_WORLD.size)"
echo "[$(date)] env ok"

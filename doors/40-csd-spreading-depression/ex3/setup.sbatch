#!/bin/bash -l
#SBATCH --job-name=xmas-40-setup
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Ellingsrud et al. (eNeuro 2022): the environment, then a launch check.
# The code README's image (quay.io/fenicsproject/stable) is stored in the
# Docker v1 manifest format, which neither current Docker nor Apptainer 1.5
# pulls ("unsupported MediaType ... manifest.v1+prettyjws"). So
# the run uses the workstation's FEniCS 2019.1.0 conda environment, rebuilt
# here package by package from its explicit list (env-explicit.txt:
# `conda list --explicit`, 409 conda-forge package URLs), into $DOOR/env
# (DOOR: the door's folder on eX3).
# Launch check: imports and versions, writable home / work / cache
# directories, the input files present, the authors' modules import.
#
# Submit from the door's folder on eX3:  sbatch ex3/setup.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
DOOR=$HOME/xmas/40
ENV=$DOOR/env
WORK=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/pkgs" "$WORK/home" "$WORK/cache" "$WORK/run"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$WORK/pkgs
if [ ! -d "$ENV" ]; then
    conda create -y -q -p "$ENV" --file "$DOOR/env-explicit.txt"
fi
conda activate "$ENV"
conda list | grep -E "^(fenics-dolfin|python|numpy|petsc|matplotlib|h5py|hdf5) " || true
echo "[$(date)] launch check"
cd "$WORK/run"
HOME=$WORK/home DIJITSO_CACHE_DIR=$WORK/cache/dijitso INSTANT_CACHE_DIR=$WORK/cache/instant \
MPLBACKEND=Agg PYTHONPATH=$DOOR/code timeout 900 python3 -c '
import os, sys
import dolfin, numpy, matplotlib
print("python", sys.version.split()[0], "| dolfin", dolfin.__version__,
      "| numpy", numpy.__version__, "| matplotlib", matplotlib.__version__)
print("petsc", dolfin.has_petsc(), "| hdf5", dolfin.has_hdf5())
for d in (os.environ["HOME"], os.getcwd(), os.environ["DIJITSO_CACHE_DIR"].rsplit("/", 1)[0]):
    p = os.path.join(d, ".w")
    open(p, "w").write("ok"); os.remove(p)
    print("writable", d)
for f in ("solver_BDF2.py", "problems.py", "problem_base.py", "plotter.py"):
    print("present", f, os.path.isfile(os.path.join(os.environ["PYTHONPATH"], f)))
print("present door_run.py", os.path.isfile(os.path.expanduser("~/xmas/40/door_run.py")))
import problems, solver_BDF2, plotter  # noqa: F401
from dolfin import IntervalMesh, Constant
m = IntervalMesh(80, 0, 0.01)
problems.Problem(m, "near(x[0], 0.01)", Constant(0.0), Constant(0.0))
print("authors modules import and a Problem builds: OK")
'
echo "[$(date)] done"

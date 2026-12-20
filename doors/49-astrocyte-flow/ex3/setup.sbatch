#!/bin/bash -l
#SBATCH --job-name=xmas-49-setup
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Sætra et al. (PLoS Comput Biol 2023): the environment on eX3, the
# same packages as the workstation's environment, from its explicit conda spec
# (env-explicit.txt: exact URLs and md5s; built from the code's
# environment.yml, conda-forge python 3.10 + fenics-dolfin + numpy, plus
# matplotlib), then ffian @ 99bfe16 (pip, no deps). Then a launch check under
# a timeout: imports and versions, writable home/work/cache (DOLFIN's JIT
# cache), the inputs present, and one JIT compile of the model's forms.
# Submit from $DOOR, the door's directory on the cluster:  sbatch ex3/setup.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
DOOR=$HOME/xmas/49
ENV=$DOOR/env
WORK=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/pkgs" "$WORK/home" "$WORK/cache"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
export CONDA_PKGS_DIRS=$WORK/pkgs
if [ ! -d "$ENV" ]; then
    conda create -y -q -p "$ENV" --file "$DOOR/env-explicit.txt"
fi
conda activate "$ENV"
python -m pip install -q --no-deps "$DOOR/ffian"
conda list | grep -E "^(fenics-dolfin|python|numpy|petsc|matplotlib) " || true

echo "[$(date)] launch check"
export DOOR ANALYSIS_SRC=$DOOR/analysis/src
export HOME=$WORK/home DIJITSO_CACHE_DIR=$WORK/cache XDG_CACHE_HOME=$WORK/cache
cd "$WORK"
timeout 600 python - <<'PY'
import os, sys, tempfile
import dolfin, numpy, matplotlib, ffian
print("python", sys.version.split()[0], "dolfin", dolfin.__version__,
      "numpy", numpy.__version__, "matplotlib", matplotlib.__version__)
print("numpy from", numpy.__file__)
for d in (os.environ["HOME"], os.environ["DIJITSO_CACHE_DIR"], os.getcwd()):
    with tempfile.NamedTemporaryFile(dir=d) as f:
        f.write(b"x")
    print("writable", d)
analysis = os.environ.get("ANALYSIS_SRC")
for p in (analysis + "/reproduce_main_results.py", analysis + "/plotter.py",
          os.environ["DOOR"] + "/door_run.py"):
    print("input", p, os.path.isfile(p))
    assert os.path.isfile(p), p
from ffian import flow_model
mesh = dolfin.IntervalMesh(20, 0, 3.0e-4)
m = flow_model.Model("M2", mesh, 3.0e-4, dolfin.Constant(0.0), 9.15e-7, 10, 210)
S = flow_model.Solver(m, 1e-3, 0.002)
S.solve_system(path_results=False)
print("JIT compile and 2 steps on a small mesh: ok")
PY
echo "[$(date)] done"

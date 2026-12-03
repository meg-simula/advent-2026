#!/bin/bash -l
#SBATCH --job-name=xmas-61-env
#SBATCH --partition=milanq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:40:00
#SBATCH --output=ex3/logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Build the door's conda env in a
# small batch job on a compute node rather than on the shared login node
# (eX3 compute nodes reach conda-forge). The env is created from an explicit
# package list exported from the workstation env (ex3/zebrafish-explicit.txt:
# the same DOLFINx 0.9.0 stack, no solve). Package cache cleaned afterwards.
# Submit from the door folder:  sbatch ex3/build_env.sbatch
set -euo pipefail
PREFIX=${ZFISH_ENV:-$HOME/conda-envs/xmas-zebrafish}
module load miniforge3/x86_64/24.9.2-0
export CONDA_FETCH_THREADS=2 CONDA_EXTRACT_THREADS=2
echo "[$(date +%T)] host $(hostname); prefix $PREFIX"
if [ ! -d "$PREFIX" ]; then
  mamba create -y -p "$PREFIX" --file ex3/zebrafish-explicit.txt
  conda clean -p -t -y
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u  # conda-forge activation scripts read unset variables
conda activate "$PREFIX"
set -u
python -c "import dolfinx, adios4dolfinx; print('dolfinx', dolfinx.__version__)"
echo "[$(date +%T)] done"

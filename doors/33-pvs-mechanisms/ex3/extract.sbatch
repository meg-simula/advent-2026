#!/bin/bash -l
#SBATCH --job-name=xmas-33-extract
#SBATCH --partition=defq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
#SBATCH --output=/home/%u/xmas/33/logs/%x-%j.out
#SBATCH --propagate=NONE
# The door's compact extracts (ex3/extract.py) -> extract/ in the door's
# folder on the cluster
set -eo pipefail
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $HOME/conda-envs/xmas-render
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd $HOME/xmas/33
timeout 60 python -c "import h5py, scipy; print('launch check ok')"
python ex3/extract.py results mechanisms-behind-pvs-flow/3D extract
du -sh extract

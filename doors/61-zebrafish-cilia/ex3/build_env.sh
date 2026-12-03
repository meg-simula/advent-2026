#!/bin/bash -l
# Build the door's conda env on the eX3 login node, politely (lowest CPU/IO
# priority, few conda threads, package cache cleaned afterwards).
# Run from the door folder:  nohup ex3/build_env.sh > ex3/build_env.log 2>&1 < /dev/null &
set -euo pipefail
PREFIX=${ZFISH_ENV:-$HOME/conda-envs/xmas-zebrafish}
cd "$(dirname "$0")/.."
module load miniforge3/x86_64/24.9.2-0
export CONDA_FETCH_THREADS=4 CONDA_EXTRACT_THREADS=2
echo "[$(date)] host $(hostname); prefix $PREFIX"
nice -n 19 ionice -c3 conda env create -y -p "$PREFIX" -f envspec/zebrafish.yml
conda clean -p -t -y
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$PREFIX"
python -c "import dolfinx, adios4dolfinx; print('dolfinx', dolfinx.__version__)"
echo "[$(date)] done"

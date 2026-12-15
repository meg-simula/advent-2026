#!/bin/bash
# Run extract.py in the FEniCS 2019.1.0 environment. Usage: extract.sh <run dir> <seconds> <out.npz>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
# shellcheck disable=SC1091
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate endfoot-fenics
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg
export DIJITSO_CACHE_DIR="$HERE/.cache/dijitso" INSTANT_CACHE_DIR="$HERE/.cache/instant"
OUT="$(realpath -m "$3")"
cd "$1"
PYTHONPATH="$ROOT/external/csd-eneuro2022/code" python3 -u "$HERE/extract.py" "$2" "$OUT"

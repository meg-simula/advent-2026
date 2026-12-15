#!/bin/bash
# Ellingsrud et al., eNeuro 2022: run door_run.py (the paper's Model A
# with the published code) in the conda environment with FEniCS 2019.1.0, the
# version the paper used. The README's image, quay.io/fenicsproject/stable,
# is stored in the Docker v1 manifest format, which current Docker refuses to
# pull; the environment's packages are listed in env-explicit.txt.
# Usage: run.sh <run dir> [Tstop s]   (call it through render/with_lock.sh)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CODE="$ROOT/external/csd-eneuro2022/code"
RUN=$1
TSTOP=${2:-201}
mkdir -p "$RUN"
# shellcheck disable=SC1091
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate endfoot-fenics
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export DIJITSO_CACHE_DIR="$HERE/.cache/dijitso" INSTANT_CACHE_DIR="$HERE/.cache/instant"
cd "$RUN"
PYTHONPATH="$CODE" /usr/bin/time -v python3 -u "$HERE/door_run.py" "$TSTOP"

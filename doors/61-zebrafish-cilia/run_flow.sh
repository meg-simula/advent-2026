#!/bin/bash
# Herlyng et al., Fluids Barriers CNS 2025: cilia-driven flow in the
# zebrafish brain ventricles. Runs the published flow solver (one cardiac
# cycle, model C, original mesh) for a cilia scenario:
#   0 = all cilia, 1 = no anterior, 2 = no dorsal, 3 = no ventral cilia.
# Usage: run_flow.sh <scenario> [mpi ranks]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
REPO="$ROOT/external/zebrafish-cilia-csf"
[ -d "$REPO/.git" ] || git clone https://github.com/hherlyng/zebrafish-cilia-csf.git "$REPO"
git -C "$REPO" checkout -q f408e72
git -C "$REPO" diff --quiet && git -C "$REPO" apply "$HERE/patches/zebrafish-f408e72-enable-output.patch"
cd "$REPO/src"
conda run -p "$ROOT/envs/zebrafish" --no-capture-output mpirun -np "${2:-4}" python3 simulate_flow.py 0 "$1"

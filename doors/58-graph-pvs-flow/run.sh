#!/bin/bash
# Gjerde et al., J Math Biol 2024: run the paper's perivascular network
# simulation (github.com/IngeborgGjerde/mixed-fem-on-graphs, commit 21c09ac,
# section_4_perivascular_simulations/simulation.py) in the graphnics image
# ghcr.io/ingeborggjerde/graphnics:v1.0.0 with graphnics at c8ec30e (2023-08-09),
# the graphnics revision current at the code's commit (2023-12-22); graphnics'
# own Dockerfile at c8ec30e builds exactly this (v1.0.0 image + pip install .).
# Usage: run.sh <run name> [simulation.py args...]
#   e.g. run.sh fig3 --Ns 5 --gamma 1.0
# Results: ./results/<run name>/ (data/flow_*.txt, sim.png); time limit: SIM_LIMIT.
# Patches in ./patches/ are applied to a fresh copy of the script folder (./.src/).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CODE="$ROOT/external/mixed-fem-on-graphs"
GN="$ROOT/external/graphnics-c8ec30e"
[ -d "$CODE/.git" ] || git clone https://github.com/IngeborgGjerde/mixed-fem-on-graphs.git "$CODE"
git -C "$CODE" checkout -q 21c09ac
if [ ! -d "$GN" ]; then
  [ -d "$ROOT/external/graphnics/.git" ] || git clone https://github.com/IngeborgGjerde/graphnics.git "$ROOT/external/graphnics"
  git -C "$ROOT/external/graphnics" worktree add "$GN" c8ec30e
fi
# Fresh copy of the script folder with the minimal patches applied (patches/).
SRC="$HERE/.src"
rm -rf "$SRC" && mkdir -p "$SRC"
cp -r "$CODE/section_4_perivascular_simulations" "$SRC/"
for P in "$HERE"/patches/*.patch; do patch -s -d "$SRC/section_4_perivascular_simulations" -p1 < "$P"; done
NAME=$1; shift
IMG=ghcr.io/ingeborggjerde/graphnics:v1.0.0@sha256:f931668fbda29db76b906146516584fa942430345ba8314abeb27d2be7d1e0a2
OUT="$HERE/results/$NAME"
mkdir -p "$OUT/data" "$HERE/.cache"
TO=""; [ -n "${SIM_LIMIT:-}" ] && TO="timeout $SIM_LIMIT"
MEM="${SIM_MEM:-12g}"
# Layout: the script appends ../graphnics/data (relative to the working directory)
# to sys.path for generate_arterial_tree; it writes data/ and sim.png to the cwd.
"$HERE/docker_peak.sh" --network none --memory "$MEM" --memory-swap "$MEM" \
  --user "$(id -u):$(id -g)" -e HOME=/cache -e OMP_NUM_THREADS=1 -e MPLBACKEND=Agg \
  -e PYTHONPATH=/work/graphnics \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$SRC:/code:ro" -v "$GN:/work/graphnics:ro" \
  -v "$OUT:/work/run" -w /work/run "$IMG" \
  bash -c "$TO python3 -u /code/section_4_perivascular_simulations/simulation.py $*"

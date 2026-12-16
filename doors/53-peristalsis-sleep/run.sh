#!/bin/bash
# Gjerde et al., J Appl Phys 2023: run one of the paper's simulation scripts
# (github.com/scientificcomputing/perivascular-peristalsis, commit 6b2741e,
# simulation/) in the environment its Dockerfile builds: the graphnics image
# ghcr.io/ingeborggjerde/graphnics:v1.0.0 (same recipe: fenics_mixed_dimensional
# 21-06-22 + fenics_ii + cbc.block) with graphnics at c8ec30e (graphnics head at the
# code's commit date, 2023-08-25; the Dockerfile clones the head) and fenics_ii at
# 58c41f0 (pinned in the Dockerfile) on PYTHONPATH. Network disabled.
# graphnics is copied to ./.graphnics and patched (patches/graphnics-*.patch);
# the code's simulation/ to ./.simulation (patches/perivascular-peristalsis-*.patch).
# Usage: run.sh <run name> <script.py> [script args...]
#   e.g. run.sh single run_comparison.py --betas 2 --Ls 1 --ts_per_cycle 25 --lambdas 0.1 1 2 10
# Results: ./results/<run name>/results/... (the scripts write to results/ in the cwd)
# Time limit: SIM_LIMIT (e.g. 15m); memory cap SIM_MEM (default 12g).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CODE="$ROOT/external/perivascular-peristalsis"
GN="$ROOT/external/graphnics-c8ec30e"
FII="$ROOT/external/fenics_ii-58c41f0"
[ -d "$CODE/.git" ] || git clone https://github.com/scientificcomputing/perivascular-peristalsis.git "$CODE"
git -C "$CODE" checkout -q 6b2741e
if [ ! -d "$GN" ]; then
  [ -d "$ROOT/external/graphnics/.git" ] || git clone https://github.com/IngeborgGjerde/graphnics.git "$ROOT/external/graphnics"
  git -C "$ROOT/external/graphnics" worktree add "$GN" c8ec30e
fi
if [ ! -d "$FII" ]; then
  [ -d "$ROOT/external/fenics_ii/.git" ] || git clone https://github.com/MiroK/fenics_ii.git "$ROOT/external/fenics_ii"
  git -C "$ROOT/external/fenics_ii" worktree add "$FII" 58c41f0
fi
# graphnics copy with the minimal patch(es) in patches/graphnics-*.patch applied.
GNP="$HERE/.graphnics"
rm -rf "$GNP" && cp -r "$GN" "$GNP" && rm -f "$GNP/.git"
for P in "$HERE"/patches/graphnics-*.patch; do [ -f "$P" ] && patch -s -d "$GNP" -p1 < "$P"; done
# The code's simulation/ copied with patches/perivascular-peristalsis-*.patch
# applied (the tree script's artery radius fixed); mounted over
# /code/simulation. run_comparison.py (Table I) is untouched by it.
SIMP="$HERE/.simulation"
rm -rf "$SIMP" && cp -r "$CODE/simulation" "$SIMP"
for P in "$HERE"/patches/perivascular-peristalsis-*.patch; do [ -f "$P" ] && patch -s -d "$SIMP" -p1 < "$P"; done
# Diagnostics only: extra patches named in SIM_DIAG_PATCHES.
for P in ${SIM_DIAG_PATCHES:-}; do patch -s -d "$SIMP" -p1 < "$P"; done
NAME=$1; SCRIPT=$2; shift 2
IMG=ghcr.io/ingeborggjerde/graphnics:v1.0.0@sha256:f931668fbda29db76b906146516584fa942430345ba8314abeb27d2be7d1e0a2
OUT="$HERE/results/$NAME"
mkdir -p "$OUT/results/interacting/sols" "$OUT/results/comparison" "$HERE/.cache"
TO=""; [ -n "${SIM_LIMIT:-}" ] && TO="timeout $SIM_LIMIT"
MEM="${SIM_MEM:-12g}"
# Layout: the scripts append ../analytics and ../graphnics/data (relative to the
# working directory) to sys.path and write results/ to the working directory.
"$HERE/docker_peak.sh" --network none --memory "$MEM" --memory-swap "$MEM" \
  --user "$(id -u):$(id -g)" -e HOME=/cache -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MPLBACKEND=Agg \
  -e PYTHONPATH=/work/graphnics:/work/fenics_ii \
  --entrypoint "" -v "$HERE/.cache:/cache" -v "$CODE:/code:ro" -v "$SIMP:/code/simulation:ro" -v "$CODE/analytics:/work/analytics:ro" \
  -v "$GNP:/work/graphnics:ro" -v "$FII:/work/fenics_ii:ro" -v "$OUT:/work/run" -w /work/run "$IMG" \
  bash -c "$TO python3 -u /code/simulation/$SCRIPT $*"

#!/bin/bash
# Build the simulation environments for the smoke tests, equivalent to
# each repo's CI where it has one, with one solver run per environment
# (CI's "create python=X, then env update" is folded into a single env create:
# a two-step update can stall for an hour in conda's solver).
# Environments go to envs/<name> (git-ignored). Logs: smoke/logs/<name>.log.
# Steps run sequentially to keep memory use low. Commands that build or JIT-compile
# run inside the activated environment (conda run), as CI does.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
X="$ROOT/external"
LOG="$ROOT/smoke/logs"
mkdir -p "$LOG"
step() { local name=$1; shift; local t0=$(date +%s); echo "[$(date +%T)] start $name"; ( "$@" ) > "$LOG/$name.log" 2>&1; local rc=$?; echo "[$(date +%T)] $name rc=$rc ($(( $(date +%s)-t0 ))s)"; }

# --- Herlyng et al., Fluids Barriers CNS 2025: zebrafish-cilia-csf @ f408e72: CI = python 3.13 + environment.yml (unpinned)
step env-61 bash -c "
  mamba env create -y -p '$ROOT/envs/zebrafish' -f '$ROOT/smoke/envspecs/zebrafish.yml' &&
  conda run -p '$ROOT/envs/zebrafish' python -c 'import dolfinx, adios4dolfinx; print(\"dolfinx\", dolfinx.__version__)'"

# --- Ch.11 knp-emi-cgx @ f77619d: CI = environment.yml (pins python 3.10, dolfinx 0.9.0), pip install ., tests
step env-ch11 bash -c "
  mamba env create -y -p '$ROOT/envs/knp-emi-cgx' -f '$X/knp-emi-cgx/environment.yml' &&
  cd '$X/knp-emi-cgx' && conda run -p '$ROOT/envs/knp-emi-cgx' --no-capture-output python -m pip install . --no-build-isolation &&
  conda run -p '$ROOT/envs/knp-emi-cgx' python -c 'import dolfinx; print(\"dolfinx\", dolfinx.__version__)'"
step ci-ch11 bash -c "
  cd '$X/knp-emi-cgx' && P='conda run -p $ROOT/envs/knp-emi-cgx --no-capture-output python3' &&
  \$P ./src/CGx/utils/generate_square_mesh.py -N 32 -o './input/geometries/' &&
  \$P ./tests/KNPEMI/electric_potential_norms_direct_solver.py &&
  \$P ./tests/KNPEMI/electric_potential_norms_iterative_solver.py &&
  \$P ./tests/KNPEMI/ion_conservation.py"

# --- Causemann et al., Nat Commun 2026: brain-PVS-SAS-transport @ c216a95: CI = snakemake 8.14.0, dry run, create envs
step env-64-snakemake mamba create -y -p "$ROOT/envs/snakemake-8.14" -c conda-forge -c bioconda \
  git snakemake==8.14.0 snakemake-storage-plugin-http snakemake-executor-plugin-cluster-generic
step ci-64-dryrun bash -c "cd '$X/brain-PVS-SAS-transport' && '$ROOT/envs/snakemake-8.14/bin/snakemake' -c1 -n -p plots/test/test_total_conc.svg"
step ci-64-envs bash -c "cd '$X/brain-PVS-SAS-transport' && '$ROOT/envs/snakemake-8.14/bin/snakemake' -c1 -p --conda-frontend conda --conda-create-envs-only plots/test/test_total_conc.svg --config meshing=False"

# --- Causemann et al., PNAS 2026: endfoot-mechanics @ d7a8864: no CI; env from envs/fenics_env.yml
step env-63 bash -c "
  mamba env create -y -p '$ROOT/envs/endfoot' -f '$X/endfoot-mechanics/envs/fenics_env.yml' &&
  conda run -p '$ROOT/envs/endfoot' python -c 'import dolfin; print(\"dolfin\", dolfin.__version__)'"

echo "[$(date +%T)] ALL DONE"

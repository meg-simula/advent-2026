#!/bin/bash -l
#SBATCH --job-name=xmas-64-setup
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/xmas/64/logs/%x-%j.out
#SBATCH --propagate=NONE
# Setup: the Snakemake env and the repo's conda env, a dry run of the
# whole plan, then the cheap steps (mesh refine, the 1D peristaltic PVS
# flows) and the MPI launch check.
set -eo pipefail
source $HOME/xmas/64/ex3/common.sh
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
[ -x "$SMK/bin/snakemake" ] || conda create -y -q -p "$SMK" -c conda-forge -c bioconda \
  python=3.12 git snakemake==8.14.0 snakemake-storage-plugin-http snakemake-executor-plugin-cluster-generic
cd "$R"
ALL=($(for m in "${MODELS[@]}"; do echo "results/$m/${m}_sas.xdmf results/$m/mean_concentrations.yml"; done))
"${SNAKE[@]}" -c 8 --conda-create-envs-only "${ALL[@]}"
"${SNAKE[@]}" -n "${ALL[@]}" > "$D/logs/dryrun-$SLURM_JOB_ID.txt" 2>&1 || true
tail -40 "$D/logs/dryrun-$SLURM_JOB_ID.txt"
mpi_check
"${SNAKE[@]}" -c 8 mesh/standard/standard.xdmf mesh/standard/standard_outer.xdmf \
  results/pvs_flow_peristaltic/vasomotion-strong/pvs_flow.hdf \
  results/pvs_flow_peristaltic/cardiac_pvs_oscillation/pvs_flow.hdf
echo "[$(date)] setup finished"

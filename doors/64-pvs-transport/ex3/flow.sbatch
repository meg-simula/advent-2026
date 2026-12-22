#!/bin/bash -l
#SBATCH --job-name=xmas-64-flow
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=12:00:00
#SBATCH --output=/home/%u/xmas/64/logs/%x-%j.out
#SBATCH --propagate=NONE
# CSF flow: the three steady Stokes solves of the SAS flow (the repo's
# computeSASFlow: mpiexec -n 16, 4 OpenMP threads each = 64 CPUs, ~300 GB per
# the repo's readme), one after another so only one ~300 GB solve is in
# memory at a time; then the two dispersion fields. Half a defq node (64 of
# 128 CPUs); the authors' own eX3 profile gives each rule 4 h.
set -eo pipefail
source $HOME/xmas/64/ex3/common.sh
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
cd "$R"
mpi_check
( peak=0; while sleep 20; do
    kb=$(ps -u "$USER" -o rss=,args= | awk '/sas_flow_Hdiv|compute_dispersion/ && !/awk/ {s += $1} END {print s + 0}')
    [ "$kb" -gt "$peak" ] && peak=$kb && echo "$peak" > "$D/logs/flow-peak-rss-kb-$SLURM_JOB_ID"
  done ) &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT
for f in "${FLOWS[@]}"; do
  echo "[$(date)] $f"
  /usr/bin/time -v -o "$D/logs/time-$f-$SLURM_JOB_ID.txt" "${SNAKE[@]}" -c 64 "results/csf_flow/$f/flow.hdf"
done
"${SNAKE[@]}" -c 8 results/csf_flow/cardiac_sas_flow/R.xdmf results/csf_flow/respiratory_sas_flow/R.xdmf
echo "[$(date)] flow finished; peak RSS (kB): $(cat "$D/logs/flow-peak-rss-kb-$SLURM_JOB_ID" 2>/dev/null)"

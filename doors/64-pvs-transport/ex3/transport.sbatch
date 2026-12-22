#!/bin/bash -l
#SBATCH --job-name=xmas-64-transport
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --output=/home/%u/xmas/64/logs/%x-%j.out
#SBATCH --propagate=NONE
# Transport: the two mixed-dimensional transport runs side by side (the
# repo's runSimuation: 16 OpenMP threads, ~50 GB each per its readme; 24 h of
# tracer, dt = 120 s), then each model's mean concentrations (totalTracer).
set -eo pipefail
source $HOME/xmas/64/ex3/common.sh
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
cd "$R"
T=($(for m in "${MODELS[@]}"; do echo "results/$m/${m}_sas.xdmf results/$m/mean_concentrations.yml"; done))
/usr/bin/time -v -o "$D/logs/time-transport-$SLURM_JOB_ID.txt" "${SNAKE[@]}" -c 32 "${T[@]}"
echo "[$(date)] transport finished"

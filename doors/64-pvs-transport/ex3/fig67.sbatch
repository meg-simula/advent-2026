#!/bin/bash -l
#SBATCH --job-name=xmas-64-fig67
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=04:30:00
#SBATCH --output=/home/%u/xmas/64/logs/%x-%j.out
#SBATCH --propagate=NONE
# Figs. 6-7: the paper's three remaining transport runs, as published
# (configfiles unchanged), side by side (16 OpenMP threads each, ~50 GB each
# per the repo's readme; modelA and modelA-strongVM took 2 h 56 min on 32 CPUs):
#   LargePVS   dilated PVS, high PVS flow   (Fig. 7; vs modelA-strongVM)
#   LargePVSA  dilated PVS, baseline flow   (Fig. 7; vs modelA)
#   modelB2-100 PVS-CSF permeability x100, high PVS flow (Fig. 6; vs modelA-strongVM)
# then each model's mean concentrations, and compact extracts (extract.py)
# into $D/extract_fig67/ (common.sh).
set -eo pipefail
source $HOME/xmas/64/ex3/common.sh
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
cd "$R"
NEW=(LargePVS LargePVSA modelB2-100)
T=($(for m in "${NEW[@]}"; do echo "results/$m/${m}_sas.xdmf results/$m/mean_concentrations.yml"; done))
( peak=0; while sleep 30; do
    kb=$(ps -u "$USER" -o rss=,args= | awk '/python/ && !/awk/ {s += $1} END {print s + 0}')
    [ "$kb" -gt "$peak" ] && peak=$kb && echo "$peak" > "$D/logs/fig67-peak-rss-kb-$SLURM_JOB_ID"
  done ) &
MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$D/logs/time-fig67-$SLURM_JOB_ID.txt" "${SNAKE[@]}" -c 48 "${T[@]}"
echo "[$(date)] transport finished; peak RSS (kB): $(cat "$D/logs/fig67-peak-rss-kb-$SLURM_JOB_ID" 2>/dev/null)"
ENV=$(ls -d "$R"/.snakemake/conda/*/ | head -1)
OMP_NUM_THREADS=8 conda run -p "$ENV" --no-capture-output python -u "$D/ex3/extract.py" "$D/extract_fig67" "${NEW[@]}"
echo "[$(date)] extracts finished"

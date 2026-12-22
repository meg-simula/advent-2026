#!/bin/bash -l
#SBATCH --job-name=xmas-64-extract
#SBATCH --partition=milanq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/xmas/64/logs/%x-%j.out
#SBATCH --propagate=NONE
# Compact extracts of the two finished transport runs for the video
# (extract.py: artery concentrations every step, three slices and the pial
# surface every 10 min to 12 h then hourly, the repo's own metrics) instead of
# copying the 2 x 79 GB home. Reads only; writes $D/extract/ (common.sh).
set -eo pipefail
source $HOME/xmas/64/ex3/common.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
ENV=$(ls -d "$R"/.snakemake/conda/*/ | head -1)
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, env $ENV"
cd "$R"
PY=(conda run -p "$ENV" --no-capture-output python)
timeout 300 "${PY[@]}" -c "import h5py, pyvista, yaml, fenics; print('launch check ok')"
/usr/bin/time -v -o "$D/logs/time-extract-$SLURM_JOB_ID.txt" \
  "${PY[@]}" -u "$D/ex3/extract.py" "$D/extract" "${MODELS[@]}"
echo "[$(date)] extract finished"

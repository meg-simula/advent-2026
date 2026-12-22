#!/bin/bash -l
#SBATCH --job-name=xmas-64-extract3d
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:15:00
#SBATCH --output=/home/%u/xmas/64/logs/%x-%j.out
#SBATCH --propagate=NONE
# Compact 3D extracts of the finished runs (extract3d.py: tracer at
# the mesh vertices in CSF and parenchyma every 10 min to 12 h then hourly,
# the compartment means and totals, the CSF production flow and dispersion
# factors, the net periarterial velocities). Reads only; writes
# $D/extract3/ (common.sh).
set -eo pipefail
source $HOME/xmas/64/ex3/common.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
ENV=$(ls -d "$R"/.snakemake/conda/*/ | head -1)
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID, env $ENV"
cd "$R"
timeout 300 "$ENV/bin/python" -c "import h5py, numpy, yaml; print('launch check ok')"
/usr/bin/time -v -o "$D/logs/time-extract3d-$SLURM_JOB_ID.txt" \
  "$ENV/bin/python" -u "$D/ex3/extract3d.py" "$D/extract3" "${MODELS[@]}"
echo "[$(date)] extract3d finished"

#!/bin/bash -l
#SBATCH --job-name=xmas-30-traces
#SBATCH --partition=defq
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
# Traces at x = 200 um from a run (RUN = axonbundle_stimuli_BC_emi, ...).
set -eo pipefail
module load miniforge3/x86_64/24.9.2-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/conda-envs/xmas-render"
export OPENBLAS_NUM_THREADS=1
cd "$HOME/xmas/30"
mkdir -p traces
python ex3/traces.py "results/data/$RUN/res_0" "traces/$RUN.npz"

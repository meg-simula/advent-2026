#!/bin/bash -l
#SBATCH --job-name=xmas-64-fig67-test
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:45:00
#SBATCH --output=/home/%u/xmas/64/logs/%x-%j.out
#SBATCH --propagate=NONE
# Figs. 6-7, test job: launch check; the two dilated-PVS peristaltic
# flows (the repo's configs cardiac_pvs_oscillation_enlarged and
# vasomotion-strong-enlarged, unchanged; small); an output test: modelA's own
# configuration run for 3 steps (xmastest-modelA, a copy with T = 360 s),
# compared with the earlier modelA run; then fig67_check.py.
set -eo pipefail
source $HOME/xmas/64/ex3/common.sh
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
cd "$R"
mpi_check
sed 's/^T : 86400.*/T : 360 # xmas output test: 3 steps/' configfiles/modelA.yml > configfiles/xmastest-modelA.yml
"${SNAKE[@]}" -c 16 \
  results/pvs_flow_peristaltic/cardiac_pvs_oscillation_enlarged/pvs_flow.hdf \
  results/pvs_flow_peristaltic/vasomotion-strong-enlarged/pvs_flow.hdf \
  results/xmastest-modelA/xmastest-modelA_sas.xdmf
ENV=$(ls -d "$R"/.snakemake/conda/*/ | head -1)
"$ENV/bin/python" "$D/ex3/fig67_check.py"
echo "[$(date)] test finished"

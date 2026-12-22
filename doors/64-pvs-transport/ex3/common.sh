# Shared settings for the eX3 job scripts (sourced)
D=$HOME/xmas/64
R=$D/brain-PVS-SAS-transport            # the authors' repo @ c216a95 (code, configs, T1 segmentation, volume mesh)
SMK=$HOME/conda-envs/xmas-snakemake # Snakemake 8.14.0 + plugins, as the repo's CI
export PATH=/cm/shared/apps/miniforge3/x86_64/24.9.2-0/bin:$SMK/bin:$PATH
export HYDRA_LAUNCHER=fork              # MPICH (conda) must not try srun under Slurm (it hangs)
SNAKE=(snakemake --use-conda --conda-frontend conda --config meshing=False -p --rerun-triggers mtime)
FLOWS=(sas_flow cardiac_sas_flow respiratory_sas_flow)
MODELS=(modelA modelA-strongVM)          # baseline and high PVS flow (the paper's Fig. 5 comparison)
mpi_check() {  # a short launch check in the repo's env before a main run
  local env
  env=$(for d in "$R"/.snakemake/conda/*/; do [ -x "$d/bin/mpiexec" ] && [ -x "$d/bin/python" ] && echo "$d"; done | head -1)
  [ -n "$env" ] || { echo "ERROR: no conda env with mpiexec"; return 1; }
  timeout 120 "$env/bin/mpiexec" -n 2 "$env/bin/python" -c \
    "from mpi4py import MPI; print('rank', MPI.COMM_WORLD.rank, 'of', MPI.COMM_WORLD.size)" \
    || { echo "ERROR: MPI launch check failed or hung"; return 1; }
}

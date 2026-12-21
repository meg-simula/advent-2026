#!/bin/bash -l
#SBATCH --job-name=xmas-55-setup
#SBATCH --partition=defq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --propagate=NONE
#
# Berre et al. (SIAM J Sci Comput 2024): build the Apptainer image from
# the workstation's Docker image xmas/55-cutfem:julia1.9.1-gridap0.17.17
# (../Dockerfile: julia:1.9.1 with the package versions of the code's README),
# copied here as `docker save | gzip` (55-cutfem.tar.gz, checksum alongside).
# The archive is unpacked on node-local /work, then built into
# $DOOR/55-cutfem.sif.
#
# Submit from $DOOR, the door's directory on the cluster:  sbatch ex3/setup.sbatch
set -eo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
DOOR=$HOME/xmas/55
WORK=/work/$USER/$SLURM_JOB_ID
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/tmp"
echo "[$(date)] host $(hostname), job $SLURM_JOB_ID"
free -g | head -2
cd "$DOOR"
sha256sum -c 55-cutfem.tar.gz.sha256
gunzip -c 55-cutfem.tar.gz > "$WORK/55-cutfem.tar"
module load apptainer/1.5.0
export APPTAINER_TMPDIR=$WORK/tmp
apptainer build --force "$DOOR/55-cutfem.sif" "docker-archive://$WORK/55-cutfem.tar"
ls -la "$DOOR/55-cutfem.sif"
echo "[$(date)] check"
timeout 600 apptainer exec --cleanenv --home "$WORK/home" "$DOOR/55-cutfem.sif" \
    bash -c 'mkdir -p $HOME; julia --version; echo JULIA_PROJECT=$JULIA_PROJECT; which file'
echo "[$(date)] done"

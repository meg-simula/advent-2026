#!/bin/bash
# Regenerate the Ch.11 mesh (5 µm cube, 100 cells) with emimesh at the chapter's commit.
# Run from anywhere; needs network for the first run (conda envs + MICrONS download).
# Usage: make_mesh.sh [config.yml] [meshing-case]
#   default:          config.yml           envelopsize+18
#   chapter-text edge: config_edge0125.yml  envelopsize+18_edgelengthr+0.0125
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EMIMESH="$ROOT/external/emimesh"
SNAKEMAKE="$ROOT/envs/snakemake/bin/snakemake"
CONFIG="$ROOT/doors/ch11-dense-cortex/${1:-config.yml}"
CASE="results/cortical_mm3/meshes/size+5000/dx+20_ncells+100/${2:-envelopsize+18}"

[ -d "$EMIMESH/.git" ] || git clone https://github.com/scientificcomputing/emimesh.git "$EMIMESH"
git -C "$EMIMESH" checkout -q b81c9155
git -C "$EMIMESH" diff --quiet && git -C "$EMIMESH" apply "$ROOT/doors/ch11-dense-cortex/patches/emimesh-b81c9155-cpu-and-pins.patch"

[ -x "$SNAKEMAKE" ] || mamba create -y -p "$ROOT/envs/snakemake" -c conda-forge -c bioconda "snakemake=8"

export EMIMESH_CL_DEVICE="${EMIMESH_CL_DEVICE:-cpu}"   # pocl CPU device; set to NVIDIA on a GPU machine
cd "$EMIMESH"
"$SNAKEMAKE" --configfile "$CONFIG" --use-conda --cores "${CORES:-12}" \
  "$CASE/mesh.xdmf" "$CASE/facets.xdmf" "$CASE/meshstatistic.yml"

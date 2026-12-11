#!/bin/bash
# MRI2FEM I door (Mardal et al., Mathematical Modeling of the Human Brain,
# 2022; chapter 3): frames and video from the chapter's pipeline re-run
# (run.sh -> work/: surfaces, meshes, 72 h diffusion) and the T1 image from
# the book's open data set. Each step is skipped when its output exists;
# `--from N` redoes steps N and later.
#
#   0  image    extract_image.py -> results/image.npz (the data set's T1 and
#               brain mask, cropped to the brain; nibabel env)
#   1  frames   mri2fem_frames.py sections-data -> results/sections.npz (the
#               tracer on three T1 sections at 3, 6, 24, 48 h), then
#               mri2fem_frames.py -> results/frames/ (image, surface, mesh,
#               diffusion, sections; the mesh and diffusion from work_fine/,
#               run_fine.sh first if needed)  ~25 min with 3 workers
#   2  compose  ../../render/compose_door.py video.yml -> results/video/
#
# The data set (Zenodo 4899120, mri2fem-dataset.tar.gz, 896 MB, CC BY 4.0) is
# downloaded to ../../external/mri2fem-dataset-zenodo/ and only the three
# files used here are unpacked.
#
# Usage: make_video.sh [--from N] [4x5|16x9]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FROM=99
[ "${1:-}" = "--from" ] && { FROM=$2; shift 2; }
FMT="${1:-4x5}"
CAP="$ROOT/smoke/memcap.sh"
ENV="$ROOT/envs/knp-emi-cgx"  # pyvista, meshio
ENV_NIB="$ROOT/envs/mri2fem-twocomp"  # nibabel, scipy
DATA="$ROOT/external/mri2fem-dataset-zenodo"
SUBJ="$DATA/mri2fem-dataset/freesurfer/ernie"
cd "$HERE"

run() {
  local step=$1 out=$2; shift 2
  if [ "$step" -lt "$FROM" ] && [ -e "$out" ]; then echo "step $step: have $out"; return; fi
  echo "step $step: $*"
  "$@"
}
py() { "$CAP" "${MEM:-6G}" conda run -p "${PYENV:-$ENV}" --no-capture-output python "$@"; }

if [ ! -f "$SUBJ/mri/orig.mgz" ]; then
  mkdir -p "$DATA"
  [ -f "$DATA/mri2fem-dataset.tar.gz" ] || curl -sL -o "$DATA/mri2fem-dataset.tar.gz" \
    "https://zenodo.org/api/records/4899120/files/mri2fem-dataset.tar.gz/content"
  tar -xzf "$DATA/mri2fem-dataset.tar.gz" -C "$DATA" \
    mri2fem-dataset/freesurfer/ernie/mri/orig.mgz \
    mri2fem-dataset/freesurfer/ernie/mri/brainmask.mgz \
    mri2fem-dataset/freesurfer/ernie/surf/lh.pial
fi
# the finer mesh and its diffusion run (run_fine.sh, ~30 min, < 1 GB)
[ -f "$HERE/work_fine/results/amounts.csv" ] || "$HERE/run_fine.sh"
mkdir -p "$HERE/results"
PYENV=$ENV_NIB MEM=4G run 0 "$HERE/results/image.npz" py extract_image.py "$SUBJ" results/image.npz
MEM=8G run 1 "$HERE/results/sections.npz" py mri2fem_frames.py sections-data results/sections.npz
MEM=8G run 1 "$HERE/results/frames/frames.json" py mri2fem_frames.py frames results/frames 3
mkdir -p "$HERE/results/video"
run 2 "$HERE/results/video/mri2fem1-$FMT.mp4" \
  py "$ROOT/render/compose_door.py" video.yml "$HERE/results/video/mri2fem1-$FMT.mp4" "$FMT"
echo "done: results/video/mri2fem1-$FMT.mp4, its thumbnail and results/video/mri2fem1-$FMT-slides/"

#!/bin/bash
# Bring what the video needs home from eX3 (run on the workstation).
#
#   results/extract/       ex3/extract.sbatch, plus from the authors' repo the
#                          volume mesh (mesh/standard/standard.{h5,xdmf}) and
#                          the artery network (mesh/networks/arteries_smooth.vtk)
#   results/extract3/      ex3/extract3d.sbatch
#   results/extract_flow/  three flow fields from the repo's workflow (setup and
#                          flow jobs), renamed:
#       pvs_u_cardiac.h5     results/pvs_flow_peristaltic/cardiac_pvs_oscillation/pvs_u.h5
#       pvs_u_vasomotion.h5  results/pvs_flow_peristaltic/vasomotion-strong/pvs_u.h5
#       csf_v_production.h5  results/csf_flow/sas_flow/csf_v.h5 (CSF flow card, off)
#   results/extract_fig67/ ex3/fig67.sbatch (wider-PVS card, off), with FIG67=1
#
# About 520 MB (800 MB with FIG67=1). HOST is eX3's ssh name (default ex3);
# extra arguments go to rsync, e.g. fetch.sh --dry-run --checksum -i to see
# what differs from the local copies without changing them.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST="${HOST:-ex3}"
D=xmas/64                        # the jobs' folder on eX3 (ex3/common.sh)
R=$D/brain-PVS-SAS-transport     # the authors' repo there
mkdir -p results/extract results/extract3 results/extract_flow
rsync -a "$@" "$HOST:$D/extract/" results/extract/
rsync -a "$@" "$HOST:$R/mesh/standard/standard.h5" "$HOST:$R/mesh/standard/standard.xdmf" \
  "$HOST:$R/mesh/networks/arteries_smooth.vtk" results/extract/
rsync -a "$@" "$HOST:$D/extract3/" results/extract3/
rsync -a "$@" "$HOST:$R/results/pvs_flow_peristaltic/cardiac_pvs_oscillation/pvs_u.h5" \
  results/extract_flow/pvs_u_cardiac.h5
rsync -a "$@" "$HOST:$R/results/pvs_flow_peristaltic/vasomotion-strong/pvs_u.h5" \
  results/extract_flow/pvs_u_vasomotion.h5
rsync -a "$@" "$HOST:$R/results/csf_flow/sas_flow/csf_v.h5" \
  results/extract_flow/csf_v_production.h5
if [ "${FIG67:-0}" = 1 ]; then
  mkdir -p results/extract_fig67
  rsync -a "$@" "$HOST:$D/extract_fig67/" results/extract_fig67/
fi

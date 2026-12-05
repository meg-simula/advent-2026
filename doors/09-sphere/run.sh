#!/bin/bash
# Run the ported Williamson 5 test (Rognes et al., Geosci Model Dev 2013)
# in a legacy FEniCS container (DOLFIN 2019.2.0.dev0), network disabled.
# Usage: [W5_SCRIPT=torus_lsw.py] run.sh [script options], e.g. run.sh --family BDM --order 1 --mesh 4 --days 15 --output-hours 1
# Memory: the container runs under Docker's cgroup, not the caller's, so
# smoke/memcap.sh cannot cap it; the cap is set here instead (W5_MEM, default 4g).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CACHE="$HERE/.cache"   # persistent FFC/dijitso JIT cache
mkdir -p "$CACHE" "$HERE/results"
MEM="${W5_MEM:-4g}"
docker run --rm --network none --memory "$MEM" --memory-swap "$MEM" --user "$(id -u):$(id -g)" -e HOME=/cache -e OMP_NUM_THREADS=1 \
  --entrypoint "" -v "$CACHE:/cache" -v "$HERE:/work" -w /work \
  quay.io/fenicsproject/dev:latest python3 -u "${W5_SCRIPT:-w5.py}" "$@"

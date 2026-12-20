#!/bin/bash
# Run the paper's model scenarios with the authors' own run_model()
# (door_run.py), each single-threaded at the lowest priority, in parallel,
# then extract the door's fields (extract.py). Each run prints its start and
# exit code, so a silent death is visible.
# Env: envs/ffian (conda-forge fenics-dolfin 2019.1.0, numpy, matplotlib, from
# the code's environment.yml; exact list in env-explicit.txt) + ffian @ 99bfe16.
# Usage: run.sh [scenarios, default "M1 M2 M3"] [Tstop, default 250]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SCEN=${1:-"M1 M2 M3"}
TSTOP=${2:-250}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
RUN=(nice -n 19 "$HOME/miniforge3/bin/conda" run --no-capture-output -p "$ROOT/envs/ffian")
mkdir -p "$HERE/work" "$HERE/results"
cd "$HERE/work"
for m in $SCEN; do
  (
    echo "[run $(date +%H:%M:%S)] $m: start"
    /usr/bin/time -v "${RUN[@]}" python "$HERE/door_run.py" "$m" "$TSTOP" 2>&1 \
      | grep -v "^Current time" > "$HERE/results/run_$m.log"
    rc=${PIPESTATUS[0]}
    echo "[run $(date +%H:%M:%S)] $m: exit $rc"
    if [ "$rc" = 0 ]; then
      "${RUN[@]}" python "$HERE/extract.py" "$HERE/results/data/$m/" "$m" \
        "$HERE/results/$m.npz" 2>&1 | grep -v -i "warn" | tee "$HERE/results/extract_$m.log"
    fi
  ) &
done
wait
echo "[run $(date +%H:%M:%S)] all done"

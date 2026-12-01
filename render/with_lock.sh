#!/bin/bash
# Run one heavy local step (frame render, compose, a model sweep) under a
# shared lock, so only one runs at a time on the workstation, at low priority
# and with single-threaded maths libraries. Waits for the lock; prints when it
# starts and ends, with the exit code, so a silent death is visible.
# Usage: render/with_lock.sh <label> <command> [args...]
set -uo pipefail
LABEL=$1
shift
LOCK=/tmp/xmas-render.lock
echo "[with_lock $(date +%H:%M:%S)] $LABEL: waiting for the lock"
flock "$LOCK" bash -c '
  echo "[with_lock $(date +%H:%M:%S)] '"$LABEL"': start (load $(cut -d" " -f1 /proc/loadavg))"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 "$@"
  rc=$?
  echo "[with_lock $(date +%H:%M:%S)] '"$LABEL"': exit $rc"
  exit $rc
' _ "$@"

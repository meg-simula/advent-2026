#!/bin/bash
# Run a command inside a memory-capped systemd user scope and report its peak
# memory. If the cap is hit, the kernel kills the run instead of squeezing the
# rest of the workstation.
# Usage: memcap.sh <max, e.g. 22G> <command> [args...]
set -uo pipefail
MAX=$1; shift
UNIT="xmas-$(date +%s)-$$"
systemd-run --user --scope --quiet --unit="$UNIT" -p MemoryMax="$MAX" -p MemorySwapMax=0 "$@" &
PID=$!
PEAK=0
while kill -0 "$PID" 2>/dev/null; do
  CUR=$(systemctl --user show "$UNIT.scope" -p MemoryCurrent --value 2>/dev/null)
  [[ "$CUR" =~ ^[0-9]+$ ]] && (( CUR > PEAK )) && PEAK=$CUR
  sleep 1
done
wait "$PID"; RC=$?
echo "memcap: rc=$RC peak=$(( PEAK / 1024 / 1024 )) MB (cap $MAX)"
exit $RC

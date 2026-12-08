#!/bin/bash
# Run a Docker container and report its peak memory (cgroup v2 memory.peak).
# Usage: docker_peak.sh <docker run args, without -d/--rm> ; logs stream to stdout.
# smoke/memcap.sh cannot cap containers (they run under Docker's cgroup), so the
# caller passes --memory/--memory-swap; this script only measures.
# "peak" is the cgroup high-water mark and includes page cache (e.g. files the
# run writes); "peak_anon" is the sampled (1 s) maximum of process memory.
set -uo pipefail
CID=$(docker run -d "$@") || exit 1
docker logs -f "$CID" 2>&1 &
LPID=$!
CG="/sys/fs/cgroup/system.slice/docker-$CID.scope"
PEAK=0
ANON=0
T0=$(date +%s)
while [ "$(docker inspect -f '{{.State.Running}}' "$CID" 2>/dev/null)" = true ]; do
  P=$(cat "$CG/memory.peak" 2>/dev/null || echo 0)
  ((P > PEAK)) && PEAK=$P
  A=$(awk '$1=="anon"{print $2}' "$CG/memory.stat" 2>/dev/null || echo 0)
  ((${A:-0} > ANON)) && ANON=$A
  sleep 1
done
RC=$(docker wait "$CID")
OOM=$(docker inspect -f '{{.State.OOMKilled}}' "$CID")
wait "$LPID"
docker rm "$CID" >/dev/null
echo "docker_peak: rc=$RC oom=$OOM wall=$(($(date +%s) - T0)) s peak=$((PEAK / 1024 / 1024)) MB (incl. page cache) peak_anon=$((ANON / 1024 / 1024)) MB"
exit "$RC"

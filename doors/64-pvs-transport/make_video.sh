#!/bin/bash
# Causemann et al., Nat Commun 2026: frames and video from our eX3
# re-run (modelA and modelA-strongVM, 24 h each) via the compact extracts in
# results/extract/ and results/extract3/ (ex3/extract.py, ex3/extract3d.py).
#
# Frames live in one folder per phase, results/frames/<phase>/, so one card
# can be rendered again without the others: finale5.py (model, movie, grid,
# csfflow and finale4.py's phases), pvs_effects.py (amounts, pvsnet, strongflow,
# widepvs) and pvs_hook.py (pvshook). Every heavy step runs
# through render/with_lock.sh (one heavy local job at a time).
#
#   make_video.sh frames [all|model,movie,...]
#       render those phases' frames (default all: every phase video.yml
#       uses; each phase folder is cleared and written again, the others
#       are left alone)
#   make_video.sh card [--compose-only] <phase|N> [...]
#       re-render the named phases' frames (a position N,
#       or --compose-only, only re-composes), compose the whole video with
#       the per-card cache (only changed cards are encoded; no slides) to
#       results/video/64-4x5-iter.mp4, and write a preview of just those
#       cards, results/video/64-4x5-card-<names>.mp4, with their slides
#       (-slide.png)
#   make_video.sh final
#       the video in one pass without the cache, its thumbnail and slides,
#       then a two-pass encode to about 2 Mbit/s (<= 12 MB):
#       results/video/64-4x5.mp4 (the one-pass master kept as
#       64-4x5-master.mp4)
#
# Phases: model, movie, grid, amounts, pvshook, pvsnet, strongflow (the
# video), csfflow, widepvs (off) and finale4.py's clip, pvsflow, spread, pair (off)
# (video.yml says which card shows which). PY picks the Python (default: the
# workstation's knp-emi-cgx env, with pyvista); WORKERS the render workers.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PY:-$ROOT/envs/knp-emi-cgx/bin/python}"
LOCK="$ROOT/render/with_lock.sh"
COMPOSE="$ROOT/render/compose_door.py"
OUT="$HERE/results/video"
PHASES="model movie grid clip csfflow pvsflow spread pair amounts pvsnet strongflow widepvs pvshook"
cd "$HERE"
mkdir -p "$OUT"

frames() {  # frames <phase,phase,...|all>; each phase to the script that draws it
  local list="$1" f5=() fx=() hook=0
  if [ "$list" = all ]; then
    list="$("$PY" -c 'import yaml; print(",".join(c["phase"] for c in yaml.safe_load(open("video.yml"))["cards"] if "phase" in c))')"
  fi
  for p in ${list//,/ }; do
    case "$p" in
      amounts|pvsnet|strongflow|widepvs) fx+=("$p") ;;
      pvshook) hook=1 ;;
      *) f5+=("$p") ;;
    esac
  done
  if [ ${#f5[@]} -gt 0 ]; then
    "$LOCK" "pvs-transport frames ${f5[*]}" "$PY" -W ignore finale5.py frames results/frames \
      --phase "$(IFS=,; echo "${f5[*]}")" --workers "${WORKERS:-4}"
  fi
  if [ ${#fx[@]} -gt 0 ]; then
    "$LOCK" "pvs-transport frames ${fx[*]}" "$PY" -W ignore pvs_effects.py frames results/frames \
      --phase "$(IFS=,; echo "${fx[*]}")" --workers "${WORKERS:-4}"
  fi
  if [ "$hook" = 1 ]; then
    "$LOCK" "pvs-transport frames pvshook" "$PY" -W ignore pvs_hook.py frames results/frames
  fi
}

cmd="${1:-}"
[ $# -gt 0 ] && shift
case "$cmd" in
  frames)
    frames "${1:-all}"
    ;;
  card)
    compose_only=0
    if [ "${1:-}" = "--compose-only" ]; then compose_only=1; shift; fi
    [ $# -gt 0 ] || { echo "usage: make_video.sh card [--compose-only] <phase|N> [...]"; exit 1; }
    render=()
    for c in "$@"; do
      if [ "$compose_only" = 0 ] && [[ " $PHASES " == *" $c "* ]]; then render+=("$c"); fi
    done
    if [ ${#render[@]} -gt 0 ]; then frames "$(IFS=,; echo "${render[*]}")"; fi
    cards="$(IFS=,; echo "$*")"
    name="$(IFS=-; echo "$*")"
    "$LOCK" "pvs-transport compose (cached)" "$PY" "$COMPOSE" video.yml "$OUT/64-4x5-iter.mp4" 4x5 \
      --cache results/compose_cache --no-slides
    "$LOCK" "pvs-transport preview $cards" "$PY" "$COMPOSE" video.yml "$OUT/64-4x5-card-$name.mp4" 4x5 \
      --cache results/compose_cache --cards "$cards"
    "$PY" card_slide.py video.yml "$cards" "$OUT/64-4x5-card-$name-slide.png"
    ;;
  final)
    "$LOCK" "pvs-transport compose (final)" "$PY" "$COMPOSE" video.yml "$OUT/64-4x5-master.mp4" 4x5
    mv "$OUT/64-4x5-master.thumb.jpg" "$OUT/64-4x5.thumb.jpg"
    rm -rf "$OUT/64-4x5-slides"
    mv "$OUT/64-4x5-master-slides" "$OUT/64-4x5-slides"
    log="$(mktemp -d)/x264"
    "$LOCK" "pvs-transport encode" bash -c "
      ffmpeg -v error -y -i '$OUT/64-4x5-master.mp4' -c:v libx264 -preset slow -b:v 2000k \
        -pass 1 -passlogfile '$log' -pix_fmt yuv420p -an -f mp4 /dev/null &&
      ffmpeg -v error -y -i '$OUT/64-4x5-master.mp4' -c:v libx264 -preset slow -b:v 2000k \
        -pass 2 -passlogfile '$log' -pix_fmt yuv420p -movflags +faststart -c:a copy \
        '$OUT/64-4x5.mp4'"
    ls -la "$OUT/64-4x5.mp4"
    echo "done: results/video/64-4x5.mp4, its thumbnail and results/video/64-4x5-slides/"
    ;;
  *)
    sed -n '2,29p' "$HERE/make_video.sh"
    exit 1
    ;;
esac

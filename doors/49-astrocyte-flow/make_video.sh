#!/bin/bash
# Render cards, assemble, compose and stage. Each card script writes its own frames
# under results/options_d2/<card>/; assemble_d2.py links them into one folder
# per phase (results/frames_d2/); the composer keeps each card's encoded
# segment in results/compose_cache_d2, so a rebuild encodes only the cards
# that changed. Every heavy step runs through render/with_lock.sh.
#
#   make_video.sh frames [all|card1,domain,card2,gap,chain,cubes]
#       render those cards again (default all), then assemble
#   make_video.sh card [--compose-only] <card|phase|N> [...]
#       re-render the named cards (unless --compose-only), assemble, compose
#       the whole video with the cache to results/video/49-d2-4x5-iter.mp4
#       and a preview of just those cards (phase names or positions in
#       video.yml) to results/video/49-d2-4x5-card-<names>.mp4
#   make_video.sh draft
#       the whole video with the cache, its thumbnail and carousel slides:
#       results/video/49-d2-4x5.mp4 and results/video/49-d2-4x5-slides/
#   make_video.sh final
#       the video in one pass without the cache, its thumbnail and slides:
#       results/video/49-4x5.mp4 and results/video/49-4x5-slides/
#   make_video.sh stage
#       copy the final video, carousel and stills for the calendar page
#
# Cards and their scripts: card1 card1_vessels.py (after view_top.py),
# card2 card2_cube.py, chain card_chain2.py (phases chain, flowM2, flowM1),
# numbers card_numbers.py. Headlines, durations and order are in video.yml.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="${PY:-$ROOT/envs/knp-emi-cgx/bin/python}"
LOCK="$ROOT/render/with_lock.sh"
COMPOSE="$ROOT/render/compose_door.py"
OPT="results/options_d2"
OUT="$HERE/results/video"
SPEC="video.yml"
CACHE="results/compose_cache_d2"
CHAIN_ARGS="${CHAIN_ARGS:-chain3 flowstills}"  # what card_chain2.py renders
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$HERE"
mkdir -p "$OUT"

card_of() {  # a phase name -> the card that renders it
  case "$1" in
    gap1|gap3) echo gap ;;
    chain|flowM2|flowM1) echo chain ;;
    *) echo "$1" ;;
  esac
}

frames() {  # frames <card,card,...|all>
  local list="$1"
  [ "$list" = all ] && list="card1,card2,chain,numbers"  # the cards in video.yml
  for c in ${list//,/ }; do
    case "$c" in
      card1) "$PY" view_top.py results "$OPT/A" && "$LOCK" "astrocyte-flow card1" "$PY" card1_vessels.py "$OPT/card1" ;;
      card2) "$LOCK" "astrocyte-flow card2" "$PY" card2_cube.py "$OPT/card2" ;;
      # shellcheck disable=SC2086
      chain) "$LOCK" "astrocyte-flow chain" "$PY" card_chain2.py results "$OPT/chain2" $CHAIN_ARGS ;;
      numbers) "$PY" card_numbers.py results "$OPT/numbers" ;;
      *) echo "unknown card: $c"; exit 1 ;;
    esac
  done
  "$PY" assemble_d2.py
}

compose_full() {  # compose_full <out.mp4> [extra composer args]
  local out="$1"; shift
  "$LOCK" "astrocyte-flow compose d2" "$PY" "$COMPOSE" "$SPEC" "$out" 4x5 --cache "$CACHE" "$@"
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
    [ $# -gt 0 ] || { echo "usage: make_video.sh card [--compose-only] <card|phase|N> [...]"; exit 1; }
    render=()
    for c in "$@"; do
      [[ "$c" =~ ^[0-9]+$ ]] && continue
      r="$(card_of "$c")"
      [[ " ${render[*]-} " == *" $r "* ]] || render+=("$r")
    done
    if [ "$compose_only" = 0 ] && [ ${#render[@]} -gt 0 ]; then
      frames "$(IFS=,; echo "${render[*]}")"
    else
      "$PY" assemble_d2.py
    fi
    compose_full "$OUT/49-d2-4x5-iter.mp4" --no-slides
    name="$(IFS=-; echo "$*")"
    "$LOCK" "astrocyte-flow preview $*" "$PY" "$COMPOSE" "$SPEC" "$OUT/49-d2-4x5-card-$name.mp4" 4x5 \
      --cache "$CACHE" --cards "$(IFS=,; echo "$*")"
    ;;
  draft)
    "$PY" assemble_d2.py
    compose_full "$OUT/49-d2-4x5.mp4"
    echo "done: results/video/49-d2-4x5.mp4, its thumbnail and results/video/49-d2-4x5-slides/"
    ;;
  final)
    "$PY" assemble_d2.py
    "$LOCK" "astrocyte-flow compose (final)" "$PY" "$COMPOSE" "$SPEC" "$OUT/49-4x5.mp4" 4x5
    echo "done: results/video/49-4x5.mp4, its thumbnail and results/video/49-4x5-slides/"
    ;;
  stage)
    V="$ROOT/overview/video" I="$ROOT/overview/img"
    ffmpeg -v error -y -i "$OUT/49-4x5.mp4" -c copy -movflags +faststart "$V/49-4x5.mp4"
    cp "$OUT/49-4x5-slides/slides.pdf" "$V/49-carousel-4x5.pdf"
    cp "$OUT/49-4x5.thumb.jpg" "$I/49-door-4x5.jpg"
    "$PY" - "$OUT/49-4x5-slides" "$I/49-slides.jpg" <<'PYEOF'
import sys
from pathlib import Path
from PIL import Image
files = sorted(Path(sys.argv[1]).glob("slide*.png"))
cols, w, h = 5, 220, 275
rows = (len(files) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * h), "black")
for k, f in enumerate(files):
    sheet.paste(Image.open(f).convert("RGB").resize((w, h), Image.LANCZOS), ((k % cols) * w, (k // cols) * h))
sheet.save(sys.argv[2], quality=88)
print(f"{len(files)} slides -> {sys.argv[2]}")
PYEOF
    ls -la "$V/49-4x5.mp4" "$V/49-carousel-4x5.pdf" "$I/49-door-4x5.jpg" "$I/49-slides.jpg"
    ;;
  *)
    sed -n '2,30p' "$HERE/make_video.sh"
    exit 1
    ;;
esac

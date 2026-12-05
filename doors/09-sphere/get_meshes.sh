#!/bin/bash
# Fetch the icosahedral sphere meshes from the supplement of Rognes et al.,
# Geosci Model Dev 2013 (doi:10.5194/gmd-6-2099-2013) into doors/09-sphere/meshes/.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SUP="$ROOT/external/gmd2013-sphere"
mkdir -p "$SUP" "$HERE/meshes"
[ -f "$SUP/supplement.zip" ] || curl -s -L -f -o "$SUP/supplement.zip" \
  "https://gmd.copernicus.org/articles/6/2099/2013/gmd-6-2099-2013-supplement.zip"
unzip -q -o "$SUP/supplement.zip" -d "$SUP"
cp "$SUP"/supplement/examples/williamson2/meshes/sphere_ico*_earth.xml.gz "$HERE/meshes/"
ls "$HERE/meshes"

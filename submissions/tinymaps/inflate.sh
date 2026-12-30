#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$(mktemp -d)"
# compiled while the GPU network warms up
( if "${CC:-cc}" -O3 -mavx2 -mfma -mbmi2 -std=gnu11 -ffp-contract=off -o "$BUILD/maps.new" "$HERE/code_lane/maps.c" -lm -lpthread; then mv "$BUILD/maps.new" "$BUILD/maps"; else touch "$BUILD/maps.failed"; fi ) &
MAP_DECODER="$BUILD/maps" "${PYTHON:-python3}" "$HERE/inflate_lane.py" "$1" "$2"
wait

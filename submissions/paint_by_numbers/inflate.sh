#!/usr/bin/env bash
# inflate.sh <archive dir> <output dir> <video names file>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$(mktemp -d)"
# the two -fno flags let gcc use vector instructions. They do not change any result.
"${CC:-cc}" -O3 -std=gnu11 -ffp-contract=off -fno-math-errno -fno-trapping-math -o "$BUILD/maps" "$HERE/maps.c" -lm
python "$HERE/inflate.py" "$1" "$2" "$BUILD/maps"

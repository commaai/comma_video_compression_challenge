#!/usr/bin/env bash
# compress.sh [work dir]: rebuilds archive.zip from videos/0.mkv. Needs a GPU and about two hours.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${1:-$HERE/work}"
mkdir -p "$WORK"

python "$HERE/compress/targets.py" "$WORK"
python "$HERE/compress/train_renderer.py" "$WORK"
python "$HERE/compress/train_patterns.py" "$WORK"

# each map is predicted from the two before it, exactly as in inflate.py
for i in $(seq 0 599); do echo "$i $((i > 0 ? i - 1 : -1)) $((i > 1 ? i - 2 : -1))"; done > "$WORK/order.txt"
"${CC:-cc}" -O3 -std=gnu11 -ffp-contract=off -fno-math-errno -fno-trapping-math -o "$WORK/maps" "$HERE/maps.c" -lm
"$WORK/maps" e "$WORK/maps.u8" "$WORK/order.txt" "$WORK/maps.bin"

python "$HERE/compress/build.py" "$WORK"

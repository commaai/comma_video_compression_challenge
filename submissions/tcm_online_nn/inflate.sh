#!/usr/bin/env bash
# [Claude 12-06 CP3] E21 inflate -- compile the row-level integer TCM coder, decode the E21 token
# stream (real online-trained CNN, row by row, through the bridge.h C API), render #157 frames.
#
#   bash inflate.sh <archive.zip | archive_dir | payload_file> <out_dir> [video_names]
#
# Produces <out_dir>/0.raw (1200 x 874 x 1164 x 3 headerless uint8 RGB).
# env: CC (default cc), PYTHON (default python3), TCM_BUILD_DIR, FZ_DEVICE,
#      FZ_BATCH (leave at 8 for #157-identical frames), TCM_BITS (0 = skip the
#      per-pixel code-length accounting), TCM_HASH_LOG.
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "usage: $0 <archive.zip|archive_dir|payload> <out_dir> [video_names]" >&2
  exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCHIVE="$1"
OUT="$2"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

CCBIN="${CC:-cc}"
if ! command -v "$CCBIN" >/dev/null 2>&1; then echo "a C compiler is required (set CC)" >&2; exit 69; fi
BUILD="${TCM_BUILD_DIR:-$(mktemp -d)}"
mkdir -p "$BUILD"

# [Claude 12-07] AVX2/FMA/BMI2 都有才用 x86-64-v3 (手写 AVX2 点积); 否则退回 v2 / 基线 —— 三种编译输出逐位相同 (AVX2 段在 #ifdef 里)
MARCH=x86-64
if grep -qw sse4_2 /proc/cpuinfo 2>/dev/null; then MARCH=x86-64-v2; fi
if grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo && grep -qw bmi2 /proc/cpuinfo; then MARCH=x86-64-v3; fi
echo "[inflate] cc $CCBIN -O3 -march=$MARCH -funroll-loops -std=c11 -ffp-contract=off -> $BUILD/tcm_row.so" >&2
"$CCBIN" -O3 -march="$MARCH" -funroll-loops -std=c11 -ffp-contract=off -fPIC -shared -o "$BUILD/tcm_row.so" "$HERE/tcm_row/tcm_row.c"

export TCM_LIB="$BUILD/tcm_row.so"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python3}"
if ! "$PY" -c 'import numpy, torch' 2>/dev/null; then
  echo "[inflate] $PY lacks numpy/torch; set PYTHON to a suitable interpreter" >&2
fi

time "$PY" "$HERE/inflate_e21.py" "$ARCHIVE" "$OUT"
echo "[inflate] done: $OUT/0.raw $(stat -c%s "$OUT/0.raw") B" >&2

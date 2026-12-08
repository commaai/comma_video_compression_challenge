#!/usr/bin/env bash
# [Claude 12-07] rebuilt so it runs from this directory alone (decodes #157's tokens from the F1 archive).
# Compression (optional). Rebuilds archive.zip from the F1 fusion archive
# (= #157's renderer + carrier sections + #157's 600 token maps coded with plain #156 TCM, 116,964 B,
#  sha256 8612b864fd81cae9...):
#   1. decode the 600 token maps from the fusion archive with this directory's TCM coder (NN off);
#      they are #157's token maps, sha256 bb4e302afd794a98...
#   2. re-encode them with the online-trained integer CNN feeding the TCM mixers (e21_codec.py encode);
#   3. repack: same renderer + carrier sections, new token stream.
# Needs a C compiler, a CUDA GPU and the repo venv (torch 2.9.0+cu128). All temporaries go to a temp dir.
#   bash compress.sh <f1_fusion_archive.zip> [out_archive.zip]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
F1="${1:?usage: compress.sh <f1_fusion_archive.zip> [out_archive.zip]}"
F1="$(cd "$(dirname "$F1")" && pwd)/$(basename "$F1")"
OUT="${2:-$HERE/archive_new.zip}"
mkdir -p "$(dirname "$OUT")"
OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
PY="${PYTHON:-python3}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

CCBIN="${CC:-cc}"
MARCH=x86-64
if grep -qw sse4_2 /proc/cpuinfo 2>/dev/null; then MARCH=x86-64-v2; fi
if grep -qw avx2 /proc/cpuinfo 2>/dev/null && grep -qw fma /proc/cpuinfo && grep -qw bmi2 /proc/cpuinfo; then MARCH=x86-64-v3; fi
CFLAGS=(-O3 -march="$MARCH" -funroll-loops -std=c11 -ffp-contract=off)
"$CCBIN" "${CFLAGS[@]}" -fPIC -shared -o "$WORK/tcm_row.so" "$HERE/tcm_row/tcm_row.c"
"$CCBIN" "${CFLAGS[@]}" -o "$WORK/tcm_row_cli" "$HERE/tcm_row/tcm_row.c" -lm

# 1. token maps from the fusion archive's plain-TCM stream
PYTHONPATH="$HERE" "$PY" - "$F1" "$WORK/f1.tcm" <<'EOF'
import sys
import e21_format as F
parts = F.unpack(F.read_archive(sys.argv[1]))
if parts['flags'] & 2:
    raise SystemExit('expected the F1 fusion archive (plain TCM token stream), got an NN stream')
open(sys.argv[2], 'wb').write(parts['token_stream'])
print(f"[compress] fusion token stream {len(parts['token_stream']):,} B", file=sys.stderr)
EOF
env -u TCM_NN -u TCM_NNUNIF -u TCM_NNDEEP TCM_BITS=0 "$WORK/tcm_row_cli" d "$WORK/f1.tcm" "$WORK/tokens.u8"
echo "[compress] token maps sha256 $(sha256sum "$WORK/tokens.u8" | cut -c1-16) (#157: bb4e302afd794a98)" >&2

# 2. online-trained CNN + TCM encode
TCM_LIB="$WORK/tcm_row.so" "$PY" "$HERE/e21_codec.py" encode --frames 600 --tokens "$WORK/tokens.u8" \
  --params "$HERE/encoder_params.txt" --out "$WORK/enc600.tcm"

# 3. repack
"$PY" "$HERE/e21_format.py" build "$F1" "$WORK/enc600.tcm" "$OUT"
echo "[compress] wrote $OUT" >&2

#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IN="$(cd "$1" && pwd)"; mkdir -p "$2"; OUT="$(cd "$2" && pwd)"; LIST="$(realpath "$3")"
cd "$ROOT"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  python -m submissions.painter.inflate "$IN/painter.bin" "$OUT/${line%.*}.raw"
done < "$LIST"

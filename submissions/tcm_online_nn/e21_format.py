"""
E21 archive container: spec + pack/unpack + rebuild from the F1 fusion archive.

Claude (12-05) wrote the container; reviewed by taco.

payload = b"FZ1" | u8 flags | u8 rsv | u16 len(renderer) | u16 len(carrier)
          | renderer | carrier | token_stream

flags:
  bit0 = 1   FZ1 container version
  bit1 = 2   E21: the token stream comes from the "TCM + online NN" mixed coder; clear = F1 fusion (plain TCM)
  bit2..7    reserved, must be 0

renderer / carrier are the two sections of #157's archive, byte-identical.
token_stream is the TCM stream (whole run); its length is the rest of the payload.

selftest:  python e21_format.py selftest ~/cc_fusion/dz_tcm_fusion/archive.zip
           -- unpack the fusion payload and pack it again; must be byte-identical.
"""
from __future__ import annotations

import io
import struct
import sys
import zipfile
from pathlib import Path

MAGIC = b"FZ1"
HDR = struct.Struct("<3sBBHH")
FLAG_NN = 0b10
MEMBER = "p"


def unpack(payload: bytes) -> dict:
    magic, flags, rsv, nr, nc = HDR.unpack_from(payload)
    if magic != MAGIC:
        raise ValueError("not an FZ1 payload")
    if flags & 0xFC:
        raise ValueError(f"unknown flags {flags:#x}")
    if not (flags & 1):
        raise ValueError("FZ1 version flag (bit0) not set")
    o = HDR.size
    renderer = payload[o:o + nr]; o += nr
    carrier = payload[o:o + nc]; o += nc
    if len(renderer) != nr or len(carrier) != nc:
        raise ValueError("truncated payload")
    return dict(flags=flags, rsv=rsv, renderer=renderer, carrier=carrier, token_stream=payload[o:])


def pack(renderer: bytes, carrier: bytes, token_stream: bytes, nn: bool) -> bytes:
    if len(renderer) > 0xFFFF or len(carrier) > 0xFFFF:
        raise ValueError("section too large for u16")
    flags = 1 | (FLAG_NN if nn else 0)
    return (HDR.pack(MAGIC, flags, 0, len(renderer), len(carrier))
            + renderer + carrier + token_stream)


def read_archive(path: str) -> bytes:
    with zipfile.ZipFile(path) as z:
        return z.read(MEMBER)


def write_archive(path: str, payload: bytes) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr(MEMBER, payload)


def build_from_fusion(fusion_archive: str, token_stream_path: str, out_archive: str) -> None:
    """F1 融合 archive + 新的 token 码流 -> E21 archive（NN flag 置位，其余逐字节不变）。"""
    parts = unpack(read_archive(fusion_archive))
    tok = Path(token_stream_path).read_bytes()
    write_archive(out_archive, pack(parts["renderer"], parts["carrier"], tok, nn=True))
    print(f"wrote {out_archive}: {Path(out_archive).stat().st_size:,} B "
          f"(token {len(tok):,} + renderer {len(parts['renderer']):,} + carrier {len(parts['carrier']):,})")


def selftest(fusion_archive: str) -> bool:
    payload = read_archive(fusion_archive)
    parts = unpack(payload)
    again = pack(parts["renderer"], parts["carrier"], parts["token_stream"], nn=bool(parts["flags"] & FLAG_NN))
    ok = again == payload
    print(f"payload {len(payload):,} B  flags={parts['flags']}  token={len(parts['token_stream']):,}  "
          f"renderer={len(parts['renderer']):,}  carrier={len(parts['carrier']):,}  "
          f"round-trip {'IDENTICAL' if ok else 'MISMATCH'}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "selftest":
        raise SystemExit(0 if selftest(sys.argv[2]) else 1)
    if len(sys.argv) >= 5 and sys.argv[1] == "build":
        build_from_fusion(sys.argv[2], sys.argv[3], sys.argv[4])
        raise SystemExit(0)
    print(__doc__)
    raise SystemExit(2)

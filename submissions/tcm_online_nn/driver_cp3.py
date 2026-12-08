#!/usr/bin/env python3
"""CP3b: E21 inflate driver -- row-level TCM decode (ctypes) + #157 render.

Claude (12-06): decode glue is new; the render loop below is adapted from #157's inflate.py.

This is the deployment skeleton with the CNN replaced by FAKE training: every
row's 5-class log2 probabilities are the constant uniform value
Q8 = round(log2(1/5) * 256) = -594.  Because the arithmetic decoder inverts the
encoder for *any* deterministic probability sequence, such a stream is
lossless, so the decoded maps are #157's maps bit for bit and the rendered
0.raw must equal #157's byte for byte.

Decode loop (one round trip through the bridge.h interface per row):

  for m in 0..599:
      tcm_get_context()                 # t-1/t-2/cmap/cmap2/cmap3 for the CNN (unused here)
      for y in 0..383:
          tcm_set_nn_probs(uniform)     # probs of row y, fed *before* decoding it
          tcm_decode_row()
          tcm_get_row(y)                # vertical-causal row cache for the CNN
      tcm_finish_map()
      tcm_get_map() / tcm_get_bits()    # replay buffer + TCM code lengths for training

then #157's renderer path (dz_render / dz_motion / dz_dither, copied verbatim
from the F1 fusion entry) writes the headerless 1200 x 874 x 1164 x 3 raw video.

usage: driver_cp3.py <archive.zip | archive_dir | payload_file> <out_dir>

env: TCM_LIB (path of tcm_row.so), FZ_DEVICE (cuda|cpu), FZ_BATCH (default 8,
     must stay 8 to match #157's numerics), TCM_HASH_LOG (per-row prob hash log)
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
E21 = HERE.parent
sys.path.insert(0, str(E21))
sys.path.insert(0, str(HERE))

import e21_format  # noqa: E402  (container, read-only)
import dz_render, dz_motion, dz_dither  # noqa: E402

N, MAP_H, MAP_W, NCLS = 600, 384, 512, 5
UNIF_Q8 = -round(float(np.log2(NCLS)) * 256)      # -594
EXPECT_RENDERER, EXPECT_CARRIER = 12141, 4248
EXPECT_TOKEN = "bb4e302afd794a98d8d20f1fbf2790e6ca427a8a1610dc48adaf173ec85aac40"


# ---------------------------------------------------------------- ctypes bind

def load_lib(path: str | None = None) -> ctypes.CDLL:
    path = path or os.environ.get("TCM_LIB")
    if not path:
        raise SystemExit("set TCM_LIB to the compiled tcm_row.so")
    lib = ctypes.CDLL(path)
    u8p, i16p = ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int16)
    lib.tcm_open.restype = ctypes.c_void_p
    lib.tcm_open.argtypes = [u8p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.tcm_close.argtypes = [ctypes.c_void_p]
    lib.tcm_decode_row.argtypes = [ctypes.c_void_p]
    lib.tcm_decode_row.restype = ctypes.c_int
    lib.tcm_set_nn_probs.argtypes = [ctypes.c_void_p, i16p]
    lib.tcm_set_nn_probs.restype = ctypes.c_int
    lib.tcm_get_context.argtypes = [ctypes.c_void_p] + [u8p] * 5
    lib.tcm_get_context.restype = ctypes.c_int
    lib.tcm_get_map.argtypes = [ctypes.c_void_p, u8p]
    lib.tcm_get_map.restype = ctypes.c_int
    lib.tcm_get_row.argtypes = [ctypes.c_void_p, ctypes.c_int, u8p]
    lib.tcm_get_row.restype = ctypes.c_int
    lib.tcm_get_bits.argtypes = [ctypes.c_void_p, i16p]
    lib.tcm_get_bits.restype = ctypes.c_int
    lib.tcm_finish_map.argtypes = [ctypes.c_void_p]
    lib.tcm_finish_map.restype = ctypes.c_int
    lib.tcm_get_nmaps.argtypes = [ctypes.c_void_p]
    lib.tcm_get_nmaps.restype = ctypes.c_int
    return lib


# ---------------------------------------------------------------- decode loop

def decode(stream: bytes, lib: ctypes.CDLL, nmaps_max: int = N, hash_log: str | None = None) -> np.ndarray:
    buf = (ctypes.c_uint8 * len(stream)).from_buffer_copy(stream)
    ctx = lib.tcm_open(buf, len(stream), nmaps_max, MAP_H, MAP_W, 1)   # nn_on = 1
    if not ctx:
        raise RuntimeError("tcm_open failed (bad stream header?)")
    nmaps = lib.tcm_get_nmaps(ctx)
    c1, c2, c3, c4, c5 = ((ctypes.c_uint8 * (MAP_H * MAP_W))() for _ in range(5))
    mapp = (ctypes.c_uint8 * (MAP_H * MAP_W))()
    bits = (ctypes.c_int16 * (MAP_H * MAP_W))()
    row = (ctypes.c_uint8 * MAP_W)()
    probs = np.full((MAP_W, NCLS), UNIF_Q8, dtype=np.int16)      # fake training: uniform
    probs_p = probs.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
    log = open(hash_log, "w") if hash_log else None
    maps = np.empty((nmaps, MAP_H, MAP_W), dtype=np.uint8)
    ctx_hash = hashlib.sha256()
    try:
        for m in range(nmaps):
            rc = lib.tcm_get_context(ctx, c1, c2, c3, c4, c5)
            if rc != 0:
                raise RuntimeError(f"tcm_get_context failed at map {m} (rc={rc})")
            for k in (c1, c2, c3, c4, c5):          # hash of the CNN input channels
                ctx_hash.update(memoryview(k))
            for y in range(MAP_H):
                if lib.tcm_set_nn_probs(ctx, probs_p) != 0:
                    raise RuntimeError(f"tcm_set_nn_probs failed at map {m} row {y}")
                if lib.tcm_decode_row(ctx) != 0:
                    raise RuntimeError(f"tcm_decode_row failed at map {m} row {y}")
                if lib.tcm_get_row(ctx, y, row) != 0:
                    raise RuntimeError(f"tcm_get_row failed at map {m} row {y}")
                maps[m, y] = np.frombuffer(row, dtype=np.uint8)
            if lib.tcm_finish_map(ctx) != 0:
                raise RuntimeError(f"tcm_finish_map failed at map {m}")
            if lib.tcm_get_map(ctx, mapp) != 0 or lib.tcm_get_bits(ctx, bits) != 0:
                raise RuntimeError(f"tcm_get_map/get_bits failed at map {m}")
            maps[m] = np.frombuffer(mapp, dtype=np.uint8).reshape(MAP_H, MAP_W)
            if log:
                log.write(f"{m} ctx {ctx_hash.hexdigest()} bits {hashlib.sha256(bits).hexdigest()}\n")
            if m % 100 == 0:
                print(f"[decode] {m}/{nmaps}", flush=True)
    finally:
        if log:
            log.close()
        lib.tcm_close(ctx)
    return maps


# ---------------------------------------------------------------- #157 render
# render_motion() / configure() copied verbatim from
# ~/cc_fusion/dz_tcm_fusion/inflate.py (the F1 entry that reproduces #157).

class _Shim:
    N = N
    CAMERA_H = 874
    CAMERA_W = 1164


def render_motion(renderer, semantic, knobs, tokens, destination, device, direct=False, batch=8):
    import torch
    import torch.nn.functional as F
    N, H, W = (renderer.N, renderer.CAMERA_H, renderer.CAMERA_W)
    semantic = semantic.eval().to(device)
    output = np.memmap(destination, mode='w+', dtype=np.uint8, shape=(N * 2, H, W, 3))
    dither = dz_dither.Dither(device)
    knobs = knobs.to(device)
    with torch.no_grad():
        for start in range(0, N, batch):
            end = min(start + batch, N)
            tok = tokens[start:end].long().to(device)
            sem = semantic(tok, torch.arange(start, end, device=device))
            if direct:
                master = dither.full(sem).float()
            else:
                master = F.interpolate(sem, size=(H, W), mode='bilinear', align_corners=False).clamp(0.0, 255.0).round()
            seen = F.interpolate(master, size=(dz_motion.EH, dz_motion.EW), mode='bilinear')
            slave = dither.full(dz_motion.slave(seen, tok, knobs[start:end]))
            output[2 * start + 1:2 * end:2] = master.to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            output[2 * start:2 * end:2] = slave.permute(0, 2, 3, 1).cpu().numpy()
            if start % 160 == 0:
                print(f"[render] {start}/{N}", flush=True)
    output.flush()


def configure(device):
    import torch
    # match the reference decoder's numerics (see pr141 runtime/hpac_inference.configure_cuda_reproducibility)
    if device == 'cuda':
        try:
            torch.backends.cuda.matmul.fp32_precision = 'ieee'
            torch.backends.cudnn.conv.fp32_precision = 'ieee'
        except (AttributeError, RuntimeError):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)
    return device


# ---------------------------------------------------------------- main

def read_payload(arg: str) -> bytes:
    p = Path(arg).expanduser()
    if p.is_dir():
        f = p / 'p'
        if not f.exists():
            raise SystemExit(f"{p} has no 'p' payload")
        return f.read_bytes()
    if p.suffix == '.zip':
        return e21_format.read_archive(str(p))
    return p.read_bytes()


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        raise SystemExit(__doc__)
    archive, out_dir = Path(argv[1]).expanduser(), Path(argv[2]).expanduser()
    if len(argv) > 3:
        print(f"[cp3] extra args ignored: {argv[3:]}", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    payload = read_payload(str(archive))
    parts = e21_format.unpack(payload)
    renderer_blob, carrier_blob, tcm_blob = parts['renderer'], parts['carrier'], parts['token_stream']
    print(f"[cp3] payload {len(payload):,} B flags={parts['flags']} renderer={len(renderer_blob):,} "
          f"carrier={len(carrier_blob):,} token_stream={len(tcm_blob):,}", flush=True)
    assert len(renderer_blob) == EXPECT_RENDERER, f"renderer {len(renderer_blob)} != {EXPECT_RENDERER}"
    assert len(carrier_blob) == EXPECT_CARRIER, f"carrier {len(carrier_blob)} != {EXPECT_CARRIER}"

    lib = load_lib()
    t0 = time.time()
    maps = decode(tcm_blob, lib, N, os.environ.get("TCM_HASH_LOG"))
    t1 = time.time()
    tok_sha = hashlib.sha256(maps.tobytes()).hexdigest()
    print(f"[cp3] decoded {maps.shape[0]} maps in {t1 - t0:.1f} s, token sha256 {tok_sha} "
          f"{'OK' if tok_sha == EXPECT_TOKEN else 'MISMATCH'}", flush=True)

    import torch
    tokens = torch.from_numpy(maps)
    renderer = dz_render.decode(renderer_blob)
    knobs = torch.from_numpy(dz_motion.decode_blob(carrier_blob))
    device = configure(os.environ.get('FZ_DEVICE', 'cuda'))
    batch = int(os.environ.get('FZ_BATCH', '8'))
    out_raw = out_dir / '0.raw'
    if out_raw.exists():
        out_raw.unlink()
    t2 = time.time()
    render_motion(_Shim(), renderer, knobs, tokens, out_raw, device, direct=True, batch=batch)
    if device == 'cuda':
        torch.cuda.synchronize()
    t3 = time.time()
    size = out_raw.stat().st_size
    print(f"[cp3] render ({device}, batch {batch}) {t3 - t2:.1f} s -> {out_raw} {size:,} B", flush=True)
    print(f"[cp3] TIMING decode {t1 - t0:.1f} s | render {t3 - t2:.1f} s | total {time.time() - t_all:.1f} s",
          flush=True)
    return 0 if tok_sha == EXPECT_TOKEN else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))

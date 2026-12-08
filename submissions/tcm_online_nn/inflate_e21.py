#!/usr/bin/env python3
"""
[Claude 12-06 CP3] E21 inflate: archive -> E21 token decode (real CNN row-by-row + TCM,
e21_codec.decode_stream) -> #157 render -> <out_dir>/0.raw.

Render/decode overlap (default): after every FZ_BATCH decoded frames a background thread renders the
batch on the lowest-priority CUDA stream (row inference > training > render). Batch split, order and
operators are identical to driver_cp3.render_motion(direct=True); the batches only start earlier.
E21_RENDER_OVERLAP=0 falls back to serial.

usage: inflate_e21.py <archive.zip | archive_dir | payload_file> <out_dir>
env:   TCM_LIB (tcm_row.so), FZ_DEVICE (cuda), FZ_BATCH (8; any other value no longer reproduces
       #157 byte-for-byte), E21_LOG (per-frame hash log), E21_RENDER_OVERLAP (1)
"""
from __future__ import annotations

import hashlib
import os
import queue
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import numpy as np          # noqa: E402
import driver_cp3 as D      # noqa: E402  (render_motion / configure / read_payload / 常量)
import e21_codec as C       # noqa: E402


class RenderWorker(threading.Thread):
    """后台渲染线程: feed(t, maps) 在第 t 帧解完后由解码循环调用, 凑满一批就渲染这一批。"""

    def __init__(self, parts, out_raw, device, batch):
        super().__init__(daemon=True)
        import torch
        self.torch = torch
        self.device, self.batch = device, batch
        self.semantic = D.dz_render.decode(parts['renderer']).eval().to(device)
        self.knobs = torch.from_numpy(D.dz_motion.decode_blob(parts['carrier'])).to(device)
        self.dither = D.dz_dither.Dither(device)
        sh = D._Shim
        self.n = sh.N
        self.out = np.memmap(out_raw, mode='w+', dtype=np.uint8, shape=(sh.N * 2, sh.CAMERA_H, sh.CAMERA_W, 3))
        lo, _ = torch.cuda.Stream.priority_range()
        self.stream = torch.cuda.Stream(priority=lo)
        self.q = queue.Queue()
        self.start_f = 0
        self.busy = 0.0
        self.err = None
        self.start()

    def feed(self, t, maps):
        if self.err is not None:         # [Claude 12-07] 渲染线程已出错: 立刻在主线程报, 不等解码跑完
            raise RuntimeError('RenderWorker failed') from self.err
        if (t + 1) % self.batch == 0 or t + 1 == self.n:
            self.q.put((self.start_f, t + 1, maps))
            self.start_f = t + 1

    def _render(self, s, e, maps):
        """= driver_cp3.render_motion 的一次循环 (direct=True)。"""
        torch = self.torch
        F = torch.nn.functional
        tok = torch.from_numpy(np.ascontiguousarray(maps[s:e])).long().to(self.device)
        sem = self.semantic(tok, torch.arange(s, e, device=self.device))
        master = self.dither.full(sem).float()
        seen = F.interpolate(master, size=(D.dz_motion.EH, D.dz_motion.EW), mode='bilinear')
        slave = self.dither.full(D.dz_motion.slave(seen, tok, self.knobs[s:e]))
        self.out[2 * s + 1:2 * e:2] = master.to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        self.out[2 * s:2 * e:2] = slave.permute(0, 2, 3, 1).cpu().numpy()

    def run(self):
        torch = self.torch
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                t0 = time.time()
                with torch.cuda.stream(self.stream), torch.no_grad():
                    self._render(*item)
                self.busy += time.time() - t0
        except BaseException as ex:      # noqa: BLE001  (主线程在 finish 里重新抛出)
            self.err = ex

    def finish(self):
        self.q.put(None)
        self.join()
        if self.err is not None:
            raise self.err
        self.out.flush()


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    out_dir = Path(argv[2]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    parts = D.e21_format.unpack(D.read_payload(argv[1]))
    if not parts['flags'] & D.e21_format.FLAG_NN:
        raise SystemExit('archive 没有 NN 标志 (不是 E21 流)')
    assert len(parts['renderer']) == D.EXPECT_RENDERER and len(parts['carrier']) == D.EXPECT_CARRIER
    device = D.configure(os.environ.get('FZ_DEVICE', 'cuda'))
    import torch
    batch = int(os.environ.get('FZ_BATCH', '8'))
    out_raw = out_dir / '0.raw'
    if out_raw.exists():
        out_raw.unlink()
    overlap = device == 'cuda' and os.environ.get('E21_RENDER_OVERLAP', '1') == '1'
    rw = RenderWorker(parts, out_raw, device, batch) if overlap else None

    t0 = time.time()
    maps = C.decode_stream(parts['token_stream'], device, log_path=os.environ.get('E21_LOG'),
                           progress=rw.feed if rw else None)
    t1 = time.time()
    sha = hashlib.sha256(maps.tobytes()).hexdigest()
    print(f"[e21] decoded {maps.shape[0]} maps in {t1 - t0:.1f} s, token sha256 {sha[:16]} "
          f"{'OK' if sha == D.EXPECT_TOKEN else 'MISMATCH'}", flush=True)

    t2 = time.time()
    if rw:
        rw.finish()
        how = f'overlapped (worker busy {rw.busy:.1f} s)'
    else:
        semantic = D.dz_render.decode(parts['renderer'])
        knobs = torch.from_numpy(D.dz_motion.decode_blob(parts['carrier']))
        D.render_motion(D._Shim(), semantic, knobs, torch.from_numpy(maps), out_raw, device, direct=True, batch=batch)
        how = 'serial'
    if device == 'cuda':
        torch.cuda.synchronize()
    t3 = time.time()
    print(f"[e21] render {how}, tail after decode {t3 - t2:.1f} s -> {out_raw} {out_raw.stat().st_size:,} B", flush=True)
    print(f"[e21] TIMING decode {t1 - t0:.1f} s | render tail {t3 - t2:.1f} s | total {time.time() - t_all:.1f} s",
          flush=True)
    return 0 if sha == D.EXPECT_TOKEN else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))

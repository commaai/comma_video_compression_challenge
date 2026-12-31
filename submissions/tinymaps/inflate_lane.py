"""inflate_lane.py ARCHIVE_FOLDER OUT_FOLDER [MAPS]   turns the archive into OUT_FOLDER/0.raw: 600 pairs of frames, 874 x 1164 x 3 bytes each.

Three programs work side by side: this one, the map decoder (code_lane/maps.c) and the GPU networks that help it (live.py).
The map decoder adds every finished map to maps.u8; this program waits for the maps it needs.
MAPS: a file with all class maps, for tests. Then the other two aren't started."""
import os, shutil, struct, subprocess, sys, threading, time, zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import live
from sizes import FRAME_H, FRAME_W, H, PAIRS, W

T0 = time.time()
HERE = Path(__file__).resolve().parent
LANE = 68      # bytes of the lane part
AT_ONCE = 8    # pairs painted together
MAPS_CRC = 0xc098b1a8   # of all 600 maps, as the encoder had them; only to tell whether they came out right

class Maps:   # from a file that has them all, for tests
  def __init__(self, file:Path): self.file = file

  def start(self, stream:bytes, lane:bytes, map_motion:np.ndarray): pass

  def get(self, a:int, b:int) -> np.ndarray:   # maps a .. b - 1
    return np.fromfile(self.file, np.uint8, (b - a) * H * W, offset=a * H * W).reshape(b - a, H, W)

  def finish(self): pass

  def close(self): pass

class DecodedMaps(Maps):
  """From the map decoder, as soon as they are written. GPU networks (live.py) help it: they warm up on made-up roads, then learn from
  the maps while these are decoded. The two programs share a file, the link"""
  def __init__(self, work:Path):   # starts the networks
    super().__init__(work / 'maps.u8')
    self.work = work
    (work / 'maps.q').unlink(missing_ok=True)   # the map motion, which the networks wait for; start() writes it
    in_memory = os.path.isdir('/dev/shm') and shutil.disk_usage('/dev/shm').free > 2 * live.SIZE
    self.link = (Path('/dev/shm') if in_memory else work) / f'maps_link_{os.getpid()}'
    with open(self.link, 'wb') as f: f.truncate(live.SIZE)
    self.ready = threading.Event()
    command = [sys.executable, str(HERE / 'live.py'), str(self.link), str(PAIRS), str(work / 'maps.q')]
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8')   # without it torch doesn't promise the same results every time
    self.networks = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, env=env)
    threading.Thread(target=self.pass_on, daemon=True).start()

  def pass_on(self):   # what the networks print
    assert self.networks.stdout
    for line in self.networks.stdout:
      print(line, end='', flush=True)
      if line.startswith('ready'): self.ready.set()

  def start(self, stream:bytes, lane:bytes, map_motion:np.ndarray):   # the map decoder, once the networks are warm
    (self.work / 'maps.tcm').write_bytes(stream)
    (self.work / 'maps.lane').write_bytes(lane)
    self.file.write_bytes(b'')
    map_motion.astype('<i4').tofile(self.work / 'maps.q_')
    os.replace(self.work / 'maps.q_', self.work / 'maps.q')   # so that it appears whole
    while not self.ready.wait(.05):
      if self.networks.poll() is not None: raise RuntimeError('the GPU network did not start')
    program = Path(os.environ['MAP_DECODER'])   # inflate.sh is still compiling it, perhaps
    while not program.exists():
      if program.with_name('maps.failed').exists(): raise RuntimeError('the map decoder did not compile')
      time.sleep(.05)
    print(f'maps start, {time.time() - T0:.0f} s', flush=True)
    files = [self.work / 'maps.tcm', self.file, self.work / 'maps.lane', self.work / 'maps.q', self.link]
    self.decoder = subprocess.Popen([str(program), *map(str, files)], stdout=subprocess.DEVNULL)

  def get(self, a:int, b:int) -> np.ndarray:
    while os.path.getsize(self.file) < b * H * W:
      if self.decoder.poll() is not None and os.path.getsize(self.file) < b * H * W:
        raise RuntimeError(f'the map decoder stopped, code {self.decoder.returncode}')
      time.sleep(.02)
    return super().get(a, b)

  def finish(self):
    if self.decoder.wait(): raise RuntimeError(f'the map decoder failed, code {self.decoder.returncode}')
    print(f'maps decoded, {time.time() - T0:.0f} s', flush=True)
    # one float that differs from the encoder's makes all later maps nonsense, and with them the video. Then stop, rather than hand it over
    if zlib.crc32(np.memmap(self.file, np.uint8, 'r')) != MAPS_CRC:
      raise RuntimeError("wrong maps: this machine's arithmetic differs from the encoder's")
    self.networks.wait(120)
    for name in ('maps.tcm', 'maps.u8', 'maps.lane', 'maps.q'): (self.work / name).unlink(missing_ok=True)

  def close(self):
    self.networks.kill()
    self.link.unlink(missing_ok=True)

if __name__ == '__main__':   # the networks need minutes to warm up, so they start before torch is loaded here
  OUT = Path(sys.argv[2])
  OUT.mkdir(parents=True, exist_ok=True)
  MAPS = Maps(Path(sys.argv[3])) if len(sys.argv) > 3 else DecodedMaps(OUT)

import torch
from torch.nn import functional as F
import drawnet, dz_dither, dz_motion, packed

# in a thread of low priority: the map decoder is still busy and goes first
def in_background(work:Callable[[], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
  def lowered():
    try:
      os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 15)
    except OSError:
      pass
    return work()
  with ThreadPoolExecutor(1) as pool: return pool.submit(lowered).result()

def main(archive:Path, out:Path, maps:Maps):
  p = (archive / 'p').read_bytes()   # the size of the packed part, the lane part, the packed part, the map stream
  stream_at = 2 + LANE + struct.unpack_from('<H', p)[0]
  painter, motion, boxes, map_motion = packed.decode(p[2 + LANE:stream_at], drawnet.shapes())
  dev = torch.device('cuda')
  torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
  x = torch.from_numpy(motion.astype(np.float32) * dz_motion.STEPS).to(dev)
  planes = drawnet.position_planes(dev)
  dither = dz_dither.Dither(dev)
  maps.start(p[stream_at:], p[2:2 + LANE], map_motion)
  painted = torch.cuda.Event(blocking=True)

  weights = {k: torch.from_numpy(v).to(dev) for k, v in in_background(lambda: painter(maps.get(0, packed.MAPS))).items()}
  print(f'painter ready, {time.time() - T0:.0f} s', flush=True)

  raw = np.memmap(out / '0.raw', mode='w+', dtype=np.uint8, shape=(PAIRS, 2, FRAME_H, FRAME_W, 3))
  with torch.no_grad():
    for s in range(0, PAIRS, AT_ONCE):
      e = min(PAIRS, s + AT_ONCE)
      classes = torch.from_numpy(maps.get(s, e)).to(dev).long()
      second = dither.full(drawnet.draw(weights, classes, planes))
      shrunk = F.interpolate(second.float(), size=(H, W), mode='bilinear')
      light = torch.stack([dz_motion.boxes(boxes.get(i, ())) for i in range(s, e)]).to(dev)
      first = dither.fine(dz_motion.first_frame(shrunk, classes, x[s:e], light))
      both = torch.stack([first, second], 1).permute(0, 1, 3, 4, 2).contiguous()
      painted.record()   # sleeps until the GPU is done, where .cpu() alone would keep a processor busy that the map decoder needs
      painted.synchronize()
      raw[s:e] = both.cpu().numpy()

  maps.finish()
  raw.flush()
  print(f'done, {time.time() - T0:.0f} s', flush=True)

if __name__ == '__main__':
  try:
    main(Path(sys.argv[1]), OUT, MAPS)
  finally:
    MAPS.close()

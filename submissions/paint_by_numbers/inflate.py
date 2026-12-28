"""inflate.py <archive dir> <output dir> <map decoder>"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from archive import split, unpack_motion, unpack_net
from render import H, W, first_frame, to_camera

PAIRS = 600
BATCH = 8


def decode_maps(stream, decoder):
  with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    # each map is predicted from the two before it
    order = ''.join(f'{i} {max(i - 1, -1)} {max(i - 2, -1)}\n' for i in range(PAIRS))
    (tmp / 'stream').write_bytes(stream)
    (tmp / 'order.txt').write_text(order)
    subprocess.run([decoder, 'd', tmp / 'stream', tmp / 'order.txt', tmp / 'maps'], check=True)
    return np.fromfile(tmp / 'maps', np.uint8).reshape(PAIRS, H, W)


def pick_device():
  if torch.cuda.is_available():
    return torch.device('cuda')
  return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def main():
  archive_dir, out_dir, decoder = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
  net_blob, motion_blob, maps_blob = split((archive_dir / 'x').read_bytes())
  maps = decode_maps(maps_blob, decoder)

  device = pick_device()
  net = unpack_net(net_blob).to(device)
  move, patterns, mix = (part.to(device) for part in unpack_motion(motion_blob, PAIRS))

  out_dir.mkdir(parents=True, exist_ok=True)
  with open(out_dir / '0.raw', 'wb') as f, torch.inference_mode():
    for i in range(0, PAIRS, BATCH):
      second = net(torch.from_numpy(maps[i:i + BATCH]).to(device)).round()
      first = first_frame(second, move, patterns, mix[i:i + BATCH])
      frames = torch.stack([to_camera(first), to_camera(second)], 1)
      f.write(frames.byte().permute(0, 1, 3, 4, 2).cpu().numpy().tobytes())


if __name__ == '__main__':
  main()

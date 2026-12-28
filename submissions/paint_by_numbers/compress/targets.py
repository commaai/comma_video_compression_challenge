"""targets.py <work dir>: save what the scorer's two models see in the original video."""
import sys
from pathlib import Path

from common import REPO, pick_device
import av
import numpy as np
import torch

from frame_utils import yuv420_to_rgb
from modules import DistortionNet, posenet_sd_path, segnet_sd_path

BATCH = 8  # pairs of frames


@torch.inference_mode()
def look(net, frames, device):
  pairs = torch.from_numpy(np.stack(frames)).to(device).unflatten(0, (-1, 2)).permute(0, 1, 4, 2, 3).float()
  classes = net.segnet(net.segnet.preprocess_input(pairs)).argmax(1)
  motion = net.posenet(net.posenet.preprocess_input(pairs))['pose'][:, :6]
  return classes.byte().cpu().numpy(), motion.float().cpu().numpy()


def main():
  work = Path(sys.argv[1])
  device = pick_device()
  net = DistortionNet().eval().to(device)
  net.load_state_dicts(posenet_sd_path, segnet_sd_path, device)

  results, frames = [], []
  with av.open(str(REPO / 'videos/0.mkv')) as video:
    for frame in video.decode(video=0):
      frames.append(np.asarray(yuv420_to_rgb(frame)))
      if len(frames) == 2 * BATCH:
        results.append(look(net, frames, device))
        frames = []
  if frames:
    results.append(look(net, frames, device))

  maps, motion = (np.concatenate(part) for part in zip(*results))
  np.savez(work / 'targets.npz', maps=maps, motion=motion)
  maps.tofile(work / 'maps.u8')
  print('class maps', maps.shape, 'motion', motion.shape)


if __name__ == '__main__':
  main()

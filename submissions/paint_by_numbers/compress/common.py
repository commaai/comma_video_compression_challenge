"""Paths and helpers shared by the compression scripts."""
import sys
from pathlib import Path

ENTRY = Path(__file__).resolve().parents[1]
REPO = ENTRY.parents[1]
sys.path[:0] = [str(REPO), str(ENTRY)]

import torch
from torch.nn import functional as F

VIDEO_BYTES = 37545489
PAIRS = 600


def pick_device():
  if torch.cuda.is_available():
    return torch.device('cuda')
  return torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


def straight_round(x):
  """Rounds, but lets gradients pass as if it had not."""
  return x + (x.round() - x).detach()


def yuv6(rgb):
  """comma's rgb_to_yuv6 without the in-place steps, so that gradients pass."""
  r, g, b = rgb.unbind(1)
  y = (r * .299 + g * .587 + b * .114).clamp(0, 255)
  u = ((b - y) / 1.772 + 128).clamp(0, 255)
  v = ((r - y) / 1.402 + 128).clamp(0, 255)
  return torch.stack([y[:, 0::2, 0::2], y[:, 1::2, 0::2], y[:, 0::2, 1::2], y[:, 1::2, 1::2],
                      F.avg_pool2d(u, 2), F.avg_pool2d(v, 2)], 1)

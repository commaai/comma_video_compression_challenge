"""The archive holds one file: two lengths, then renderer weights, motion and class maps."""
import struct

import numpy as np
import torch

from pack import Coder, code_weights
from render import GRID_H, GRID_W, KNOBS, PATTERNS, Renderer

MOVE_STEP = 2.0 ** -12
PATTERN_STEP = 8.0  # grey levels
MIX_STEP = 2.0 ** -7


def shapes(net):
  return [(name, tuple(p.shape)) for name, p in net.named_parameters()]


def pack_net(ints, log_steps):
  """ints: rounded weights per layer. log_steps: log2 of each layer's rounding step."""
  layers = shapes(Renderer())
  header = b''.join(struct.pack('<h', round(log_steps[name] * 1024)) for name, _ in layers)
  coder = Coder()
  code_weights(coder, layers, ints)
  return header + coder.finish()


def unpack_net(blob):
  net = Renderer()
  layers = shapes(net)
  header = 2 * len(layers)
  log_steps = struct.unpack(f'<{len(layers)}h', blob[:header])
  ints = code_weights(Coder(blob[header:]), layers)
  weights = {}
  for (name, shape), log_step in zip(layers, log_steps):
    weights[name] = torch.tensor(ints[name], dtype=torch.float32).view(shape) * 2.0 ** (log_step / 1024)
  net.load_state_dict(weights)
  return net.eval().requires_grad_(False)


def code_patterns(coder, patterns=None):
  """Small color pictures. Next to large values, large values are expected."""
  q = np.zeros((PATTERNS + 1, 3, GRID_H, GRID_W), np.int64) if patterns is None else patterns
  for m, c, y, x in np.ndindex(q.shape):
    nearby = (abs(q[m, c, y, x - 1]) if x else 0) + (abs(q[m, c, y - 1, x]) if y else 0) + (abs(q[m, c - 1, y, x]) if c else 0)
    context = ('pattern', c > 0, min(6, int(nearby).bit_length()))
    value = coder.number(context, None if patterns is None else int(q[m, c, y, x]))
    if patterns is None:
      q[m, c, y, x] = value
  return q


def code_mix(coder, pairs, mix=None):
  """How much of each pattern goes into each pair, stored as the change since the previous pair."""
  q = np.zeros((pairs, PATTERNS), np.int64) if mix is None else mix
  for j in range(PATTERNS):
    previous = 0
    for i in range(pairs):
      change = coder.number(('mix', j), None if mix is None else int(q[i, j]) - previous)
      if mix is None:
        q[i, j] = previous + change
      previous = int(q[i, j])
  return q


def pack_motion(move, patterns, mix):
  """All three as whole numbers, in units of MOVE_STEP, PATTERN_STEP and MIX_STEP."""
  coder = Coder()
  code_patterns(coder, patterns)
  code_mix(coder, len(mix), mix)
  return struct.pack(f'<{KNOBS}h', *move) + coder.finish()


def unpack_motion(blob, pairs):
  """The fixed warp, the patterns and the mixing numbers, ready for first_frame."""
  move = torch.tensor(struct.unpack_from(f'<{KNOBS}h', blob), dtype=torch.float32) * MOVE_STEP
  coder = Coder(blob[2 * KNOBS:])
  patterns = torch.from_numpy(code_patterns(coder)).float() * PATTERN_STEP
  mix = torch.from_numpy(code_mix(coder, pairs)).float() * MIX_STEP
  return move, patterns, mix


def join(net, motion, maps):
  return struct.pack('<HH', len(net), len(motion)) + net + motion + maps


def split(blob):
  net_size, motion_size = struct.unpack_from('<HH', blob)
  motion_start = 4 + net_size
  maps_start = motion_start + motion_size
  return blob[4:motion_start], blob[motion_start:maps_start], blob[maps_start:]

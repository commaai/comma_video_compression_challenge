"""train_patterns.py <work dir>: train the color patterns that set the motion PoseNet sees.

Frame 2 comes from the finished renderer and stays as it is. Frame 1 is frame 2 moved by one fixed warp, plus
patterns[0], plus six more patterns scaled by six numbers per pair (the mix). Patterns and mix are trained together.
"""
import argparse
import math
from pathlib import Path

from common import PAIRS, VIDEO_BYTES, pick_device, straight_round, yuv6
import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from archive import MIX_STEP, MOVE_STEP, PATTERN_STEP, pack_motion, unpack_net
from modules import PoseNet, posenet_sd_path
from render import GRID_H, GRID_W, H, KNOBS, PATTERNS, W, warp

# The fixed warp, in units of MOVE_STEP. It is the median of warps fitted to each pair on its own.
MOVE = [-143, 633, 7934, -52, 90, -238, 200, -904]
BATCH = 12

# epochs: passes over all pairs. step: patterns are rounded to multiples of this, 0 for no rounding.
# size: how much the size of the patterns counts. balanced: share of the stage where all six motion numbers
# count equally. After that they count as in the score, where forward speed is by far the largest.
STAGES = [
  dict(epochs=135, step=0, size=0, rate=1.0, mix_rate=0.03, balanced=0.5),
  dict(epochs=58, step=2, size=1, rate=0.6, mix_rate=0.02, balanced=0.15),
  dict(epochs=55, step=4, size=3, rate=0.5, mix_rate=0.01, balanced=0),
  dict(epochs=58, step=PATTERN_STEP, size=5, rate=0.5, mix_rate=0.01, balanced=0),
]


class Motion:
  """Everything that stays fixed: both models, frame 2, the moved frame and the motion we want."""

  def __init__(self, work, device):
    data = np.load(work / 'targets.npz')
    self.device = device
    self.target = torch.from_numpy(data['motion']).to(device)
    self.posenet = PoseNet().eval().to(device).requires_grad_(False)
    self.posenet.load_state_dict(load_file(posenet_sd_path, device=str(device)))
    net = unpack_net((work / 'renderer.bin').read_bytes()).to(device)
    move = (torch.tensor(MOVE) * MOVE_STEP).to(device)
    second, moved = [], []
    with torch.no_grad():
      for maps in torch.from_numpy(data['maps']).split(BATCH):
        frame = net(maps.to(device)).round()
        second.append(frame.byte())
        moved.append(warp(frame, move.expand(len(frame), KNOBS)).round().byte())
    self.second, self.moved = torch.cat(second), torch.cat(moved)

  def error(self, patterns, mix, chosen):
    """Six motion errors for each chosen pair. mix has one row per chosen pair."""
    color = patterns[0] + torch.einsum('bm,mchw->bchw', mix, patterns[1:])
    color = F.interpolate(color, size=(H, W), mode='bilinear', align_corners=False)
    first = straight_round((self.moved[chosen].float() + color).clamp(0, 255))
    seen = self.posenet(torch.cat([yuv6(first), yuv6(self.second[chosen].float())], 1))['pose'][:, :6]
    return seen - self.target[chosen]

  @torch.no_grad()
  def all_errors(self, patterns, mix):
    parts = torch.arange(PAIRS, device=self.device).split(2 * BATCH)
    return torch.cat([self.error(patterns, mix[part], part) for part in parts])


class MixOptimizer:
  """Adam with separate averages per pair, because only the pairs in a batch may move."""

  def __init__(self, mix):
    self.mix = mix
    self.mean, self.square = torch.zeros_like(mix), torch.zeros_like(mix)
    self.count = torch.zeros(len(mix), 1, device=mix.device)

  def step(self, chosen, grad, rate):
    self.count[chosen] += 1
    self.mean[chosen] = 0.8 * self.mean[chosen] + 0.2 * grad
    self.square[chosen] = 0.95 * self.square[chosen] + 0.05 * grad ** 2
    count = self.count[chosen]
    mean, square = self.mean[chosen] / (1 - 0.8 ** count), self.square[chosen] / (1 - 0.95 ** count)
    self.mix[chosen] -= rate * mean / (square.sqrt() + 1e-9)


def round_to(patterns, step):
  return straight_round(patterns / step) * step if step else patterns


def train(motion, patterns, mix, stage):
  patterns = patterns.clone().requires_grad_(True)
  optimizer = torch.optim.Adam([patterns], betas=(0.9, 0.99))
  mix_optimizer = MixOptimizer(mix)
  spread = motion.target.std(0)
  batches = PAIRS // BATCH
  total = stage['epochs'] * batches
  for i in range(total):
    if i % batches == 0:
      order = torch.randperm(PAIRS, device=motion.device)
    done = i / total
    slow = min(1, (i + 1) / 30) * (0.5 * (1 + math.cos(math.pi * done)) + 0.01)
    optimizer.param_groups[0]['lr'] = stage['rate'] * slow

    chosen = order[i % batches * BATCH:][:BATCH]
    part = mix[chosen].requires_grad_(True)
    error = motion.error(round_to(patterns, stage['step']), part, chosen)
    # weights slide from 1 / spread (all six numbers equal) to 30 (the same for all, as in the score)
    slide = max(0, (done - stage['balanced']) / (1 - stage['balanced']))
    weighted = ((error * spread ** (slide - 1) * 30 ** slide) ** 2).mean(1)
    if done < 0.3:
      loss = (weighted / (1 + weighted.detach())).mean()  # pairs that are far off must not drown out the others
    else:
      loss = (weighted + 1e-3).sqrt().mean()
    loss = loss * (0.03 if done < stage['balanced'] else 0.105)  # about the same scale as the score
    if stage['size']:
      bits = torch.log2(1 + 2 * (patterns / stage['step']).abs()).sum()
      loss = loss + stage['size'] * 25 * bits / 8 / VIDEO_BYTES

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    mix_optimizer.step(chosen, part.grad, stage['mix_rate'] * slow)
  return round_to(patterns.detach(), stage['step']), patterns.detach()


def solve_mix(motion, patterns, mix, rounds):
  """Newton steps on the mix alone. Each pair takes a step only if it helps."""
  error = motion.all_errors(patterns, mix)
  identity = torch.eye(6, dtype=torch.float64)
  for _ in range(rounds):
    slopes = []
    for chosen in torch.arange(PAIRS, device=motion.device).split(BATCH):
      part = mix[chosen].requires_grad_(True)
      out = motion.error(patterns, part, chosen)
      rows = [torch.autograd.grad(out[:, j].sum(), part, retain_graph=j < 5)[0] for j in range(6)]
      slopes.append(torch.stack(rows, 1))
    slopes = torch.cat(slopes).cpu().double()
    wanted = error.cpu().double()[..., None]
    for damping in (1e-6, 1e-4, 1e-2):
      step = slopes.mT @ torch.linalg.solve(slopes @ slopes.mT + damping * identity, wanted)
      trial = mix - step[..., 0].float().to(motion.device).clamp(-1, 1)
      mix, error = keep_better(motion, patterns, mix, error, trial)
  return mix


def keep_better(motion, patterns, mix, error, trial):
  trial_error = motion.all_errors(patterns, trial)
  better = (trial_error ** 2).mean(1, keepdim=True) < (error ** 2).mean(1, keepdim=True)
  return torch.where(better, trial, mix), torch.where(better, trial_error, error)


def round_mix(motion, patterns, mix, rounds=24):
  """Round the mix to MIX_STEP, then try small random changes and keep those that help."""
  mix = (mix / MIX_STEP).round() * MIX_STEP
  error = motion.all_errors(patterns, mix)
  for _ in range(rounds):
    change = torch.randint(-1, 2, mix.shape, device=mix.device) * (torch.rand_like(mix) < 0.5) * MIX_STEP
    mix, error = keep_better(motion, patterns, mix, error, mix + change)
  return mix, error


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('work', type=Path)
  parser.add_argument('--quick', type=float, default=1, help='scale all epochs by this, for testing')
  args = parser.parse_args()
  torch.manual_seed(0)
  device = pick_device()
  motion = Motion(args.work, device)

  patterns = torch.randn(PATTERNS + 1, 3, GRID_H, GRID_W, device=device) * 3
  mix = (motion.target - motion.target.mean(0)) / motion.target.std(0)  # pattern 1 starts out steering speed, and so on
  for number, stage in enumerate(STAGES, 1):
    stage = {**stage, 'epochs': max(1, round(stage['epochs'] * args.quick))}
    rounded, patterns = train(motion, patterns, mix, stage)
    mix = solve_mix(motion, rounded, mix, rounds=5 if number == len(STAGES) else 2)
    print(f'stage {number}: squared motion error {(motion.all_errors(rounded, mix) ** 2).mean():.2e}', flush=True)

  mix, error = round_mix(motion, rounded, mix)
  whole = lambda x, step: (x / step).round().long().cpu().numpy()
  blob = pack_motion(MOVE, whole(rounded, PATTERN_STEP), whole(mix, MIX_STEP))
  (args.work / 'motion.bin').write_bytes(blob)
  squared = (error ** 2).mean().item()
  print(f'{len(blob)} bytes, squared motion error {squared:.2e}, share of the score {math.sqrt(10 * squared) + 25 * len(blob) / VIDEO_BYTES:.4f}')


if __name__ == '__main__':
  main()

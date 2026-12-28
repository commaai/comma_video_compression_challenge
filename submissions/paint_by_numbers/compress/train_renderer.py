"""train_renderer.py <work dir>: train the small network that paints each class map.

It learns to make SegNet see the map it was given. First with plain weights, then with rounded ones, because the
rounded weights are what goes into the file. Progress is saved, so running the same command again continues.
"""
import argparse
import math
import time
from pathlib import Path

from common import VIDEO_BYTES, pick_device, straight_round
import numpy as np
import torch
from safetensors.torch import load_file
from torch.func import functional_call
from torch.nn import functional as F

from archive import pack_net
from modules import SegNet, segnet_sd_path
from render import Renderer

parser = argparse.ArgumentParser()
parser.add_argument('work', type=Path)
parser.add_argument('--minutes', type=float, default=85)
parser.add_argument('--batch', type=int, default=8)
parser.add_argument('--lr', type=float, default=3e-3)
parser.add_argument('--plain', type=float, default=0.3, help='share of the time spent before rounding starts')
args = parser.parse_args()

checkpoint = args.work / 'renderer.pt'
device = pick_device()
cuda = device.type == 'cuda'
torch.manual_seed(0)
if cuda:
  torch.backends.cuda.matmul.allow_tf32 = True

segnet = SegNet().eval().to(device).requires_grad_(False)
segnet.load_state_dict(load_file(segnet_sd_path, device=str(device)))
if cuda:
  segnet = segnet.to(memory_format=torch.channels_last)
fast_segnet = torch.compile(segnet) if cuda else segnet
maps = torch.from_numpy(np.load(args.work / 'targets.npz')['maps']).to(device)

net = Renderer().to(device)
params = dict(net.named_parameters())
# each layer has its own rounding step, stored as a power of two and trained too
log_steps = {name: torch.nn.Parameter(torch.tensor(-5.5, device=device)) for name in params}
optimizer = torch.optim.Adam([
  {'params': list(params.values()), 'lr': args.lr},
  {'params': list(log_steps.values()), 'lr': args.lr},
], betas=(0.9, 0.99))

state = {'step': 0, 'spent': 0.0, 'best': 1e9}
if checkpoint.exists():
  saved = torch.load(checkpoint, map_location=device)
  net.load_state_dict(saved['net'])
  optimizer.load_state_dict(saved['optimizer'])
  for name in log_steps:
    log_steps[name].data.fill_(saved['log_steps'][name])
  state = saved['state']
  print('continuing at step', state['step'], flush=True)


def rounded():
  """Rounded weights that still pass gradients, and an estimate of their size in bits."""
  weights, bits = {}, 0
  for name, w in params.items():
    step = torch.exp2(log_steps[name])
    scaled = w / step
    weights[name] = straight_round(scaled) * step
    spread = scaled.abs().mean() + 0.3
    bits = bits + w.numel() * (torch.log2(2 * spread) + 1.4427)
  return weights, bits


def look(images):
  if cuda:
    images = images.contiguous(memory_format=torch.channels_last)
  with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cuda):
    return fast_segnet(images)


def packed():
  steps = {name: s.item() for name, s in log_steps.items()}
  # pack_net stores each step in units of 1/1024, so round the weights with exactly that step
  ints = {name: (w / 2 ** (round(steps[name] * 1024) / 1024)).round().long().flatten().tolist() for name, w in params.items()}
  return pack_net(ints, steps)


@torch.no_grad()
def wrong_share(every):
  """Exactly what the scorer counts, without the speed-ups used in training."""
  weights, _ = rounded()
  chosen = maps[::every]
  wrong = 0
  for i in range(0, len(chosen), 16):
    m = chosen[i:i + 16]
    wrong += (segnet(functional_call(net, weights, (m,)).round()).argmax(1) != m).sum().item()
  return wrong / chosen.numel()


def report():
  share, blob = wrong_share(4), packed()
  score = 100 * share + 25 * len(blob) / VIDEO_BYTES
  if state['spent'] / budget > args.plain and score < state['best']:
    state['best'] = score
    (args.work / 'renderer.bin').write_bytes(blob)
  torch.save({
    'net': net.state_dict(), 'optimizer': optimizer.state_dict(), 'state': state,
    'log_steps': {name: s.item() for name, s in log_steps.items()},
  }, checkpoint)
  print(f"{state['spent'] / 60:6.1f} min  step {state['step']:6d}  wrong {share:.6f}  {len(blob)} bytes  share of the score {score:.4f}", flush=True)


budget = args.minutes * 60
order = torch.randperm(len(maps), device=device)
last_report = 0.0
while state['spent'] < budget:
  began = time.time()
  done = state['spent'] / budget
  rounding = done >= args.plain
  lr = args.lr * min(1, (state['step'] + 1) / 200) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * done)))
  for group in optimizer.param_groups:
    group['lr'] = lr

  at = state['step'] * args.batch % len(maps)
  if at == 0:
    order = torch.randperm(len(maps), device=device)
  target = maps[order[at:at + args.batch]]
  weights, bits = rounded() if rounding else (params, torch.zeros((), device=device))
  # half precision is faster, but the last part has to match how the renderer really runs
  with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cuda and done < 0.7):
    image = functional_call(net, weights, (target,)).float()
  logits = look(straight_round(image)).float()

  # gap > 0 means the right class wins
  index = target[:, None].long()
  gap = logits.gather(1, index) - logits.scatter(1, index, -1e4).amax(1, keepdim=True)
  mistakes = torch.sigmoid(-gap * 4).mean()
  margin = F.softplus((1 - gap) * 3).mean()
  loss = 100 * (mistakes + 0.02 * margin) + 25 / VIDEO_BYTES / 8 * bits
  optimizer.zero_grad()
  loss.backward()
  torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
  optimizer.step()

  state['step'] += 1
  if state['step'] % 20 == 0:
    loss.item()  # wait for the GPU so the clock is right
  state['spent'] += time.time() - began
  if state['spent'] - last_report > 120:
    last_report = state['spent']
    report()
report()
print(f"finished, best share of the score {state['best']:.4f}")

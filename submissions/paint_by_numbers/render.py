"""Renderer: class map (384x512) -> image SegNet reads the same way, then up to camera size."""
import torch
from torch import nn
from torch.nn import functional as F

H, W = 384, 512  # what SegNet and PoseNet see
CAMERA_H, CAMERA_W = 874, 1164


class Block(nn.Module):
  def __init__(self, width, dilation):
    super().__init__()
    self.dw = nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width, bias=False)
    self.pw = nn.Conv2d(width, width, 1)

  def forward(self, x):
    return x + F.gelu(self.pw(self.dw(x)))


class Renderer(nn.Module):
  def __init__(self, width=48, dilations=(1, 2, 4, 1)):
    super().__init__()
    self.first = nn.Conv2d(9, width, 3, padding=1)
    self.blocks = nn.ModuleList(Block(width, d) for d in dilations)
    self.head = nn.Conv2d(width, 3, 3, padding=1)
    y, x = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing='ij')
    self.register_buffer('pos', torch.stack([x, y, x * x, y * y])[None], persistent=False)

  def forward(self, maps):
    classes = F.one_hot(maps.long(), 5).permute(0, 3, 1, 2).float()
    x = self.first(torch.cat([classes, self.pos.expand(len(maps), -1, -1, -1)], 1))
    for block in self.blocks:
      x = block(x)
    return torch.sigmoid(self.head(x)) * 255


def sample_index(small, big):
  """The two camera rows/columns that bilinear resizing reads for each small row/column."""
  center = (torch.arange(small, dtype=torch.float64) + 0.5) * big / small - 0.5
  first = center.floor().long().clamp(0, big - 1)
  return first, (first + 1).clamp(max=big - 1)


def to_camera(img):
  """Upsample so that the scorer's bilinear downsampling gives back round(img) exactly:
  the scale is above 2, so no camera pixel is read by two small pixels."""
  img = img.round().clamp(0, 255)
  big = F.interpolate(img, size=(CAMERA_H, CAMERA_W), mode='nearest')
  for rows in sample_index(H, CAMERA_H):
    for cols in sample_index(W, CAMERA_W):
      big[:, :, rows[:, None], cols[None, :]] = img
  return big


# Frame 1 is frame 2 moved by one fixed warp, plus a mix of trained color patterns. Only PoseNet looks at
# frame 1, so the patterns can be anything. How much of each pattern goes in sets the motion PoseNet sees.
KNOBS = 8
PATTERNS = 6
GRID_H, GRID_W = 24, 32


def bilinear(img, grid_x, grid_y):
  """Sample img at grid positions in -1..1. Same as grid_sample, but with gradients on every device."""
  px = (grid_x.clamp(-1, 1) + 1) / 2 * (W - 1)
  py = (grid_y.clamp(-1, 1) + 1) / 2 * (H - 1)
  x0 = px.detach().floor().clamp(max=W - 2)
  y0 = py.detach().floor().clamp(max=H - 2)
  fx, fy = (px - x0)[:, None], (py - y0)[:, None]
  corner, flat = (y0 * W + x0).long(), img.flatten(2)

  def at(offset):
    index = (corner + offset).flatten(1)[:, None].expand(-1, 3, -1)
    return flat.gather(2, index).view_as(img)

  top = at(0) * (1 - fx) + at(1) * fx
  bottom = at(W) * (1 - fx) + at(W + 1) * fx
  return top * (1 - fy) + bottom * fy


def warp(img, knobs):
  ys, xs = torch.linspace(-1, 1, H, device=img.device), torch.linspace(-1, 1, W, device=img.device)
  y, x = torch.meshgrid(ys, xs, indexing='ij')
  road = y.clamp(min=0) ** 2  # zero above the horizon, growing towards the car
  shift_x, shift_y, zoom, roll, spread, stretch, contrast, brightness = knobs[:, :, None, None].unbind(1)
  grid_x = x + 0.05 * (shift_x + zoom * x - roll * y + spread * x * road)
  grid_y = y + 0.05 * (shift_y + zoom * y + roll * x + stretch * road)
  moved = bilinear(img, grid_x, grid_y)
  return (moved * (1 + 0.1 * contrast[:, None]) + 10 * brightness[:, None]).clamp(0, 255)


def first_frame(second, move, patterns, mix):
  """move: 8 numbers for the fixed warp. patterns: the first is always added, the others are scaled by mix."""
  base = warp(second, move.expand(len(second), KNOBS)).round()
  color = patterns[0] + torch.einsum('bm,mchw->bchw', mix, patterns[1:])
  color = F.interpolate(color, size=(H, W), mode='bilinear', align_corners=False)
  return (base + color).clamp(0, 255).round()

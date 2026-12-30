"""Makes the first frame of a pair from the second: the picture is moved as the car's own motion would move it. Works at the size
of the class maps."""
from collections.abc import Iterable
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from sizes import H, W

FOCAL, CENTRE_X, HORIZON = 400.0, 256.0, 174.0   # the camera, in pixels
SHIFT = 20.0                                     # pixels a unit of roll ... far_zoom

# What one step of a pair's nine stored whole numbers is worth: zoom, roll, far_x, far_y, road_x, road_y, shear_x, shear_y, far_zoom.
# Far: everything that isn't road. The last three are 0 in most pairs
STEPS = np.array([4e-5, 0.00025, 0.001, 0.001, 0.002, 0.002, 0.008, 0.008, 0.008], np.float32)

BOX_SIZES = ((16, 128), (32, 64), (32, 128), (64, 64), (64, 128), (128, 32), (128, 64), (128, 128))   # heights and widths
BOX_LIGHT = (-70.0, -35.0, 35.0, 70.0)

def boxes(codes:Iterable[int]) -> Tensor:   # brighter or darker rectangles for a few first frames
  light = torch.zeros(H, W)
  for code in codes:   # where on a grid of 32 pixels, which size, how bright
    code, brightness = divmod(int(code), 4)
    code, size = divmod(code, 8)
    y, x = divmod(code, 16)
    h, w = BOX_SIZES[size]
    light[32 * y:32 * y + h, 32 * x:32 * x + w] += BOX_LIGHT[brightness]
  return light

def first_frame(second:Tensor, maps:Tensor, x:Tensor, light:Tensor) -> Tensor:
  """second: the second frame, shrunk; x: the pairs' nine numbers, times STEPS; light: from boxes()"""
  zoom, roll, far_x, far_y, road_x, road_y, shear_x, shear_y, far_zoom = x[:, :, None, None].unbind(1)
  v, u = torch.meshgrid(torch.arange(H, device=x.device) + 0.5, torch.arange(W, device=x.device) + 0.5, indexing='ij')
  du, dv = (u - CENTRE_X)[None], (v - HORIZON)[None]

  # the drive straight ahead: only what lies on the ground comes nearer, so nothing from the horizon up
  z = (1.0 + zoom * (dv / FOCAL).clamp_min(0.0)).clamp_min(0.001)

  # on top of it: roll, and shifts of the road and of all else, with a soft edge between them
  road = (maps <= 1).float()[:, None]
  for _ in range(2): road = F.avg_pool2d(F.pad(road, (2, 2, 2, 2), mode='replicate'), 5, 1)
  road = road[:, 0]
  far = 1.0 - road
  below = dv.clamp_min(0.0) / 50.0
  right = -roll * dv / 100.0 + far * (far_x + far_zoom * du / 100.0) + road * (road_x + shear_x * below)
  down = roll * du / 100.0 + far * (far_y + far_zoom * dv / 100.0) + road * (road_y + shear_y * below)
  from_u = du / z + CENTRE_X + SHIFT * right
  from_v = dv / z + HORIZON + SHIFT * down

  # the car's own hood doesn't move, and nothing is read from it: every column ends just above it
  hood = maps == 4
  no_hood = torch.full_like(hood[:, 0], H, dtype=torch.long)
  first_row = torch.where(hood.any(1), hood.float().argmax(1), no_hood).float()
  from_v = torch.minimum(from_v, (first_row - 1.5)[:, None, :])
  hood = hood[:, None].float()

  soft = F.avg_pool2d(F.pad(second, (1, 1, 1, 1), mode='replicate'), 3, 1)
  grid = torch.stack([from_u / W * 2 - 1, from_v / H * 2 - 1], -1)
  moved = F.grid_sample(soft, grid, mode='bilinear', padding_mode='border', align_corners=False)
  return hood * second + (1.0 - hood) * moved + light[:, None]

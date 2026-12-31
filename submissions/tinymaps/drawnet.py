"""The painter: a small network that turns a class map into a picture. The same weights for every map.

It works on blocks of 2 x 2 pixels with 64 channels: one layer that mixes a block's inputs, six blocks of a 3 x 3 filter for every
channel and a 64 x 64 matrix, one layer that gives the colours of a block's 4 pixels.
All six blocks share one matrix, and blocks 3 to 5 use the filters of blocks 0 to 2 again; each has its own offsets and gains."""
import torch
from torch import Tensor
from torch.nn import functional as F
from sizes import H, W

WIDTH = 64
SPACING = (1, 2, 4, 1, 2, 4)   # of the filters' taps, block by block
FILTERS = (0, 1, 2, 0, 1, 2)   # which filters each block uses

# Every layer's name in the archive and its shape, in the order they are stored. packed.py goes by parts of these names:
# 'free' says that a filter's sign is not fixed by convention. That works for one set of filters only, because all share a matrix
def shapes() -> list[tuple[str, tuple[int, ...]]]:
  w = WIDTH
  layers = [('mix.weight', (w, 20, 1, 1)),   # 4 classes at 4 pixels, 4 planes that tell the place
            ('first.bias', (w,)),
            ('blocks.0.dw.weight', (w, 1, 3, 3)),
            ('blocks.1.free.dw.weight', (w, 1, 3, 3)),
            ('blocks.2.free.dw.weight', (w, 1, 3, 3)),
            ('blocks.0.pw.weight', (w, w, 1, 1))]
  for i in range(len(SPACING)): layers += [(f'blocks.{i}.pw.bias', (w,)), (f'blocks.{i}.gain', (w,))]
  return layers + [('head.one', (w, 12, 1, 1)), ('head.bias', (12,))]   # 3 colours at 4 pixels

def position_planes(dev:torch.device) -> Tensor:   # across, down, and their squares, each about -1.75 to 1.75
  y, x = torch.meshgrid(torch.linspace(-1.0, 1.0, H), torch.linspace(-1.0, 1.0, W), indexing='ij')
  planes = [x * 1.75, y * 1.75, (x.square() - 1 / 3) * 3.375, (y.square() - 1 / 3) * 3.375]
  return torch.stack(planes)[None].to(dev)

def draw(p:dict[str, Tensor], maps:Tensor, planes:Tensor) -> Tensor:   # p: weights by name; maps: n x H x W classes -> n x 3 x H x W, 0 to 255
  n, h, w = len(maps), H // 2, W // 2
  classes = F.one_hot(maps, 5).permute(0, 3, 1, 2)[:, 1:].to(planes.dtype)   # class 0, road, is all zeros
  classes = classes.reshape(n, 4, h, 2, w, 2).permute(0, 3, 5, 1, 2, 4).reshape(n, 16, h, w)
  place = F.avg_pool2d(planes, 2).expand(n, -1, -1, -1)

  x = F.conv2d(torch.cat([classes, place], 1), p['mix.weight'])
  x = x + p['first.bias'][None, :, None, None]
  filters = [p['blocks.0.dw.weight'], p['blocks.1.free.dw.weight'], p['blocks.2.free.dw.weight']]
  for i, d in enumerate(SPACING):
    y = F.conv2d(x, filters[FILTERS[i]], padding=d, dilation=d, groups=WIDTH)
    y = F.gelu(F.conv2d(y, p['blocks.0.pw.weight'], p[f'blocks.{i}.pw.bias']))
    x = x + y * (1 + p[f'blocks.{i}.gain'])[None, :, None, None]
  colours = torch.sigmoid(F.conv2d(F.gelu(x), p['head.one'].transpose(0, 1), p['head.bias'])) * 255.0
  return colours.reshape(n, 2, 2, 3, h, w).permute(0, 3, 4, 1, 5, 2).reshape(n, 3, H, W)

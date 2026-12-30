"""Made-up road clips as class maps, which the networks train on before the first real map: a flat road that bends, solid and
dashed lines, vehicles, the car's own hood, and edges that jitter as a segmentation network's do.
The camera's centre column and the range of the horizon match the video. The other numbers were set by hand.

Every random number comes from numpy's PCG64, which is exact everywhere, and the drawing is elementwise torch in double precision.
Encoder and decoder draw the same clips only if every draw comes in the same order: don't move, add or drop one."""
import math
import numpy as np
import torch
from numpy.random import Generator
from torch import Tensor
from sizes import H, W

FOCAL, CENTRE_X = 400., 262.
SQRT2 = math.sqrt(2)

SPEED = 2., 3.6                 # metres a map
LANES = 3, 7
LANE_WIDTH = 3.7
LINE_WIDTH = .12, .2
DASH_PERIOD = 12.2              # metres from dash to dash
WEAR = .25                      # how much the dashes differ in strength
CARS = 6
ONCOMING = .2                   # share of vehicles that come towards us

# lines as the segmentation network would see them: their true width, blurred by BLUR pixels, against a noisy threshold
BLUR, THRESHOLD, THRESHOLD_NOISE = .6, .3, .3
NOISE_STAYS = .5                # share of that noise that stays from map to map

# jitter of the edges, in pixels or so
LINE_JITTER = .3                # of the lines' edges, against the others'
SLOW, MEDIUM, FINE = .3, .35, .25   # stays for some maps; new on every map; new and finer
WHOLE_DOWN, WHOLE_ACROSS = .25, .5  # of large areas together
HOOD_NEW, HOOD_SLOW, HOOD_FINE = .6, .35, .1

def between(rng:Generator, a:float, b:float) -> float: return a + (b - a) * rng.random()

def bell(rng:Generator, *shape:int) -> np.ndarray:   # about normal, size 1: the sum of six even draws
  return (rng.random((*shape, 6)).sum(-1) - 3) * SQRT2

def smooth_field(rng:Generator, dev:str, grid_y:int, grid_x:int, n:int) -> Tensor:   # n random fields of H x W, about normal, from knots so far apart
  knots = torch.from_numpy(rng.random((n, H // grid_y + 3, W // grid_x + 3, 6)).sum(3) - 3).to(dev) * SQRT2
  y = (torch.arange(H, device=dev, dtype=torch.float64) + .5) / grid_y
  x = (torch.arange(W, device=dev, dtype=torch.float64) + .5) / grid_x
  iy, ix = y.long(), x.long()

  def ease(f:Tensor) -> Tensor: return f * f * (3 - 2 * f)

  fy, fx = ease(y - iy)[:, None], ease(x - ix)[None]
  above = knots[:, iy][:, :, ix] * (1 - fx) + knots[:, iy][:, :, ix + 1] * fx
  below = knots[:, iy + 1][:, :, ix] * (1 - fx) + knots[:, iy + 1][:, :, ix + 1] * fx
  return (above * (1 - fy) + below * fy) * 1.35

class Drive:   # the camera's path, map by map
  def __init__(self, rng:Generator, n:int):
    self.height = 1.1 + .5 * rng.random()
    speed = self.speed = between(rng, *SPEED)
    self.step, self.horizon, self.yaw, self.side, self.roll, self.bend = (np.empty(n) for _ in range(6))
    v = speed
    horizon = 168 + 14 * rng.random()
    pitch = pitch_speed = yaw = yaw_speed = drift = side = 0.
    bend = bell(rng) * 1.2e-4
    next_bend = bend
    for t in range(n):
      v += .02 * float(bell(rng)) + .02 * (speed - v)
      self.step[t] = v
      pitch_speed = .5 * pitch_speed + .55 * float(bell(rng)) - .15 * pitch
      pitch += pitch_speed
      self.horizon[t] = horizon + pitch
      yaw_speed = .85 * yaw_speed + .0006 * float(bell(rng)) - .02 * yaw
      yaw += yaw_speed
      self.yaw[t] = yaw
      drift = .9 * drift + .05 * float(bell(rng))
      side = .98 * side + .1 * drift
      self.side[t] = side
      self.roll[t] = (self.roll[t - 1] * .8 if t else 0.) + .0012 * float(bell(rng))
      if rng.random() < .02: next_bend = float(bell(rng)) * 1.5e-4
      bend = bend + .06 * (next_bend - bend)
      self.bend[t] = bend
    self.way = np.cumsum(self.step)

  def as_map_motion(self, rng:Generator, n:int) -> np.ndarray:   # columns: zoom, horizon, horizon one map ago, sideways, roll
    def change(a:np.ndarray) -> np.ndarray: return np.diff(a, prepend=a[0])
    motion = np.zeros((n, 5))
    motion[:, 0] = self.step / (FOCAL * self.height)
    motion[:, 1] = self.horizon
    motion[:, 2] = np.concatenate([self.horizon[:1], self.horizon[:-1]])
    motion[:, 3] = -FOCAL * change(self.yaw) - FOCAL * self.bend * self.step
    motion[:, 4] = change(self.roll) + change(self.side) / self.height * .6
    for _ in range(3): bell(rng, n)   # NOTE: not used: once errors added to the motion. The next clip's draws come after them
    return motion

class Road:
  def __init__(self, rng:Generator, dev:str):
    lanes = LANES[0] + int(rng.random() * (LANES[1] - LANES[0] + 1))
    self.lanes = lanes
    self.left = -(.5 + int(rng.random() * lanes)) * LANE_WIDTH + .4 * float(bell(rng))
    self.lines = [self.left + LANE_WIDTH * i for i in range(lanes + 1)]
    self.line_width = between(rng, *LINE_WIDTH)
    self.dash = 3. + 1.2 * rng.random()
    self.phase = rng.random(lanes + 1) * (rng.random() < .5) * DASH_PERIOD
    self.edge_left = self.lines[0] - .4 - 3 * rng.random()
    self.edge_right = self.lines[-1] + .4 + 3.5 * rng.random()
    rng.random(lanes - 1)   # NOTE: not used: once a chance for solid lines inside
    self.solid = [True] + [False] * (lanes - 1) + [True]
    self.missing = rng.random(lanes + 1) < .1
    self.strength = torch.from_numpy(1 + WEAR * bell(rng, lanes + 1, 512)).to(dev)   # of every dash, or of every 12 m of a solid line

class Vehicle:   # rounded, with bumps of its own
  def __init__(self, rng:Generator, road:Road):
    lane = int(rng.random() * (road.lanes + 1)) if rng.random() < .8 else -1 - int(rng.random() * 2)
    self.speed = (rng.random() - .55) * .8   # over ours
    self.distance = 6 + 110 * rng.random() ** 1.5
    self.side = road.left + LANE_WIDTH * (lane + .5) + .3 * float(bell(rng))
    self.width = .85 + .35 * rng.random()   # half of it
    self.height = 1.35 + 1.3 * rng.random() ** 3
    rng.random()   # NOTE: not used, but the later draws have to stay the same
    self.squareness = 2.2 + 2.5 * rng.random()
    self.clearance = .04 + .12 * rng.random()
    self.bumps = .035 * bell(rng, 6)
    self.bump_phase = 6.28 * rng.random(6)
    self.oncoming = rng.random() < ONCOMING

  def turn_around(self, rng:Generator, road:Road, our_speed:float):
    self.speed = -(1.8 + .4 * rng.random()) * our_speed
    self.side = road.lines[0] - 3. - 14 * rng.random()
    self.distance = 20 + 120 * rng.random()

  def move(self, rng:Generator) -> bool:   # -> is it to be seen?
    self.distance += self.speed
    if 4 <= self.distance <= 150: return True
    if self.oncoming:
      self.distance = 60 + 90 * rng.random()
    else:
      self.distance = 8 + 120 * rng.random()
      self.speed = (rng.random() - .55) * .8
    return False

  def shape(self, x:Tensor, y:Tensor, drive:Drive, t:int) -> Tensor:   # -> mask
    z = self.distance
    centre = CENTRE_X + (self.side - drive.side[t] - drive.yaw[t] * z + drive.bend[t] * z * z / 2) * FOCAL / z
    ground = drive.horizon[t] + FOCAL * drive.height / z
    up = (ground - y) / (self.height * FOCAL / z)   # 0 at the ground, 1 at the roof
    across = (x - centre) / (self.width * FOCAL / z)   # -1 to 1

    def bumpy(at:Tensor, first:int) -> Tensor:   # sum() starts from 0, term after term
      return 1 + sum(float(self.bumps[first + k]) * torch.sin((k + 1) * 3.14159 * at + float(self.bump_phase[first + k])) for k in range(3))

    across = across * bumpy(up, 0)
    up = up * bumpy(across, 3)
    top = ((up - .35) / .65).clamp(min=0)
    inside = top ** 2.4 + across.abs() ** (self.squareness + 1.5) < 1
    underside = self.clearance * (1 - (across / .8).abs() ** 5) + .12 * ((across.abs() - .8).clamp(min=0) / .2) ** 2
    return inside & (up > underside)

def edge_blur(inner:Tensor, outer:Tensor) -> Tensor:   # how much of a blurred bar covers a pixel
  r = SQRT2 * BLUR
  return .5 * (torch.erf(inner / r) + torch.erf(outer / r))

def line_paint(road:Road, X:Tensor, Z:Tensor, drive:Drive, t:int, dev:str) -> Tensor:
  """How strongly each pixel is covered by lane paint. X, Z: where it lies on the road, sideways and ahead"""
  seen_way = drive.way[t] + Z
  pixels = FOCAL / Z   # a metre, at that distance
  best = torch.zeros((H, W), dtype=torch.float64, device=dev)
  for i, line in enumerate(road.lines):
    if road.missing[i]: continue
    slant = (line - drive.side[t]) / drive.height
    g = 1 / math.sqrt(1 + slant * slant)
    off = (X - line).abs() * pixels * g
    half = road.line_width * (1.25 if road.solid[i] else 1.) / 2 * pixels * g
    cover = edge_blur(half - off, half + off)
    u = seen_way + road.phase[i]
    strength = road.strength[i][torch.div(u, DASH_PERIOD, rounding_mode='floor').long().clamp(0, 511)]
    along = 1.
    if not road.solid[i]:
      pixels_along = FOCAL * drive.height / (Z * Z) / g
      b = torch.remainder(u, DASH_PERIOD) - road.dash / 2
      b = torch.where(b > DASH_PERIOD / 2, b - DASH_PERIOD, b) * pixels_along
      half = road.dash / 2 * pixels_along
      along = edge_blur(half - b, half + b)
    best = torch.maximum(best, cover * along * strength)
  return best

def clip(rng:Generator, n:int, dev:str, jitter:float) -> tuple[Tensor, np.ndarray]:   # -> n maps (n x H x W) and their motion numbers
  drive = Drive(rng, n)
  road = Road(rng, dev)
  vehicles = [Vehicle(rng, road) for _ in range(int(rng.random() * CARS) + 1)]
  for v in vehicles:
    if v.oncoming: v.turn_around(rng, road, drive.speed)

  yy = torch.arange(H, device=dev, dtype=torch.float64)[:, None] + .5
  xx = torch.arange(W, device=dev, dtype=torch.float64)[None] + .5
  top, curve, middle, wave = 278 + 12 * rng.random(), 5 + 9 * rng.random(), .3 + .4 * rng.random(), 2 * float(bell(rng))
  hood = top + curve * (2 * (xx / W - middle)) ** 2 + wave * torch.sin(xx / 75 + 6 * rng.random())
  skyline = smooth_field(rng, dev, 24, 40, 1)[0] * 1.2
  slow = smooth_field(rng, dev, 12, 28, 2) * SLOW
  hood_slow = smooth_field(rng, dev, 400, 60, 1)[0, :1]
  noise = smooth_field(rng, dev, 6, 12, 1)[0]
  maps = torch.empty((n, H, W), dtype=torch.uint8, device=dev)

  for t in range(n):
    slow = .9 * slow + .436 * SLOW * smooth_field(rng, dev, 12, 28, 2)
    medium = smooth_field(rng, dev, 8, 14, 2)
    fine = smooth_field(rng, dev, 4, 6, 2)
    edges = (slow + MEDIUM * medium + FINE * fine) * jitter
    whole = smooth_field(rng, dev, 40, 100, 2)
    noise = NOISE_STAYS * noise + math.sqrt(1 - NOISE_STAYS ** 2) * smooth_field(rng, dev, 6, 12, 1)[0]

    # where every pixel looks, the edges moved by so much of the jitter -> its place in the picture, rows below the horizon,
    # distance ahead, place across the road
    def look(amount:float) -> tuple[Tensor, ...]:
      y, x = yy + edges[0] * .6 * amount, xx + edges[1] * .8 * amount
      y, x = y + whole[0] * WHOLE_DOWN, x + whole[1] * WHOLE_ACROSS
      f, c = y - drive.horizon[t], x - CENTRE_X
      f, c = f - drive.roll[t] * c, c + drive.roll[t] * f
      down = f.clamp(min=.35)
      Z = FOCAL * drive.height / down
      return y, x, f, Z, c * drive.height / down + drive.side[t] + drive.yaw[t] * Z - drive.bend[t] * Z * Z / 2

    y, x, f, _, X = look(1.)
    on_road = (f > 1.2 + .5 * skyline) & (X > road.edge_left) & (X < road.edge_right)
    m = torch.where(on_road, 0, 2)
    _, _, _, Z, X = look(LINE_JITTER)
    paint = line_paint(road, X, Z, drive, t, dev)
    m = torch.where(on_road & (paint > THRESHOLD * torch.exp(THRESHOLD_NOISE * noise)), 1, m)
    for v in sorted(vehicles, key=lambda v: -v.distance):
      if v.move(rng): m = torch.where(v.shape(x, y, drive, t), 3, m)
    hood_slow = .9 * hood_slow + .436 * smooth_field(rng, dev, 400, 60, 1)[0, :1]
    hood_edge = HOOD_NEW * smooth_field(rng, dev, 400, 60, 1)[0, :1] + HOOD_SLOW * hood_slow + HOOD_FINE * fine[0]
    m = torch.where(yy > hood + hood_edge, 4, m)
    maps[t] = m.byte()
  return maps, drive.as_map_motion(rng, n)

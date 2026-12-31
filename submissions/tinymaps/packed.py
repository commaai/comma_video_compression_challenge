"""The packed part of the archive: motion numbers, brightness boxes, map motion, and the painter's weights.

Every number is read with a range decoder. Its table of chances comes from several predictors at once, weighted by how well each has done so far:
the decoder repeats step by step what the encoder did, and both learn from every number as it becomes known.

All sums here are written so that every machine gets the same bits: elementwise + - * / sqrt on doubles and integers, sums added one after the other.
No numpy sum(), dot, exp or log, whose order or last bit differs between machines and versions. The last bit matters: one other
table entry and everything after it is nonsense."""
import functools, math, operator
from collections.abc import Callable, Iterable, Iterator
import numpy as np
from sizes import PAIRS

BITS = 24
ONE = 1 << BITS   # chances are whole numbers that add up to this
EVEN = 2e-4       # this share of every table is spread evenly, so that no value is impossible
LN2, SQRT_HALF = 0.6931471805599453, 0.7071067811865476

# ---- small tools

def add_up(values:Iterable[float], start:float=0.0) -> float:   # NOTE: one after the other. Not sum(): since Python 3.12 that corrects its rounding
  return functools.reduce(operator.add, values, start)

# numpy's and the C library's own ln and exp may differ in the last bit from one machine to the next.
# These use + - * / alone. The order of the sums is part of the format.
def ln(x:float) -> float:
  m, e = math.frexp(x)
  if m < SQRT_HALF:
    m *= 2
    e -= 1
  z = (m - 1) / (m + 1)   # ln(m) = 2 * (z + z^3 / 3 + z^5 / 5 + ...)
  z2 = z * z
  s = 0.0
  for k in range(25, 0, -2): s = s * z2 + 1.0 / k
  return 2 * z * s + e * LN2

def exp(x:float) -> float:
  if x < -700: return 0.0
  n = int(x / LN2 + (0.5 if x > 0 else -0.5))
  r = x - n * LN2
  s = 1.0
  for k in range(18, 0, -1): s = 1 + r * s / k
  return math.ldexp(s, n)

def vexp(x:np.ndarray) -> np.ndarray:   # exp of an array of numbers <= 0. NOTE: another series than exp(), so other last bits
  x = np.maximum(x, -700.0)
  n = x / LN2
  n += 0.5
  np.floor(n, out=n)
  r = n * LN2
  np.subtract(x, r, out=r)
  s = r / 13
  s += 1.0
  for k in range(12, 0, -1):   # s = 1 + r * s / k, in place. Dividing by 2, 4 and 8 is exact as a multiplication, which is faster
    s *= r
    if k in (2, 4, 8): s *= 1.0 / k
    elif k > 1: s /= k
    s += 1.0
  return np.ldexp(s, n.astype(np.int32))

def cumulated(p:np.ndarray) -> np.ndarray:   # chances -> whole numbers that add up to ONE, none below 1, as running totals
  n = len(p)
  f = 1 + np.floor(p * (1 - EVEN) * (ONE - 2 * n) + EVEN / n * (ONE - 2 * n)).astype(np.int64)
  f[int(np.argmax(f))] += ONE - int(f.sum())
  c = np.zeros(n + 1, np.int64)
  np.cumsum(f, out=c[1:])
  return c

class RangeDecoder:
  def __init__(self, data:bytes):
    self.data = data
    self.at = 7
    self.code = int.from_bytes((data + bytes(7))[:7], 'big')
    self.range = 1 << 56

  def take(self, low:int, size:int, unit:int):
    self.code -= unit * low
    self.range = unit * size
    while self.range < 1 << 48:
      byte = self.data[self.at] if self.at < len(self.data) else 0
      self.code = self.code << 8 | byte
      self.at += 1
      self.range <<= 8

  def pick(self, totals:np.ndarray) -> int:   # one value, its chances given as running totals
    unit = self.range // ONE
    v = int(np.searchsorted(totals, min(self.code // unit, ONE - 1), 'right')) - 1
    self.take(int(totals[v]), int(totals[v + 1] - totals[v]), unit)
    return v

  def raw(self, n:int) -> int:   # one of n equally likely values
    unit = self.range // n
    v = min(self.code // unit, n - 1)
    self.take(v, 1, unit)
    return v

  def rest(self) -> bytes: return self.data[self.at - (6 if self.range >= 1 << 49 else 5):]   # the bytes that follow this stream

# ---- the learning parts

class RLS:   # recursive least squares: a weighted sum of what is known already, and it learns the weights
  def __init__(self, weights:list[float], spread:float):   # spread: how freely the weights move at first
    self.w = np.array(weights, np.float64)
    self.P = np.eye(len(weights)) * spread

  def guess(self, x:list[float]) -> float:   # looks at the first numbers of x, as many as there are weights
    self.x = x[:len(self.w)]
    self.y = add_up(map(operator.mul, self.w.tolist(), self.x))
    return self.y

  def learn(self, v:float, noise:float):
    px = np.zeros(len(self.x))   # P times x
    for j, a in enumerate(self.x):
      if a: px = px + self.P[:, j] * a
    noise += add_up(map(operator.mul, px.tolist(), self.x))
    self.w = self.w + px / noise * (v - self.y)
    self.P = self.P - np.multiply.outer(px, px) / noise

class RunningMean:   # of sizes; `fade` is the least weight of a new one
  def __init__(self, start:float, fade:float):
    self.mean = start
    self.n = 3.0
    self.fade = fade

  def learn(self, size:float):
    self.n += 1
    self.mean += (size - self.mean) * max(1 / self.n, self.fade)

class Mixture:
  """The table of chances of the next number. Every predictor gives a middle and a mean size of its misses. Around each middle
  lie bell curves of three shapes and several widths, and each of these curves has a weight: how likely it made the numbers seen
  so far, older ones fading."""
  # chance ~ exp(-|x|^power); the factor turns a mean size into the curve's width
  SHAPES = ((1.0, 1.0), (1.5, 0.738488111621648), (2.0, 0.5641895835477563))

  def __init__(self, predictors:int, widths:tuple[float, ...], fade:float):
    self.widths = np.array(widths, np.float64)
    self.fade = fade
    self.count = (predictors, len(self.SHAPES), len(widths))
    self.w = np.zeros(self.count)   # ln of the weights

  def table(self, middles:list[float], sizes:list[float], centre:int, step:int, n:int) -> np.ndarray:   # of 2n + 1 bins of width `step`
    # each curve is taken at the bins' edges and middles: every half step
    x = np.arange(-2 * n - 1, 2 * n + 2) * 0.5 * step + centre
    scale = np.array(sizes)[:, None, None] * self.widths[None, :, None]
    P = np.empty((*self.count, 2 * n + 1))
    central = [i for i, y in enumerate(middles) if y == centre]
    others = [i for i, y in enumerate(middles) if y != centre]
    if central:   # both sides are alike, so one is enough
      self.fill_central(P, central, np.abs(x[2 * n + 1:][None, None] - centre), scale[central], n)
    if others:
      self.fill(P, others, np.abs(x[None, None] - np.array([middles[i] for i in others])[:, None, None]), scale[others])
    total = np.cumsum(P, axis=-1)[..., -1]
    P /= (total + 1e-280)[..., None]
    self.p = P
    self.n = 2 * n + 1

    weight = vexp(self.w - self.w.max()).ravel()
    on = np.flatnonzero(weight > 1e-9)
    return np.cumsum(weight[on][:, None] * P.reshape(-1, self.n)[on], axis=0)[-1] / add_up(weight[on].tolist())

  def curves(self, distance:np.ndarray, scale:np.ndarray) -> Iterator[tuple[int, np.ndarray]]:
    for k, (power, width) in enumerate(self.SHAPES):
      z = distance * width / scale
      if power == 1.5: z = z * np.sqrt(z)
      elif power == 2.0: z = z * z
      yield k, vexp(np.negative(z, out=z))

  # A bin's chance is (left edge + 4 * middle + right edge), Simpson's rule
  def fill(self, P:np.ndarray, rows:list[int], distance:np.ndarray, scale:np.ndarray):
    for k, f in self.curves(distance, scale): P[rows, k] = f[..., 0:-2:2] + 4.0 * f[..., 1:-1:2] + f[..., 2::2]

  def fill_central(self, P:np.ndarray, rows:list[int], distance:np.ndarray, scale:np.ndarray, n:int):
    for k, f in self.curves(distance, scale):
      middle = 4.0 * f[..., 0::2]
      right = f[..., 1::2]
      left = np.concatenate([right[..., :1], right[..., :-1]], -1)
      P[rows, k, :, n:] = left + middle + right
      P[rows, k, :, :n] = (right + middle + left)[..., :0:-1]   # mirrored: the sums run the other way round, for the same last bit

  def learn(self, i:int):   # bin i was right
    p = self.p[..., i] * (1 - EVEN) + EVEN / self.n
    self.w = self.fade * self.w + np.array([ln(v) for v in p.ravel().tolist()]).reshape(self.count)

# ---- one number, one yes or no

NUMBER_BINS = 160       # on each side of the middle; the outermost ones mean: comes as it is, in 24 bits
FINE_ENOUGH = 24        # bins get wider until the smallest expected miss is below this many of them

def number(io:RangeDecoder, mix:Mixture, middles:list[float], sizes:list[float]) -> int:   # one whole number of any size
  low = 0   # this many of its last bits come raw
  while min(sizes) > FINE_ENOUGH << low: low += 1
  step = 1 << low
  centre = int(math.floor(add_up(middles) / len(middles) / step + 0.5))
  p = mix.table(middles, sizes, centre * step, step, NUMBER_BINS)
  top = io.pick(cumulated(p)) - NUMBER_BINS
  if abs(top) == NUMBER_BINS:
    v = io.raw(1 << 24) - (1 << 23)
  else:
    v = (top + centre) * step - (step >> 1)
    if low: v += io.raw(step)
  mix.learn(top + NUMBER_BINS)
  return v

def flag(io:RangeDecoder, seen:list[int]) -> int:   # yes or no; seen: how often each has come so far
  yes = 1 + int((ONE - 2) * (2 * seen[1] + 1) / (2 * seen[0] + 2 * seen[1] + 2))
  v = io.pick(np.array([0, ONE - yes, ONE]))
  seen[v] += 1
  return v

# ---- a column of numbers, one a pair or a map

def hard_pair(misses:list[list[float]], mine:list[float], t:int) -> float:
  """Pairs that are hard to predict are so in all their numbers. How far this pair's earlier numbers, the two pairs before and
  the next pair were off, against the usual.
  misses: of the columns read before, mine: of this column so far"""
  seen = [(1.0, column[t]) for column in misses]   # weight, miss
  for back, w in ((1, 0.2), (2, 0.1)):
    if t >= back: seen += [(w, column[t - back]) for column in (*misses, mine)]
  if t + 1 < PAIRS: seen += [(0.2, column[t + 1]) for column in misses]
  return add_up((w * miss for w, miss in seen), 4.0) / add_up((w for w, _ in seen), 4.0)

def before(col:list[int], t:int, i:int) -> float: return float(col[t - i]) if t >= i else 0.0   # the number i places before t

MOST_MISSES = 6.0

def series(io:RangeDecoder, n:int, known:Callable[[int], list[float]], start:list[float], lengths:tuple[int, ...], first_size:float,
           spreads:tuple[float, ...], fades:tuple[float, ...], widths:tuple[float, ...], forget:float, floor:float, clip:float=math.inf,
           hard:Callable[[list[float], int], float]=lambda mine, t: 1.0) -> tuple[list[int], list[float]]:
  """Reads one column of n numbers -> the column; how far each was from the plain average of the guesses, in usual misses.
  The predictors look at the column's last four numbers and then at known(t). start: the first weights for all of these; lengths: how
  many of them a predictor sees. Each length comes once per entry of `spreads`.
  clip: misses beyond this many usual ones teach less. hard: how large a miss to expect of number t, against the usual"""
  models = [RLS(start[:length], spread) for length in lengths for spread in spreads]
  sizes = [[RunningMean(first_size, fade) for fade in fades] for _ in models]
  mix = Mixture(len(models) * len(fades), widths, forget)
  col: list[int] = []
  misses: list[float] = []
  for t in range(n):
    harder = hard(misses, t)
    x = [before(col, t, i) for i in range(1, 5)] + known(t)
    guesses = [model.guess(x) for model in models]
    v = number(io, mix, [y for y in guesses for _ in fades], [max(z.mean * harder, floor) for own in sizes for z in own])
    col.append(v)
    usual = add_up(z.mean for own in sizes for z in own) / mix.count[0]
    misses.append(min(abs(v - add_up(guesses) / len(guesses)) / max(usual, floor), MOST_MISSES))
    for model, own, y in zip(models, sizes, guesses):
      off = abs(v - y)
      q = own[0].mean * harder
      model.learn(float(v), 2.0 * q * q * max(1.0, off / (clip * max(q, floor))))
      for z in own: z.learn(off / harder)
  return col, misses

# ---- the map motion: 5 numbers a map (zoom, horizon, its change, sideways, roll), which move the last map to help guess the next

MAP_MIDDLE = (150, 250, 0, 0, 0)
MAP_SIZE = (8.0, 3.0, 2.0, 2.0, 1.5)
map_series = functools.partial(series, spreads=(0.01, 0.1), fades=(0.02, 0.06), widths=(0.7, 1.0, 1.4), forget=0.98, floor=0.15)

def read_map_motion(io:RangeDecoder) -> list[list[int]]:   # -> 5 columns; map 0 has no motion
  done: list[list[int]] = []   # columns read so far, without their middles
  for j in range(5):
    def known(t:int) -> list[float]:   # the numbers before this one, on this one's scale. NOTE: the two lines round differently
      same_map = [done[i][t] * (MAP_SIZE[j] / MAP_SIZE[i]) for i in range(j)]
      last_map = [before(done[i], t, 1) * MAP_SIZE[j] / MAP_SIZE[i] for i in range(j)]
      return same_map + last_map

    start = [0.7, 0.2, 0.0, 0.0] + [0.0] * 2 * j
    done.append(map_series(io, PAIRS - 1, known, start, (4, len(start)) if j else (4,), MAP_SIZE[j])[0])
  return [[0] + [v + MAP_MIDDLE[j] for v in col] for j, col in enumerate(done)]

# ---- the drawing's motion: 9 numbers a pair (dz_motion.py says what they mean), and the boxes

MAIN, RARE = 6, 3   # numbers that every pair has, and those that are mostly 0
PAIR_SIZE = (3500.0, 20.0, 22.0, 20.0, 40.0, 25.0)
pair_series = functools.partial(series, spreads=(0.01, 0.1), fades=(0.02,), widths=(0.8, 1.0, 1.25), forget=0.95, floor=0.15, clip=3.0)
MAP_UNIT = (60.0, 60.0, 2.0, 4.0, 2.0)
# first weight of the map motion of this map (0-4) and the next one (5-9) for roll (1) and the two far shifts (2, 3)
FROM_MAPS = {(1, 4): 1.0, (1, 9): 1.0, (2, 3): 0.5, (2, 8): 0.5, (3, 2): 0.5, (3, 7): 0.5}
BOX_CODES = 12 * 16 * 8 * 4   # rows, columns, shapes, brightnesses: dz_motion.boxes()

def read_main_numbers(io:RangeDecoder, map_motion:list[list[int]]) -> list[list[int]]:
  camera = [[(v - MAP_MIDDLE[j]) / MAP_UNIT[j] if t else 0.0 for t, v in enumerate(map_motion[j])] for j in range(5)]
  done: list[list[int]] = []
  misses: list[list[float]] = []
  for k in range(MAIN):
    def known(t:int) -> list[float]:   # the motion of this map and of the next one, and this pair's numbers so far, on this one's scale
      maps = [camera[j][at] * PAIR_SIZE[k] for at in (t, min(t + 1, PAIRS - 1)) for j in range(5)]
      return maps + [d[t] / PAIR_SIZE[j] * PAIR_SIZE[k] for j, d in enumerate(done)]

    past = [0.34, 0.3, 0.18, 0.18] if k == 0 else [0.25, 0.1, 0.05, 0.1]
    start = past + [FROM_MAPS.get((k, j), 0.0) for j in range(10)] + [0.0] * k
    hard = functools.partial(hard_pair, misses)
    col, mine = pair_series(io, PAIRS, known, start, (4, 14, 14 + k), PAIR_SIZE[k], hard=hard)
    done.append(col)
    misses.append(mine)
  return done

def read_rare_numbers(io:RangeDecoder) -> list[list[int]]:   # a flag, whose chances depend on how many the pair has had, then the value
  used = [0] * PAIRS
  columns = []
  for _ in range(RARE):
    seen = [[0, 0] for _ in range(RARE)]
    size = RunningMean(20.0, 0.04)
    mix = Mixture(1, (0.7, 1.0, 1.4), 0.98)
    col = []
    for t in range(PAIRS):
      v = 0
      if flag(io, seen[used[t]]):
        v = number(io, mix, [0.0], [size.mean])
        size.learn(abs(v))
        used[t] += 1
      col.append(v)
    columns.append(col)
  return columns

def read_boxes(io:RangeDecoder) -> dict[int, list[int]]:   # -> pair: its boxes of other brightness on the first frame
  boxes = {}
  seen, more = [0, 0], [0, 0]
  for t in range(PAIRS):
    if not flag(io, seen): continue
    boxes[t] = [io.raw(BOX_CODES)]
    while flag(io, more): boxes[t].append(io.raw(BOX_CODES))
  return boxes

# ---- the painter

Shapes = list[tuple[str, tuple[int, ...]]]   # as drawnet.shapes() gives them

def is_filter(name:str) -> bool: return name.endswith('dw.weight')

# The 3 x 3 filters are stored as sums of nine patterns: flat, slope and bend downwards times the same sideways
UNIT = [[v / math.sqrt(sum(u * u for u in row)) for v in row] for row in ((1, 1, 1), (1, 0, -1), (1, -2, 1))]
NINE = np.array([[down[y] * across[x] for y in range(3) for x in range(3)] for down in UNIT for across in UNIT])

# which of the first layer's eight steps belongs to each of its 20 inputs: 4 classes at each of the 4 pixels of a block, then 4
# planes that tell the place
FIRST_LAYER_STEPS = [*range(4)] * 4 + [4, 5, 6, 7]

def to_floats(name:str, x:np.ndarray, step:int, finer:list[int]) -> np.ndarray:
  """The stored whole numbers x -> weights. step: the layer's step in 1/256 octaves; finer: more steps on top, in quarter octaves,
  for the first layer's inputs or the filters' nine patterns"""
  if name == 'mix.weight':
    steps = 2.0 ** (step / 256 + np.array(finer, np.float64)[FIRST_LAYER_STEPS] / 4)
    return (x * steps.reshape(1, 20, 1, 1)).astype(np.float32)
  if is_filter(name):
    steps = 2.0 ** (step / 256 + np.array(finer, np.float64) / 4)
    return (x.reshape(-1, 9) * steps @ NINE).reshape(x.shape).astype(np.float32)
  return (x * 2.0 ** (step / 256)).astype(np.float32)

# expected size of a weight, from the earlier ones in its row and its column. row_trust, col_trust: how slowly it leaves the
# layer's own size
class WeightSize:
  def __init__(self, columns:int, layer_size:float, row_trust:float, col_trust:float):
    self.columns = columns
    self.layer_size = layer_size
    self.row_trust = row_trust
    self.col_trust = col_trust
    self.col = [0.0] * columns
    self.rows = 0
    self.start_row()

  def start_row(self):
    self.of_col = [(self.col_trust + a) / (self.col_trust + self.rows) for a in self.col]
    self.row_sum = 0.0
    self.row: list[float] = []

  def next(self, c:int) -> float:
    of_row = (self.row_trust + self.row_sum) / (self.row_trust + c)
    return max(self.layer_size * (of_row * self.of_col[c]), 0.15)

  def seen(self, c:int, size:float):
    a = size / self.layer_size
    self.row_sum += a / self.of_col[c]
    self.row.append(a)

  def end_row(self):
    of_row = (self.row_trust + self.row_sum) / (self.row_trust + self.columns)
    for j in range(self.columns): self.col[j] += self.row[j] / of_row
    self.rows += 1
    self.start_row()

TRUSTS = ((16.0, 6.0), (8.0, 3.0), (32.0, 12.0), (32.0, 3.0), (8.0, 12.0))   # row, column: five versions side by side

# the first column of the mixing layer is sorted: running totals for the smallest of k draws that are >= last
def smallest(p:np.ndarray, L:int, last:int, k:int) -> np.ndarray:
  n = 2 * L + 1
  a = last + L
  tail = [0.0] * (n + 1)   # chance of value i or more
  q = p.tolist()
  for i in range(n - 1, -1, -1): tail[i] = tail[i + 1] + q[i]
  all_above = [0.0] * (n + 1)   # chance that all k are i or more
  for i in range(a, n):
    r = 1.0
    for _ in range(k): r *= tail[i] / tail[a]
    all_above[i] = r
  totals = cumulated(np.array([max(all_above[i] - all_above[i + 1], 0.0) for i in range(a, n)]))
  return np.concatenate([np.zeros(a, np.int64), totals])

def read_header(io:RangeDecoder, name:str, last_finer:list[int]) -> tuple[int, int, int, list[int], int]:
  """-> the layer's step, ln2 * 8 of its first size, its limit, finer steps, and the middle of its numbers. last_finer: the
  steps of the filters before, which these are told against"""
  step = io.raw(3072) - 2816   # 1/256 octaves
  size = 20 + 4 * io.raw(8)
  limit = int(2 ** (1 + ((3 * size) // 8 + 10) / 3))
  finer = []
  if name == 'mix.weight': finer = [io.raw(16) for _ in range(8)]
  if is_filter(name):
    mix = Mixture(1, (0.7, 1.0, 1.4), 0.98)
    usual = RunningMean(3.0, 0.1)
    average = 0.0
    for j in range(8):
      d = number(io, mix, [average], [usual.mean])
      usual.learn(abs(d - average))
      average += (d - average) / (j + 1.5)
      last_finer[j] += d
    finer = [0] + last_finer
  middle = 0
  if name.endswith('.gain'): middle = -int(math.floor(exp(-step * LN2 / 256) + 0.5))   # gains are stored less 1, and lie near -1
  return step, size, limit, finer, middle

# offsets and gains: predicted by the layer's middle and by their average so far
def read_list(io:RangeDecoder, n:int, first_size:float, L:int, middle:int) -> list[int]:
  x = []
  mix = Mixture(2, (0.8, 1.0, 1.25), 0.995)
  total = middle * 1.5
  misses = first_size * 3.0
  for i in range(n):
    average = total / (i + 1.5)
    p = mix.table([float(middle), average], [first_size, misses / (i + 3.0) + 0.15], middle, 1, L)
    v = io.pick(cumulated(p)) - L + middle
    mix.learn(v - middle + L)
    x.append(v)
    total += v
    misses += abs(v - average)
  return x

def read_matrix(io:RangeDecoder, name:str, R:int, C:int, first_size:float, L:int) -> list[int]:
  """R x C weights, row by row. The predictors: 0 with each of five sizes, the column's average, and for the first layer and the
  filters a sum of the row's earlier weights"""
  first = name == 'mix.weight'
  linear = first or is_filter(name)
  positive_start = name.endswith('dw.weight') and '.free.' not in name   # by convention the first number of such a filter that is not 0 is positive
  sizes = [WeightSize(C, first_size, *trust) for trust in TRUSTS]
  rows = [RLS([0.0] * c, 0.01 if first else 1 / 30.0) for c in range(C)]
  mix = Mixture(len(TRUSTS) + 1 + linear, (1.0,), 0.995)
  x = []
  scaled = np.zeros((R, C))   # the weights, each against its expected size
  col_sum = [0.0] * C
  last = -L   # of the sorted first column
  for r in range(R):
    only_zeros = True
    for c in range(C):
      expected = [z.next(c) for z in sizes]
      unit = expected[0]
      middles = [0.0] * len(sizes) + [col_sum[c] / (r + 20.0) * unit]
      expected = expected + [unit]
      if linear:
        middles.append(rows[c].guess(scaled[r, :c].tolist()) * unit)
        expected.append(unit * 0.95)
      p = mix.table(middles, expected, 0, 1, L)

      if first and c == 0:
        totals = smallest(p, L, last, R - r)
      elif positive_start and only_zeros:
        not_negative = p[L:]
        totals = np.concatenate([np.zeros(L, np.int64), cumulated(not_negative / float(np.cumsum(not_negative)[-1]))])
      else:
        totals = cumulated(p)
      v = io.pick(totals) - L

      mix.learn(v + L)
      x.append(v)
      if v: only_zeros = False
      if first and c == 0: last = v
      for z in sizes: z.seen(c, abs(v))
      e = v / unit
      scaled[r, c] = e
      col_sum[c] += e
      if linear: rows[c].learn(e, 1.0)
    for z in sizes: z.end_row()
  return x

def read_painter(io:RangeDecoder, shapes:Shapes) -> dict[str, np.ndarray]:   # -> its weights by name
  layers = {}
  last_finer = [10] * 8
  for name, shape in shapes:
    step, size, L, finer, middle = read_header(io, name, last_finer)
    first_size = exp(size * LN2 / 8)
    if len(shape) == 1: x = read_list(io, shape[0], first_size, L, middle)
    else: x = read_matrix(io, name, shape[0], math.prod(shape[1:]), first_size, L)
    layers[name] = to_floats(name, np.array(x, np.float64).reshape(shape), step, finer)
  return layers

# ---- hidden bytes
# The painter's first 624 bytes aren't in the archive. Many class maps and many sets of motion numbers are equally good, so the
# encoder picked ones whose hashes spell those bytes.
# Every map settles 20 bits, every pair 22. They overlap: each hash is moved up by the bits that the ones before it have settled, and all are XORed.
# The constants and the order of every step below are part of the format.

M64 = (1 << 64) - 1

PAIR_BYTES, PAIR_BITS, PAIR_LEAD = 224, 22, 8   # LEAD: the first ones all start at bit 0

def bytes_from_motion(columns:list[list[int]]) -> bytes:   # a hash of every pair's nine numbers
  n = len(columns[0])
  s = at = 0
  for t in range(n):
    x = t + 1
    for col in columns:
      x = (x ^ (int(col[t]) & 0xffffffff)) * 0x9E3779B97F4A7C15 & M64
      x ^= x >> 29
    s ^= ((x * 0xBF58476D1CE4E5B9 & M64) >> (64 - PAIR_BITS)) << at
    at = 8 * PAIR_BYTES * max(0, t + 1 - PAIR_LEAD) // (n - PAIR_LEAD)
  return (s & (1 << 8 * PAIR_BYTES) - 1).to_bytes(PAIR_BYTES, 'little')

MAPS = 560   # only these are looked at, so that the painter can be made while the last maps are being decoded
MAP_BYTES, MAP_BITS, MAP_LEAD = 400, 20, 4
MAP_STEP = 121   # the maps go in 0, 121, 242, ... (mod 560): that spreads out the maps that left the encoder no choice

def splitmix64_finish(a:np.ndarray) -> np.ndarray:   # its last steps, on a whole array
  a = (a ^ a >> np.uint64(30)) * np.uint64(0xBF58476D1CE4E5B9)
  a = (a ^ a >> np.uint64(27)) * np.uint64(0x94D049BB133111EB)
  return a ^ a >> np.uint64(31)

# a map's hash is the XOR of one random number for every pixel and its class, so the encoder could choose changes in different
# places independently
def bytes_from_maps(maps:np.ndarray) -> bytes:
  s = 0
  size = maps[0].size
  for n in range(MAPS):
    t = n * MAP_STEP % MAPS
    pixel = np.arange(t * size + 1, t * size + size + 1, dtype=np.uint64)
    key = (pixel * np.uint64(8) + maps[t].reshape(-1)) * np.uint64(0x9E3779B97F4A7C15)
    h = int(np.bitwise_xor.reduce(splitmix64_finish(key)))
    at = 8 * MAP_BYTES * max(0, n - MAP_LEAD) // (MAPS - MAP_LEAD)
    s ^= (h >> (64 - MAP_BITS)) << at
  return (s & (1 << 8 * MAP_BYTES) - 1).to_bytes(MAP_BYTES, 'little')

# ---- all of it

def decode(blob:bytes, shapes:Shapes) -> tuple[Callable[[np.ndarray], dict[str, np.ndarray]], np.ndarray, dict[int, list[int]], np.ndarray]:
  """-> painter, motion (PAIRS x 9), boxes (pair: codes), map motion (PAIRS x 5); the last three as whole numbers.
  painter is a function: some of its bytes are hidden in the maps, so it takes the first MAPS maps and returns its weights"""
  io = RangeDecoder(bytes(blob))
  map_motion = read_map_motion(io)
  motion = read_main_numbers(io, map_motion) + read_rare_numbers(io)
  boxes = read_boxes(io)
  rest = bytes_from_motion(motion) + io.rest()

  def painter(maps:np.ndarray) -> dict[str, np.ndarray]: return read_painter(RangeDecoder(bytes_from_maps(maps) + rest), shapes)

  return painter, np.array(motion, np.int64).T, boxes, np.array(map_motion, np.int32).T

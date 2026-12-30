"""The network that learns from the decoded maps while the coder works, and its training. The encoder trained the same networks on
the same maps, so every operation here, its order and its number format are part of the archive: same bits on every T4 with the
same torch.

A network has three parts:
- the past part, a small U-Net on the GPU: sees the twelve maps before, moved to where they should be now. Runs once a map
- the rows part, six layers that see the rows above only. In training it runs here (Stack); while a map is decoded, on the
  processor (code_lane/link.h), because it needs rows that come one by one
- the pixel part, small layers that also see the 16 pixels to the left, at the pixels only where the coder asks. In training here, else in link.h too

The losses are taken at the pixels the coder asked about (up to 4 yes-or-no questions each) and, with a smaller weight, at all
pixels for the first two parts."""
import contextlib, math
from collections.abc import Iterable, Iterator
import numpy as np
import torch
from torch import Tensor, nn
from torch.autograd.function import FunctionCtx
import dreams, kernels
from sizes import APART, CAUSAL, GATE, HIDDEN, LEFT, LOOK, PAST, ROWS, TAPS, TOP_ROW, UP, W

F = nn.functional

# ---- settings

CHANNELS = PAST, 48, 64                 # of the past part, at full, half and quarter size
PAST_MAPS = 12
INPUTS = 80                             # planes made by the kernel `history`

STEPS_PER_MAP = 28                      # training steps while a map is decoded, one map each
LEARNING_RATE, LAST_RATE = 4e-3, .25    # the rate falls to this part of it, along a cosine
WARM_UP = 60                            # steps
DECAY, BETA1, BETA2, CLIP = .01, .9, .99, 1.
AVERAGE = .99                           # fade of the running average of the weights, which is what the coder gets
DROPPED = round(.1 * 256)               # dropout, of 256
MIRRORED = .25                          # share of the training maps that are turned left to right
NEWEST_FIRST = 2                        # this many of 8 steps take the newest map,
RECENT, WINDOW = .3, 96                 # of the others, this share comes from the last WINDOW maps, the rest from all
PAST_LOSS, BASE_LOSS, ASKED_LOSS = .5, .25, 5.
MOST_ASKED = 12288                      # asked pixels kept a map
MOST_STEPS = 64                         # a call of train()
LOSS_SCALE = 1024.                      # half precision needs it

DREAM_CLIPS, DREAM_MAPS, DREAM_STEPS = 16, 40, 2000   # made-up clips to start with
DREAM_JITTER = .7, 1.6

# ---- small things

CHANNELS_LAST = dict(memory_format=torch.channels_last)

def flat(x:Tensor) -> Tensor:   # n x c x h x w -> one row a pixel. Channels are last in memory already, or this fails
  return x.permute(0, 2, 3, 1).view(-1, x.shape[1])

def unflat(x:Tensor, like:tuple[int, ...]) -> Tensor:   # back; like: the shape it had, whatever its channels
  b, _, h, w = like
  return x.view(b, h, w, x.shape[-1]).permute(0, 3, 1, 2)

def upsample(x:Tensor) -> Tensor:   # every pixel becomes 2 x 2. Channels stay last in memory: a mix of layouts costs a T4 half its time
  b, c, h, w = x.shape
  return x.permute(0, 2, 3, 1)[:, :, None, :, None].expand(b, h, 2, w, 2, c).reshape(b, 2 * h, 2 * w, c).permute(0, 3, 1, 2)

def rms_norm(x:Tensor) -> Tensor:   # x / rms over the channels; for use only, the kernels do it in training
  with torch.autocast('cuda', enabled=False):
    s = (torch.linalg.vector_norm(x, 2, 1, True, dtype=torch.float32).square() / x.shape[1] + 1e-4).rsqrt().to(x.dtype)
    return x * s

class Conv1x1(nn.Conv2d):   # as a matrix product, which is faster
  def __init__(self, a:int, b:int, bias:bool=True): super().__init__(a, b, 1, bias=bias)

  def forward(self, x:Tensor) -> Tensor: return F.linear(x.permute(0, 2, 3, 1), self.weight[:, :, 0, 0], self.bias).permute(0, 3, 1, 2)

def zero(layer:nn.Conv2d|nn.Linear) -> nn.Conv2d|nn.Linear:   # starts as 0. The random numbers for it have been drawn already, and have to be
  nn.init.zeros_(layer.weight)
  if layer.bias is not None: nn.init.zeros_(layer.bias)
  return layer

def cross_entropy(o:Tensor, one:Tensor) -> Tensor:   # the mean over all pixels; torch's own has no repeatable version for maps
  return -(o.log_softmax(1) * one).sum() / (one.numel() / 5)

# ---- steps of the network with a way back of their own: many layers in few passes over memory, with the kernels

class Pick(torch.autograd.Function):   # the pixels i (all different) of a map. The way back is a plain write, so the bits never depend on the order
  @staticmethod
  def forward(ctx:FunctionCtx, x:Tensor, i:Tensor) -> Tensor:
    ctx.i, ctx.shape = i, x.shape
    return x.permute(0, 2, 3, 1).reshape(-1, x.shape[1]).index_select(0, i)

  @staticmethod
  def backward(ctx:FunctionCtx, g:Tensor) -> tuple[Tensor|None, ...]:
    b, c, h, w = ctx.shape
    o = torch.zeros((b * h * w, c), dtype=g.dtype, device=g.device)
    o[ctx.i] = g
    return o.view(b, h, w, c).permute(0, 3, 1, 2), None

# as the products below want them: offsets as they are, 1x1 layers as matrices, filters with channels last
def ready(weights:Iterable[Tensor], dtype:torch.dtype) -> list[Tensor]:
  return [w if w.ndim == 1 else w.to(dtype).flatten(1) if w.shape[2:] == (1, 1) else w.to(dtype).contiguous(**CHANNELS_LAST) for w in weights]

def conv_back(g:Tensor, x:Tensor, w:Tensor, pad:list[int], dilation:list[int]) -> tuple[Tensor, Tensor]:   # -> gradients of x and w
  return torch.ops.aten.convolution_backward(g, x, w, None, [1, 1], pad, dilation, False, [0, 0], 1, [True, True, False])[:2]

def as_layer(g:Tensor) -> Tensor: return g.float()[:, :, None, None]   # the gradient of a matrix, in the shape of its 1x1 layer

def offset_sums(n:int, channels:int, device:torch.device) -> Tensor:   # room for act_back's sums
  return torch.empty(((n + 255) // 256 * 8, channels), device=device)

KEEP_SCALE = 256. / (256 - DROPPED)

class Stack(torch.autograd.Function):
  """All layers of the rows part and the last norm: x += act(conv(norm(x)) + past) @ W2, in place, then silu(norm(x)).
  weights: W0 (past features into x), then W1, b1, Wz, W2 of every layer"""
  @staticmethod
  def forward(ctx:FunctionCtx, x:Tensor, past:Tensor, step:Tensor, *weights:Tensor) -> Tensor:
    with torch.autocast('cuda', enabled=False):
      B, C, H, W_ = x.shape
      n = B * H * W_
      X, Z = flat(x), flat(past)
      w = ready(weights, x.dtype)
      X.addmm_(Z, w[0].T)
      keep = []
      for j, (up, apart) in enumerate(zip(UP, APART)):
        W1, b1, Wz, W2 = w[1 + 4 * j:5 + 4 * j]
        u = torch.empty((B * (H + up) * W_, C), dtype=x.dtype, device=x.device)
        s = torch.empty(n, device=x.device)
        kernels.run('normpad', C, len(u), X, u, s, H * W_, up * W_)
        c = torch.conv2d(unflat(u, (B, C, H + up, W_)), W1, None, 1, (0, TAPS // 2 * apart), (up, apart))
        c = flat(c)
        c.addmm_(Z, Wz.T)
        y = torch.empty_like(c)
        kernels.run('act', C, n, c, b1, y, step, j + 1, DROPPED, KEEP_SCALE, 1)
        X.addmm_(y, W2.T)
        keep.append((u, s, c, y))
      o, v, s = torch.empty_like(X), torch.empty_like(X), torch.empty(n, device=x.device)
      kernels.run('normact', C, n, X, o, v, s)
      ctx.keep = keep, v, s, Z, w
      ctx.shape = x.shape
      return unflat(o, x.shape)

  @staticmethod
  def backward(ctx:FunctionCtx, g:Tensor) -> tuple[Tensor|None, ...]:
    with torch.autocast('cuda', enabled=False):
      B, C, H, W_ = ctx.shape
      n = B * H * W_
      keep, v, s, Z, w = ctx.keep
      last = flat(g.contiguous(**CHANNELS_LAST))
      g = torch.empty_like(last)
      kernels.run('normact_back', C, n, last, v, s, g, 0)
      g_past = torch.zeros_like(Z)
      G = [None] * len(w)
      part = offset_sums(n, C, g.device)
      for j in reversed(range(len(UP))):
        up, apart = UP[j], APART[j]
        W1, b1, Wz, W2 = w[1 + 4 * j:5 + 4 * j]
        u, s, c, y = keep[j]
        G[4 + 4 * j] = as_layer(torch.mm(g.T, y))
        gc = torch.mm(g, W2)
        kernels.run('act_back', C, n, gc, c, part)
        G[2 + 4 * j] = part.sum(0)
        G[3 + 4 * j] = as_layer(torch.mm(gc.T, Z))
        g_past.addmm_(gc, Wz)
        gu, gw = conv_back(unflat(gc, ctx.shape), unflat(u, (B, C, H + up, W_)), W1, [0, TAPS // 2 * apart], [up, apart])
        G[1 + 4 * j] = gw.float()
        kernels.run('normpad_back', C, n, flat(gu), u, s, g, H * W_, up * W_)
      G[0] = as_layer(torch.mm(g.T, Z))
      g_past.addmm_(g, w[0])
      ctx.keep = None
      return unflat(g, ctx.shape), unflat(g_past, ctx.shape), None, *G

class Blocks(torch.autograd.Function):
  """Blocks of the past part, one after the other: x += act(conv(silu(norm(x)))) @ W2, in place; if last, then silu(norm(x)).
  weights: W1, b1, W2 of every block; apart: how far their taps are apart; number: the first block's, for its dropout. Drops whole channels"""
  @staticmethod
  def forward(ctx:FunctionCtx, x:Tensor, apart:list[int], step:Tensor, number:int, last:bool, *weights:Tensor) -> Tensor:
    with torch.autocast('cuda', enabled=False):
      B, C, H, W_ = x.shape
      n = B * H * W_
      X = flat(x)
      w = ready(weights, x.dtype)

      def norm_and_act() -> tuple[Tensor, Tensor, Tensor]:
        u, v, s = torch.empty_like(X), torch.empty_like(X), torch.empty(n, device=x.device)
        kernels.run('normact', C, n, X, u, v, s)
        return u, v, s

      keep = []
      for j, d in enumerate(apart):
        W1, b1, W2 = w[3 * j:3 * j + 3]
        u, v, s = norm_and_act()
        c = flat(torch.conv2d(unflat(u, x.shape), W1, None, 1, d, d))
        y = torch.empty_like(c)
        kernels.run('act', C, n, c, b1, y, step, number + j, DROPPED, KEEP_SCALE, H * W_)
        X.addmm_(y, W2.T)
        keep.append((u, v, s, c, y))
      ctx.apart, ctx.shape, ctx.last = apart, x.shape, last
      if last:
        o, v, s = norm_and_act()
        ctx.keep = keep, v, s, w
        return unflat(o, x.shape)
      ctx.keep = keep, None, None, w
      ctx.mark_dirty(x)
      return x

  @staticmethod
  def backward(ctx:FunctionCtx, g:Tensor) -> tuple[Tensor|None, ...]:
    with torch.autocast('cuda', enabled=False):
      B, C, H, W_ = ctx.shape
      n = B * H * W_
      keep, v, s, w = ctx.keep
      g = flat(g.contiguous(**CHANNELS_LAST))
      G = [None] * len(w)
      part = offset_sums(n, C, g.device)
      if ctx.last:
        last = g
        g = torch.empty_like(last)
        kernels.run('normact_back', C, n, last, v, s, g, 0)
      else:
        g = g.clone()
      for j in reversed(range(len(ctx.apart))):
        d = [ctx.apart[j]] * 2
        W1, b1, W2 = w[3 * j:3 * j + 3]
        u, v, s, c, y = keep[j]
        G[2 + 3 * j] = as_layer(torch.mm(g.T, y))
        gc = torch.mm(g, W2)
        kernels.run('act_back', C, n, gc, c, part)
        G[1 + 3 * j] = part.sum(0)
        gu, gw = conv_back(unflat(gc, ctx.shape), unflat(u, ctx.shape), W1, d, d)
        G[3 * j] = gw.float()
        kernels.run('normact_back', C, n, flat(gu), v, s, g, 1)
      ctx.keep = None
      return unflat(g, ctx.shape), None, None, None, None, *G

class Tail(torch.autograd.Function):
  """The last layer of the rows part at every pixel, and both kinds of features at the pixels i (all different): the way back
  writes both into one gradient"""
  @staticmethod
  def forward(ctx:FunctionCtx, z:Tensor, past:Tensor, w:Tensor, b:Tensor, i:Tensor) -> tuple[Tensor, Tensor, Tensor]:
    with torch.autocast('cuda', enabled=False):
      Z, Y = flat(z), flat(past)
      w = w.to(z.dtype).flatten(1)
      c = Z.shape[1]
      o = torch.addmm(b.to(z.dtype), Z, w[:, :c].T)
      o.addmm_(Y, w[:, c:].T)
      ctx.keep = Z, Y, w, i
      ctx.shapes = z.shape, past.shape
      return unflat(o, z.shape).float(), Z.index_select(0, i), Y.index_select(0, i)

  @staticmethod
  def backward(ctx:FunctionCtx, g:Tensor, gz:Tensor, gy:Tensor) -> tuple[Tensor|None, ...]:
    with torch.autocast('cuda', enabled=False):
      Z, Y, w, i = ctx.keep
      c = Z.shape[1]
      g = g.permute(0, 2, 3, 1).reshape(-1, 5).to(Z.dtype)
      a, b = torch.mm(g, w[:, :c]), torch.mm(g, w[:, c:])
      kernels.run('add_rows', c, len(i), a, gz.contiguous(), i)
      kernels.run('add_rows', b.shape[1], len(i), b, gy.contiguous(), i)
      ctx.keep = None
      return unflat(a, ctx.shapes[0]), unflat(b, ctx.shapes[1]), as_layer(torch.cat([torch.mm(g.T, Z), torch.mm(g.T, Y)], 1)), g.float().sum(0), None

class Blend(torch.autograd.Function):
  """The first guess: ln of a learned mix w of the three fading averages in the inputs p"""
  @staticmethod
  def forward(ctx:FunctionCtx, p:Tensor, w:Tensor) -> Tensor:
    P = p.permute(0, 2, 3, 1).reshape(-1, p.shape[1]).to(torch.half)
    o = torch.empty((len(P), 5), device=p.device)
    kernels.run('blend', 64, len(P), P, w, o, p.shape[1])
    ctx.keep = P, o
    return unflat(o, p.shape)

  @staticmethod
  def backward(ctx:FunctionCtx, g:Tensor) -> tuple[Tensor|None, ...]:
    P, o = ctx.keep
    t = torch.empty((len(P), 3), device=g.device)
    kernels.run('blend_back', 64, len(P), P, o, g.permute(0, 2, 3, 1).reshape(-1, 5).contiguous(), t, P.shape[1])
    ctx.keep = None
    return None, t.sum(0)

# ---- the network. Every layer draws its random start when it is made, and the optimizer takes the weights in the order in which
# they are named here: keep both orders

class Block(nn.Module):   # of the past part
  def __init__(self, c:int, apart:int=1):
    super().__init__()
    self.apart = apart
    self.c1 = nn.Conv2d(c, c, 3, padding=apart, dilation=apart)
    self.c2 = zero(Conv1x1(c, c, bias=False))

  def forward(self, x:Tensor) -> Tensor: return x + self.c2(F.silu(self.c1(F.silu(rms_norm(x)))))   # for use; Blocks does it in training

class RowsLayer(nn.Module):   # weights only: Stack uses them in training, and link.h
  def __init__(self, c:int, past:int, up:int, apart:int):
    super().__init__()
    self.conv = nn.Conv2d(c, c, (2, TAPS), dilation=(up, apart))
    self.past = Conv1x1(past, c, bias=False)
    self.out = zero(Conv1x1(c, c, bias=False))

def waves() -> Tensor:   # where a pixel is: sines and cosines of its row and column, 12 planes
  y = torch.linspace(-1, 1, ROWS).view(1, 1, ROWS, 1)
  x = torch.linspace(-1, 1, W).view(1, 1, 1, W)
  return torch.cat([f(at * q * math.pi / 2).expand(1, 1, ROWS, W) for at in (y, x) for q in (1, 2, 4) for f in (torch.sin, torch.cos)], 1)

class Net(nn.Module):
  def __init__(self):
    super().__init__()
    a, b, c = CHANNELS
    k = CAUSAL
    self.register_buffer('place', waves(), persistent=False)
    self.register_buffer('one_hot', torch.eye(6, 5), persistent=False)   # 5, outside: nothing
    # the past part
    self.stem1, self.stem2 = Conv1x1(INPUTS, a), nn.Conv2d(a, a, 3, padding=1)
    self.where = nn.Conv2d(12, a, 1, bias=False)
    # the motion of three maps and a flag for mirrored ones. NOTE: two inputs are always 0. Without them all later layers would start
    # from other random numbers
    self.film = nn.Linear(18, a)
    nn.init.zeros_(self.film.weight)
    self.b0 = Block(a)
    self.d1 = nn.Conv2d(a, b, 2, stride=2)
    self.b1 = nn.ModuleList([Block(b), Block(b)])
    self.d2 = nn.Conv2d(b, c, 2, stride=2)
    self.b2 = nn.ModuleList([Block(c, apart) for apart in (1, 2, 4, 1)])
    self.u1 = Conv1x1(c, b)
    self.bu1 = Block(b)
    self.u0 = Conv1x1(b, a)
    self.bu0 = Block(a)
    self.head = zero(Conv1x1(a, 5))
    self.mixp = nn.Parameter(torch.tensor([.45, .35, .1]))   # of the three fading averages, for the first guess
    # the rows part, with the names of link.h from here on
    self.first = nn.Conv2d(10, k, (3, 7))
    self.first_past = Conv1x1(a, k, bias=False)
    self.layer = nn.ModuleList([RowsLayer(k, a, up, apart) for up, apart in zip(UP, APART)])
    self.rows_guess = zero(Conv1x1(k + a, 5))
    # the pixel part
    self.hidden = nn.Linear(k + a, HIDDEN)
    self.left = nn.Linear(5 * LEFT, HIDDEN, bias=False)
    self.near = nn.Linear(5 * (2 * LOOK + 1), HIDDEN, bias=False)
    self.deep1, self.deep2 = nn.Linear(HIDDEN, HIDDEN), zero(nn.Linear(HIDDEN, HIDDEN))
    self.guess = zero(nn.Linear(HIDDEN, 5))
    self.fix = zero(nn.Linear(HIDDEN, 5))   # its correction of the coder's guess
    # one more correction, which knows the question
    self.gate = nn.Linear(HIDDEN, GATE)
    self.gate_question = nn.Linear(20, GATE, bias=False)
    self.gate_out = zero(nn.Linear(GATE, 1))

  def past(self, p:Tensor, motion:Tensor, step:Tensor|None=None) -> tuple[Tensor, Tensor]:   # -> features, guess. step: in training, for the dropout
    def run(blocks:Iterable[Block], x:Tensor, number:int, last:bool=False) -> Tensor:
      if step is not None:
        return Blocks.apply(x, [b.apart for b in blocks], step, number, last, *[w for b in blocks for w in (b.c1.weight, b.c1.bias, b.c2.weight)])
      for b in blocks: x = b(x)
      return F.silu(rms_norm(x)) if last else x

    if step is not None:
      base = Blend.apply(p, self.mixp)
    else:
      averages = p[:, :15].float().reshape(-1, 3, 5, ROWS, W)
      base = torch.log((averages * self.mixp.view(1, 3, 1, 1, 1)).sum(1).clamp(min=0) + .004)
    h = self.stem2(self.stem1(p) + self.where(self.place.contiguous(**CHANNELS_LAST))) + self.film(motion)[:, :, None, None]
    h = run([self.b0], h, 100)
    h1 = run(self.b1, self.d1(h), 110)
    h2 = run(self.b2, self.d2(h1), 120)
    h1 = run([self.bu1], h1 + upsample(self.u1(h2)), 130)
    h = run([self.bu0], h + upsample(self.u0(h1)), 140, True)
    return h, self.head(h).float() + base

  # -> features at the pixels i, the guess from the rows above everywhere
  def rows_in_training(self, h:Tensor, guess:Tensor, classes:Tensor, i:Tensor, step:Tensor) -> tuple[Tensor, Tensor]:
    seen = torch.cat([classes, classes - guess.detach().softmax(1)], 1)[:, :, :classes.shape[2] - 1]
    z = self.first(F.pad(seen, (3, 3, 3, 0)).contiguous(**CHANNELS_LAST))   # moved down by a row: a row never sees itself
    z = Stack.apply(z, h, step, self.first_past.weight, *[w for b in self.layer for w in (b.conv.weight, b.conv.bias, b.past.weight, b.out.weight)])
    o, zi, hi = Tail.apply(z, h, self.rows_guess.weight, self.rows_guess.bias, i)
    return torch.cat([zi, hi], 1), o + guess

  # at pixels (b, y, x). guess: from the rows above; framed: classes with LEFT columns more, 5 = outside
  def pixel(self, features:Tensor, guess:Tensor, framed:Tensor, b:Tensor, y:Tensor, x:Tensor) -> tuple[Tensor, Tensor, Tensor]:
    m = F.pad(guess.detach().softmax(1), (LOOK, LOOK))
    near = torch.cat([m[b, :, y, x + d] for d in range(1 + 2 * LOOK)], 1)
    left = self.one_hot[torch.stack([framed[b, y, x + j].long() for j in range(LEFT)], 1)].flatten(1)   # pixels x - LEFT .. x - 1
    v = self.hidden(features) + self.left(left) + self.near(near)
    v = F.silu(v)
    v = v + self.deep2(F.silu(self.deep1(v)))
    return v, self.guess(v).float() + guess.detach()[b, :, y, x], self.fix(v).float()

  # v: hidden units, one row a pixel; the rest one row a question, 4 a pixel. z: the coder's ln odds; p: the network's own
  # guess, asked class against the next
  def ask(self, v:Tensor, z:Tensor, p:Tensor, question:tuple[Tensor, ...]) -> Tensor:
    with torch.autocast('cuda', enabled=False):
      z = z.float()[:, None]
      p = p.detach().float()[:, None]
      q = self.gate_question(torch.cat([z * .25, z.abs() * .25, torch.tanh(z), p * .25, p.abs() * .25, torch.tanh(p), *question], 1))
      h = self.gate(v.float())
      h = (h[:, None] + q.view(len(h), 4, -1)).flatten(0, 1)
      return self.gate_out(F.silu(h))[:, 0]

# ---- the questions

THE_OTHERS = np.zeros((5, 5, 3), np.int64)   # for two classes the other three, in order
for a in range(5):
  for b in range(5):
    if a != b: THE_OTHERS[a, b] = [v for v in range(5) if v not in (a, b)]

def normal_motion(q:np.ndarray) -> Tensor:   # the motion numbers of all maps, each on its own scale; this map's, the last one's and the next one's
  m = ((q - q[1:].mean(0)) / (q[1:].std(0) + 1e-6)).astype(np.float32)
  m = torch.from_numpy(m).to('cuda').clamp(-4, 4)
  m[0] = 0
  return torch.cat([m, torch.cat([m[:1], m[:-1]]), torch.cat([m[1:], m[-1:]])], 1)

class Maps:
  """What there is to learn from, on the GPU: the maps and the questions about them. Several learners share it"""
  def __init__(self, n:int):
    M = MOST_ASKED
    self.classes = torch.full((n, ROWS, LEFT + W + 1), 5, dtype=torch.uint8, device='cuda')   # 5 = outside the picture
    self.way = torch.zeros((n, 5), device='cuda')       # the motion numbers, for the kernel `history`
    self.motion = torch.zeros((n, 16), device='cuda')   # and as an input
    self.asked = torch.arange(M, device='cuda')[None].repeat(n, 1)   # pixels
    self.asked_weight = torch.zeros((n, M), device='cuda')
    self.signs = torch.zeros((n, M, 4, 5), dtype=torch.int8, device='cuda')   # for each question 1 at the asked class, -1 at the next in line
    self.answers = torch.zeros((n, M, 4, 3), device='cuda')                   # the coder's ln odds, the answer, was it asked?
    self.pairs = torch.zeros((n, M, 2), dtype=torch.uint8, device='cuda')     # the coder's first two candidates

  def set_motion(self, q:np.ndarray):   # the map motion as stored: whole numbers, maps x 5
    way = [(float(a[0]) * 4e-5, float(a[1]) * .7, float(a[1]) * .7 - float(a[2]) * .16, float(a[3]) * .16, float(a[4]) * 1e-3) for a in q]
    self.way[:] = torch.tensor(way, device='cuda')[:len(self.way)]
    self.motion[:, :15] = normal_motion(q.astype(np.float32))[:len(self.motion)]

  def add_map(self, k:int, classes:Tensor): self.classes[k, :, LEFT:LEFT + W] = classes.to('cuda', non_blocking=True)

  def add_questions(self, k:int, q:np.ndarray):
    """q: the coder's questions about map k, in its order. Kept as one row a pixel with up to 4 questions; free rows hold
    other pixels of the map with weight 0, so no pixel comes twice"""
    c1, c2, node = (q[name].astype(np.int64) for name in ('c1', 'c2', 'node'))
    pixel = q['y'].astype(np.int64) * W + q['x']
    new = np.ones(len(pixel), bool)
    new[1:] = pixel[1:] != pixel[:-1]
    row = np.cumsum(new) - 1
    n = int(new.sum())

    # question 0: is it c1? 1: c2? 2 and 3: the first, the second of the others? If not, the next in line may be it
    o = THE_OTHERS[c1, c2]
    line = np.stack([c1, c2, o[:, 0], o[:, 1], o[:, 2]], 1)
    each = np.arange(len(node))
    signs = np.zeros((n, 4, 5), np.int8)
    signs[row, node, line[each, node]] = 1
    signs[row, node, line[each, node + 1]] -= 1
    answers = np.zeros((n, 4, 3), np.float32)
    answers[row, node, 0] = q['z']
    answers[row, node, 1] = q['bit']
    answers[row, node, 2] = 1
    pairs = np.zeros((n, 2), np.uint8)
    pairs[row, 0] = c1
    pairs[row, 1] = c2

    pixel = pixel[new]
    u = min(n, MOST_ASKED)
    free = np.ones(ROWS * W, bool)
    free[pixel] = False
    self.asked[k] = torch.from_numpy(np.concatenate([pixel[:u], np.flatnonzero(free)[:MOST_ASKED - u]])).to('cuda')
    self.asked_weight[k] = 0
    self.asked_weight[k, :u] = 1
    for room, new_ones in ((self.signs, signs), (self.answers, answers), (self.pairs, pairs)):
      room[k] = 0
      room[k, :u] = torch.from_numpy(new_ones[:u]).to('cuda')

  def ask_near_edges(self, rng:np.random.Generator):   # made-up maps have no coder: ask near the edges of the map and of the one before
    noise = torch.from_numpy(rng.permutation(ROWS * W).astype(np.int64)).to('cuda')
    for t in range(1, len(self.classes)):
      edge = torch.zeros((ROWS, W), dtype=torch.bool, device='cuda')
      for u in (t, t - 1):
        c = self.classes[u, :, LEFT:LEFT + W]
        down, across = c[1:] != c[:-1], c[:, 1:] != c[:, :-1]
        edge[1:] |= down
        edge[:-1] |= down
        edge[:, 1:] |= across
        edge[:, :-1] |= across
      edge = F.max_pool2d(edge[None, None].float(), (3, 7), 1, (1, 3))[0, 0].flatten() > 0
      first = (edge.long() * (ROWS * W) + noise).sort(descending=True).indices[:MOST_ASKED]   # the edges in random order, then other pixels
      self.asked[t] = first
      self.asked_weight[t] = edge[first].float()

  def look_back(self, t:Tensor, turn:Tensor) -> Tensor:   # the network's input, from the maps before t. turn: 1 = turned left to right
    n = len(t) * ROWS * W
    o = torch.empty((n, INPUTS), dtype=torch.half, device='cuda')
    kernels.run('history', 64, n, self.classes, self.way, t, turn, o, ROWS, self.classes.shape[2], LEFT, TOP_ROW, PAST_MAPS)
    return unflat(o, (len(t), INPUTS, ROWS, W))

def half_precision() -> torch.autocast: return torch.autocast('cuda', dtype=torch.float16, cache_enabled=False)

class Learner:
  """One network and its training.
  A training step has fixed shapes and lives wholly on the GPU, so it is recorded once as a CUDA graph and replayed: the
  processor, which the map decoder needs, has nearly nothing to do."""
  def __init__(self, maps:Maps, seed:int, all_steps:int):   # all_steps: to come, for the learning rate
    torch.manual_seed(seed)
    self.maps, self.all_steps = maps, all_steps
    self.rng = np.random.default_rng(seed)
    self.net = Net().to('cuda').to(**CHANNELS_LAST)
    self.steps = 0
    self.steps_before = 0   # of the dreams
    self.graph = torch.cuda.CUDAGraph()

    self.loss = torch.zeros((), device='cuda')
    self.now = torch.zeros(1, dtype=torch.int64, device='cuda')   # which line of the plan is next
    self.plan = torch.zeros((MOST_STEPS, 1), dtype=torch.int64, device='cuda')
    self.rates = torch.zeros((MOST_STEPS, 4), device='cuda')
    self.mirrored = torch.zeros((MOST_STEPS, 1), device='cuda')
    self.mirror_sign = torch.tensor([1., 1, 1, -1, -1] * 3 + [1.], device='cuda')   # what mirroring does to the motion numbers
    self.step_number = torch.full((1,), seed * 1000003, dtype=torch.int64, device='cuda')   # for the dropout

    # all weights in one piece, those that decay first
    self.params = list(self.net.parameters())
    self.order = sorted(self.params, key=lambda p: p.ndim <= 1)
    self.decaying = sum(p.numel() for p in self.params if p.ndim > 1)
    self.weights = torch.cat([p.detach().reshape(-1) for p in self.order])
    self.average = self.weights.clone()
    self.moment1, self.moment2 = torch.zeros_like(self.weights), torch.zeros_like(self.weights)
    for p, piece in self.pieces(self.weights).items(): p.data = piece

  def pieces(self, row:Tensor) -> dict[nn.Parameter, Tensor]:   # all weights in one piece -> {weight: its own part, in its shape}
    return {p: piece.view(p.shape) for p, piece in zip(self.order, row.split([p.numel() for p in self.order]))}

  def training_step(self):   # everything on the GPU; no value may come back to the processor
    maps, n = self.maps, ROWS * W
    t = self.plan.index_select(0, self.now)[0]
    rates = self.rates.index_select(0, self.now)[0]
    turn = self.mirrored.index_select(0, self.now)[0]
    turned = turn[:, None] > 0

    # the map's inputs, turned left to right if the plan says so
    p = maps.look_back(t, turn)
    c = maps.classes.index_select(0, t)[:, :, LEFT:LEFT + W]
    c = torch.where(turned[:, None], c.flip(-1), c)
    motion = maps.motion.index_select(0, t)
    motion = torch.where(turned, motion * self.mirror_sign, motion) + F.pad(turn[:, None], (15, 0))
    motion = F.pad(motion, (0, 2))

    # the asked pixels and their questions
    i = maps.asked.index_select(0, t)
    i = torch.where(turned, i + W - 1 - 2 * (i % W), i).flatten()
    b, y, x = i // n, i % n // W, i % W
    signs = maps.signs.index_select(0, t).flatten(0, 1).float()
    answers = maps.answers.index_select(0, t).flatten(0, 1)
    weight = maps.asked_weight.index_select(0, t).flatten()
    pairs = maps.pairs.index_select(0, t).flatten(0, 1).long()
    one = torch.stack([c == k for k in range(5)], 1).float()   # one hot
    target = self.net.one_hot[c.reshape(-1).index_select(0, i).long()]
    nodes = torch.eye(4, device='cuda').repeat(MOST_ASKED, 1)
    first, second = (self.net.one_hot[pairs[:, j]][:, None].expand(MOST_ASKED, 4, 5).reshape(-1, 5) for j in (0, 1))
    coder, answer = answers[:, :, 0], answers[:, :, 1]
    # the coder's own guess did not know what is left of a turned pixel, so no correction is learned there
    counts = answers[:, :, 2] * (1 - turn).repeat_interleave(MOST_ASKED)[:, None]

    def asked_loss(o:Tensor) -> Tensor: return -((o.log_softmax(1) * target).sum(1) * weight).sum()

    with half_precision(): h, past = self.net.past(p, motion, self.step_number)
    scale = ASKED_LOSS / n
    loss = scale * PAST_LOSS * asked_loss(Pick.apply(past, i)) + BASE_LOSS * PAST_LOSS * cross_entropy(past, one)
    with half_precision():
      features, rows = self.net.rows_in_training(h, past, one, i, self.step_number)
      v, guess, correction = self.net.pixel(features, rows, F.pad(c, (LEFT, 1), value=5), b, y, x)
    r = coder + (signs * correction[:, None]).sum(2)
    own = (signs * guess[:, None]).sum(2)
    r = r + self.net.ask(v, coder.flatten(), own.flatten(), (nodes, first, second)).view(MOST_ASKED, 4)
    answers_loss = ((F.softplus(r) - answer * r) * counts).sum()
    loss = loss + scale * (asked_loss(guess) + asked_loss(Pick.apply(rows, i)) + answers_loss) + BASE_LOSS * cross_entropy(rows, one)

    for a in self.params: a.grad = None
    (loss * LOSS_SCALE).backward()
    g = torch.cat([a.grad.reshape(-1) for a in self.order])
    kernels.run('adamw', 64, len(g), self.weights, g, self.moment1, self.moment2, self.average, rates, torch.linalg.vector_norm(g),
                self.decaying, BETA1, BETA2, DECAY, CLIP, LOSS_SCALE)
    self.loss += loss.detach()
    self.now += 1
    self.step_number += 1

  def choose(self, newest:int, steps:int) -> list[int]:   # which of the maps 1 .. newest the next steps are to take
    def one(step:int) -> int:
      if step % 8 < NEWEST_FIRST: return newest
      return int(self.rng.integers(max(1, newest + 1 - WINDOW) if self.rng.random() < RECENT else 1, newest + 1))
    return [one(self.steps + j) for j in range(steps)]

  def rates_at(self, step:int) -> tuple[float, float, float, float]:
    """The learning rate; fade of the average, less at first; two corrections of AdamW's averages, which start from 0"""
    slope = min(1, (step + 1) / WARM_UP)
    cosine = LAST_RATE + (1 - LAST_RATE) * .5 * (1 + math.cos(math.pi * min(1, step / self.all_steps)))
    s = self.steps_before + step
    return LEARNING_RATE * slope * cosine, min(AVERAGE, (s + 2) / (s + 11)), 1 - BETA1 ** (s + 1), math.sqrt(1 - BETA2 ** (s + 1))

  def train(self, plan:list[int]):   # plan: the map for each step
    steps = len(plan)
    self.loss.zero_()
    self.now.zero_()
    self.plan[:steps] = torch.tensor(plan, device='cuda')[:, None]
    self.mirrored[:steps] = torch.from_numpy((self.rng.random((steps, 1)) < MIRRORED).astype(np.float32)).to('cuda')
    self.rng.random((2, steps))   # NOTE: not used: once choices of maps played backwards and faster. The later draws have to stay the same
    self.rates[:steps] = torch.tensor([self.rates_at(self.steps + j) for j in range(steps)], device='cuda')

    before = torch.cuda.Event(blocking=True)
    for _ in plan:
      if self.steps == 2:   # recorded after two steps, in which torch and its libraries set themselves up. Recording does not run it
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph): self.training_step()
      if self.steps < 2: self.training_step()
      else: self.graph.replay()
      self.steps += 1
      # one step may wait behind the running one: so the GPU never waits for a launch, and the processor still sleeps
      done = torch.cuda.Event(blocking=True)
      done.record()
      before.synchronize()
      before = done

  @contextlib.contextmanager
  def averaged(self) -> Iterator[None]:   # with the averaged weights in place of the present ones
    aside = self.weights.clone()
    self.weights.copy_(self.average)
    yield
    self.weights.copy_(aside)

def wait_for_gpu():   # sleeps until the GPU is done: 2.5 ms of processor time a step, where polling took 40 and synchronize() 100
  e = torch.cuda.Event(blocking=True)
  e.record()
  e.synchronize()

# ---- before the first real map

def dream(maps:Maps, seed:int, all_steps:int) -> Learner:   # -> a learner for these maps that has been trained on made-up clips
  rng = np.random.default_rng(1000 + seed)
  dreamt = Maps(DREAM_CLIPS * DREAM_MAPS)
  for c in range(DREAM_CLIPS):
    jitter = dreams.between(rng, *DREAM_JITTER)
    rng.random()   # NOTE: not used; the clips' draws come after it
    classes, way = dreams.clip(rng, DREAM_MAPS, 'cuda', jitter)
    k = slice(c * DREAM_MAPS, (c + 1) * DREAM_MAPS)
    dreamt.classes[k, :, LEFT:LEFT + W] = classes[:, TOP_ROW:TOP_ROW + ROWS]
    dreamt.way[k] = torch.from_numpy(way.astype(np.float32)).to('cuda')
    dreamt.motion[k, :15] = normal_motion(np.stack([way[:, 0], way[:, 1], way[:, 1] - way[:, 2], way[:, 3], way[:, 4]], 1))
  dreamt.ask_near_edges(rng)

  dreamer = Learner(dreamt, seed, DREAM_STEPS)
  usable = [c * DREAM_MAPS + t for c in range(DREAM_CLIPS) for t in range(PAST_MAPS, DREAM_MAPS)]
  for j in range(0, DREAM_STEPS, 32): dreamer.train(dreamer.rng.choice(usable, min(32, DREAM_STEPS - j)).tolist())
  torch.cuda.synchronize()

  learner = Learner(maps, seed, all_steps)
  learner.steps_before = dreamer.steps
  for name in ('weights', 'average', 'moment1', 'moment2'): getattr(learner, name).copy_(getattr(dreamer, name))
  # to look at only: bytes a map in the last steps, share of asked pixels
  print(f'dreamt: {float(dreamer.loss) / 32 * ROWS * W / math.log(2) / 8:.1f}, {float(dreamt.asked_weight.mean())}', flush=True)
  return learner

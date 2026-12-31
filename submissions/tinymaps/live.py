"""live.py LINK MAPS MOTION   the GPU's side of the link to the map decoder (code_lane/link.h).

LINK: the file both programs share. For every map: take the classes and questions of the last map, hand over the weights and what
the past says about this map, then train until the next one.
The encoder ran the same thing, so it learned the same weights. MOTION: the file with the map motion; it may appear while the
made-up clips are still being trained on."""
from __future__ import annotations   # torch's types are named below, and it isn't always there
import mmap, os, sys, time
import ctypes as C
from collections.abc import Iterable, Iterator
import numpy as np
from sizes import CAUSAL, GATE, HIDDEN, LEFT, LOOK, PAST, ROWS, TAPS, UP, W

if __name__ == '__main__':   # not for inflate_lane.py: it takes SIZE from here before it loads torch
  import torch
  from torch.nn import functional as F
  import gpunet

# The layout of the file, field by field as in link.h: change neither alone. Every matrix but two: channel in, channel out
NETWORKS = 3
MOST_QUESTIONS = 60000

def floats(n:int, *shape:int) -> type[C.Array]: return (floats(*shape) if shape else C.c_float) * n

class Asked(C.Structure):
  _fields_ = [('y', C.c_uint16), ('x', C.c_uint16), ('node', C.c_uint8), ('c1', C.c_uint8), ('c2', C.c_uint8), ('bit', C.c_uint8), ('z', C.c_float)]

class RowsLayer(C.Structure):
  _fields_ = [('conv', floats(2, TAPS, CAUSAL, CAUSAL)), ('conv_offset', floats(CAUSAL)),
              ('past', floats(PAST, CAUSAL)), ('out', floats(CAUSAL, CAUSAL))]

class Network(C.Structure):
  _fields_ = [('first', floats(21, 6, CAUSAL)), ('layer', RowsLayer * len(UP)),
              ('rows_guess', floats(CAUSAL + PAST, 8)), ('rows_guess_offset', floats(8)),
              ('hidden', floats(CAUSAL + PAST, HIDDEN)), ('hidden_offset', floats(HIDDEN)),
              ('left', floats(LEFT, 6, HIDDEN)), ('near', floats(5 * (2 * LOOK + 1), HIDDEN)),
              ('deep1', floats(HIDDEN, HIDDEN)), ('deep1_offset', floats(HIDDEN)),
              ('deep2', floats(HIDDEN, HIDDEN)), ('deep2_offset', floats(HIDDEN)),
              ('guess', floats(5, HIDDEN)), ('guess_offset', floats(8)), ('fix', floats(5, HIDDEN)), ('fix_offset', floats(8)),
              ('gate', floats(HIDDEN, GATE)), ('gate_offset', floats(GATE)), ('gate_question', floats(20, GATE)),
              ('gate_out', floats(GATE)), ('gate_out_offset', floats(8)),
              ('past_features', floats(ROWS, W, PAST)), ('start', floats(ROWS, W, CAUSAL)), ('past_guess', floats(ROWS, W, 8))]

class Link(C.Structure):
  _fields_ = [('maps_in', C.c_uint32), ('past_out', C.c_uint32), ('quit', C.c_uint32), ('questions', C.c_int32), ('unused', C.c_int32 * 12),
              ('net', Network * NETWORKS), ('classes', C.c_uint8 * W * ROWS), ('question', Asked * MOST_QUESTIONS)]

SIZE = C.sizeof(Link)
view = np.ctypeslib.as_array

def weights_for(net:gpunet.Net, place:Network) -> Iterator[tuple[np.ndarray, torch.Tensor]]:   # where in the link -> what goes there
  # the classes come in as a table: one hot, and once more inside "classes less the guess". The guess's own part is in `start` already
  w = net.first.weight.float()
  yield view(place.first)[:, :5], (w[:, :5] + w[:, 5:10]).reshape(CAUSAL, 5, 21).permute(2, 1, 0)
  for layer, p in zip(net.layer, place.layer):
    yield view(p.conv), layer.conv.weight.permute(2, 3, 1, 0)
    yield view(p.conv_offset), layer.conv.bias
    yield view(p.past), layer.past.weight[:, :, 0, 0].T
    yield view(p.out), layer.out.weight[:, :, 0, 0].T
  yield view(place.rows_guess)[:, :5], net.rows_guess.weight[:, :, 0, 0].T
  yield view(place.left)[:, :5], net.left.weight.T.reshape(LEFT, 5, HIDDEN)
  for name in ('hidden', 'near', 'deep1', 'deep2', 'gate', 'gate_question', 'gate_out'):
    yield view(getattr(place, name)), getattr(net, name).weight.T
  for name in ('guess', 'fix'): yield view(getattr(place, name)), getattr(net, name).weight   # these two the other way round: channel out, channel in
  for name in ('rows_guess', 'hidden', 'deep1', 'deep2', 'guess', 'fix', 'gate', 'gate_out'):
    offset = getattr(net, name).bias
    yield view(getattr(place, name + '_offset'))[:len(offset)], offset

class Sender:   # one network's way into the link: copies start on the GPU and are written once they have arrived
  def __init__(self, place:Network):
    self.place = place
    self.pinned: dict[str, torch.Tensor] = {}

  def copy(self, name:str, t:torch.Tensor):
    if name not in self.pinned: self.pinned[name] = torch.empty(t.shape, dtype=t.dtype).pin_memory()
    self.pinned[name].copy_(t, non_blocking=True)

  def start(self, net:gpunet.Net, **activations:torch.Tensor):
    self.names = list(activations)
    for name, t in activations.items(): self.copy(name, t.float()[0].permute(1, 2, 0).contiguous())
    pairs = [(where, t.detach().float()) for where, t in weights_for(net, self.place)]
    self.where = [where for where, _ in pairs]
    self.copy('weights', torch.cat([t.reshape(-1) for _, t in pairs]))   # in one piece
    self.arrived = torch.cuda.Event(blocking=True)
    self.arrived.record()

  def finish(self):
    self.arrived.synchronize()
    values = self.pinned['weights'].numpy()
    i = 0
    for where in self.where:
      where[...] = values[i:i + where.size].reshape(where.shape)
      i += where.size
    for name in self.names: np.copyto(view(getattr(self.place, name)), self.pinned[name].numpy())

def same_bits_every_time():
  torch.use_deterministic_algorithms(True, warn_only=False)
  torch.utils.deterministic.fill_uninitialized_memory = False
  torch.backends.cudnn.deterministic = True
  torch.backends.cudnn.benchmark = False
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False

# printed now and then: two runs with the same sums did the same
def checksum(tensors:Iterable[torch.Tensor]) -> float: return float(sum(p.double().abs().sum() for p in tensors))

def wait_for_map(link:Link, k:int):   # until the decoder starts on map k
  t = time.time()
  i = 0
  while link.maps_in < k + 1:
    i += 1
    time.sleep(0 if i < 50 else 2e-4)
    if link.quit or time.time() - t > 1800: raise SystemExit('the coder is gone')

def main(path:str, n:int, motion:str):
  same_bits_every_time()
  torch.set_num_threads(1)
  with open(path, 'r+b') as file: link = Link.from_buffer(mmap.mmap(file.fileno(), SIZE))
  classes, questions = view(link.classes), view(link.question)
  senders = [Sender(place) for place in link.net]

  # the same network from different random starts; they share the maps
  t0 = time.time()
  maps = gpunet.Maps(n)
  learners = [gpunet.dream(maps, seed, gpunet.STEPS_PER_MAP * (n - 3)) for seed in range(1, NETWORKS + 1)]
  torch.cuda.synchronize()
  torch.cuda.empty_cache()
  print('dreams %.1f s' % (time.time() - t0), 'hash %.12g' % checksum(p for l in learners for p in l.params), flush=True)

  while not os.path.exists(motion): time.sleep(.02)
  maps.set_motion(np.fromfile(motion, np.int32).reshape(-1, 5))
  spent = dict(wait=0., past=0., train=0.)

  def report(what:str|int, digits:int):
    averages = [(l.params, l.pieces(l.average)) for l in learners]
    total = checksum(own[p] for params, own in averages for p in params)
    print(what, {a: round(b, 1) for a, b in spent.items()}, f'hash %.{digits}g' % total, flush=True)

  print('ready', flush=True)
  for k in range(n):
    t0 = time.time()
    wait_for_map(link, k)
    t1 = time.time()
    spent['wait'] += t1 - t0
    if k:
      asked = questions[:link.questions].copy()   # needed for training only: used after the decoder has got what it waits for
      maps.add_map(k - 1, torch.from_numpy(classes.copy()))
    with torch.no_grad():
      for l, sender in zip(learners, senders):
        t = torch.tensor([k], device='cuda')
        with l.averaged():
          with gpunet.half_precision():
            h, guess = l.net.past(maps.look_back(t, torch.zeros(1, device='cuda')), F.pad(maps.motion.index_select(0, t), (0, 2)))
            # the first causal layer as far as it depends on the past alone
            less = -guess.float().softmax(1)[:, :, :ROWS - 1]
            start = F.conv2d(F.pad(less, (3, 3, 3, 0)), l.net.first.weight[:, 5:], l.net.first.bias) + l.net.first_past(h)
          sender.start(l.net, past_features=h, start=start, past_guess=F.pad(guess, (0, 0, 0, 0, 0, 3)))
      for sender in senders: sender.finish()   # the first network's numbers are written while the GPU works on the second
    link.past_out = k + 1
    t2 = time.time()
    spent['past'] += t2 - t1

    if k: maps.add_questions(k - 1, asked)
    if k >= 2:
      for l in learners: l.train(l.choose(k - 1, gpunet.STEPS_PER_MAP))
      spent['cpu'] = time.process_time()
      gpunet.wait_for_gpu()
    spent['train'] += time.time() - t2
    if k % 25 == 0: report(k, 10)
  report('networks done', 14)

if __name__ == '__main__':
  try:
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
  except Exception:
    with open(sys.argv[1], 'r+b') as f:   # tells the decoder not to wait for this program any more
      f.seek(Link.quit.offset)
      f.write(b'\1\0\0\0')
    raise

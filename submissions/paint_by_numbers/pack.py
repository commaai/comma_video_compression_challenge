"""Adaptive binary arithmetic coding for small integers. Integer maths only, so it is exact everywhere."""
from math import prod


class Coder:
  """Encodes when data is None, otherwise decodes data."""

  def __init__(self, data=None):
    self.data, self.pos, self.out = data, 0, bytearray()
    self.low, self.high, self.code = 0, 0xffffffff, 0
    self.models = {}  # context -> (probability of a one, times seen)
    if data is not None:
      for _ in range(4):
        self.code = self.code << 8 | self._next_byte()

  def _next_byte(self):
    byte = self.data[self.pos] if self.pos < len(self.data) else 0
    self.pos += 1
    return byte

  def bit(self, context, bit=None):
    p, seen = self.models.get(context, (32768, 0))
    mid = self.low + ((self.high - self.low) * p >> 16)
    if self.data is not None:
      bit = int(self.code <= mid)
    if bit:
      self.high = mid
    else:
      self.low = mid + 1

    p += ((65535 if bit else 0) - p) // (seen + 2)
    self.models[context] = (min(max(p, 256), 65280), min(seen + 1, 60))

    while (self.low ^ self.high) >> 24 == 0:
      if self.data is None:
        self.out.append(self.high >> 24)
      else:
        self.code = (self.code << 8 | self._next_byte()) & 0xffffffff
      self.low = self.low << 8 & 0xffffffff
      self.high = (self.high << 8 | 255) & 0xffffffff
    return bit

  def number(self, context, value=None):
    """A signed integer: is it zero, its sign, how many bits it has, then those bits."""
    encoding = self.data is None

    def ask(question, answer):
      return self.bit((context, *question), int(answer) if encoding else None)

    if ask(('zero',), value == 0):
      return 0
    negative = ask(('sign',), encoding and value < 0)
    size = abs(value) if encoding else 0
    bits = 0
    while ask(('bits', bits), size >> (bits + 1) != 0):
      bits += 1
    result = 1
    for i in range(bits - 1, -1, -1):
      # the top bits depend on each other, the low ones are close to random
      where = result if bits - i < 3 else i
      result = result << 1 | ask(('value', bits, where), size >> i & 1)
    return -result if negative else result

  def finish(self):
    return bytes(self.out) + self.high.to_bytes(4, 'big')[:2]


def code_weights(coder, layers, ints=None):
  """Codes the rounded weights of each layer. Weights near large ones are expected to be large too."""
  result = {}
  for name, shape in layers:
    count = prod(shape)
    row = count // shape[0]
    values = list(ints[name]) if ints is not None else [0] * count
    for i in range(count):
      nearby = 0
      if i >= 1:
        nearby += 2 * abs(values[i - 1])
      if i >= 2:
        nearby += abs(values[i - 2])
      if i >= row:
        nearby += 2 * abs(values[i - row])
      context = (name, min(7, nearby.bit_length()))
      values[i] = coder.number(context, values[i] if ints is not None else None)
    result[name] = values
  return result

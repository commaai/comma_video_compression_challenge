"""Enlarges a picture of 384 x 512 to 874 x 1164 whole numbers, so that shrinking it again gives the first one back almost exactly.

The networks that judge the video shrink every frame to 384 x 512, bilinearly without smoothing: each small pixel is a weighted
mean of 4 large ones, and no two small pixels share one.
So the large picture may be anything sensible (bicubic here), and then the 4 pixels behind every small one are set to whole
numbers whose weighted mean hits the wanted value."""
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F
from kernels import Kernels
from sizes import FRAME_H, FRAME_W, H, W

FULL_MISS, FINE_MISS = 0.004, 0.001   # full() and fine() look further where they miss by more

# for every small row (or column): the two large ones it is made of, and the share of the second. In single precision, as the
# judges' code does it
def taps(n_in:int, n_out:int) -> tuple[Tensor, Tensor, Tensor]:
  scale = np.float32(n_in) / np.float32(n_out)
  at = scale * (np.arange(n_out, dtype=np.float32) + np.float32(0.5)) - np.float32(0.5)
  at = np.maximum(at, np.float32(0.0))
  first = at.astype(np.int64)
  share = (at - first.astype(np.float32)).astype(np.float32)
  return torch.from_numpy(first), torch.from_numpy(np.minimum(first + 1, n_in - 1)), torch.from_numpy(share)

# The two searches as GPU kernels, one thread a value.
# T: the wanted values; W: 4 weights a small pixel, largest first; at: where its 4 large pixels lie; px, big: pixels of a small
# and of a large picture; tol: a miss that is good enough
KERNEL = r"""
static __device__ __forceinline__ float between(float v, float low, float high) { return fminf(fmaxf(v, low), high); }

static __device__ __forceinline__ void store(unsigned char* o, const int* q, float v0, float v1, float v2, float v3) {
  o[q[0]] = (unsigned char)v0;
  o[q[1]] = (unsigned char)v1;
  o[q[2]] = (unsigned char)v2;
  o[q[3]] = (unsigned char)v3;
}

/* a, b, c: how far the first three pixels are above the fourth, k. Differences up to 2 are tried, and where that misses by more than
   tol, up to 16 for two of them */
extern "C" __global__ void dither(int n, const float* T, const float* W, const int* at, unsigned char* out, int px, int big, float tol) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int p = i % px, m = i / px;
  const float t = T[i], w0 = W[4 * p], w1 = W[4 * p + 1], w2 = W[4 * p + 2];
  float best = 1e30f, v0 = 0, v1 = 0, v2 = 0, v3 = 0;
  for (int a = -2; a <= 2; a++) for (int b = -2; b <= 2; b++) for (int c = -2; c <= 2; c++) {
    const float r = t - (w0 * a + w1 * b + w2 * c);
    const int lo = min(0, min(a, min(b, c))), hi = max(0, max(a, max(b, c)));
    const float k = between(rintf(r), (float)-lo, 255.f - hi), e = fabsf(r - k);
    if (e < best) { best = e; v0 = k + a; v1 = k + b; v2 = k + c; v3 = k; }
  }
  if (best > tol) for (int a = -16; a <= 16; a++) for (int b = -16; b <= 16; b++) {
    const float r = t - (w0 * a + w1 * b);
    const int lo = min(0, min(a, b)), hi = max(0, max(a, b));
    const float k = between(rintf(r), (float)-lo, 255.f - hi), e = fabsf(r - k);
    if (e < best) { best = e; v0 = k + a; v1 = k + b; v2 = k; v3 = k; }
  }
  store(out + (size_t)m * big, at + 4 * p, v0, v1, v2, v3);
}

/* Every pair of differences a, b up to r is tried for the second and third pixel, x = k + a and y = k + b; r grows until the miss is
   small enough. The first pixel, k, does the rough work, the fourth, z, takes up the rest; where it would have to move by more than
   24, x and y move first */
extern "C" __global__ void fine(int n, const float* T, const float* W, const int* at, unsigned char* out, int px, int big, float tol) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int p = i % px, m = i / px;
  const float t = T[i], w1 = W[4 * p + 1], w2 = W[4 * p + 2], w3 = W[4 * p + 3];
  float best = 1e30f, v0 = 0, v1 = 0, v2 = 0, v3 = 0;
  for (int r = 4; r <= 32 && best > tol; r *= 2) for (int a = -r; a <= r; a++) for (int b = -r; b <= r; b++) {
    float q = t - w1 * a - w2 * b, e;
    const float k = between(rintf(q), (float)max(0, max(-a, -b)), 255.f - max(0, max(a, b)));
    q -= k;
    float x = k + a, y = k + b, z = k;
    e = fabsf(q) - 24.f * (w2 + w3);
    if (e > 0) {
      e = between(copysignf(ceilf(e / fmaxf(w1, 1e-6f)), q), -x, 255.f - x);
      q -= w1 * e;
      x += e;
    }
    e = fabsf(q) - 24.f * w3;
    if (e > 0) {
      e = between(copysignf(ceilf(e / fmaxf(w2, 1e-6f)), q), -y, 255.f - y);
      q -= w2 * e;
      y += e;
    }
    e = between(rintf(q / fmaxf(w3, 1e-6f)), -z, 255.f - z);
    q -= w3 * e;
    z += e;
    if (fabsf(q) < best) { best = fabsf(q); v0 = k; v1 = x; v2 = y; v3 = z; }
  }
  store(out + (size_t)m * big, at + 4 * p, v0, v1, v2, v3);
}
"""

class Dither:
  def __init__(self, dev:torch.device):
    y0, y1, fy = taps(FRAME_H, H)
    x0, x1, fx = taps(FRAME_W, W)
    assert (y0[1:] > y1[:-1]).all() and (x0[1:] > x1[:-1]).all(), 'blocks overlap'
    upper, lower, left, right = (1 - fy)[:, None], fy[:, None], (1 - fx)[None], fx[None]
    weights, order = torch.stack([upper * left, upper * right, lower * left, lower * right], -1).sort(dim=-1, descending=True)
    at = torch.stack([y[:, None] * FRAME_W + x for y in (y0, y1) for x in (x0, x1)], -1).gather(-1, order)
    self.weights, self.at = weights.to(dev), at.int().to(dev)   # of the 4 large pixels behind every small one, largest weight first
    self.kernels = Kernels(KERNEL, [], ['libnvrtc.so.12', 'libnvrtc.so.13', 'libnvrtc.so'])

  @torch.no_grad()
  def run(self, name:str, T:Tensor, miss:float) -> Tensor:   # T: n x 3 x H x W -> n x 3 x FRAME_H x FRAME_W, uint8
    T = T.clamp(0.0, 255.0).contiguous()
    large = F.interpolate(T, size=(FRAME_H, FRAME_W), mode='bicubic', align_corners=False)
    out = large.clamp(0.0, 255.0).round().to(torch.uint8).contiguous()
    self.kernels(name, T.numel(), T.numel(), T, self.weights, self.at, out, H * W, FRAME_H * FRAME_W, miss)
    return out

  def full(self, T:Tensor) -> Tensor: return self.run('dither', T, FULL_MISS)
  # about six times closer: for the first frame, whose motion PoseNet reads to a part in 10,000
  def fine(self, T:Tensor) -> Tensor: return self.run('fine', T, FINE_MISS)

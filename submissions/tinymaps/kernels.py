"""GPU kernels: how they are compiled and started, and those of the networks' training step. dz_dither.py has two more.

A T4 spends two thirds of a plain torch training step on reading and writing features, once for every small operation. These
kernels do norm, activation, dropout and offsets in one pass each.
They are compiled when the program starts by the NVRTC that comes with torch, straight to machine code, so their bits depend on that library alone."""
import functools, glob, os
import ctypes as C
import torch

def library(names:list[str]) -> C.CDLL:   # from the system, or from the packages that come with torch
  for n in names:
    try:
      return C.CDLL(n)
    except OSError:
      pass
  packages = os.path.dirname(os.path.dirname(torch.__file__))
  for n in names:
    for f in glob.glob(os.path.join(packages, 'nvidia', '*', 'lib*', n)): return C.CDLL(f)
  raise OSError(names)

def check(result:int, what:str): assert result == 0, f'{what}: {result}'

class Kernels:
  def __init__(self, source:str, options:list[str], nvrtc:list[str]):   # nvrtc: names of the compiler's library, the first one found is used
    compiler = library(nvrtc)
    self.cuda = library(['libcuda.so.1', 'libcuda.so'])
    major, minor = torch.cuda.get_device_capability()
    flags = [o.encode() for o in (f'--gpu-architecture=sm_{major}{minor}', '--fmad=false', *options)]
    program, size = C.c_void_p(), C.c_size_t()
    check(compiler.nvrtcCreateProgram(C.byref(program), source.encode(), b'kernels.cu', 0, None, None), 'create')
    if compiler.nvrtcCompileProgram(program, len(flags), (C.c_char_p * len(flags))(*flags)):
      compiler.nvrtcGetProgramLogSize(program, C.byref(size))
      log = C.create_string_buffer(size.value)
      compiler.nvrtcGetProgramLog(program, log)
      raise RuntimeError(log.value.decode()[:6000])
    check(compiler.nvrtcGetCUBINSize(program, C.byref(size)), 'size')
    self.code = C.create_string_buffer(size.value)
    check(compiler.nvrtcGetCUBIN(program, self.code), 'code')
    compiler.nvrtcDestroyProgram(C.byref(program))

    torch.zeros(1, device='cuda')   # so that torch has set up the GPU
    self.module = C.c_void_p()
    check(self.cuda.cuModuleLoadData(C.byref(self.module), self.code), 'load')
    self.functions: dict[str, C.c_void_p] = {}

  def __call__(self, name:str, threads:int, *values:torch.Tensor|float|int):   # values: the kernel's arguments
    if name not in self.functions:
      self.functions[name] = C.c_void_p()
      check(self.cuda.cuModuleGetFunction(C.byref(self.functions[name]), self.module, name.encode()), name)
    v = [C.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else C.c_float(x) if isinstance(x, float) else C.c_int(x) for x in values]
    arguments = (C.c_void_p * len(v))(*[C.cast(C.byref(x), C.c_void_p) for x in v])
    stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
    check(self.cuda.cuLaunchKernel(self.functions[name], (threads + 255) // 256, 1, 1, 256, 1, 1, 0, stream, arguments, None), name)

# ---- the networks' kernels. CH: channels, set when compiled. Features are half floats, all channels of a pixel side by side
KERNELS = r'''
typedef unsigned short u16;
typedef unsigned int u32;
#define K (CH / 8)   /* pieces of 8 channels = 16 bytes a pixel */
#define DEV static __device__ __forceinline__
#define EACH(k, n) _Pragma("unroll") for (int k = 0; k < (n); k++)

DEV float h2f(u32 u) { float f; const u16 h = (u16)u; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
DEV u32 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
DEV void get(const uint4 q, float* v) {
  v[0] = h2f(q.x); v[1] = h2f(q.x >> 16);
  v[2] = h2f(q.y); v[3] = h2f(q.y >> 16);
  v[4] = h2f(q.z); v[5] = h2f(q.z >> 16);
  v[6] = h2f(q.w); v[7] = h2f(q.w >> 16);
}
DEV uint4 put(const float* v) {
  return make_uint4(f2h(v[0]) | f2h(v[1]) << 16, f2h(v[2]) | f2h(v[3]) << 16, f2h(v[4]) | f2h(v[5]) << 16, f2h(v[6]) | f2h(v[7]) << 16);
}
DEV u32 stir(u32 h) { h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; return h ^ h >> 16; }
DEV float gate(float x) { return 1.f / (1.f + expf(-x)); }   /* silu(x) = x * gate(x) */

/* P neighbouring threads share a pixel, 16 bytes each, so that a warp reads one stretch of memory. tot: the sum over them */
#if CH == 32
#define P 4
DEV float tot(float a) { a += __shfl_xor_sync(~0u, a, 1); a += __shfl_xor_sync(~0u, a, 2); return a; }
#else
#define P 8
DEV float tot(float a) { a += __shfl_xor_sync(~0u, a, 1); a += __shfl_xor_sync(~0u, a, 2); a += __shfl_xor_sync(~0u, a, 4); return a; }
#endif

/* this thread: pixel i, piece k of it, f: where that lies; threads without work go along, because tot() needs all */
#define HERE \
  const int t_ = blockIdx.x * blockDim.x + threadIdx.x, i = t_ / P, k = t_ % P; \
  const bool on = i < n && k < K; \
  const size_t f = (size_t)i * K + k;
/* float a = 1 / rms of the pixel's channels v */
#define SQ(v, a) \
  float a = 0; \
  EACH(m, 8) a = fmaf(v[m], v[m], a); \
  a = 1.f / sqrtf(tot(a) * (1.f / CH) + 1e-4f);

/* u = x / rms, with dW pixels (some rows) of zeros before every map of HW pixels; s: 1 / rms */
extern "C" __global__ void normpad(const int n, const uint4* __restrict__ x, uint4* __restrict__ u, float* __restrict__ s, const int HW,
                                   const int dW) {
  HERE
  const int R = HW + dW, b = i / R, r = i - b * R - dW, j = b * HW + r;
  const bool d = on && r >= 0;
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (d) get(x[(size_t)j * K + k], v);
  SQ(v, t)
  if (d && k == 0) s[j] = t;
  EACH(m, 8) v[m] *= t;
  if (on) u[f] = put(v);
}

/* g += the way back through it */
extern "C" __global__ void normpad_back(const int n, const uint4* __restrict__ gu, const uint4* __restrict__ u, const float* __restrict__ s,
                                        uint4* __restrict__ g, const int HW, const int dW) {
  HERE
  const size_t o = (size_t)(i + (i / HW + 1) * dW) * K + k;
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0}, w[8] = {0, 0, 0, 0, 0, 0, 0, 0}, e[8], t = 0;
  if (on) { get(gu[o], v); get(u[o], w); }
  EACH(m, 8) t = fmaf(v[m], w[m], t);
  t = tot(t) * (1.f / CH);
  if (on) {
    const float z = s[i];
    get(g[f], e);
    EACH(m, 8) e[m] = fmaf(z, fmaf(-t, w[m], v[m]), e[m]);
    g[f] = put(e);
  }
}

/* v = x / rms, u = silu(v) */
extern "C" __global__ void normact(const int n, const uint4* __restrict__ x, uint4* __restrict__ u, uint4* __restrict__ v_, float* __restrict__ s) {
  HERE
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (on) get(x[f], v);
  SQ(v, t)
  if (on) {
    if (k == 0) s[i] = t;
    EACH(m, 8) v[m] *= t;
    v_[f] = put(v);
    EACH(m, 8) v[m] *= gate(v[m]);
    u[f] = put(v);
  }
}

/* g = old g (if add) + the way back through it */
extern "C" __global__ void normact_back(const int n, const uint4* __restrict__ gu, const uint4* __restrict__ v_, const float* __restrict__ s,
                                        uint4* __restrict__ g, const int add) {
  HERE
  float r[8] = {0, 0, 0, 0, 0, 0, 0, 0}, w[8] = {0, 0, 0, 0, 0, 0, 0, 0}, e[8], t = 0;
  if (on) { get(gu[f], r); get(v_[f], w); }
  EACH(m, 8) {
    const float q = gate(w[m]);
    r[m] *= q * fmaf(w[m], 1.f - q, 1.f);
    t = fmaf(r[m], w[m], t);
  }
  t = tot(t) * (1.f / CH);
  if (on) {
    const float z = s[i];
    if (add) get(g[f], e);
    else EACH(m, 8) e[m] = 0;
    EACH(m, 8) e[m] = fmaf(z, fmaf(-t, w[m], r[m]), e[m]);
    g[f] = put(e);
  }
}

/* y = dropout(silu(c + b)); c becomes the slope. cut / 256: how often a value is dropped, up: 1 / (1 - that); group: this many pixels in a
   row share their mask, which is a hash of the step, the layer (id) and the place */
extern "C" __global__ void act(const int n, uint4* __restrict__ c, const float* __restrict__ b, uint4* __restrict__ y,
                               const long long* __restrict__ step, const int id, const int cut, const float up, const int group) {
  HERE
  if (!on) return;
  const u32 key = stir((u32)step[0] * 0x9E3779B1u + (u32)id * 0x7F4A7C15u + 12345u), a = (u32)(i / group) * (2 * K) + 2 * k;
  float v[8], w[8];
  get(c[f], v);
  const u32 r0 = stir(key ^ a * 0x9E3779B1u), r1 = stir(key ^ (a + 1) * 0x9E3779B1u);
  EACH(m, 8) {
    const float x = v[m] + b[8 * k + m], q = gate(x), z = (int)(((m < 4 ? r0 : r1) >> 8 * (m & 3)) & 255u) >= cut ? up : 0.f;
    w[m] = x * q * z;
    v[m] = q * fmaf(x, 1.f - q, 1.f) * z;
  }
  y[f] = put(w);
  c[f] = put(v);
}

/* g *= slope d; part: sums of g over 32 pixels, a row each: the gradient of the offsets. Here a warp takes 32 pixels in P steps */
extern "C" __global__ void act_back(const int n, uint4* __restrict__ g, const uint4* __restrict__ d, float* __restrict__ part) {
  const int t_ = blockIdx.x * blockDim.x + threadIdx.x, w_ = t_ / 32, l = t_ % 32, k = l % P;
  float a[8] = {0, 0, 0, 0, 0, 0, 0, 0}, v[8], w[8];
  for (int q = 0; q < P; q++) {
    const int i = w_ * 32 + q * (32 / P) + l / P;
    if (i < n && k < K) {
      const size_t f = (size_t)i * K + k;
      get(g[f], v);
      get(d[f], w);
      EACH(m, 8) { v[m] *= w[m]; a[m] += v[m]; }
      g[f] = put(v);
    }
  }
  EACH(m, 8) { for (int h = P; h < 32; h <<= 1) a[m] += __shfl_xor_sync(~0u, a[m], h); }
  if (l < K) EACH(m, 8) part[(size_t)w_ * CH + 8 * k + m] = a[m];
}

/* g[at[i]] += a[i], for rows that are all different */
extern "C" __global__ void add_rows(const int n, uint4* __restrict__ g, const uint4* __restrict__ a, const long long* __restrict__ at) {
  HERE
  if (!on) return;
  const size_t o = (size_t)at[i] * K + k;
  float v[8], w[8];
  get(g[o], v);
  get(a[f], w);
  EACH(m, 8) v[m] += w[m];
  g[o] = put(v);
}

/* AdamW on all weights at once, with clipping (nrm: the gradient's size, ls: its scale) and the running average e of the weights.
   q: rate, fade of the average, 1 - b1^t, sqrt(1 - b2^t); the first nw weights decay */
extern "C" __global__ void adamw(const int n, float* __restrict__ p, const float* __restrict__ g, float* __restrict__ m, float* __restrict__ v,
                                 float* __restrict__ e, const float* __restrict__ q, const float* __restrict__ nrm, const int nw, const float b1,
                                 const float b2, const float wd, const float clip, const float ls) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float c = clip / (nrm[0] / ls + 1e-6f), a = g[i] * ((c < 1.f ? c : 1.f) / ls);
  const float M = fmaf(b1, m[i], (1.f - b1) * a), V = fmaf(b2, v[i], (1.f - b2) * a * a);
  m[i] = M;
  v[i] = V;
  float w = p[i];
  if (i < nw) w *= 1.f - q[0] * wd;
  w -= q[0] / q[2] * M / (sqrtf(V) / q[3] + 1e-8f);
  p[i] = w;
  e[i] = fmaf(q[1], e[i], (1.f - q[1]) * w);
}

/* What the past says at every pixel: for map T[b] the J maps before it, each read where this pixel was then (the coder's motion model), bilinear.
   cls: all maps, hh rows of `pitch` bytes with `left` before the picture; way: 5 motion numbers a map; turn: 1 = mirrored; y0: the first row's
   place in the whole picture. out, 80 values a pixel: 3 fading averages of the classes (15), the average at the same pixel without motion (5),
   the first six moved maps one by one (30), the two maps before unmoved (10), logarithms of the four averages (20) */
#define WID 512
extern "C" __global__ void history(const int n, const unsigned char* __restrict__ cls, const float* __restrict__ way, const long long* __restrict__ T,
                                   const float* __restrict__ turn, uint4* __restrict__ out, const int hh, const int pitch, const int left,
                                   const int y0, const int J) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int b = i / (hh * WID), y = i / WID % hh, x_ = i % WID, x = turn[b] > 0.f ? WID - 1 - x_ : x_, t = (int)T[b];
  const float fade[4] = {.5f, .75f, .92f, .92f};
  float o[80], a[4][5], p[4] = {1.f, 1.f, 1.f, 1.f}, z[4] = {0, 0, 0, 0};   /* sums, weights now, sums of weights */
  for (int k = 0; k < 80; k++) o[k] = 0;
  for (int k = 0; k < 20; k++) a[k / 5][k % 5] = 0;

  float v = (float)(y + y0) + .5f, u = (float)x + .5f;   /* where the pixel was */
  int e = t;
  for (int j = 0; j < J && t > 0; j++) {
    if (e > 0) {   /* one map further back; at the start of the video map 0 is read again and again */
      const float *w = way + 5 * e, k = w[0], h = w[1], m = w[2], sx = w[3], r = w[4];
      const float f = v - h, c = u - 262.f, d = 1.f + k * (f > 0 ? f : 0.f);
      v = m + f / d - r * c;
      u = 262.f + c / d - sx + r * f;
      e--;
    }
    const unsigned char* M = cls + (size_t)e * hh * pitch + left;
    float py = v - (float)y0 - .5f, px = u - .5f;
    py = py < 0 ? 0 : py > hh - 1 ? hh - 1 : py;
    px = px < 0 ? 0 : px > WID - 1 ? WID - 1 : px;
    const int iy = (int)py, ix = (int)px, jy = iy + 1 < hh ? iy + 1 : iy, jx = ix + 1 < WID ? ix + 1 : ix;
    const float fy = py - iy, fx = px - ix;
    float w[6] = {0, 0, 0, 0, 0, 0};
    w[M[iy * pitch + ix]] += (1 - fy) * (1 - fx);
    w[M[iy * pitch + jx]] += (1 - fy) * fx;
    w[M[jy * pitch + ix]] += fy * (1 - fx);
    w[M[jy * pitch + jx]] += fy * fx;
    const int raw = M[y * pitch + x];
    for (int g = 0; g < 3; g++) for (int c = 0; c < 5; c++) a[g][c] += p[g] * w[c];
    if (raw < 5) a[3][raw] += p[3];
    for (int g = 0; g < 4; g++) { z[g] += p[g]; p[g] *= fade[g]; }
    if (j < 6) for (int c = 0; c < 5; c++) o[20 + 5 * j + c] = w[c];
    if (j < 2 && raw < 5) o[50 + 5 * j + raw] = 1.f;
  }
  for (int c = 0; c < 5; c++) for (int g = 0; g < 4; g++) {
    const float q = z[g] > 0 ? a[g][c] / z[g] : .2f;
    o[5 * g + c] = q;
    o[60 + 5 * g + c] = logf(q + .004f) * .25f;
  }
  for (int k = 0; k < 10; k++) out[(size_t)i * 10 + k] = put(o + 8 * k);
}

/* ln of a mix (w) of the three fading averages, the first 15 of a pixel's m inputs; and what the way back needs for w */
extern "C" __global__ void blend(const int n, const u16* __restrict__ x, const float* __restrict__ w, float* __restrict__ base, const int m) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u16* a = x + (size_t)i * m;
  EACH(c, 5) {
    const float q = w[0] * h2f(a[c]) + w[1] * h2f(a[5 + c]) + w[2] * h2f(a[10 + c]);
    base[(size_t)i * 5 + c] = logf((q > 0.f ? q : 0.f) + .004f);
  }
}
extern "C" __global__ void blend_back(const int n, const u16* __restrict__ x, const float* __restrict__ base, const float* __restrict__ g,
                                      float* __restrict__ out, const int m) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const u16* a = x + (size_t)i * m;
  float o[3] = {0, 0, 0};
  EACH(c, 5) {
    const float r = g[(size_t)i * 5 + c] * expf(-base[(size_t)i * 5 + c]);
    EACH(j, 3) o[j] = fmaf(r, h2f(a[5 * j + c]), o[j]);
  }
  EACH(j, 3) out[(size_t)i * 3 + j] = o[j];
}
'''

A_THREAD_EACH = ('act_back', 'adamw', 'history', 'blend', 'blend_back')   # one thread a pixel or weight; the others take P threads a pixel

@functools.cache
def compiled(channels:int) -> Kernels:
  return Kernels(KERNELS, ['-std=c++17', f'-DCH={channels}'], ['libnvrtc.so.12', 'libnvrtc.so.13', 'libnvrtc.so.11.2', 'libnvrtc.so'])

def run(name:str, channels:int, n:int, *values:torch.Tensor|float|int):   # n: pixels, or weights; every kernel's first argument
  threads = n if name in A_THREAD_EACH else n * (4 if channels == 32 else 8)
  compiled(channels)(name, threads, n, *values)

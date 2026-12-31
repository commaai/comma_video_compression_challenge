/* What every part uses: the sizes, maps with a border, memory, and arithmetic of our own.
   The encoder ran this same program, so every number has to come out the same on every machine: no exp, log or sin from a
   library, and sums always in the same order. */
#ifndef COMMON_H
#define COMMON_H
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

enum { H = 384, W = 512, MAPS = 600 };
/* classes of a pixel: road, lane marking, everything beyond the road, vehicle, our own car; and what lies outside the picture */
enum { ROAD, LANE, BEYOND, VEHICLE, HOOD, OUTSIDE };

/* A bordered map: 8 more pixels all round, so that reading near a pixel needs no care. Its pointer is that of pixel (0, 0) */
enum { BORDER = 8, PW = W + 2 * BORDER, PH = H + 2 * BORDER, BORDERED = PW * PH, ORIGIN = BORDER * PW + BORDER };
static inline int at(const uint8_t *m, int y, int x) { return m[y * PW + x]; }

#define INLINE static inline __attribute__((always_inline))

static void die(const char *why) {
  fprintf(stderr, "map decoder: %s\n", why);
  exit(1);
}

/* Zeroed memory, never given back. Large pieces in huge pages if the system has them; middling ones share those. Only for the
   main thread, or before the others start */
static void *alloc_zeroed(size_t bytes) {
  static char *pool = NULL;
  static size_t left = 0;
  const size_t huge = (size_t)1 << 21;
  bytes = (bytes + 63) / 64 * 64;
  const int pooled = bytes >= 1 << 15 && bytes < huge;
  if (pooled && left >= bytes) {
    void *p = pool;
    pool += bytes;
    left -= bytes;
    return p;
  }
  void *p;
  const size_t n = pooled ? 16 * huge : bytes;
  if (posix_memalign(&p, n >= huge ? huge : 64, n)) die("out of memory");
  if (n >= huge) madvise(p, n, MADV_HUGEPAGE);
  memset(p, 0, n);
  if (pooled) {
    pool = (char *)p + bytes;
    left = n - bytes;
  }
  return p;
}
static uint8_t *new_map(int fill) {
  uint8_t *m = alloc_zeroed(BORDERED);
  memset(m, fill, BORDERED);
  return m + ORIGIN;
}
static inline int bordered(int i) { return i / W * PW + i % W; }   /* place y * W + x -> its place in a bordered map */
static void copy_map(uint8_t *to, const uint8_t *from) { memcpy(to - ORIGIN, from - ORIGIN, BORDERED); }

/* ---- arithmetic */

static double own_exp(double x) {
  if (x < -700) return 0;
  if (x > 700) x = 700;
  static const double c[13] = {1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0,
      1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0};
  const int n = (int)(x * 1.4426950408889634 + (x < 0 ? -0.5 : 0.5));
  const double r = (x - n * 0.693147180369123816490) - n * 1.90821492927058770002e-10;
  double p = 1.0 / 6227020800.0;
  for (int i = 0; i < 13; i++) p = p * r + c[i];
  union { uint64_t u; double d; } power;
  power.u = (uint64_t)(1023 + n) << 52;
  return p * power.d;
}
static double logistic(double z) { return 1 / (1 + own_exp(-z)); }

static double own_ln(double x) {
  union { double d; uint64_t u; } s;
  s.d = x;
  int e = (int)(s.u >> 52) - 1023;
  s.u = (s.u & 0xfffffffffffffull) | 1023ull << 52;
  double m = s.d;
  if (m > 1.4142135623730951) { m *= 0.5; e++; }
  const double f = (m - 1) / (m + 1), g = f * f;
  double r = 0;
  for (int k = 10; k >= 0; k--) r = r * g + 1.0 / (2 * k + 1);
  return 2 * f * r + e * 0.6931471805599453;
}

static void own_sincos(double x, double *s, double *c) {
  const double turn = 6.283185307179586;
  x -= turn * (double)(int64_t)(x / turn + 0.5);
  x /= 8;
  const double x2 = x * x;
  double a = 0, b = 0;
  for (int k = 10; k >= 1; k--) {
    a = -x2 / ((2 * k) * (2 * k + 1)) * (1 + a);
    b = -x2 / ((2 * k - 1) * (2 * k)) * (1 + b);
  }
  double sine = x * (1 + a), cosine = 1 + b;
  for (int i = 0; i < 3; i++) {   /* back to the whole angle: doubled three times */
    const double t = 2 * sine * cosine;
    cosine = cosine * cosine - sine * sine;
    sine = t;
  }
  *s = sine;
  *c = cosine;
}

static double own_root(double v, int n, double low) {   /* the n-th root of v, from below. It lies between low and 1 */
  double high = 1;
  for (int i = 0; i < 80; i++) {
    const double m = (low + high) / 2;
    double p = 1;
    for (int j = 0; j < n; j++) p *= m;
    if (p < v) low = m; else high = m;
  }
  return low;
}

static inline int64_t floor_div(int64_t a, int64_t b) {
  int64_t q = a / b;
  if (a % b && (a < 0) != (b < 0)) q--;
  return q;
}

INLINE float sum8(__m256 a) {
  __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
  b = _mm_add_ps(b, _mm_movehl_ps(b, b));
  b = _mm_add_ss(b, _mm_shuffle_ps(b, b, 1));
  return _mm_cvtss_f32(b);
}

/* David Stafford's Mix01: mixes all bits. The tables are looked up by some of the result's top bits */
static inline uint64_t mix01(uint64_t x) {
  x ^= x >> 31;
  x *= 0x7fb5d329728ea185ULL;
  x ^= x >> 27;
  x *= 0x81dadef4bc2dd44dULL;
  x ^= x >> 33;
  return x;
}
static inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
#endif

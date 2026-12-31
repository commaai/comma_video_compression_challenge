/* The parts that guess one bit: the range decoder, counters, mixers and APMs. All in whole numbers.
   A chance is a number of 2^32. On the stretched scale, which mixers add on, it is ln(p / (1 - p)) * 256, within +-4095 */
#ifndef CODER_H
#define CODER_H
#include "common.h"
#include "tables.h"

/* ---- the range decoder */

typedef struct {
  uint64_t low, high, value;
  const uint8_t *in, *end;
} Stream;

static inline uint8_t next_byte(Stream *s) { return s->in < s->end ? *s->in++ : 0; }

static void open_stream(Stream *s, const uint8_t *in, size_t size) {
  *s = (Stream){0, ~(uint64_t)0, 0, in, in + size};
  for (int i = 0; i < 8; i++) s->value = s->value << 8 | next_byte(s);
}

static inline int read_bit(Stream *s, uint32_t p) {   /* p: the chance of a 1 */
  const uint64_t middle = s->low + (uint64_t)(((unsigned __int128)(s->high - s->low) * p) >> 32);
  const int bit = s->value <= middle;
  if (bit) s->high = middle; else s->low = middle + 1;
  while ((s->low ^ s->high) >> 56 == 0) {
    s->value = s->value << 8 | next_byte(s);
    s->low <<= 8;
    s->high = s->high << 8 | 255;
  }
  return bit;
}

/* ---- the stretched scale */

#define MOST_SURE (0xffffffffu - 4096)   /* no chance goes above this, or below 4096 */
static inline uint32_t clamp_prob(uint32_t p) { return p < 4096 ? 4096 : p > MOST_SURE ? MOST_SURE : p; }

static inline int32_t log2_65536(uint32_t x) {   /* log2(x) * 65536 */
  const int k = 31 - __builtin_clz(x);
  const uint32_t m = (k >= 12 ? x >> (k - 12) : x << (12 - k)) & 4095;
  return (k << 16) + (int32_t)log2_tab[m];
}
static inline int clamp_s(int s) { return s < -4095 ? -4095 : s > 4095 ? 4095 : s; }
static inline int stretch(uint32_t p) {
  uint32_t q = 0u - p;
  if (p == 0) p = 1;
  if (q == 0) q = 1;
  const int32_t d = log2_65536(p) - log2_65536(q);
  return clamp_s((int)(((int64_t)d * 45426) >> 24));
}
static inline uint32_t squash(int s) { return squash_tab[clamp_s(s) + 4095]; }

/* ---- counters: what followed the same surroundings so far. A cell has one for each of the four questions */

typedef struct {
  uint32_t p[4];
  uint16_t n[4];       /* how often it was asked */
  uint32_t check;      /* part of the hash, to tell surroundings apart */
  uint32_t unused;     /* makes it 32 bytes */
} Cell;

static inline void learn_counter(uint32_t *p, uint16_t *n, int bit) {
  const uint32_t rate = rate_tab[*n];
  if (bit) *p += (uint32_t)(((uint64_t)~*p * rate) >> 16);
  else *p -= (uint32_t)(((uint64_t)*p * rate) >> 16);
  if (*n < 4092) (*n)++;
}
static inline Cell *find_cell(Cell *table, int bits, uint64_t hash) {
  Cell *c = &table[hash >> (64 - bits)];
  const uint32_t check = (uint32_t)hash | 1;
  if (c->check != check) {   /* something else was here: start anew */
    for (int i = 0; i < 4; i++) { c->p[i] = 1u << 31; c->n[i] = 0; }
    c->check = check;
  }
  return c;
}

/* ---- mixers: a weighted sum of guesses, with a set of weights for each situation */

typedef struct {
  int32_t *w;       /* sets x inputs, 65536 = 1 */
  uint16_t *seen;   /* how often each set was used: it learns fast at first */
  int n, rate;
} Mixer;

static uint64_t inverse[65536];   /* 2^57 / (32 + i), rounded up */
static void make_inverses(void) {
  for (int i = 0; i < 65536; i++) {
    const uint64_t d = 32 + (uint64_t)i;
    inverse[i] = ((1ULL << 57) + d - 1) / d;
  }
}
static inline int64_t divide(int64_t n, int seen) {   /* n / (32 + seen), exactly, without a slow division */
  const uint64_t u = n < 0 ? (uint64_t)-n : (uint64_t)n;
  if (u >> 40) return n / (32 + seen);
  const uint64_t q = (uint64_t)(((unsigned __int128)u * inverse[seen]) >> 57);
  return n < 0 ? -(int64_t)q : (int64_t)q;
}

static void open_mixer(Mixer *m, int inputs, int sets, int rate, int32_t weight) {
  m->n = inputs;
  m->rate = rate;
  m->w = malloc(sizeof(int32_t) * (size_t)inputs * (size_t)sets);
  m->seen = calloc((size_t)sets, 2);
  if (!m->w || !m->seen) die("out of memory");
  for (int i = 0; i < inputs * sets; i++) m->w[i] = weight;
}
INLINE int mix(const Mixer *m, int n, int set, const int *x) {   /* n: m->n, given as a constant */
  const int32_t *w = m->w + (size_t)set * n;
  __m256i sum = _mm256_setzero_si256();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256i a = _mm256_loadu_si256((const __m256i *)(w + i)), b = _mm256_loadu_si256((const __m256i *)(x + i));
    sum = _mm256_add_epi64(sum, _mm256_mul_epi32(a, b));
    sum = _mm256_add_epi64(sum, _mm256_mul_epi32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32)));
  }
  int64_t s[4];
  _mm256_storeu_si256((__m256i *)s, sum);
  int64_t d = s[0] + s[1] + s[2] + s[3];
  for (; i < n; i++) d += (int64_t)w[i] * x[i];
  return clamp_s((int)(d >> 16));
}
INLINE void learn_mixer(Mixer *m, int n, int set, const int *x, int bit, uint32_t p) {   /* p: the chance it gave */
  int32_t *w = m->w + (size_t)set * n;
  const int64_t error = ((int64_t)bit << 32) - (int64_t)p;
  int64_t e = (error >> 8) * m->rate;
  const int seen = m->seen[set];
  e += divide(e * 12 * 32, seen);
  if (seen < 65535) m->seen[set] = (uint16_t)(seen + 1);
  int32_t step = (int32_t)(e >> 16);
  if (step > 262143) step = 262143;
  if (step < -262143) step = -262143;
  if (step == 0) return;
  for (int i = 0; i < n; i++) w[i] += (x[i] * step) >> 14;
}

/* ---- APMs, adaptive probability maps: for each situation, what a guess really turned out to mean, at 33 points of the scale with straight
   lines between */

enum { POINTS = 33 };
typedef struct {
  uint32_t *p;
  uint8_t *seen;
  int here, part;   /* where the last guess fell: the point below it, and 0..256 on towards the next */
} APM;

static void open_apm(APM *c, int situations) {
  const size_t n = (size_t)situations * POINTS;
  c->p = malloc(sizeof(uint32_t) * n);
  c->seen = calloc(n, 1);
  if (!c->p || !c->seen) die("out of memory");
  for (size_t i = 0; i < n; i++) c->p[i] = squash(((int)(i % POINTS) - 16) * 256);
}
static inline uint32_t refine(APM *c, int situation, int s) {
  const int v = clamp_s(s) + 4096, j = v >> 8, part = v & 255;   /* v < 8192, so there is always a next point */
  c->here = situation * POINTS + j;
  c->part = part;
  const uint32_t *p = c->p + c->here;
  return (uint32_t)(((uint64_t)p[0] * (uint64_t)(256 - part) + (uint64_t)p[1] * (uint64_t)part) >> 8);
}
static inline void learn_apm(APM *c, int bit) {
  const int64_t slowest = 65536 >> 7, target = bit ? 0xffffffffLL : 0;
  uint32_t *p = c->p + c->here;
  uint8_t *seen = c->seen + c->here;
  const int64_t r0 = rate_tab[seen[0]] > slowest ? rate_tab[seen[0]] : slowest;
  const int64_t r1 = rate_tab[seen[1]] > slowest ? rate_tab[seen[1]] : slowest;
  const int64_t d0 = ((target - (int64_t)p[0]) * (256 - c->part) >> 8) * r0 >> 16;
  const int64_t d1 = ((target - (int64_t)p[1]) * c->part >> 8) * r1 >> 16;
  if (c->part < 192 && seen[0] < 255) seen[0]++;
  if (c->part > 64 && seen[1] < 255) seen[1]++;
  p[0] = (uint32_t)((int64_t)p[0] + d0);
  p[1] = (uint32_t)((int64_t)p[1] + d1);
}
#endif

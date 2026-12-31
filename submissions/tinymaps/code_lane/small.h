/* Four small networks that learn while the maps are decoded. They get every question the coder isn't sure about: what it saw
   round the pixel, what its own parts said, and what the GPU networks say. A last mixing makes one chance out of all of that.
   Every 192 questions they are trained once, on those and 1024 older ones, on the other threads. To leave time for that, their
   answers come from weights two trainings back.
   The way the work is cut up is there for speed only: all sums are made in one fixed order, so neither the size of a piece nor
   the number of threads changes a bit. */
#ifndef SMALL_H
#define SMALL_H
#include "edges.h"
#include "history.h"
#include "link.h"
#include "road.h"
#include "vehicles.h"

/* ---- the sizes of the networks: two hidden layers and one output for each kind of question */

enum { NETS = 4, UNITS1 = 128, UNITS2 = 64, QUESTIONS = 4,
       PANEL = 32,                      /* weights stand in panels of 32 outputs, a row for each input */
       PANELS1 = UNITS1 / PANEL, PANELS2 = UNITS2 / PANEL };
enum { CODER_INPUTS = 181,              /* numbers handed over by the coder: see fill_question in pixel.h */
       LEANS = 3,                       /* and how the last answers for these two classes went, on three time scales */
       VIEWS = 3 };                     /* averages of the last maps, see below */
enum { DENSE = CODER_INPUTS + VIEWS * (7 * 7 + 5 * 5) + 5 * 5 + 7 + 5 + 22 + 1 + LEANS + 8 + 9,   /* inputs that are numbers: see list_inputs */
       DENSE8 = (DENSE + 7) / 8 * 8,
       SEEN = (8 + 5 * 15) + 2 * 7 * 7 + 5 * 5 * 5,   /* pixels seen in some map, two inputs each */
       CELLS = 2 * SEEN + 25 + QUESTIONS + 4 };       /* inputs that are 0 or 1 */
_Static_assert(DENSE == 483 && CELLS == 645, "the networks' inputs");

typedef struct {
  float dense[PANELS1][DENSE][PANEL];
  float cells[PANELS1][CELLS][PANEL];
  float offset1[UNITS1];
  float second[PANELS2][UNITS1][PANEL];
  float offset2[UNITS2];
  float out[QUESTIONS][UNITS2], out_offset[QUESTIONS];
  float own[QUESTIONS];               /* the coder's own answer goes straight to the output */
} __attribute__((aligned(64))) Weights;
enum { NUMBERS = sizeof(Weights) / sizeof(float) };

enum { CHUNK = 192, REPLAYED = 1024,    /* questions a training: new ones and old ones */
       WINDOW = 48,                     /* the old ones come from this many maps */
       BEHIND = 2,                      /* answers wait only for the training this many chunks back */
       IN_WORK = 4,                     /* chunks prepared or trained on at a time */
       SHARDS = 4,                      /* parts of a chunk whose gradients are summed up separately */
       BATCH = 120,                     /* questions worked on together: a multiple of 24 */
       BATCHES_A_SHARD = 3, BATCHES = SHARDS * BATCHES_A_SHARD };
_Static_assert(CHUNK + REPLAYED <= SHARDS * BATCHES_A_SHARD * BATCH, "batches too small");

/* ---- the questions kept to learn from */

typedef struct {
  int16_t map, y, x;
  uint8_t c1, c2, node, bit;          /* the two likeliest classes; which of the four questions; 1 = yes */
  int16_t own;                        /* the coder's answer, stretched */
  int16_t in[CODER_INPUTS + LEANS];
  uint16_t p;                         /* the chance of a yes that was given in the end, of 65535 */
} Question;
enum { MOST_KEPT = (WINDOW + 4) * 30000 };
static Question *kept_questions;        /* a ring */
static int64_t question_count, chunk_start, map_start[MAPS];
static inline Question *question_at(int64_t i) { return kept_questions + i % MOST_KEPT; }

/* ---- what they see of the maps. All of it is kept for the last maps, for the old questions */

/* 5 bordered maps each, one a class: its share in an average of the last maps, of 255. 0: the last 6 maps, fading fast; 1: the
   last 12, fading slowly; both moved to now. 2: all maps, not moved: average[1] */
static uint8_t *view[VIEWS][KEPT];
static uint8_t *vehicle_view[KEPT];     /* vehicles expected, see vehicles.h */
static uint8_t *corrected_view[2][KEPT];/* the same corrected by the rows above; [1]: a row further down */
static int8_t *surprise[KEPT];          /* how wrong the networks were at the first question, -127..127 */

static void view_rows(void *map, int piece) {
  enum { FAST = 6, SLOW = 12, HOOD_BACK = 6 };
  static const double fade[2] = {0.4, 0.8};
  const int k = *(const int *)map, slot = k % KEPT, y0 = piece * ROWS_A_PIECE, y1 = y0 + ROWS_A_PIECE, back = k < SLOW ? k : SLOW;
  const uint8_t *last = map_of(k - 1);
  for (int y = y0; y < y1; y++) for (int x4 = 0; x4 < W; x4 += 4) {
    int with_road[4], with_vehicle[4], any = 0;
    float sum[4][2][5] = {{{0}}};
    double weight[2] = {1, 1};
    __m256d v = _mm256_set1_pd(y + 0.5), u = four_columns(x4);
    for (int e = 0; e < 4; e++) {
      with_road[e] = at(last, y, x4 + e) <= BEYOND;
      /* at the edge of our own hood */
      for (int j = 2; with_road[e] && j <= HOOD_BACK && j <= k; j++) if (at(map_of(k - j), y, x4 + e) == HOOD) with_road[e] = 0;
      any |= with_road[e];
      with_vehicle[e] = vehicle_at[y * W + x4 + e] >= 0;
    }
    for (int j = 1; j <= back; j++) {
      const uint8_t *m = map_of(k - j);
      int corner[4];
      float part[4][4];
      if (any) {
        one_map_back(&v, &u, &motion[k - j + 1]);
        split_place(v, u, H - 1.001, W - 1.001, corner, part);
      }
      for (int e = 0; e < 4; e++) if (with_vehicle[e]) vehicle_past(y * W + x4 + e, j - 1, &corner[e], part[e]);
      for (int s = 0; s < 2; s++) {
        const float w = (float)weight[s];
        weight[s] *= fade[s];
        if (s == 0 && j > FAST) continue;
        for (int e = 0; e < 4; e++) {
          if (with_vehicle[e] || with_road[e]) add_place(sum[e][s], m + corner[e], part[e], w);
          else sum[e][s][at(m, y, x4 + e)] += w;
        }
      }
    }
    for (int e = 0; e < 4; e++) {
      const int x = x4 + e, o = y * PW + x;
      for (int s = 0; s < VIEWS; s++) {
        float *p = s < 2 ? sum[e][s] : average[1][y * W + x];
        if (s < 2 && with_road[e] && !with_vehicle[e]) {
          p[HOOD] = 0;
          p[at(last, y, x)] += 1e-3f;
        }
        float all = p[0] + p[1] + p[2] + p[3] + p[4];
        for (int c = 0; c < 5; c++) view[s][slot][c * BORDERED + o] = (uint8_t)(p[c] / all * 255.0f + 0.5f);
      }
    }
  }
}
static void small_row(int k, int y) {   /* before row y; correct_vehicles comes first */
  for (int j = 0; j < 2; j++) memcpy(corrected_view[j][k % KEPT] + y * PW, corrected[j], W);
}

/* ---- the inputs for a question */

typedef struct { int runs, pixels; struct { int at, length; } run[8]; } Shape;   /* pixels seen, as runs side by side */
static Shape before_it, seven, five;    /* what is decoded already: 8 to the left and five rows of 15 above; squares of 7 x 7 and 5 x 5 */
static float place_waves[2][W][11];     /* a row's (0) or column's (1) place, and sines and cosines of it */

static void add_runs(Shape *s, int y0, int y1, int x0, int x1) {
  for (int y = y0; y <= y1; y++) {
    s->run[s->runs].at = y * PW + x0;
    s->run[s->runs++].length = x1 - x0 + 1;
    s->pixels += x1 - x0 + 1;
  }
}
/* two inputs a pixel: it is c2; it is neither. Appends the ones that are on */
INLINE int list_cells(const uint8_t *m, const Shape *g, int first, int c1, int c2, uint16_t *cells, int n) {
  const __m128i v1 = _mm_set1_epi8((char)c1), v2 = _mm_set1_epi8((char)c2);
  for (int i = 0; i < g->runs; i++) {
    const __m128i z = _mm_loadu_si128((const __m128i *)(m + g->run[i].at));
    const unsigned neither = ~(unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(z, v2));
    unsigned on = ~(unsigned)_mm_movemask_epi8(_mm_cmpeq_epi8(z, v1)) & ((1u << g->run[i].length) - 1);
    for (; on; on &= on - 1) {
      const int j = __builtin_ctz(on);
      cells[n++] = (uint16_t)(first + 2 * j + (int)(neither >> j & 1));
    }
    first += 2 * g->run[i].length;
  }
  return n;
}
INLINE float *add_square(float *d, const uint8_t *m, int r) {   /* (2 r + 1)^2 pixels round m. Writes up to 7 numbers past the end */
  m -= r * PW + r;
  for (int i = 0; i <= 2 * r; i++, m += PW, d += 2 * r + 1)
      _mm256_storeu_ps(d, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)m))), _mm256_set1_ps(1.0f / 255)));
  return d;
}
static int list_inputs(const Question *q, float *dense, uint16_t *cells) {   /* fills dense, and lists the cells that are 1; returns their number */
  const int k = q->map, y = q->y, x = q->x, c1 = q->c1, c2 = q->c2, slot = k % KEPT, o = y * PW + x;
  int n = 0, b = 0;
#define SEE(map, shape) { n = list_cells((map) + o, &shape, b, c1, c2, cells, n); b += 2 * shape.pixels; }
  SEE(map_of(k), before_it)
  if (k >= 1) SEE(map_of(k - 1), seven) else b += 2 * seven.pixels;
  if (k >= 2) SEE(map_of(k - 2), five) else b += 2 * five.pixels;
  SEE(moved[slot], seven)
  SEE(moved_all[slot], five)
  SEE(moved_twice[slot], five)
  SEE(over_hills[slot], five)
  SEE(expected_map[slot], five)
#undef SEE
  cells[n++] = (uint16_t)(b + c1 * 5 + c2);
  b += 25;
  cells[n++] = (uint16_t)(b + q->node);
  b += QUESTIONS;
  cells[n++] = (uint16_t)(b + (y & 1));
  cells[n++] = (uint16_t)(b + 2 + (x & 1));

  float *d = dense;
  for (int i = 0; i < CODER_INPUTS; i += 8)
      _mm256_storeu_ps(d + i, _mm256_mul_ps(
          _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i *)(q->in + i)))), _mm256_set1_ps(1.0f / 1024)));
  d += CODER_INPUTS;
  for (int s = 0; s < VIEWS; s++) {
    d = add_square(d, view[s][slot] + o + c1 * BORDERED, 3);
    d = add_square(d, view[s][slot] + o + c2 * BORDERED, 2);
  }
  d = add_square(d, vehicle_view[slot] + o, 2);
  for (int i = -3; i <= 3; i++) *d++ = corrected_view[0][slot][o + i] * (1.0f / 255);
  for (int i = -2; i <= 2; i++) *d++ = corrected_view[1][slot][o + i] * (1.0f / 255);
  memcpy(d, place_waves[0][y], sizeof place_waves[0][y]);
  memcpy(d + 11, place_waves[1][x], sizeof place_waves[1][x]);
  d += 22;
  *d++ = q->own * (1.0f / 1024);
  for (int i = 0; i < LEANS; i++) *d++ = q->in[CODER_INPUTS + i] * (1.0f / 1024);
  static const int before[8] = {-1, -2, -3, -PW - 1, -PW, -PW + 1, -PW + 2, -2 * PW};
  for (int i = 0; i < 8; i++) *d++ = surprise[slot][o + before[i]] * (1.0f / 127);
  for (int i = 0; i < 9; i++) *d++ = k >= 1 ? surprise[(k - 1) % KEPT][o + (i / 3 - 1) * PW + i % 3 - 1] * (1.0f / 127) : 0;
  return n;
}

/* fetches all that list_inputs will read, some questions ahead */
INLINE void fetch(const void *p, size_t n) {
  for (size_t i = 0; i < n; i += 64) _mm_prefetch((const char *)p + i, _MM_HINT_T0);
  _mm_prefetch((const char *)p + n - 1, _MM_HINT_T0);
}
INLINE void fetch_square(const void *p, int r) { for (int y = -r; y <= r; y++) fetch((const char *)p + y * PW - r, (size_t)(2 * r + 1)); }
static void fetch_inputs(const Question *q) {
  const int k = q->map, slot = k % KEPT, o = q->y * PW + q->x;
  for (int y = -5; y <= 0; y++) fetch(map_of(k) + o + y * PW - 8, 16);
  fetch_square(map_of(k - 1) + o, 3);
  fetch_square(map_of(k - 2) + o, 2);
  fetch_square(moved[slot] + o, 3);
  fetch_square(moved_all[slot] + o, 2);
  fetch_square(moved_twice[slot] + o, 2);
  for (int s = 0; s < VIEWS; s++) {
    fetch_square(view[s][slot] + q->c1 * BORDERED + o, 3);
    fetch_square(view[s][slot] + q->c2 * BORDERED + o, 2);
  }
  for (int y = -2; y <= 0; y++) fetch(surprise[slot] + o + y * PW - 3, 6);
  fetch_square(surprise[(k + KEPT - 1) % KEPT] + o, 1);
}

/* ---- arithmetic. Questions (or inputs) go through in threes, so that one load of a weight serves three sums. Inputs that are 0
   are left out; if only one or two of three are 0, adding 0 * w changes nothing */

INLINE __m256 hardswish(__m256 x) {   /* x * (x / 6 + 1/2, held within 0..1) */
  const __m256 c = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.0f / 6), _mm256_set1_ps(0.5f)), _mm256_setzero_ps()),
      _mm256_set1_ps(1));
  return _mm256_mul_ps(x, c);
}
INLINE __m256 hardswish_slope(__m256 x) {
  const __m256 middle = _mm256_fmadd_ps(x, _mm256_set1_ps(1.0f / 3), _mm256_set1_ps(0.5f));
  const __m256 right = _mm256_cmp_ps(x, _mm256_set1_ps(3), _CMP_GT_OQ), left = _mm256_cmp_ps(x, _mm256_set1_ps(-3), _CMP_LT_OQ);
  return _mm256_andnot_ps(left, _mm256_blendv_ps(middle, _mm256_set1_ps(1), right));
}
INLINE void add_to(float *a, const float *b, int n) {
  for (int i = 0; i < n; i += 8) _mm256_store_ps(a + i, _mm256_add_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i)));
}
INLINE void multiply_by(float *a, const float *b, int n) {
  for (int i = 0; i < n; i += 8) _mm256_store_ps(a + i, _mm256_mul_ps(_mm256_load_ps(a + i), _mm256_load_ps(b + i)));
}

static uint64_t set_bits[256];   /* byte i of entry m: place of the i-th bit that is set in m */
static void list_set_bits(void) {
  for (int m = 0; m < 256; m++) for (int i = 0, n = 0; i < 8; i++) if (m >> i & 1) set_bits[m] |= (uint64_t)i << 8 * n++;
}
INLINE int not_zero(__m256 x) { return _mm256_movemask_ps(_mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_NEQ_UQ)); }

/* the numbers of x that aren't 0, and their places. n: a multiple of 8. Writes up to 7 past the end */
INLINE int pick_not_zero(const float *x, int n, float *v, uint16_t *id) {
  int k = 0;
  for (int i = 0; i < n; i += 8) {
    const __m256 a = _mm256_load_ps(x + i);
    const int m = not_zero(a);
    const __m128i p = _mm_loadl_epi64((const __m128i *)&set_bits[m]);
    _mm256_storeu_ps(v + k, _mm256_permutevar8x32_ps(a, _mm256_cvtepu8_epi32(p)));
    _mm_storeu_si128((__m128i *)(id + k), _mm_add_epi16(_mm_cvtepu8_epi16(p), _mm_set1_epi16((short)i)));
    k += __builtin_popcount((unsigned)m);
  }
  return k;
}
/* the places where x, y or z isn't 0: the numbers go to v0, v1, v2 from k on, first + place (or names[place]) to id. Returns the
   new k. Writes up to 8 past the end */
INLINE int pick_three(const float *x, const float *y, const float *z, int n, int first, float *v0, float *v1, float *v2, uint16_t *id, int k,
    const uint16_t *names) {
  for (int i = 0; i < n; i += 8) {
    const __m256 a = _mm256_load_ps(x + i), b = _mm256_load_ps(y + i), c = _mm256_load_ps(z + i);
    const int m = not_zero(a) | not_zero(b) | not_zero(c);
    const __m128i p = _mm_loadl_epi64((const __m128i *)&set_bits[m]), p2 = _mm_cvtepu8_epi16(p);
    const __m256i p4 = _mm256_cvtepu8_epi32(p);
    _mm256_storeu_ps(v0 + k, _mm256_permutevar8x32_ps(a, p4));
    _mm256_storeu_ps(v1 + k, _mm256_permutevar8x32_ps(b, p4));
    _mm256_storeu_ps(v2 + k, _mm256_permutevar8x32_ps(c, p4));
    __m128i name;
    if (names) name = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(names + i)),
        _mm_add_epi16(_mm_mullo_epi16(p2, _mm_set1_epi16(0x0202)), _mm_set1_epi16(0x0100)));
    else name = _mm_add_epi16(p2, _mm_set1_epi16((short)(first + i)));
    _mm_storeu_si128((__m128i *)(id + k), name);
    k += __builtin_popcount((unsigned)m);
  }
  return k;
}

/* Three rows of two panels: r0 += sum of v0[k] * m[id[k]], and so r1 with v1, r2 with v2. In the second panel the rows are r_step
   floats on, m is m_step floats on */
static void add_three_8(float *r0, float *r1, float *r2, size_t r_step, const float *m, size_t m_step, int n, const uint16_t *id,
    const float *v0, const float *v1, const float *v2) {
  for (int p = 0; p < 2; p++, r0 += r_step, r1 += r_step, r2 += r_step, m += m_step) {
#define ROW(j) __m256 a##j##0 = _mm256_load_ps(r##j), a##j##1 = _mm256_load_ps(r##j + 8), a##j##2 = _mm256_load_ps(r##j + 16), \
  a##j##3 = _mm256_load_ps(r##j + 24);
    ROW(0) ROW(1) ROW(2)
#undef ROW
    for (int k = 0; k < n; k++) {
      const float *w = m + (size_t)id[k] * PANEL;
      const __m256 x0 = _mm256_broadcast_ss(v0 + k), x1 = _mm256_broadcast_ss(v1 + k), x2 = _mm256_broadcast_ss(v2 + k);
#define ADD(q) { const __m256 b = _mm256_load_ps(w + 8 * q); a0##q = _mm256_fmadd_ps(x0, b, a0##q); a1##q = _mm256_fmadd_ps(x1, b, a1##q); \
  a2##q = _mm256_fmadd_ps(x2, b, a2##q); }
      ADD(0) ADD(1) ADD(2) ADD(3)
#undef ADD
    }
#define ROW(j) _mm256_store_ps(r##j, a##j##0); _mm256_store_ps(r##j + 8, a##j##1); _mm256_store_ps(r##j + 16, a##j##2); \
  _mm256_store_ps(r##j + 24, a##j##3);
    ROW(0) ROW(1) ROW(2)
#undef ROW
  }
}
__attribute__((target("avx512f")))
static void add_three_16(float *r0, float *r1, float *r2, size_t r_step, const float *m, size_t m_step, int n, const uint16_t *id,
    const float *v0, const float *v1, const float *v2) {
#define ROW(j) __m512 a##j##0 = _mm512_load_ps(r##j), a##j##1 = _mm512_load_ps(r##j + 16), a##j##2 = _mm512_load_ps(r##j + r_step), \
  a##j##3 = _mm512_load_ps(r##j + r_step + 16);
  ROW(0) ROW(1) ROW(2)
#undef ROW
  for (int k = 0; k < n; k++) {
    const float *w = m + (size_t)id[k] * PANEL, *z = w + m_step;
    const __m512 x0 = _mm512_set1_ps(v0[k]), x1 = _mm512_set1_ps(v1[k]), x2 = _mm512_set1_ps(v2[k]);
#define ADD(q, p) { const __m512 b = _mm512_load_ps(p); a0##q = _mm512_fmadd_ps(x0, b, a0##q); a1##q = _mm512_fmadd_ps(x1, b, a1##q); \
  a2##q = _mm512_fmadd_ps(x2, b, a2##q); }
    ADD(0, w) ADD(1, w + 16) ADD(2, z) ADD(3, z + 16)
#undef ADD
  }
#define ROW(j) _mm512_store_ps(r##j, a##j##0); _mm512_store_ps(r##j + 16, a##j##1); _mm512_store_ps(r##j + r_step, a##j##2); \
  _mm512_store_ps(r##j + r_step + 16, a##j##3);
  ROW(0) ROW(1) ROW(2)
#undef ROW
}

/* One row of two panels: r += sum of m[id[k]]; with v, of v[k] * m[id[k]]. The rows of m needed soon are fetched ahead: id must go on for 8 more */
#define FETCH_ROWS(m, m_step, i) { const char *f = (const char *)((m) + (size_t)(i) * PANEL), *g = f + (m_step) * 4; \
  _mm_prefetch(f, _MM_HINT_T0); _mm_prefetch(f + 64, _MM_HINT_T0); _mm_prefetch(g, _MM_HINT_T0); _mm_prefetch(g + 64, _MM_HINT_T0); }
__attribute__((target("avx512f")))
static void add_one_16(float *r, size_t r_step, const float *m, size_t m_step, int n, const uint16_t *id, const float *v, int ahead) {
  float *s = r + r_step;
  __m512 a = _mm512_load_ps(r), b = _mm512_load_ps(r + 16), c = _mm512_load_ps(s), d = _mm512_load_ps(s + 16);
  for (int k = 0; k < n; k++) {
    const float *w = m + (size_t)id[k] * PANEL, *z = w + m_step;
    if (ahead) FETCH_ROWS(m, m_step, id[k + 8])
    if (v) {
      const __m512 x = _mm512_set1_ps(v[k]);
      a = _mm512_fmadd_ps(x, _mm512_load_ps(w), a);
      b = _mm512_fmadd_ps(x, _mm512_load_ps(w + 16), b);
      c = _mm512_fmadd_ps(x, _mm512_load_ps(z), c);
      d = _mm512_fmadd_ps(x, _mm512_load_ps(z + 16), d);
    } else {
      a = _mm512_add_ps(a, _mm512_load_ps(w));
      b = _mm512_add_ps(b, _mm512_load_ps(w + 16));
      c = _mm512_add_ps(c, _mm512_load_ps(z));
      d = _mm512_add_ps(d, _mm512_load_ps(z + 16));
    }
  }
  _mm512_store_ps(r, a);
  _mm512_store_ps(r + 16, b);
  _mm512_store_ps(s, c);
  _mm512_store_ps(s + 16, d);
}
INLINE void add_one(float *r, size_t r_step, const float *m, size_t m_step, int n, const uint16_t *id, const float *v, const int ahead) {
  if (use_avx512) { add_one_16(r, r_step, m, m_step, n, id, v, ahead); return; }
  float *s = r + r_step;
#define ALL(X) X(0) X(1) X(2) X(3)
#define LOAD(q) __m256 a##q = _mm256_load_ps(r + 8 * q), b##q = _mm256_load_ps(s + 8 * q);
  ALL(LOAD)
  for (int k = 0; k < n; k++) {
    const float *w = m + (size_t)id[k] * PANEL, *z = w + m_step;
    if (ahead) FETCH_ROWS(m, m_step, id[k + 8])
    if (v) {
      const __m256 x = _mm256_broadcast_ss(v + k);
#define ADD(q) a##q = _mm256_fmadd_ps(x, _mm256_load_ps(w + 8 * q), a##q); b##q = _mm256_fmadd_ps(x, _mm256_load_ps(z + 8 * q), b##q);
      ALL(ADD)
#undef ADD
    } else {
#define ADD(q) a##q = _mm256_add_ps(a##q, _mm256_load_ps(w + 8 * q)); b##q = _mm256_add_ps(b##q, _mm256_load_ps(z + 8 * q));
      ALL(ADD)
#undef ADD
    }
  }
#define STORE(q) _mm256_store_ps(r + 8 * q, a##q); _mm256_store_ps(s + 8 * q, b##q);
  ALL(STORE)
#undef STORE
#undef LOAD
#undef ALL
}

/* one network, one question. v, id: the dense inputs that aren't 0 */
static float answer_of(const Weights *w, const float *v, const uint16_t *id, int n, const uint16_t *cells, int cell_count, int node, float own) {
  float a[UNITS1] __attribute__((aligned(64))), b[UNITS2] __attribute__((aligned(64))), av[UNITS1 + 8];
  uint16_t ai[UNITS1 + 16];
  memcpy(a, w->offset1, sizeof a);
  for (int p = 0; p < PANELS1; p += 2) {
    float *r = a + p * PANEL;
    add_one(r, PANEL, w->dense[p][0], PANEL * DENSE, n, id, v, 1);
    add_one(r, PANEL, w->cells[p][0], PANEL * CELLS, cell_count, cells, NULL, 1);
    for (int i = 0; i < 2 * PANEL; i += 8) _mm256_store_ps(r + i, hardswish(_mm256_load_ps(r + i)));
  }
  memcpy(b, w->offset2, sizeof b);
  const int m = pick_not_zero(a, UNITS1, av, ai);
  memset(ai + m, 0, 8 * sizeof *ai);
  add_one(b, PANEL, w->second[0][0], PANEL * UNITS1, m, ai, av, 1);
  __m256 s = _mm256_setzero_ps();
  for (int j = 0; j < UNITS2; j += 8) s = _mm256_fmadd_ps(hardswish(_mm256_load_ps(b + j)), _mm256_load_ps(w->out[node] + j), s);
  return sum8(s) + w->out_offset[node] + w->own[node] * own;
}

/* ---- training: a chunk's questions are made into batches once, for all four networks */

/* so many inputs at a time, so that their weights stay in the fastest cache */
enum { DENSE_BLOCK = 80, DENSE_BLOCKS = (DENSE8 + DENSE_BLOCK - 1) / DENSE_BLOCK,
       CELL_BLOCK = 128, CELL_BLOCKS = (CELLS + CELL_BLOCK - 1) / CELL_BLOCK,
       THREES = 166 };                                                               /* groups of three dense inputs */
static uint16_t three[THREES][3];   /* dense inputs that are often other than 0 together: neighbours. NONE: fewer than three */
enum { NONE = 0xffff };

typedef struct {   /* one chunk: which questions, and the training's rates */
  int64_t first, oldest;   /* its first question; the oldest one to replay */
  int n, all;              /* questions of its own; with the replayed ones */
  double rate, fade1, fade2;
} Chunk;
static Chunk chunks[16];   /* a ring */
static inline Chunk *chunk_at(long u) { return &chunks[u % 16]; }

/* In here the questions stand in threes with many inputs in common; place[i] is that of the i-th. Sums over questions are still
   made in the order of i */
typedef struct {
  int n, place[BATCH];
  int node[BATCH];                                      /* by place, like the next two */
  float own[BATCH], wanted[BATCH];
  /* for the way there: each three's dense inputs, block after block; each question's cells */
  uint32_t dense_from[DENSE_BLOCKS][BATCH / 3 + 1], cells_from[CELL_BLOCKS][BATCH + 1];
  uint16_t dense_id[BATCH * DENSE8 + 32], cell_id[BATCH * CELLS + 32];
  float dense_v[3][BATCH * DENSE8 + 32];
  /* for the way back: the places where an input of each group of three isn't 0; the places where a cell is 1 */
  uint32_t three_from[THREES + 1];
  uint16_t three_place[BATCH * DENSE8 + 32];
  float three_v[3][BATCH * DENSE8 + 32];
  int cell_count;                                       /* cells that are 1 anywhere */
  uint16_t cell[CELLS];
  uint32_t cell_from[CELLS + 1];
  uint16_t cell_place[BATCH * CELLS + 32];
} Batch;
static Batch (*batches[IN_WORK])[BATCHES];

enum { NEXT = BATCH * PANEL };           /* floats from one panel of a layer to the next */
/* aligned: the 512-bit ways load and store whole registers of 64 bytes, and stop the program at any other address */
typedef float Layer1[PANELS1][BATCH][PANEL] __attribute__((aligned(64)));
typedef float Layer2[PANELS2][BATCH][PANEL] __attribute__((aligned(64)));
typedef struct {   /* what one thread needs for its work */
  float inputs[BATCH + 1][DENSE8], by_input[DENSE8][BATCH];
  Layer1 sum1, out1, error1, keep;       /* before and after the hardswish; the gradient; dropout */
  Layer2 sum2, error2;
  float out1_by_unit[UNITS1][BATCH];
  float second_transposed[PANELS1][UNITS2][PANEL] __attribute__((aligned(64)));
  float zeros[PANEL * (DENSE + 1)] __attribute__((aligned(64)));   /* stands in where there is no third */
  Weights gradient;
  uint16_t cells[BATCH * CELLS / 2 + 1024];
  uint64_t dropout;                      /* what the random numbers start from */
} __attribute__((aligned(64))) Scratch;

typedef struct {
  Weights *w, *g, *m, *v;                /* weights, gradient, and Adam's two averages */
  Weights *shard_g[SHARDS];              /* gradients made by helpers. [0] isn't used */
  Weights *average[BEHIND];              /* running average of w, after the last two trainings: the answers are made with it */
} Net;
static Net net[NETS];

static void group_inputs(void) {   /* the threes, along rows of neighbours; what is left over of each square makes threes of its own */
  enum { REST = DENSE - CODER_INPUTS - VIEWS * (7 * 7 + 5 * 5) };
  static const struct { int rows, length; } part[] = {{1, CODER_INPUTS}, {7, 7}, {5, 5}, {7, 7}, {5, 5}, {7, 7}, {5, 5}, {1, REST}};
  int n = 0, i = 0;
  for (size_t p = 0; p < sizeof part / sizeof *part; p++) {
    uint16_t left[16];
    int over = 0;
    for (int r = 0; r < part[p].rows; r++) {
      int j = 0;
      for (; j + 3 <= part[p].length; j += 3, n++) for (int e = 0; e < 3; e++) three[n][e] = (uint16_t)i++;
      for (; j < part[p].length; j++) left[over++] = (uint16_t)i++;
    }
    for (int j = 0; j < over; j += 3, n++) for (int e = 0; e < 3; e++) three[n][e] = j + e < over ? left[j + e] : NONE;
  }
  if (n != THREES) die("the inputs are grouped wrongly");
}

INLINE void transpose_8x8(const float *s, size_t s_step, float *d, size_t d_step) {
  __m256 a[8], b[8];
  for (int i = 0; i < 8; i++) a[i] = _mm256_load_ps(s + i * s_step);
  for (int i = 0; i < 8; i += 2) {
    b[i] = _mm256_unpacklo_ps(a[i], a[i + 1]);
    b[i + 1] = _mm256_unpackhi_ps(a[i], a[i + 1]);
  }
  for (int i = 0; i < 8; i += 4) {
    a[i] = _mm256_shuffle_ps(b[i], b[i + 2], 0x44);
    a[i + 1] = _mm256_shuffle_ps(b[i], b[i + 2], 0xEE);
    a[i + 2] = _mm256_shuffle_ps(b[i + 1], b[i + 3], 0x44);
    a[i + 3] = _mm256_shuffle_ps(b[i + 1], b[i + 3], 0xEE);
  }
  for (int i = 0; i < 4; i++) {
    _mm256_store_ps(d + i * d_step, _mm256_permute2f128_ps(a[i], a[i + 4], 0x20));
    _mm256_store_ps(d + (i + 4) * d_step, _mm256_permute2f128_ps(a[i], a[i + 4], 0x31));
  }
}
/* 8 columns of the rows place[0..n) of s, then zeros -> 8 rows, BATCH apart */
INLINE void transpose_places(const float *s, const int *place, int n, float *d) {
  float t[64] __attribute__((aligned(32)));
  for (int i = 0; i < 8; i++) _mm256_store_ps(t + 8 * i, i < n ? _mm256_load_ps(s + (size_t)place[i] * PANEL) : _mm256_setzero_ps());
  transpose_8x8(t, 8, d, BATCH);
}

/* -- making a batch */

/* of batch j of chunk u: the chunk's own, then old ones by chance. fresh: how many of them are its own */
static int choose_questions(long u, int j, const Question **q, int *fresh) {
  const Chunk *c = chunk_at(u);
  const int shard = j / BATCHES_A_SHARD, part = j % BATCHES_A_SHARD;
  const int s0 = c->all * shard / SHARDS, s1 = c->all * (shard + 1) / SHARDS;
  const int from = s0 + (s1 - s0) * part / BATCHES_A_SHARD, n = s0 + (s1 - s0) * (part + 1) / BATCHES_A_SHARD - from;
  const uint64_t old = (uint64_t)(c->first - c->oldest);
#define DRAW(i, attempt) question_at(c->oldest + (int64_t)(splitmix64((uint64_t)u << 20 ^ (uint64_t)(i) ^ (uint64_t)(attempt) << 56) % old))
  for (int i = 0; i < n; i++) {
    q[i] = from + i < c->n ? question_at(c->first + from + i) : DRAW(from + i, 0);
    _mm_prefetch((const char *)q[i], _MM_HINT_T0);
  }
  enum { SURE = 1500 };   /* rather not one the coder was sure about */
  for (int i = 0; i < n; i++) {
    if (from + i >= c->n) for (int attempt = 1; attempt < 8 && abs(q[i]->own) > SURE; attempt++) q[i] = DRAW(from + i, attempt);
    fetch(q[i], sizeof(Question));
  }
#undef DRAW
  *fresh = c->n - from;
  return n;
}
enum { MASK_WORDS = (DENSE8 + 63) / 64 };
/* threes of questions with as few inputs as possible that aren't 0 (mask). at: the question at each place, -1 = none; returns the
   number of places */
static int line_up(int n, uint64_t mask[][MASK_WORDS], int *at) {
  int left[BATCH], more = n, places = 0;
  for (int i = 0; i < n; i++) left[i] = i;
  while (more > 0) {
    uint64_t any[MASK_WORDS];
    const int a = left[--more];
    at[places++] = a;
    memcpy(any, mask[a], sizeof any);
    for (int e = 0; e < 2; e++) {
      int least = 1 << 30, best = -1;
      for (int j = 0; j < more; j++) {
        int bits = 0;
        for (int w = 0; w < MASK_WORDS; w++) bits += __builtin_popcountll(any[w] | mask[left[j]][w]);
        if (bits < least) { least = bits; best = j; }
      }
      if (best < 0) { at[places++] = -1; continue; }
      const int o = left[best];
      at[places++] = o;
      left[best] = left[--more];
      for (int w = 0; w < MASK_WORDS; w++) any[w] |= mask[o][w];
    }
  }
  return places;
}
static void make_batch(long u, int j, Scratch *k) {
  Batch *b = &(*batches[u % IN_WORK])[j];
  const Question *q[BATCH];
  int fresh, at[BATCH];
  const int n = b->n = choose_questions(u, j, q, &fresh), n8 = (n + 7) / 8 * 8;

  /* the inputs, one question after the other */
  uint64_t mask[BATCH][MASK_WORDS];
  uint16_t count[CELLS];
  int from[BATCH + 1];   /* each question's cells in k->cells */
  memset(mask, 0, sizeof mask);
  memset(count, 0, sizeof count);
  from[0] = 0;
  for (int i = 0; i < n && i < 4; i++) fetch_inputs(q[i]);
  for (int i = 0; i < n; i++) {
    if (i + 4 < n) fetch_inputs(q[i + 4]);
    float *d = k->inputs[i];
    uint16_t *cells = k->cells + from[i];
    const int c = list_inputs(q[i], d, cells);
    from[i + 1] = from[i] + c;
    for (int e = DENSE; e < DENSE8; e++) d[e] = 0;
    for (int e = 0; e < c; e++) count[cells[e]]++;
    for (int e = 0; e < DENSE8; e += 8) mask[i][e >> 6] |= (uint64_t)(unsigned)not_zero(_mm256_load_ps(d + e)) << (e & 63);
  }
  memset(k->inputs[n], 0, sizeof(float) * (size_t)(n8 - n) * DENSE8);

  const int places = line_up(n, mask, at);
  for (int p = 0; p < places; p++) if (at[p] >= 0) {
    const int i = at[p];
    b->place[i] = p;
    b->node[p] = q[i]->node;
    b->own[p] = q[i]->own * (1.0f / 256);
    /* old questions: half the answer, half the chance given then */
    b->wanted[p] = i < fresh ? (float)q[i]->bit : 0.5f * q[i]->bit + 0.5f * (q[i]->p * (1.0f / 65535));
  }

  /* the way there */
  int m = 0;
  for (int z = 0; z < DENSE_BLOCKS; z++) for (int p = 0; p < n; p += 3) {
    const int f = z * DENSE_BLOCK, length = DENSE8 - f < DENSE_BLOCK ? DENSE8 - f : DENSE_BLOCK;
    const float *d[3];
    for (int e = 0; e < 3; e++) d[e] = (at[p + e] < 0 ? k->zeros : k->inputs[at[p + e]]) + f;
    b->dense_from[z][p / 3] = (uint32_t)m;
    m = pick_three(d[0], d[1], d[2], length, f, b->dense_v[0], b->dense_v[1], b->dense_v[2], b->dense_id, m, NULL);
    b->dense_from[z][p / 3 + 1] = (uint32_t)m;
  }
  int next[BATCH];
  m = 0;
  memcpy(next, from, sizeof(int) * (size_t)n);
  for (int z = 0; z < CELL_BLOCKS; z++) {
    for (int p = 0; p < places; p++) if (at[p] >= 0) {
      const int i = at[p];
      b->cells_from[z][p] = (uint32_t)m;
      for (; next[i] < from[i + 1] && k->cells[next[i]] < (z + 1) * CELL_BLOCK; next[i]++) b->cell_id[m++] = k->cells[next[i]];
    }
    b->cells_from[z][n] = (uint32_t)m;
  }

  /* the way back */
  uint16_t place[BATCH + 16];
  uint32_t to[CELLS], sum = 0;
  for (int i = 0; i < n; i++) place[i] = (uint16_t)b->place[i];
  b->cell_count = 0;
  for (int c = 0; c < CELLS; c++) if (count[c]) {
    b->cell[b->cell_count] = (uint16_t)c;
    b->cell_from[b->cell_count++] = to[c] = sum;
    sum += count[c];
  }
  b->cell_from[b->cell_count] = sum;
  for (int i = 0; i < n; i++) for (int e = from[i]; e < from[i + 1]; e++) b->cell_place[to[k->cells[e]]++] = place[i];
  for (int f = 0; f < DENSE8; f += 8) for (int i = 0; i < n8; i += 8) transpose_8x8(k->inputs[i] + f, DENSE8, k->by_input[f] + i, BATCH);
  m = 0;
  for (int t = 0; t < THREES; t++) {
    const float *d[3];
    for (int e = 0; e < 3; e++) d[e] = three[t][e] == NONE ? k->zeros : k->by_input[three[t][e]];
    b->three_from[t] = (uint32_t)m;
    m = pick_three(d[0], d[1], d[2], n8, 0, b->three_v[0], b->three_v[1], b->three_v[2], b->three_place, m, place);
  }
  b->three_from[THREES] = (uint32_t)m;
}

/* -- one batch through one network, there and back */

static void (*add_three)(float *, float *, float *, size_t, const float *, size_t, int, const uint16_t *, const float *, const float *,
    const float *) = add_three_8;
static uint16_t counting[UNITS2];   /* 0, 1, 2, ... */

static void draw_dropout(uint64_t key, float *o, int n) {   /* 0 with a chance of 10 %, else 1 / 0.9 */
  const uint64_t a = splitmix64(key), b = splitmix64(a), c = splitmix64(b), d = splitmix64(c);
  const __m256i least = _mm256_set1_epi32((int)(10 * 0x7fffffffLL / 100));
  const __m256 kept = _mm256_set1_ps(100.0f / 90.0f);
  __m256i x = _mm256_or_si256(_mm256_set_epi64x((long long)a, (long long)b, (long long)c, (long long)d), _mm256_set1_epi32(1));
  for (int i = 0; i < n; i += 8) {
    x = _mm256_xor_si256(x, _mm256_slli_epi32(x, 13));
    x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 17));
    x = _mm256_xor_si256(x, _mm256_slli_epi32(x, 5));
    _mm256_store_ps(o + i, _mm256_and_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_srli_epi32(x, 1), least)), kept));
  }
}
static void batch_there(const Weights *w, const Batch *b, Scratch *k) {   /* -> sum1, out1, sum2 */
  const int n = b->n, n3 = (n + 2) / 3 * 3;
  for (int p = 0; p < PANELS1; p++) for (int i = 0; i < n3; i++) memcpy(k->sum1[p][i], w->offset1 + p * PANEL, PANEL * sizeof(float));
  for (int p = 0; p < PANELS1; p += 2) {
    float (*s)[PANEL] = k->sum1[p];
    for (int z = 0; z < CELL_BLOCKS; z++) for (int i = 0; i < n; i++) {
      const uint32_t f = b->cells_from[z][i];
      add_one(s[i], NEXT, w->cells[p][0], PANEL * CELLS, (int)(b->cells_from[z][i + 1] - f), b->cell_id + f, NULL, 0);
    }
    for (int z = 0; z < DENSE_BLOCKS; z++) for (int i = 0; i < n3; i += 3) {
      const uint32_t f = b->dense_from[z][i / 3];
      add_three(s[i], s[i + 1], s[i + 2], NEXT, w->dense[p][0], PANEL * DENSE, (int)(b->dense_from[z][i / 3 + 1] - f), b->dense_id + f,
          b->dense_v[0] + f, b->dense_v[1] + f, b->dense_v[2] + f);
    }
  }
  for (int p = 0; p < PANELS1; p++) {
    float *a = k->out1[p][0];
    for (int i = 0; i < n3 * PANEL; i += 8) _mm256_store_ps(a + i, hardswish(_mm256_load_ps(k->sum1[p][0] + i)));
    draw_dropout(k->dropout * 64 + (uint64_t)p, k->keep[p][0], n3 * PANEL);
    multiply_by(a, k->keep[p][0], n3 * PANEL);
  }
  for (int p = 0; p < PANELS2; p++) for (int i = 0; i < n3; i++) memcpy(k->sum2[p][i], w->offset2 + p * PANEL, PANEL * sizeof(float));
  for (int i = 0; i < n3; i += 3) {
    uint16_t id[UNITS1 + 8];
    float v0[UNITS1 + 8], v1[UNITS1 + 8], v2[UNITS1 + 8];
    int m = 0;
    for (int p = 0; p < PANELS1; p++)
        m = pick_three(k->out1[p][i], k->out1[p][i + 1], k->out1[p][i + 2], PANEL, p * PANEL, v0, v1, v2, id, m, NULL);
    add_three(k->sum2[0][i], k->sum2[0][i + 1], k->sum2[0][i + 2], NEXT, w->second[0][0], PANEL * UNITS1, m, id, v0, v1, v2);
  }
}
static void batch_output(const Weights *w, Weights *g, const Batch *b, Scratch *k) {   /* the answers, and the way back to sum2: -> error2 */
  for (int s = 0; s < b->n; s++) {
    const int i = b->place[s], q = b->node[i];
    float a[UNITS2] __attribute__((aligned(32)));
    __m256 z = _mm256_setzero_ps();
    for (int j = 0; j < UNITS2; j += 8) {
      const __m256 x = hardswish(_mm256_load_ps(k->sum2[j / PANEL][i] + j % PANEL));
      _mm256_store_ps(a + j, x);
      z = _mm256_fmadd_ps(x, _mm256_load_ps(w->out[q] + j), z);
    }
    const float answer = sum8(z) + w->out_offset[q] + w->own[q] * b->own[i];
    const float e = (float)(logistic(answer) - (double)b->wanted[i]);
    const __m256 v = _mm256_set1_ps(e);
    g->out_offset[q] += e;
    g->own[q] += e * b->own[i];
    for (int j = 0; j < UNITS2; j += 8) {
      const __m256 da = _mm256_mul_ps(v, _mm256_load_ps(a + j));
      _mm256_store_ps(g->out[q] + j, _mm256_add_ps(_mm256_load_ps(g->out[q] + j), da));
      const __m256 d = _mm256_mul_ps(_mm256_mul_ps(v, _mm256_load_ps(w->out[q] + j)),
          hardswish_slope(_mm256_load_ps(k->sum2[j / PANEL][i] + j % PANEL)));
      _mm256_store_ps(k->error2[j / PANEL][i] + j % PANEL, d);
      _mm256_store_ps(g->offset2 + j, _mm256_add_ps(_mm256_load_ps(g->offset2 + j), d));
    }
  }
}
static void batch_back(Weights *g, const Batch *b, Scratch *k) {   /* from error2 to the gradients of the other weights */
  const int n = b->n, n3 = (n + 2) / 3 * 3, n8 = (n + 7) / 8 * 8;
  uint16_t place[BATCH + 16], id[BATCH + 8];
  float v[3][BATCH + 8] __attribute__((aligned(32)));
  for (int i = 0; i < n; i++) place[i] = (uint16_t)b->place[i];

  /* second layer: three units of the first at a time */
  for (int p = 0; p < PANELS1; p++) for (int j = 0; j < PANEL; j += 8) for (int i = 0; i < n8; i += 8)
      transpose_places(k->out1[p][0] + j, b->place + i, n - i < 8 ? n - i : 8, k->out1_by_unit[p * PANEL + j] + i);
  for (int i = 0; i < UNITS1; i += 3) {
    const int second = i + 1 < UNITS1, third = i + 2 < UNITS1;
    const int m = pick_three(k->out1_by_unit[i], second ? k->out1_by_unit[i + 1] : k->zeros, third ? k->out1_by_unit[i + 2] : k->zeros,
        n8, 0, v[0], v[1], v[2], id, 0, place);
    add_three(g->second[0][i], second ? g->second[0][i + 1] : k->zeros, third ? g->second[0][i + 2] : k->zeros, PANEL * UNITS1,
        k->error2[0][0], NEXT, m, id, v[0], v[1], v[2]);
  }

  /* error2 -> error1 */
  for (int i = 0; i < n3; i += 3) {
    for (int e = 0; e < 3; e++) for (int p = 0; p < PANELS2; p++) {
      if (i + e < n) memcpy(v[e] + p * PANEL, k->error2[p][i + e], PANEL * sizeof(float));
      else memset(v[e] + p * PANEL, 0, PANEL * sizeof(float));
    }
    for (int p = 0; p < PANELS1; p++) memset(k->error1[p][i], 0, 3 * PANEL * sizeof(float));
    for (int p = 0; p < PANELS1; p += 2)
        add_three(k->error1[p][i], k->error1[p][i + 1], k->error1[p][i + 2], NEXT, k->second_transposed[p][0], PANEL * UNITS2, UNITS2,
            counting, v[0], v[1], v[2]);
    for (int p = 0; p < PANELS1; p++) {
      float *o = k->error1[p][i];
      for (int j = 0; j < 3 * PANEL; j += 8)
          _mm256_store_ps(o + j, _mm256_mul_ps(_mm256_load_ps(o + j), hardswish_slope(_mm256_load_ps(k->sum1[p][i] + j))));
      multiply_by(o, k->keep[p][i], 3 * PANEL);
    }
  }

  /* first layer */
  for (int p = 0; p < PANELS1; p++) for (int i = 0; i < n; i++) add_to(g->offset1 + p * PANEL, k->error1[p][b->place[i]], PANEL);
  for (int p = 0; p < PANELS1; p += 2) {
    const float *e = k->error1[p][0];
    for (int i = 0; i < b->cell_count; i++)
        add_one(g->cells[p][b->cell[i]], PANEL * CELLS, e, NEXT, (int)(b->cell_from[i + 1] - b->cell_from[i]),
            b->cell_place + b->cell_from[i], NULL, 0);
    for (int t = 0; t < THREES; t++) {
      const uint32_t f = b->three_from[t];
      const int m = (int)(b->three_from[t + 1] - f);
      float *r[3];
      if (!m) continue;
      for (int j = 0; j < 3; j++) r[j] = three[t][j] == NONE ? k->zeros : g->dense[p][three[t][j]];
      add_three(r[0], r[1], r[2], PANEL * DENSE, e, NEXT, m, b->three_place + f, b->three_v[0] + f, b->three_v[1] + f, b->three_v[2] + f);
    }
  }
}
static void shard_gradient(long u, int q, int shard, Weights *g, Scratch *k) {   /* of network q for chunk u */
  memset(g, 0, sizeof *g);
  for (int j = shard * BATCHES_A_SHARD; j < (shard + 1) * BATCHES_A_SHARD; j++) {
    const Batch *b = &(*batches[u % IN_WORK])[j];
    k->dropout = ((uint64_t)u * 16 + (uint64_t)q) * 1024 + (uint64_t)j + 0x5EED00000000ull;
    batch_there(net[q].w, b, k);
    batch_output(net[q].w, g, b, k);
    batch_back(g, b, k);
  }
}
static void transpose_second(int q, Scratch *k) {   /* the second layer's weights by output, for the way back */
  const Weights *w = net[q].w;
  for (int p = 0; p < PANELS1; p++) for (int j = 0; j < UNITS2; j++) for (int i = 0; i < PANEL; i++)
      k->second_transposed[p][j][i] = w->second[j / PANEL][p * PANEL + i][j % PANEL];
}
/* Adam. The gradient is net[q].g + last_shard: added here to save a pass over memory */
static void adam_step(long u, int q, const Weights *last_shard) {
  const Chunk *c = chunk_at(u);
  const double beta1 = 0.9, beta2 = 0.999, average = 0.99;
  const __m256 part = _mm256_set1_ps(1.0f / c->all);
  const __m256 b1 = _mm256_set1_ps((float)beta1), c1 = _mm256_set1_ps((float)(1 - beta1)), b2 = _mm256_set1_ps((float)beta2),
      c2 = _mm256_set1_ps((float)(1 - beta2));
  const __m256 rate = _mm256_set1_ps((float)(c->rate / (1 - c->fade1))), unbiased = _mm256_set1_ps((float)(1 / (1 - c->fade2))),
      tiny = _mm256_set1_ps((float)1e-8), new = _mm256_set1_ps((float)(1 - average));
  float *w = (float *)net[q].w, *m = (float *)net[q].m, *v = (float *)net[q].v, *to = (float *)net[q].average[u % BEHIND];
  const float *g = (const float *)net[q].g, *more = (const float *)last_shard, *old = (const float *)net[q].average[(u + 1) % BEHIND];
  for (int i = 0; i < NUMBERS; i += 8) {
    const __m256 x = _mm256_mul_ps(_mm256_add_ps(_mm256_load_ps(g + i), _mm256_load_ps(more + i)), part);
    const __m256 mean = _mm256_fmadd_ps(b1, _mm256_load_ps(m + i), _mm256_mul_ps(c1, x)),
        square = _mm256_fmadd_ps(b2, _mm256_load_ps(v + i), _mm256_mul_ps(c2, _mm256_mul_ps(x, x)));
    _mm256_store_ps(m + i, mean);
    _mm256_store_ps(v + i, square);
    const __m256 step = _mm256_div_ps(_mm256_mul_ps(rate, mean), _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(square, unbiased)), tiny));
    const __m256 a = _mm256_sub_ps(_mm256_load_ps(w + i), step), o = _mm256_load_ps(old + i);
    _mm256_store_ps(w + i, a);
    _mm256_store_ps(to + i, _mm256_fmadd_ps(new, _mm256_sub_ps(a, o), o));
  }
}

/* ---- who does what. A network's training on chunk u needs its own training on chunk u - 1 and the chunk's batches, nothing else.
   The thread that starts one takes its shards from the front and adds them up as it goes; a thread with nothing better to do
   takes them from the back, into shard_g. Whoever finishes last adds those, in the shards' order, and takes the step */

static _Atomic long chunks_ready;                             /* handed over by the main thread */
static _Atomic long batches_taken, batches_made[IN_WORK];
static _Atomic long started[NETS], trained[NETS];             /* chunks */
static _Atomic long shards_open[NETS];                        /* chunk << 16 | first shard not taken << 8 | last one not taken + 1 */
static _Atomic int shards_missing[NETS];
static int by_owner[NETS];                                    /* shards that are in net[].g already */

static void step_done(int q) {
  atomic_fetch_add(&trained[q], 1);
  wake_all();
}
static void finish_training(long u, int q) {
  for (int s = by_owner[q]; s < SHARDS - 1; s++) add_to((float *)net[q].g, (const float *)net[q].shard_g[s], NUMBERS);
  adam_step(u, q, net[q].shard_g[SHARDS - 1]);
  step_done(q);
}
static void train_net(long u, int q, Scratch *k) {
  Weights *g = net[q].g, *mine = &k->gradient;
  int n = 1;
  transpose_second(q, k);
  atomic_store(&shards_missing[q], SHARDS);
  atomic_store(&shards_open[q], u << 16 | 1 << 8 | SHARDS);
  wake_all();
  shard_gradient(u, q, 0, g, k);
  for (;;) {
    long v = atomic_load(&shards_open[q]);
    int shard;
    do {
      shard = (int)(v >> 8 & 255);
      if (shard >= (int)(v & 255)) { shard = -1; break; }
    } while (!atomic_compare_exchange_weak(&shards_open[q], &v, v + 256));
    if (shard < 0) break;
    if (n > 1) add_to((float *)g, (const float *)mine, NUMBERS);
    shard_gradient(u, q, shard, mine, k);
    n++;
  }
  if (n == SHARDS) {   /* nobody helped */
    adam_step(u, q, mine);
    step_done(q);
    return;
  }
  if (n > 1) add_to((float *)g, (const float *)mine, NUMBERS);
  by_owner[q] = n;
  if (atomic_fetch_sub(&shards_missing[q], n) == n) finish_training(u, q);
}
static int start_training(long u, Scratch *k) {   /* on chunk u, if some network can */
  if (atomic_load(&chunks_ready) <= u || atomic_load(&batches_made[u % IN_WORK]) < (u / IN_WORK + 1) * BATCHES) return 0;
  for (int q = 0; q < NETS; q++) {
    long v = u;
    if (atomic_load(&started[q]) == u && atomic_load(&trained[q]) == u && atomic_compare_exchange_strong(&started[q], &v, u + 1)) {
      _mm_setcsr(TRAINING_MODE);
      train_net(u, q, k);
      return 1;
    }
  }
  return 0;
}
static int help_training(long end, Scratch *k) {   /* one shard of the network with most left to do, of the chunks before `end` */
  for (;;) {
    int most = 0, q = 0;
    long open = 0;
    for (int i = 0; i < NETS; i++) {
      const long v = atomic_load(&shards_open[i]);
      const int left = (int)(v & 255) - (int)(v >> 8 & 255);
      if (left > most && v >> 16 < end) { most = left; q = i; open = v; }
    }
    if (!most) return 0;
    if (!atomic_compare_exchange_strong(&shards_open[q], &open, open - 1)) continue;
    const long u = open >> 16;
    const int shard = (int)(open & 255) - 1;
    _mm_setcsr(TRAINING_MODE);
    transpose_second(q, k);
    shard_gradient(u, q, shard, net[q].shard_g[shard], k);
    if (atomic_fetch_sub(&shards_missing[q], 1) == 1) finish_training(u, q);
    return 1;
  }
}
static int work_once(Scratch *k, long end) {   /* one piece of the most urgent work, of chunks before `end`. 0: there is none */
  if (do_job_piece()) return 1;   /* the main thread waits for it */
  if (rows_once()) return 1;      /* and will soon for this */
  long ready = atomic_load(&chunks_ready), u = ready, batch;
  if (ready > end) ready = end;
  for (int q = 0; q < NETS; q++) {
    const long v = atomic_load(&started[q]);
    if (v < u) u = v;
  }
  if (u < ready && start_training(u, k)) return 1;
  if (take_next(&batches_taken, ready * BATCHES, &batch)) {
    _mm_setcsr(TRAINING_MODE);
    make_batch(batch / BATCHES, (int)(batch % BATCHES), k);
    if ((atomic_fetch_add(&batches_made[batch / BATCHES % IN_WORK], 1) + 1) % BATCHES == 0) wake_all();
    return 1;
  }
  for (u++; u < ready; u++) if (start_training(u, k)) return 1;
  return help_training(ready, k);
}
static void *helper(void *scratch) {   /* a thread's life; ends with the program */
  for (;;) {
    const uint32_t seen = atomic_load(&changes);
    if (!work_once(scratch, LONG_MAX)) sleep_since(seen);
  }
  return NULL;
}
static Scratch *main_scratch;
static int all_trained(long n) {
  for (int q = 0; q < NETS; q++) if (atomic_load(&trained[q]) < n) return 0;
  return 1;
}
static void wait_for_training(long n) {   /* main thread: until all networks have learned from n chunks; helps meanwhile */
  if (all_trained(n)) return;
  const unsigned mode = _mm_getcsr();
  for (;;) {
    const uint32_t seen = atomic_load(&changes);
    if (all_trained(n)) break;
    if (!work_once(main_scratch, n)) sleep_since(seen);
  }
  _mm_setcsr(mode);
}

static long chunk_count;
static double rate_now = 1, rate_fade;   /* from map to map: falls to 0.3 over all of them */

static void end_chunk(int k) {   /* map k: hands the questions since the last time over for training */
  static double fade1 = 1, fade2 = 1;
  if (question_count == chunk_start) return;
  Chunk *c = chunk_at(chunk_count);
  c->first = chunk_start;
  c->n = (int)(question_count - chunk_start);
  c->oldest = map_start[k > WINDOW ? k - WINDOW : 0];
  if (c->first - c->oldest > MOST_KEPT - 65536) c->oldest = c->first - (MOST_KEPT - 65536);
  c->all = c->n + (c->first > c->oldest ? REPLAYED : 0);
  c->rate = 1e-3 * rate_now;
  c->fade1 = fade1 *= 0.9;
  c->fade2 = fade2 *= 0.999;
  chunk_start = question_count;
  atomic_store(&chunks_ready, ++chunk_count);
  wake_all();
}

/* ---- the last mixing: five weighted sums, each with weights for its own kind of situation, and a sum of those five. The weights
   are found by online Newton steps */

/* guesses: the coder's own, the small networks', the GPU networks' guess and their correction */
enum { SUMS = 5, SITUATIONS = 128, GUESSES = 1 + NETS + 2 };
static double sum_w[SUMS][SITUATIONS][GUESSES], sum_p[SUMS][SITUATIONS][GUESSES * GUESSES];
enum { ASSURANCES = 4 * QUESTIONS };                           /* question * 4 + how sure the coder is */
static double last_w[ASSURANCES][SUMS], last_p[ASSURANCES][SUMS * SUMS];
/* for two classes: errors at the first question lately, and p * (1 - p), summed up with a fade; starts anew with every map */
static double lean[25][LEANS][2];
static inline double (*lean_of(const Question *q))[2] { return lean[q->c1 < q->c2 ? q->c1 * 5 + q->c2 : q->c2 * 5 + q->c1]; }

static struct {   /* the question being answered */
  double guess[GUESSES], sum[SUMS], mean, z;                 /* ln odds; mean: of the small networks; z: the end result */
  int situation[SUMS], assurance;
} now;

static void newton_step(double *w, double *P, const double *x, int n, double p, double error) {
  double g[GUESSES], q = 0;
  const double v = p * (1 - p);
  for (int k = 0; k < n; k++) {
    double a = 0;
    for (int j = 0; j < n; j++) a += P[k * n + j] * x[j];
    g[k] = a;
    q += a * x[k];
  }
  const double d = 1 + v * q, f = v / d, h = error / d;
  for (int k = 0; k < n; k++) {
    for (int j = 0; j < n; j++) P[k * n + j] -= f * g[k] * g[j];
    w[k] += h * g[k];
  }
}
static int step_of(double v, const double *limit, int n) {   /* how many limits v isn't below */
  int i = 0;
  while (i < n && !(v < limit[i])) i++;
  return i;
}
/* returns the answer without the GPU networks' correction, which is asked for with it and then added */
static double last_mixing(const Question *q) {
  static const double limits[7] = {-1, -0.5, -0.2, 0, 0.2, 0.5, 1}, far_limits[7] = {-4, -2, -1, 0, 1, 2, 4};
  enum { FIX = GUESSES - 1, DEEP = GUESSES - 2 };
  const int node = q->node;
  now.situation[0] = now.assurance;
  now.situation[1] = node * 24 + q->y / 16;
  now.situation[2] = node * 25 + q->c1 * 5 + q->c2;
  now.situation[3] = node * 8 + step_of(now.mean - now.guess[0], limits, 7);
  now.situation[4] = node * 32 + step_of(now.guess[DEEP] - now.guess[0], far_limits, 7) + 8 * (now.assurance & 3);
  double z = 0;
  for (int s = 0; s < SUMS; s++) {
    const double *w = sum_w[s][now.situation[s]];
    double a = 0;
    for (int i = 0; i < FIX; i++) a += w[i] * now.guess[i];
    now.sum[s] = a;
    z += last_w[now.assurance][s] * a;
  }
  const int order[2] = {q->c1, q->c2};
  now.guess[FIX] += networks_last_fix(z, order, node);
  now.z = 0;
  for (int s = 0; s < SUMS; s++) {
    now.sum[s] += sum_w[s][now.situation[s]][FIX] * now.guess[FIX];
    now.z += last_w[now.assurance][s] * now.sum[s];
  }
  return z;
}

/* ---- one question. small_answer, then small_learn with what it was */

/* q: question_at(question_count), filled in up to in[CODER_INPUTS]. Returns the chance of a yes */
static uint32_t small_answer(Question *q, double guess, double fix, double *without_fix) {
  static uint16_t cells[CELLS + 16], id[DENSE8 + 16];
  static float v[DENSE8 + 16], dense[DENSE8 + 16] __attribute__((aligned(64)));
  static int upwards = 0;
  const int first = q->c1 < q->c2;
  for (int i = 0; i < LEANS; i++) {
    const double *a = lean_of(q)[i];
    double l = a[0] / (a[1] + 2) * 1024;
    l = l > 4096 ? 4096 : l < -4096 ? -4096 : l;
    q->in[CODER_INPUTS + i] = (int16_t)(first ? l : -l);
  }
  const int cell_count = list_inputs(q, dense, cells);
  for (int i = DENSE; i < DENSE8; i++) dense[i] = 0;
  const int n = pick_not_zero(dense, DENSE8, v, id);
  if (question_count == chunk_start && chunk_count >= BEHIND) wait_for_training(chunk_count - BEHIND + 1);

  const float own = q->own * (1.0f / 256);
  now.guess[0] = own;
  now.mean = 0;
  upwards ^= 1;   /* there and back: what the cache still holds of the last networks comes first */
  for (int i = 0; i < NETS; i++) {
    const int j = upwards ? i : NETS - 1 - i;
    now.guess[1 + j] = answer_of(net[j].average[chunk_count % BEHIND], v, id, n, cells, cell_count, q->node, own);
  }
  for (int j = 0; j < NETS; j++) now.mean += now.guess[1 + j];
  now.mean /= NETS;
  now.guess[1 + NETS] = guess;
  now.guess[2 + NETS] = fix;
  const int sure = abs(q->own);
  now.assurance = q->node * 4 + (sure < 256 ? 0 : sure < 640 ? 1 : sure < 1280 ? 2 : 3);
  *without_fix = last_mixing(q);
  const double p = logistic(now.z) * 4294967296.0;
  return p < 4096 ? 4096 : p > MOST_SURE ? MOST_SURE : (uint32_t)p;
}
static void small_learn(Question *q, int bit) {
  q->bit = (uint8_t)bit;
  const double given = logistic(now.z), p = given * 65535 + 0.5;
  q->p = (uint16_t)(p < 0 ? 0 : p > 65535 ? 65535 : p);
  for (int s = 0; s < SUMS; s++) {
    const double prob = logistic(now.sum[s]);
    const int i = now.situation[s];
    newton_step(sum_w[s][i], sum_p[s][i], now.guess, GUESSES, prob, bit - prob);
  }
  newton_step(last_w[now.assurance], last_p[now.assurance], now.sum, SUMS, given, bit - given);
  if (q->node == 0) {
    static const double forget[LEANS] = {0.3, 0.06, 0};
    const int first = q->c1 < q->c2;
    const double mean = logistic(now.mean), v = mean * (1 - mean), e = first ? bit - mean : mean - bit;
    for (int i = 0; i < LEANS; i++) {
      double *a = lean_of(q)[i];
      const double keep = 1 - forget[i] * v;
      a[0] = a[0] * keep + e;
      a[1] = a[1] * keep + v;
    }
    surprise[q->map % KEPT][q->y * PW + q->x] = (int8_t)((bit - mean) * 127);
  }
  question_count++;
  if (question_count - chunk_start == CHUNK) end_chunk(q->map);
}
static void small_begin(int k) {   /* before map k; vehicles_begin and average_begin come first */
  const int slot = k % KEPT;
  memset(lean, 0, sizeof lean);
  memset(surprise[slot] - ORIGIN, 0, BORDERED);
  for (int y = 0; y < H; y++) memcpy(vehicle_view[slot] + y * PW, expected + y * W, W);
  map_start[k] = question_count;
  if (k == 0) return;
  rate_now *= rate_fade;
  run_on_threads(view_rows, &k, H / ROWS_A_PIECE);
}

/* ---- at the start */

static void draw_weights(Weights *w, int q) {   /* in panels of 16 outputs, as the encoder drew them */
  enum { DRAWN = 16 };
  uint64_t seed = (uint64_t)(16 + q) << 32;
#define DRAW(scale) (float)((2 * ((double)(splitmix64(seed++) >> 11) / 9007199254740992.0) - 1) * (scale))
  const double scale1 = own_root(1.0 / (DENSE + CELLS), 2, 0), scale2 = own_root(1.0 / UNITS1, 2, 0);
  for (int p = 0; p < UNITS1 / DRAWN; p++) for (int i = 0; i < DENSE; i++) for (int j = 0; j < DRAWN; j++)
      w->dense[p / 2][i][p % 2 * DRAWN + j] = DRAW(scale1);
  for (int p = 0; p < UNITS1 / DRAWN; p++) for (int i = 0; i < CELLS; i++) for (int j = 0; j < DRAWN; j++)
      w->cells[p / 2][i][p % 2 * DRAWN + j] = DRAW(scale1);
  for (int j = 0; j < UNITS1; j++) w->offset1[j] = DRAW(scale1);
  for (int p = 0; p < UNITS2 / DRAWN; p++) for (int i = 0; i < UNITS1; i++) for (int j = 0; j < DRAWN; j++)
      w->second[p / 2][i][p % 2 * DRAWN + j] = DRAW(scale2);
  for (int j = 0; j < UNITS2; j++) w->offset2[j] = DRAW(scale2);
#undef DRAW
  for (int i = 0; i < QUESTIONS; i++) w->own[i] = 1;   /* out: 0, so that they begin by saying what the coder says */
}
static void open_small(void) {
  add_runs(&before_it, 0, 0, -8, -1);
  add_runs(&before_it, -5, -1, -7, 7);
  add_runs(&seven, -3, 3, -3, 3);
  add_runs(&five, -2, 2, -2, 2);
  for (int a = 0; a < 2; a++) for (int i = 0; i < (a ? W : H); i++) {
    const double z = (double)i / (a ? W : H);
    place_waves[a][i][0] = (float)z;
    for (int k = 0; k < 5; k++) {
      double s, c;
      own_sincos(3.141592653589793 * (1 << k) * z, &s, &c);
      place_waves[a][i][1 + 2 * k] = (float)s;
      place_waves[a][i][2 + 2 * k] = (float)c;
    }
  }
  for (int i = 0; i < KEPT; i++) {
    for (int s = 0; s < VIEWS; s++) view[s][i] = (uint8_t *)alloc_zeroed(5 * BORDERED) + ORIGIN;
    vehicle_view[i] = new_map(0);
    for (int j = 0; j < 2; j++) corrected_view[j][i] = new_map(0);
    surprise[i] = (int8_t *)new_map(0);
  }
  kept_questions = alloc_zeroed(sizeof(Question) * MOST_KEPT);
  for (int q = 0; q < NETS; q++) {
    Net *t = &net[q];
    t->w = alloc_zeroed(sizeof(Weights));
    t->m = alloc_zeroed(sizeof(Weights));
    t->v = alloc_zeroed(sizeof(Weights));
    t->g = alloc_zeroed(sizeof(Weights));
    for (int s = 1; s < SHARDS; s++) t->shard_g[s] = alloc_zeroed(sizeof(Weights));
    draw_weights(t->w, q);
    for (int s = 0; s < BEHIND; s++) {
      t->average[s] = alloc_zeroed(sizeof(Weights));
      memcpy(t->average[s], t->w, sizeof(Weights));
    }
  }
  for (int s = 0; s < SUMS; s++) for (int i = 0; i < SITUATIONS; i++) {
    for (int j = 0; j < NETS; j++) sum_w[s][i][1 + j] = 1.0 / NETS;
    for (int j = 0; j < GUESSES; j++) sum_p[s][i][j * (GUESSES + 1)] = 0.02;
  }
  for (int i = 0; i < ASSURANCES; i++) for (int s = 0; s < SUMS; s++) {
    last_w[i][s] = 1.0 / SUMS;
    last_p[i][s * (SUMS + 1)] = 0.001;
  }
  rate_fade = own_root(0.3, MAPS, 0.9);
  use_avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_is("intel");   /* elsewhere the 512-bit ways are no faster */
  if (use_avx512) add_three = add_three_16;
  list_set_bits();
  for (int i = 0; i < UNITS2; i++) counting[i] = (uint16_t)i;
  plain_mode = _mm_getcsr() & ~0x3fu;
  group_inputs();
  for (int i = 0; i < IN_WORK; i++) batches[i] = alloc_zeroed(sizeof *batches[i]);
  main_scratch = alloc_zeroed(sizeof(Scratch));
  const int helpers = helpers_wanted();
  for (int i = 0; i < helpers; i++) {
    pthread_t t;
    if (pthread_create(&t, NULL, helper, alloc_zeroed(sizeof(Scratch)))) die("cannot start a thread");
  }
}
#endif

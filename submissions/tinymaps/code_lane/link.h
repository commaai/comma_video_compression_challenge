/* The link to the GPU networks (live.py): a file both programs map into memory.
   At the start of map k the decoder has left the classes and questions of map k - 1 there and raises maps_in. The other side
   answers with its three networks' weights and what they know from the past of map k, raises past_out, and trains until the next
   map.
   What needs pixels of the present map runs here:
   - the rows part, six layers that see the rows above only. Runs on all threads, up to one row ahead of the pixel being decoded:
     a piece of row y needs row y - 1 only some 60 columns further to the right
   - the pixel part, the last layers, which also see the pixels to the left. Runs at pixels only where there is a question
   Every sum is made in one fixed order, so the bits are the same everywhere. */
#ifndef LINK_H
#define LINK_H
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include "threads.h"

/* ---- the layout of the file, field by field as in live.py: change neither alone */

enum { NETWORKS = 3,
       TOP_ROW = 152, ROWS = 144,        /* the networks know these rows of a map; elsewhere hardly anything costs a bit */
       PAST = 32, CAUSAL = 64,           /* channels of the past's and of the rows part */
       HIDDEN = 64, GATE = 32,           /* units of the pixel part, and of its last layer */
       LAYERS = 6, TAPS = 7,             /* of the rows part; every layer sees TAPS columns of two rows */
       LEFT = 16, LOOK = 8,              /* the pixel part sees 16 pixels to the left, and the guess from the rows above 8 to either side */
       NEAR = 2 * LOOK + 1,
       MOST_QUESTIONS = 60000 };

/* every matrix but guess and fix: [channel in][channel out]. Where there are 8 for 5 classes, 3 are not used; class 5 = outside, always 0 */
typedef struct {
  float conv[2][TAPS][CAUSAL][CAUSAL];   /* [a row further up, this row] */
  float conv_offset[CAUSAL];
  float past[PAST][CAUSAL];
  float out[CAUSAL][CAUSAL];
} RowsLayer;
typedef struct {
  float first[21][6][CAUSAL];            /* 3 rows of 7 pixels above: a row of numbers for each class */
  RowsLayer layer[LAYERS];
  float rows_guess[CAUSAL + PAST][8], rows_guess_offset[8];
  float hidden[CAUSAL + PAST][HIDDEN], hidden_offset[HIDDEN];
  float left[LEFT][6][HIDDEN];
  float near[NEAR][5][HIDDEN];
  float deep1[HIDDEN][HIDDEN], deep1_offset[HIDDEN], deep2[HIDDEN][HIDDEN], deep2_offset[HIDDEN];
  float guess[5][HIDDEN], guess_offset[8];
  float fix[5][HIDDEN], fix_offset[8];
  float gate[HIDDEN][GATE], gate_offset[GATE];
  float gate_question[20][GATE];         /* 6 numbers, then one row each for the question, first and second class */
  float gate_out[GATE], gate_out_offset[8];
  float past_features[ROWS][W][PAST], start[ROWS][W][CAUSAL], past_guess[ROWS][W][8];   /* what the past says about this map */
} Network;
typedef struct {
  uint16_t y, x;
  uint8_t node, c1, c2, bit;             /* which of a pixel's four questions, the two likeliest classes, 1 = yes */
  float z;                               /* ln odds of a yes, before the networks' last correction */
} Asked;
typedef struct {
  _Atomic uint32_t maps_in, past_out, quit;
  int32_t questions, unused[12];
  Network net[NETWORKS];
  uint8_t classes[ROWS][W];
  Asked question[MOST_QUESTIONS];
} Link;
_Static_assert(sizeof(Link) == 97842496, "live.py has another layout");

static Link *shared;

/* ---- the rows part: how its layers look at the picture */

static const int UP[LAYERS] = {1, 2, 4, 8, 1, 2};       /* each sees its own row and this many rows up, */
static const int APART[LAYERS] = {1, 2, 4, 8, 1, 2};    /* at columns this far apart */
enum { MARGIN = 40, WIDE = W + 2 * MARGIN,              /* zeros beyond both ends of a row */
       RING = 9 };                                      /* rows kept of each layer's input */

typedef struct {   /* one network at work */
  float z[2][W][CAUSAL];                 /* features of two rows: the one being decoded and the next */
  float sum[W][CAUSAL];                  /* scratch of one layer */
  /* the answers, by column of the row being decoded */
  float features[W][CAUSAL];             /* z after the last step */
  float guess[W][8], prob[W][8];         /* from the rows above: ln chances of the classes, and chances */
  /* the answers at its present pixel */
  float v[HIDDEN], gate[GATE], pixel_guess[8], pixel_fix[8];
  float lead;                            /* the guess for this question: asked class against the next */
  /* how far the rows part is */
  float (*kept[LAYERS])[WIDE][CAUSAL];   /* the last rows of each layer's input, over its rms */
  uint8_t above[3][W + 6];               /* classes of three rows above, 3 pixels more at each end */
  int known, end[LAYERS + 1];            /* columns known of the row above; columns finished by the first step and by each layer */
  _Atomic int busy;
  _Atomic long at;                       /* row * 512 + columns finished by all layers */
} __attribute__((aligned(64))) AtWork;
static AtWork at_work[NETWORKS];

static _Atomic int past_is_here;           /* for the present map */
static _Atomic long decoded;               /* row * 512 + columns of the present map, from TOP_ROW on */
static int map_now;

/* ---- arithmetic */

INLINE __m256 exp8(__m256 x) {
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(87.f));
  const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), 8);
  __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
  r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
  p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.f)));
  return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}
INLINE __m256 silu(__m256 x) { return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.f), exp8(_mm256_sub_ps(_mm256_setzero_ps(), x)))); }

INLINE void add_product(__m256 *o, const float *in, const float *w, int n, int out) {   /* o += in * w, n channels in, out channels out */
  for (int i = 0; i < n; i++) {
    const __m256 v = _mm256_broadcast_ss(in + i);
    for (int k = 0; k < out / 8; k++) o[k] = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + (size_t)i * out + 8 * k), o[k]);
  }
}
INLINE void load(__m256 *o, const float *from, int n) { for (int k = 0; k < n / 8; k++) o[k] = _mm256_loadu_ps(from + 8 * k); }

INLINE void rms_norm(float *o, const float *x) {
  __m256 sum = _mm256_setzero_ps();
  for (int i = 0; i < CAUSAL; i += 8) {
    const __m256 d = _mm256_loadu_ps(x + i);
    sum = _mm256_fmadd_ps(d, d, sum);
  }
  const __m256 s = _mm256_div_ps(_mm256_set1_ps(1.f), _mm256_sqrt_ps(_mm256_set1_ps(sum8(sum) * (1.f / CAUSAL) + 1e-4f)));
  for (int i = 0; i < CAUSAL; i += 8) _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), s));
}

/* o[x] += in[x] * w for the pixels x < n; `step` floats from one pixel's input to the next, `channels` of them used. This is
   where most time goes. Channel after channel, so the bits don't depend on the width of the registers; one small matrix at a
   time, so it stays in the fastest cache.
   With 8 floats a register: half of the channels out at a time, for two pixels */
static void add_products_8(float (*o)[CAUSAL], const float *in, int step, const float *w, int channels, int n) {
  for (int half = 0; half < CAUSAL; half += 32) for (int x = 0; x < n; x += 2) {
    const float *p = in + (size_t)x * step, *q = p + step;
    float *a = o[x] + half, *b = o[x + 1] + half;
    __m256 a0 = _mm256_loadu_ps(a), a1 = _mm256_loadu_ps(a + 8), a2 = _mm256_loadu_ps(a + 16), a3 = _mm256_loadu_ps(a + 24);
    __m256 b0 = _mm256_loadu_ps(b), b1 = _mm256_loadu_ps(b + 8), b2 = _mm256_loadu_ps(b + 16), b3 = _mm256_loadu_ps(b + 24);
    for (int i = 0; i < channels; i++) {
      const float *v = w + (size_t)i * CAUSAL + half;
      const __m256 s = _mm256_broadcast_ss(p + i), t = _mm256_broadcast_ss(q + i);
      const __m256 v0 = _mm256_loadu_ps(v), v1 = _mm256_loadu_ps(v + 8), v2 = _mm256_loadu_ps(v + 16), v3 = _mm256_loadu_ps(v + 24);
      a0 = _mm256_fmadd_ps(s, v0, a0); a1 = _mm256_fmadd_ps(s, v1, a1); a2 = _mm256_fmadd_ps(s, v2, a2); a3 = _mm256_fmadd_ps(s, v3, a3);
      b0 = _mm256_fmadd_ps(t, v0, b0); b1 = _mm256_fmadd_ps(t, v1, b1); b2 = _mm256_fmadd_ps(t, v2, b2); b3 = _mm256_fmadd_ps(t, v3, b3);
    }
    _mm256_storeu_ps(a, a0); _mm256_storeu_ps(a + 8, a1); _mm256_storeu_ps(a + 16, a2); _mm256_storeu_ps(a + 24, a3);
    _mm256_storeu_ps(b, b0); _mm256_storeu_ps(b + 8, b1); _mm256_storeu_ps(b + 16, b2); _mm256_storeu_ps(b + 24, b3);
  }
}
/* with 16: all channels, for four pixels */
__attribute__((target("avx512f"))) static void add_products_16(float (*o)[CAUSAL], const float *in, int step, const float *w, int channels, int n) {
  for (int x = 0; x < n; x += 4) {
    const float *p = in + (size_t)x * step;
    __m512 a[4][4];
    for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++) a[j][k] = _mm512_loadu_ps(o[x + j] + 16 * k);
    for (int i = 0; i < channels; i++) {
      const float *v = w + (size_t)i * CAUSAL;
      const __m512 v0 = _mm512_loadu_ps(v), v1 = _mm512_loadu_ps(v + 16), v2 = _mm512_loadu_ps(v + 32), v3 = _mm512_loadu_ps(v + 48);
      const __m512 s0 = _mm512_set1_ps(p[i]), s1 = _mm512_set1_ps(p[step + i]), s2 = _mm512_set1_ps(p[2 * step + i]),
          s3 = _mm512_set1_ps(p[3 * step + i]);
#define ONE(j) a[j][0] = _mm512_fmadd_ps(s##j, v0, a[j][0]); a[j][1] = _mm512_fmadd_ps(s##j, v1, a[j][1]); \
  a[j][2] = _mm512_fmadd_ps(s##j, v2, a[j][2]); a[j][3] = _mm512_fmadd_ps(s##j, v3, a[j][3]);
      ONE(0) ONE(1) ONE(2) ONE(3)
#undef ONE
    }
    for (int j = 0; j < 4; j++) for (int k = 0; k < 4; k++) _mm512_storeu_ps(o[x + j] + 16 * k, a[j][k]);
  }
}

/* ---- the rows part, piece by piece */

static void first_step(const Network *N, AtWork *S, int y, int from, int to) {
  float (*z)[CAUSAL] = S->z[y & 1];
  for (int x = from; x < to; x++) {
    __m256 a[CAUSAL / 8];
    load(a, N->start[y][x], CAUSAL);
    for (int r = 0; r < 3; r++) for (int j = 0; j < 7; j++) {
      const float *t = N->first[r * 7 + j][S->above[r][x + j]];
      for (int k = 0; k < CAUSAL / 8; k++) a[k] = _mm256_add_ps(a[k], _mm256_loadu_ps(t + 8 * k));
    }
    for (int k = 0; k < CAUSAL / 8; k++) _mm256_store_ps(z[x] + 8 * k, a[k]);
  }
}
/* z += silu(conv(z / rms) + past) * out at columns from .. to - 1; columns new_from .. new_to - 1 of its input are new */
static void one_layer(const Network *N, AtWork *S, int i, int y, int from, int to, int new_from, int new_to) {
  void (*add_products)(float (*)[CAUSAL], const float *, int, const float *, int, int) = use_avx512 ? add_products_16 : add_products_8;
  const RowsLayer *w = &N->layer[i];
  float (*z)[CAUSAL] = S->z[y & 1], (*sum)[CAUSAL] = S->sum + from;
  /* a ring: the row after this one is the oldest, UP[i] rows up */
  float (*here)[CAUSAL] = S->kept[i][y % (UP[i] + 1)], (*up)[CAUSAL] = S->kept[i][(y + 1) % (UP[i] + 1)];
  for (int x = new_from; x < new_to; x++) rms_norm(here[x + MARGIN], z[x]);
  const int n = to - from, first = MARGIN - TAPS / 2 * APART[i] + from;
  if (n <= 0) return;
  for (int x = 0; x < n; x++) memcpy(sum[x], w->conv_offset, sizeof w->conv_offset);
  for (int j = 0; j < TAPS; j++) add_products(sum, up[first + j * APART[i]], CAUSAL, w->conv[0][j][0], CAUSAL, n);
  for (int j = 0; j < TAPS; j++) add_products(sum, here[first + j * APART[i]], CAUSAL, w->conv[1][j][0], CAUSAL, n);
  add_products(sum, N->past_features[y][from], PAST, w->past[0], PAST, n);
  for (int k = 0; k < n * CAUSAL; k += 8) _mm256_store_ps(sum[0] + k, silu(_mm256_load_ps(sum[0] + k)));
  add_products(z + from, sum[0], CAUSAL, w->out[0], CAUSAL, n);
}

/* How far every step can go now in the row being worked on. end[0]: the first step, end[1 + i]: layer i. Returns the columns of
   the row above this needs, or 0 if it isn't worth doing yet */
static int how_far(long at, long done, int *end) {
  /* SPREAD: columns lost from the first step to the last layer */
  enum { PIECE = 128, SPREAD = 3 + 3 * LAYERS + TAPS / 2 * (1 + 2 + 4 + 8 + 1 + 2), SMALLEST = 32 };
  const int y = (int)(at >> 9), x = (int)(at & 511);
  if (y >= ROWS) return 0;
  const long above = (long)(y - 1) * W;
  int known = y == 0 || done >= above + W ? W : done > above ? (int)(done - above) : 0;
  if (known > x + PIECE + SPREAD) known = x + PIECE + SPREAD;
  int e = known == W ? W : known < 4 ? 0 : (known - 3) & ~3;
  end[0] = e;
  for (int i = 0; i < LAYERS; i++) {
    const int side = TAPS / 2 * APART[i];
    if (e < W) e = e < side ? 0 : (e - side) & ~3;
    end[1 + i] = e;
  }
  return e > x && (e == W || e - x >= SMALLEST) ? known : 0;
}
static void do_rows_piece(int i, int known, const int *end) {
  const Network *N = &shared->net[i];
  AtWork *S = &at_work[i];
  const int y = (int)(atomic_load(&S->at) >> 9);
  if (S->known == 0) for (int r = 0; r < 3; r++) {   /* a new row: the two rows further up are complete */
    memset(S->above[r], OUTSIDE, sizeof S->above[r]);
    if (r < 2 && y - 3 + r >= 0) memcpy(S->above[r] + 3, shared->classes[y - 3 + r], W);
  }
  if (y > 0) memcpy(S->above[2] + 3 + S->known, shared->classes[y - 1] + S->known, (size_t)(known - S->known));
  first_step(N, S, y, S->end[0], end[0]);
  for (int j = 0; j < LAYERS; j++) one_layer(N, S, j, y, S->end[1 + j], end[1 + j], S->end[j], end[j]);
  if (end[LAYERS] == W) {
    S->known = 0;
    memset(S->end, 0, sizeof S->end);
    atomic_store_explicit(&S->at, (long)(y + 1) * W, memory_order_release);
    return;
  }
  S->known = known;
  memcpy(S->end, end, sizeof S->end);
  atomic_store_explicit(&S->at, (long)y * W + end[LAYERS], memory_order_release);
}
static int rows_once(void) {   /* any thread: one piece for the network that is furthest behind. 0: nothing to do */
  if (!atomic_load_explicit(&past_is_here, memory_order_acquire)) return 0;
  int best = -1, end[LAYERS + 1];
  long least = 0;
  const long done = atomic_load_explicit(&decoded, memory_order_acquire);
  for (int i = 0; i < NETWORKS; i++) {
    const long at = atomic_load(&at_work[i].at);
    if (!atomic_load(&at_work[i].busy) && (best < 0 || at < least) && how_far(at, done, end)) { best = i; least = at; }
  }
  if (best < 0) return 0;
  AtWork *S = &at_work[best];
  int idle = 0;
  if (!atomic_compare_exchange_strong(&S->busy, &idle, 1)) return 0;
  /* now that it is ours, look again: a new map may have begun */
  const int known = atomic_load(&past_is_here) ? how_far(atomic_load(&S->at), atomic_load_explicit(&decoded, memory_order_acquire), end) : 0;
  if (known) {
    const unsigned mode = _mm_getcsr();
    _mm_setcsr(plain_mode);
    do_rows_piece(best, known, end);
    _mm_setcsr(mode);
  }
  atomic_store(&S->busy, 0);
  wake_all();
  return known > 0;
}

/* ---- the main thread's side: map, row, pixels */

static void open_link(const char *path) {
  const int f = open(path, O_RDWR);
  struct stat s;
  if (f < 0 || fstat(f, &s) || (size_t)s.st_size < sizeof(Link)) die("the link file is missing or too short");
  shared = mmap(NULL, sizeof(Link), PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
  if (shared == MAP_FAILED) die("the link file can't be mapped");
  for (int i = 0; i < NETWORKS; i++) for (int j = 0; j < LAYERS; j++) {
    at_work[i].kept[j] = aligned_alloc(64, sizeof(float) * RING * WIDE * CAUSAL);
    if (!at_work[i].kept[j]) die("out of memory");
  }
}
static double seconds(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}
static int past_has_come(void) { return (int32_t)(atomic_load_explicit(&shared->past_out, memory_order_acquire) - (uint32_t)(map_now + 1)) >= 0; }
static void wait_for_past(void) {
  enum { PATIENCE = 900 };   /* seconds */
  const double start = seconds();
  for (long i = 0; !past_has_come(); i++) {
    if (i < 200) { _mm_pause(); continue; }
    if (i < 2000) sched_yield();
    else nanosleep(&(struct timespec){0, 100000}, NULL);
    if ((i & 0xfff) == 0xfff && (seconds() - start > PATIENCE || atomic_load(&shared->quit))) die("the GPU networks don't answer");
  }
}
static void link_map(int k) {   /* hands over the last map and starts on this one */
  map_now = k;
  atomic_store(&past_is_here, 0);
  for (int i = 0; i < NETWORKS; i++) while (atomic_load(&at_work[i].busy)) _mm_pause();
  atomic_store_explicit(&shared->maps_in, (uint32_t)(k + 1), memory_order_release);
  atomic_store(&decoded, 0);
  for (int i = 0; i < NETWORKS; i++) {
    AtWork *S = &at_work[i];
    for (int j = 0; j < LAYERS; j++) memset(S->kept[j], 0, sizeof(float) * RING * WIDE * CAUSAL);
    atomic_store(&S->at, 0);
    S->known = 0;
    memset(S->end, 0, sizeof S->end);
  }
}
static int row_now;          /* number of the row being decoded, over all maps; 0: none yet */
static int guessed_in[W];    /* the row in which guess_from_rows was last done at a column */

static void link_row(int y) {   /* before row y */
  const int r = y - TOP_ROW;
  if (r >= ROWS) return;
  if (r == 0) {
    wait_for_past();
    shared->questions = 0;
  }
  /* the rows part can start early */
  if (!atomic_load(&past_is_here) && past_has_come()) {
    atomic_store_explicit(&past_is_here, 1, memory_order_release);
    wake_all();
  }
  if (r >= 0) row_now++;
}
static inline void link_pixels(const uint8_t *row, int y, int x) {   /* after pixel x - 1, x a multiple of 16: passes on 16 classes */
  if (y < TOP_ROW || y >= TOP_ROW + ROWS) return;
  memcpy(shared->classes[y - TOP_ROW] + x - 16, row + x - 16, 16);
  atomic_store_explicit(&decoded, (long)(y - TOP_ROW) * W + x, memory_order_release);
  if (!(x & 63)) wake_all();
}
static void wait_for_rows(long at) {   /* until every network has finished this many pixels; helps meanwhile */
  for (;;) {
    const uint32_t seen = atomic_load(&changes);
    long least = LONG_MAX;
    for (int i = 0; i < NETWORKS; i++) {
      const long a = atomic_load_explicit(&at_work[i].at, memory_order_acquire);
      if (a < least) least = a;
    }
    if (least >= at) return;
    if (!rows_once()) sleep_since(seen);
  }
}

/* the answers, as means over the networks */
static int asked_y;                                           /* row of the pixel, from TOP_ROW; -1: outside the networks' rows */
static float mean_guess[8], mean_fix[8];                      /* at the pixel: ln chances of the classes, and a correction of the coder's guess */
static float mean_rows_guess[W][8] __attribute__((aligned(32)));   /* by column, from the rows above only: may look ahead */
static float mean_hidden[HIDDEN];                             /* some of the hidden units of each network. The last place stays 0 */

static void guess_from_rows(int y, int x) {   /* done at a column when first needed */
  if (guessed_in[x] == row_now) return;
  guessed_in[x] = row_now;
  wait_for_rows((long)y * W + x + 1);
  __m256 sum = _mm256_setzero_ps();
  for (int i = 0; i < NETWORKS; i++) {
    const Network *N = &shared->net[i];
    AtWork *S = &at_work[i];
    float *f = S->features[x], *g = S->guess[x], *c = S->prob[x];
    rms_norm(f, S->z[y & 1][x]);
    for (int k = 0; k < CAUSAL; k += 8) _mm256_store_ps(f + k, silu(_mm256_load_ps(f + k)));
    __m256 o = _mm256_add_ps(_mm256_loadu_ps(N->rows_guess_offset), _mm256_loadu_ps(N->past_guess[y][x]));
    add_product(&o, f, N->rows_guess[0], CAUSAL, 8);
    add_product(&o, N->past_features[y][x], N->rows_guess[CAUSAL], PAST, 8);
    _mm256_store_ps(g, o);
    float most = g[0];
    for (int j = 1; j < 5; j++) most = g[j] > most ? g[j] : most;
    g[5] = g[6] = g[7] = most - 80;   /* no classes: chance 0 */
    o = _mm256_load_ps(g);
    sum = _mm256_add_ps(sum, o);
    _mm256_store_ps(c, exp8(_mm256_sub_ps(o, _mm256_set1_ps(most))));
    const float all = c[0] + c[1] + c[2] + c[3] + c[4];
    for (int j = 0; j < 5; j++) c[j] /= all;
  }
  _mm256_store_ps(mean_rows_guess[x], _mm256_mul_ps(sum, _mm256_set1_ps(1.f / NETWORKS)));
}
static void pixel_part(const Network *N, AtWork *S, int y, int x, const uint8_t *row) {
  __m256 a[HIDDEN / 8], b[HIDDEN / 8], g[GATE / 8];
  float t[HIDDEN] __attribute__((aligned(32)));
  load(a, N->hidden_offset, HIDDEN);
  add_product(a, S->features[x], N->hidden[0], CAUSAL, HIDDEN);
  add_product(a, N->past_features[y][x], N->hidden[CAUSAL], PAST, HIDDEN);
  for (int d = 0; d < NEAR; d++) {
    const int u = x + d - LOOK;
    if (u >= 0 && u < W) add_product(a, S->prob[u], N->near[d][0], 5, HIDDEN);
  }
  for (int j = 0; j < LEFT; j++) {
    const int u = x - LEFT + j;
    if (u >= 0) for (int k = 0; k < HIDDEN / 8; k++) a[k] = _mm256_add_ps(a[k], _mm256_loadu_ps(N->left[j][row[u]] + 8 * k));
  }
  for (int k = 0; k < HIDDEN / 8; k++) _mm256_store_ps(S->v + 8 * k, silu(a[k]));
  /* v += silu(v * deep1) * deep2 */
  load(b, N->deep1_offset, HIDDEN);
  for (int k = 0; k < HIDDEN / 8; k++) a[k] = _mm256_add_ps(_mm256_load_ps(S->v + 8 * k), _mm256_loadu_ps(N->deep2_offset + 8 * k));
  add_product(b, S->v, N->deep1[0], HIDDEN, HIDDEN);
  for (int k = 0; k < HIDDEN / 8; k++) _mm256_store_ps(t + 8 * k, silu(b[k]));
  add_product(a, t, N->deep2[0], HIDDEN, HIDDEN);
  for (int k = 0; k < HIDDEN / 8; k++) _mm256_store_ps(S->v + 8 * k, a[k]);
  for (int c = 0; c < 5; c++) {
    __m256 p = _mm256_setzero_ps(), r = p;
    for (int i = 0; i < HIDDEN; i += 8) {
      p = _mm256_fmadd_ps(_mm256_load_ps(S->v + i), _mm256_loadu_ps(N->guess[c] + i), p);
      r = _mm256_fmadd_ps(_mm256_load_ps(S->v + i), _mm256_loadu_ps(N->fix[c] + i), r);
    }
    S->pixel_guess[c] = sum8(p) + N->guess_offset[c] + S->guess[x][c];
    S->pixel_fix[c] = sum8(r) + N->fix_offset[c];
  }
  load(g, N->gate_offset, GATE);
  add_product(g, S->v, N->gate[0], HIDDEN, GATE);
  for (int k = 0; k < GATE / 8; k++) _mm256_store_ps(S->gate + 8 * k, g[k]);
}
static void ask_networks(int y, int x, const uint8_t *row) {   /* before the first question about a pixel. row: the classes to the left */
  asked_y = y >= TOP_ROW && y < TOP_ROW + ROWS ? y - TOP_ROW : -1;
  memset(mean_guess, 0, sizeof mean_guess);
  memset(mean_fix, 0, sizeof mean_fix);
  if (asked_y < 0) { memset(mean_hidden, 0, sizeof mean_hidden); return; }
  for (int u = x < LOOK ? 0 : x - LOOK; u <= x + LOOK && u < W; u++) guess_from_rows(asked_y, u);
  for (int i = 0; i < NETWORKS; i++) {
    AtWork *S = &at_work[i];
    enum { SHARE = HIDDEN / NETWORKS };
    pixel_part(&shared->net[i], S, asked_y, x, row);
    for (int c = 0; c < 5; c++) {
      mean_guess[c] += S->pixel_guess[c];
      mean_fix[c] += S->pixel_fix[c];
    }
    memcpy(mean_hidden + i * SHARE, S->v, sizeof(float) * SHARE);
  }
  for (int c = 0; c < 5; c++) {
    mean_guess[c] *= 1.f / NETWORKS;
    mean_fix[c] *= 1.f / NETWORKS;
  }
}

/* ---- one question: is it order[node]? The classes before it in the order are out already */

static int round_2047(double v) {
  v = v < -2047 ? -2047 : v > 2047 ? 2047 : v;
  return (int)(v + 2048.5) - 2048;
}
static int stretched_odds(const float *z, const int *order, int node) {   /* ln chances of the classes -> the coder's stretched scale */
  double others = 0;
  for (int i = node + 1; i < 5; i++) others += own_exp((double)z[order[i]] - z[order[node]]);
  return round_2047(-own_ln(others < 1e-300 ? 1e-300 : others) * 369.3299304675746);
}
static int networks_guess(const int *order, int node) { return asked_y < 0 ? 0 : stretched_odds(mean_guess, order, node); }
static int networks_rows_guess(int x, const int *order, int node) {   /* at any pixel of this row */
  if (asked_y < 0 || x < 0 || x >= W) return 0;
  guess_from_rows(asked_y, x);
  return stretched_odds(mean_rows_guess[x], order, node);
}
static int networks_fix(const int *order, int node) {
  if (asked_y < 0) return 0;
  const int a = order[node], b = order[node + 1];
  for (int i = 0; i < NETWORKS; i++) at_work[i].lead = at_work[i].pixel_guess[a] - at_work[i].pixel_guess[b];
  return round_2047((double)(mean_fix[a] - mean_fix[b]) * 256);
}
/* one more correction, made with the coder's own answer z, in ln odds. After networks_fix */
static double networks_last_fix(double z, const int *order, int node) {
  if (asked_y < 0) return 0;
  const float a = (float)z;
  double sum = 0;
  for (int i = 0; i < NETWORKS; i++) {
    const Network *N = &shared->net[i];
    const AtWork *S = &at_work[i];
    const float p = S->lead;
    const float in[6] = {a * .25f, (a < 0 ? -a : a) * .25f, (float)(1 - 2 * logistic(-2 * (double)a)), p * .25f, (p < 0 ? -p : p) * .25f,
        (float)(1 - 2 * logistic(-2 * (double)p))};
    __m256 h[GATE / 8], o = _mm256_setzero_ps();
    for (int k = 0; k < GATE / 8; k++) {
      const __m256 question = _mm256_add_ps(_mm256_load_ps(S->gate + 8 * k), _mm256_loadu_ps(N->gate_question[6 + node] + 8 * k));
      const __m256 classes = _mm256_add_ps(_mm256_loadu_ps(N->gate_question[10 + order[0]] + 8 * k),
          _mm256_loadu_ps(N->gate_question[15 + order[1]] + 8 * k));
      h[k] = _mm256_add_ps(question, classes);
    }
    add_product(h, in, N->gate_question[0], 6, GATE);
    for (int k = 0; k < GATE / 8; k++) o = _mm256_fmadd_ps(silu(h[k]), _mm256_loadu_ps(N->gate_out + 8 * k), o);
    const double s = sum8(o) + N->gate_out_offset[0];
    sum += s < -8 ? -8 : s > 8 ? 8 : s;
  }
  return sum / NETWORKS;
}
static void tell_networks(int y, int x, const int *order, int node, int bit, double z) {   /* they learn from it after the map */
  if (y < TOP_ROW || y >= TOP_ROW + ROWS || shared->questions >= MOST_QUESTIONS) return;
  shared->question[shared->questions++] = (Asked){(uint16_t)(y - TOP_ROW), (uint16_t)x, (uint8_t)node, (uint8_t)order[0],
      (uint8_t)order[1], (uint8_t)bit, (float)z};
}
#endif

/* How the picture moves from map to map. Every map comes with five numbers (from the archive) that say how the road's plane moved
   under the camera; with them, a pixel's place in the map before can be worked out. */
#ifndef MOTION_H
#define MOTION_H
#include "threads.h"

enum { KEPT = 56 };   /* maps kept: the small networks learn from the last 48, and are up to 2 steps behind */
static uint8_t *maps[KEPT];                         /* as decoded, bordered; map k is in maps[k % KEPT] */
static inline uint8_t *map_of(int k) { return maps[(k + KEPT) % KEPT]; }   /* k >= -2: before map 0, all is OUTSIDE */

static int32_t motion_numbers[MAPS][5];             /* as stored */
typedef struct { float growth, horizon, horizon_before, middle, sideways, roll; } Motion;
static Motion motion[MAPS];
enum { MIDDLE = 262 };                              /* column the camera points to */

static void set_motion(int k) {
  static const double unit[5] = {4e-5, 0.7, 0.16, 0.16, 1e-3};
  const int32_t *q = motion_numbers[k];
  const double growth = q[0] * unit[0], horizon = q[1] * unit[1], down = q[2] * unit[2];
  motion[k] = (Motion){(float)(growth > 0 ? growth : 0), (float)horizon, (float)(horizon - down), MIDDLE, (float)(q[3] * unit[3]),
      (float)(q[4] * unit[4])};
}

/* Where four pixels (row v, columns u; pixel centres at .5) were one map before: things below the horizon come closer, so they
   were smaller and nearer to it */
static inline void one_map_back(__m256d *v, __m256d *u, const Motion *m) {
#define ALL(x) _mm256_set1_pd((double)(x))
  const __m256d b = _mm256_sub_pd(*v, ALL(m->horizon)), a = _mm256_sub_pd(*u, ALL(m->middle));
  const __m256d below = _mm256_max_pd(b, _mm256_setzero_pd());
  const __m256d d = _mm256_max_pd(_mm256_add_pd(ALL(1), _mm256_mul_pd(ALL(m->growth), below)), ALL(0.05));
  *v = _mm256_sub_pd(_mm256_add_pd(ALL(m->horizon_before), _mm256_div_pd(b, d)), _mm256_mul_pd(ALL(m->roll), a));
  *u = _mm256_add_pd(_mm256_sub_pd(_mm256_add_pd(ALL(m->middle), _mm256_div_pd(a, d)), ALL(m->sideways)), _mm256_mul_pd(ALL(m->roll), b));
#undef ALL
}
static inline __m256d four_columns(int x) { return _mm256_add_pd(_mm256_set_pd(x + 3, x + 2, x + 1, x), _mm256_set1_pd(0.5)); }

/* The four pixels round each of four places, which are held within 0..last_v and 0..last_u. corner: where the upper left one is in a
   bordered map; part: how much of the place lies in it, in the one to its right, and in the two below */
static inline void split_place(__m256d v, __m256d u, double last_v, double last_u, int *corner, float (*part)[4]) {
  const __m256d zero = _mm256_setzero_pd(), half = _mm256_set1_pd(0.5);
  const __m256d pv = _mm256_min_pd(_mm256_max_pd(_mm256_sub_pd(v, half), zero), _mm256_set1_pd(last_v));
  const __m256d pu = _mm256_min_pd(_mm256_max_pd(_mm256_sub_pd(u, half), zero), _mm256_set1_pd(last_u));
  const __m128i y = _mm256_cvttpd_epi32(pv), x = _mm256_cvttpd_epi32(pu);
  _mm_storeu_si128((__m128i *)corner, _mm_add_epi32(_mm_mullo_epi32(y, _mm_set1_epi32(PW)), x));
  const __m128 fy = _mm256_cvtpd_ps(_mm256_sub_pd(pv, _mm256_cvtepi32_pd(y))), fx = _mm256_cvtpd_ps(_mm256_sub_pd(pu, _mm256_cvtepi32_pd(x)));
  const __m128 one = _mm_set1_ps(1), gy = _mm_sub_ps(one, fy), gx = _mm_sub_ps(one, fx);
  __m128 a = _mm_mul_ps(gx, gy), b = _mm_mul_ps(fx, gy), c = _mm_mul_ps(gx, fy), d = _mm_mul_ps(fx, fy);
  _MM_TRANSPOSE4_PS(a, b, c, d);
  _mm_storeu_ps(part[0], a);
  _mm_storeu_ps(part[1], b);
  _mm_storeu_ps(part[2], c);
  _mm_storeu_ps(part[3], d);
}
static inline void add_place(float *sum, const uint8_t *corner, const float *part, float weight) {   /* sum: one number a class */
  sum[corner[0]] += weight * part[0];
  sum[corner[1]] += weight * part[1];
  sum[corner[PW]] += weight * part[2];
  sum[corner[PW + 1]] += weight * part[3];
}

/* ---- the last map moved to where it should be now, and variants with the motion slightly changed */

enum { ALTERED = 12 };
static uint8_t *moved[KEPT];          /* only the flat road moves (classes 0 and 1); vehicles and the rest stay */
static uint8_t *moved_all[KEPT];      /* everything moves */
static uint8_t *moved_twice[KEPT];    /* the map before the last, moved by two steps */
static uint8_t *moved_less, *moved_more;     /* like moved_all, with less and more growth */
static uint8_t *altered[ALTERED];     /* like moved, each with one number changed: see move_maps */

typedef struct {
  uint8_t *to;
  int all, twice;
  double growth, horizon, middle, sideways, down;   /* added to the motion */
  const uint8_t *from;
  int k;
} Move;

static void move_map(void *moves, int i) {
  const Move *o = (const Move *)moves + i;
  Motion m = motion[o->k];
  m.growth = (float)(m.growth + o->growth > 0 ? m.growth + o->growth : 0);
  m.horizon += (float)o->horizon;
  m.horizon_before += (float)(o->horizon - o->down);
  m.middle += (float)o->middle;
  m.sideways += (float)o->sideways;
  for (int y = 0; y < H; y++) for (int x4 = 0; x4 < W; x4 += 4) {
    const int below = y + 0.5 > m.horizon;
    int any = 0, vp[4], up[4];
    if (below) for (int e = 0; e < 4; e++) any |= o->all || at(o->from, y, x4 + e) <= LANE;
    if (any) {
      __m256d v = _mm256_set1_pd(y + 0.5), u = four_columns(x4);
      const __m256d zero = _mm256_setzero_pd();
      one_map_back(&v, &u, &m);
      if (o->twice) one_map_back(&v, &u, &motion[o->k - 1]);
      _mm_storeu_si128((__m128i *)vp, _mm_min_epi32(_mm256_cvttpd_epi32(_mm256_max_pd(v, zero)), _mm_set1_epi32(H - 1)));
      _mm_storeu_si128((__m128i *)up, _mm_min_epi32(_mm256_cvttpd_epi32(_mm256_max_pd(u, zero)), _mm_set1_epi32(W - 1)));
    }
    for (int e = 0; e < 4; e++) {
      const int here = at(o->from, y, x4 + e);
      int c = here;
      if (o->all) {
        if (below) c = at(o->from, vp[e], up[e]);
      } else if (here <= LANE) {   /* lane markings move over the road */
        c = below && at(o->from, vp[e], up[e]) == LANE ? LANE : ROAD;
      }
      o->to[y * PW + x4 + e] = (uint8_t)c;
    }
  }
}

/* the motion once more in whole numbers: growth * 8000, twice the horizon's row, the middle column (these values until map 2) */
static int growth_steps, horizon2 = 348, middle_now = 261;
static double less_growth(int steps) { return (growth_steps > steps ? -steps : -growth_steps) / 8000.0; }

static void move_maps(int k) {
  if (k >= 2) {
    growth_steps = (int)(8000.0 * motion[k].growth + 0.5);
    horizon2 = (int)(2.0 * motion[k].horizon + 0.5);
    middle_now = MIDDLE;
  }
  const double less = less_growth(8), more = 8 / 8000.0;
  Move moves[] = {
      {.to = moved[k % KEPT]}, {.to = moved_all[k % KEPT], .all = 1}, {.to = moved_twice[k % KEPT], .twice = 1},
      {.to = moved_less, .all = 1, .growth = less}, {.to = moved_more, .all = 1, .growth = more},
      {.to = altered[0], .growth = less}, {.to = altered[1], .growth = more}, {.to = altered[2], .sideways = -1},
      {.to = altered[3], .sideways = 1}, {.to = altered[4], .horizon = -2}, {.to = altered[5], .horizon = 2}, {.to = altered[6], .middle = -4},
      {.to = altered[7], .middle = 4}, {.to = altered[8], .down = -1}, {.to = altered[9], .down = 1},
      {.to = altered[10], .growth = less_growth(16)}, {.to = altered[11], .growth = 2 * more}};
  const int n = sizeof moves / sizeof *moves;
  for (int i = 0; i < n; i++) {
    moves[i].from = map_of(k - 1 - moves[i].twice);
    moves[i].k = k;
    if (k < 2) copy_map(moves[i].to, map_of(k - 1));   /* no motion is known yet */
  }
  if (k >= 2) run_on_threads(move_map, moves, n);
}

/* ---- small shifts, found from the rows already decoded */

static int8_t shift_x[W], shift_y[W];   /* for each column: how the row above is shifted against the last map, from the columns nearby */

static void find_shifts(const uint8_t *now, const uint8_t *last, int y) {
  enum { MOST = 3, SHIFTS = 3 * (2 * MOST + 1), NEARBY = 6 };
  static int32_t wrong[SHIFTS][W + 1];   /* sums from the left */
  int n = 0, dxs[SHIFTS], dys[SHIFTS];
  for (int dy = -1; dy <= 1; dy++) for (int dx = -MOST; dx <= MOST; dx++, n++) {
    dxs[n] = dx;
    dys[n] = dy;
    wrong[n][0] = 0;
    for (int x = 0; x < W; x++) wrong[n][x + 1] = wrong[n][x] + (at(now, y - 1, x) != at(last, y - 1 + dy, x + dx));
  }
  for (int x = 0; x < W; x++) {
    const int a = x < NEARBY ? 0 : x - NEARBY, b = x + NEARBY + 1 > W ? W : x + NEARBY + 1;
    int best = 0, least = 1 << 30, shortest = 1 << 30;
    for (int s = 0; s < SHIFTS; s++) {
      const int c = wrong[s][b] - wrong[s][a], length = abs(dxs[s]) + abs(dys[s]);
      if (c < least || (c == least && length < shortest)) { least = c; shortest = length; best = s; }
    }
    shift_x[x] = (int8_t)dxs[best];
    shift_y[x] = (int8_t)dys[best];
  }
}

enum { MOST_WHOLE = 3 };
static int whole_x, whole_y;   /* the one shift that fits all rows so far best */
static int64_t whole_wrong[2 * MOST_WHOLE + 1][2 * MOST_WHOLE + 1];
static int whole_x_before, whole_y_before;   /* the last map's: wins a tie */

static void whole_shift_begin(void) {
  whole_x_before = whole_x;
  whole_y_before = whole_y;
  memset(whole_wrong, 0, sizeof whole_wrong);
}
static void find_whole_shift(const uint8_t *now, const uint8_t *last, int y) {
  int64_t least = INT64_MAX;
  int shortest = 1 << 30;
  for (int dy = -MOST_WHOLE; dy <= MOST_WHOLE; dy++) for (int dx = -MOST_WHOLE; dx <= MOST_WHOLE; dx++) {
    const uint8_t *a = now + (y - 1) * PW, *b = last + (y - 1 + dy) * PW + dx;
    int c = 0;
    for (int x = 0; x < W; x++) c += a[x] != b[x];
    const int64_t sum = whole_wrong[dy + MOST_WHOLE][dx + MOST_WHOLE] += c;
    const int length = dx == whole_x_before && dy == whole_y_before ? 0 : 1 + abs(dx) + abs(dy);
    if (sum < least || (sum == least && length < shortest)) { least = sum; shortest = length; whole_x = dx; whole_y = dy; }
  }
}

static void open_motion(void) {
  for (int i = 0; i < KEPT; i++) {
    maps[i] = new_map(OUTSIDE);
    moved[i] = new_map(OUTSIDE);
    moved_all[i] = new_map(OUTSIDE);
    moved_twice[i] = new_map(OUTSIDE);
  }
  moved_less = new_map(OUTSIDE);
  moved_more = new_map(OUTSIDE);
  for (int i = 0; i < ALTERED; i++) altered[i] = new_map(OUTSIDE);
}
#endif

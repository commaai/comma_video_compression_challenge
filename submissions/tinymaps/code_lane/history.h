/* What the last maps say about a pixel, beyond the last one alone: fading averages, single objects that moved, and pixels that are nearly certain. */
#ifndef HISTORY_H
#define HISTORY_H
#include "coder.h"
#include "motion.h"

/* ---- two fading averages of the classes: 0 over the last 8 maps, each moved to now; 1 over all maps, unmoved */

static float average[2][H * W][6];                                  /* the sixth is for what lies outside */
static uint8_t *likeliest[2];                                       /* bordered: the class with most weight */
static uint8_t first_class[2][H * W], second_class[2][H * W];       /* the two with most weight (second 5: there is none) */
static uint8_t lead[2][H * W];                                      /* the first one's lead over the second, 0..15 */

static void average_moved(int k, int y0, int y1) {
  const uint8_t *last = map_of(k - 1);
  const int back = k < 8 ? k : 8;
  for (int y = y0; y < y1; y++) for (int x4 = 0; x4 < W; x4 += 4) {
    float (*sum)[6] = &average[0][y * W + x4];
    int moves[4], any = 0;
    double weight = 1;
    __m256d v = _mm256_set1_pd(y + 0.5), u = four_columns(x4);
    for (int e = 0; e < 4; e++) any |= moves[e] = at(last, y, x4 + e) <= BEYOND;   /* vehicles and our hood don't move with the road */
    for (int j = 1; j <= back; j++, weight *= 0.5) {
      const uint8_t *m = map_of(k - j);
      const float w = (float)weight;
      int corner[4];
      float part[4][4];
      if (any) {
        one_map_back(&v, &u, &motion[k - j + 1]);
        split_place(v, u, H - 1, W - 1, corner, part);
      }
      for (int e = 0; e < 4; e++) {
        if (moves[e]) add_place(sum[e], m + corner[e], part[e], w);
        else sum[e][at(m, y, x4 + e)] += w;
      }
    }
    for (int e = 0; e < 4; e++) if (moves[e]) {
      sum[e][HOOD] = 0;
      sum[e][at(last, y, x4 + e)] += 1e-3f;
    }
  }
}
enum { ROWS_A_PIECE = 16 };
static void average_rows(void *map, int piece) {
  const int k = *(const int *)map, y0 = piece * ROWS_A_PIECE, y1 = y0 + ROWS_A_PIECE;
  const uint8_t *last = map_of(k - 1);
  average_moved(k, y0, y1);
  for (int y = y0; y < y1; y++) for (int x = 0; x < W; x++) {
    float *s = average[1][y * W + x];
    for (int c = 0; c < 5; c++) s[c] *= (float)0.85;
    s[at(last, y, x)] += 1;
  }
  for (int g = 0; g < 2; g++) for (int y = y0; y < y1; y++) for (int x = 0; x < W; x++) {
    const int i = y * W + x;
    const float *s = average[g][i];
    int a = 0, b = -1;
    for (int c = 1; c < 5; c++) if (s[c] > s[a]) a = c;
    for (int c = 0; c < 5; c++) if (c != a && (b < 0 || s[c] > s[b])) b = c;
    const float r = (s[a] - s[b]) / (s[a] + s[b] + 1e-9f);
    const int l = (int)(r * 16.0f);
    first_class[g][i] = (uint8_t)a;
    second_class[g][i] = (uint8_t)(s[b] > 0 ? b : 5);
    lead[g][i] = (uint8_t)(l > 15 ? 15 : l < 0 ? 0 : l);
    likeliest[g][y * PW + x] = (uint8_t)a;
  }
}
static void average_begin(int k) {
  if (k == 0) return;
  memset(average[0], 0, sizeof average[0]);
  run_on_threads(average_rows, &k, H / ROWS_A_PIECE);
}

/* ---- vehicles moved on by themselves: each connected piece of the last map as far as it moved before */

enum { MOST_PIECES = 4096 };
typedef struct {
  int n;
  int64_t sum_x, sum_y;
  int beside[6];   /* how many neighbours of each class: what is behind it */
} Piece;
static uint8_t *objects_moved;   /* bordered: `moved` with these vehicles in their new places */

static int find_pieces(const uint8_t *m, int32_t *number, Piece *pieces) {   /* number: the piece of each pixel, or -1 */
  static int32_t stack[H * W];
  static const int dy[4] = {-1, 1, 0, 0}, dx[4] = {0, 0, -1, 1};
  int n = 0;
  for (int i = 0; i < H * W; i++) number[i] = -1;
  for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
    if (at(m, y, x) != VEHICLE || number[y * W + x] >= 0 || n >= MOST_PIECES) continue;
    Piece *p = &pieces[n];
    int top = 0;
    memset(p, 0, sizeof *p);
    stack[top++] = y * W + x;
    number[y * W + x] = n;
    while (top) {
      const int i = stack[--top], yy = i / W, xx = i % W;
      p->n++;
      p->sum_x += xx;
      p->sum_y += yy;
      for (int d = 0; d < 4; d++) {
        const int ny = yy + dy[d], nx = xx + dx[d], j = ny * W + nx;
        if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
        const int c = at(m, ny, nx);
        if (c != VEHICLE) p->beside[c]++;
        else if (number[j] < 0) { number[j] = n; stack[top++] = j; }
      }
    }
    n++;
  }
  return n;
}
static int within16(int64_t d) { return d < -16 ? -16 : d > 16 ? 16 : (int)d; }

static void move_objects(const uint8_t *last, const uint8_t *before, const uint8_t *base) {
  static int32_t number[H * W], number_before[H * W];
  static Piece now[MOST_PIECES], old[MOST_PIECES];
  static int dxs[MOST_PIECES], dys[MOST_PIECES], behind[MOST_PIECES];
  const int n = find_pieces(last, number, now), n_old = find_pieces(before, number_before, old);
  copy_map(objects_moved, base);
  for (int a = 0; a < n; a++) {
    const Piece *p = &now[a], *found = NULL;
    dxs[a] = dys[a] = behind[a] = 0;
    if (p->n < 8) continue;
    /* the same piece one map earlier: about as large, and nearest */
    int64_t least = 24 * 24 + 1;
    for (int b = 0; b < n_old; b++) {
      const Piece *o = &old[b];
      if (o->n * 2 < p->n || o->n > p->n * 2) continue;
      const int64_t both = (int64_t)p->n * o->n, dx = floor_div(p->sum_x * o->n - o->sum_x * p->n, both),
          dy = floor_div(p->sum_y * o->n - o->sum_y * p->n, both);
      if (dx * dx + dy * dy < least) { least = dx * dx + dy * dy; found = o; }
    }
    if (!found) continue;
    const int64_t both = (int64_t)p->n * found->n;
    dxs[a] = within16(floor_div(2 * (p->sum_x * found->n - found->sum_x * p->n) + both, 2 * both));
    dys[a] = within16(floor_div(2 * (p->sum_y * found->n - found->sum_y * p->n) + both, 2 * both));
    for (int c = 1; c < 6; c++) if (p->beside[c] > p->beside[behind[a]]) behind[a] = c;
  }
  for (int i = 0; i < H * W; i++) {   /* first what was behind them, then they */
    const int a = number[i];
    if (a >= 0 && (dxs[a] || dys[a])) objects_moved[bordered(i)] = (uint8_t)behind[a];
  }
  for (int i = 0; i < H * W; i++) {
    const int a = number[i];
    if (a < 0 || (!dxs[a] && !dys[a])) continue;
    const int y = i / W + dys[a], x = i % W + dxs[a];
    if (y >= 0 && y < H && x >= 0 && x < W) objects_moved[y * PW + x] = VEHICLE;
  }
}

/* ---- pixels that are nearly certain: every view of the past has one class all round them, and so have the rows above. One
   question each, with a chance counted by place: no network, no mixing. Most pixels are of this kind, and they cost next to
   nothing */

static uint8_t sure_class[H][W];     /* 255: not sure */
static uint8_t sure_margin[H][W];    /* 0..2: how far round it that holds */
static uint8_t sure_above[W];        /* the class of the three rows above, 8 pixels to either side; 255: they differ */
static int run_class, run_length;    /* the pixels to the left */

/* lowers least and raises most to the classes within r pixels. The border counts for least only */
static void widen_range(const uint8_t *m, int r, uint8_t *least, uint8_t *most) {
  static uint8_t low[PH][PW], high[PH][PW];
  for (int y = 0; y < H + 2 * r; y++) {
    const uint8_t *s = m + (y - r) * PW - BORDER;
    uint8_t *a = low[y], *b = high[y];
    memcpy(a, s, PW);
    memset(b, 0, PW);
    for (int d = -r; d <= r; d++) for (int x = BORDER; x < BORDER + W; x++) {
      const uint8_t c = s[x + d], inside = c > HOOD ? 0 : c;
      a[x] = a[x] < c ? a[x] : c;
      b[x] = b[x] > inside ? b[x] : inside;
    }
  }
  for (int y = 0; y < H; y++) for (int d = 0; d <= 2 * r; d++) {
    const uint8_t *a = low[y + d] + BORDER, *b = high[y + d] + BORDER;
    uint8_t *l = least + y * W, *h = most + y * W;
    for (int x = 0; x < W; x++) {
      l[x] = l[x] < a[x] ? l[x] : a[x];
      h[x] = h[x] > b[x] ? h[x] : b[x];
    }
  }
}
static void find_sure(int k) {
  static uint8_t least[H * W], most[H * W];
  const uint8_t *last = map_of(k - 1), *now = moved[k % KEPT];
  uint8_t *class = &sure_class[0][0], *margin = &sure_margin[0][0];
  memset(least, 255, sizeof least);
  memset(most, 0, sizeof most);
  widen_range(last, 2, least, most);
  widen_range(now, 2, least, most);
  widen_range(moved_twice[k % KEPT], 1, least, most);
  widen_range(likeliest[0], 2, least, most);
  widen_range(map_of(k - 2), 1, least, most);
  for (int i = 0; i < H * W; i++) {
    class[i] = least[i] == most[i] && least[i] < OUTSIDE ? least[i] : 255;
    margin[i] = 0;
  }
  for (int r = 3; r <= 7; r += 4) {
    widen_range(now, r, least, most);
    widen_range(last, r, least, most);
    for (int i = 0; i < H * W; i++) margin[i] += least[i] == most[i];
  }
}
static void sure_row(const uint8_t *now, int y) {
  static int run[3][W];   /* length of the run of one class that ends at a pixel */
  const uint8_t *r[3];
  memset(sure_above, 255, sizeof sure_above);
  run_length = 0;
  run_class = 9;
  if (y < 3) return;
  for (int j = 0; j < 3; j++) {
    r[j] = now + (y - 1 - j) * PW;
    run[j][0] = 1;
    for (int x = 1; x < W; x++) run[j][x] = r[j][x] == r[j][x - 1] ? run[j][x - 1] + 1 : 1;
  }
  for (int x = 0; x < W; x++) {
    const int end = x + 8 < W ? x + 8 : W - 1, n = end - (x > 8 ? x - 8 : 0);
    const uint8_t c = r[0][x];
    if (run[0][end] > n && run[1][end] > n && run[2][end] > n && r[1][x] == c && r[2][x] == c) sure_above[x] = c;
  }
}
static inline int is_sure(const uint8_t *row, int y, int x) {   /* to be asked once for every pixel, left to right */
  const int c = sure_class[y][x];
  if (x) {
    if (row[x - 1] == run_class) run_length++;
    else { run_class = row[x - 1]; run_length = 1; }
  }
  return c < OUTSIDE && sure_margin[y][x] && c == sure_above[x] && (!x || (run_class == c && (run_length >= 8 || run_length >= x)));
}
static int read_sure(Stream *s, int y, int x) {
  static uint32_t by_64[5][4][6][2], by_8[5][4][48][2], by_cell[5][4][48][8][2];   /* pixels, surprises; by class, margin, rows and columns */
  static uint32_t others[5][5];
  const int c = sure_class[y][x], margin = sure_margin[y][x];
  uint32_t *a = by_64[c][margin][y >> 6], *b = by_8[c][margin][y >> 3], *d = by_cell[c][margin][y >> 3][x >> 6];
  /* pixels a surprise: each finer count starts from the coarser one */
  const double z0 = (a[0] + 64.0) / (a[1] + 0.5), z1 = (b[0] + z0) / (b[1] + 1.0), z2 = (d[0] + z1) / (d[1] + 1.0);
  uint64_t surprise = (uint64_t)(4294967296.0 / z2);
  if (surprise < 64) surprise = 64;
  if (surprise > 1u << 31) surprise = 1u << 31;
  a[0]++;
  b[0]++;
  d[0]++;
  if (read_bit(s, (uint32_t)(0x100000000ull - surprise))) return c;
  a[1]++;
  b[1]++;
  d[1]++;
  for (int i = 0, left = 4; i < 5; i++) if (i != c) {   /* which other class? */
    if (--left == 0) return i;
    uint32_t sum = 0;
    for (int j = i; j < 5; j++) if (j != c) sum += others[c][j] + 1;
    if (read_bit(s, (uint32_t)(((uint64_t)(others[c][i] + 1) << 32) / (sum + 1)))) { others[c][i]++; return i; }
  }
  return HOOD;
}

static void open_history(void) {
  likeliest[0] = new_map(OUTSIDE);
  likeliest[1] = new_map(OUTSIDE);
  objects_moved = new_map(OUTSIDE);
}
#endif

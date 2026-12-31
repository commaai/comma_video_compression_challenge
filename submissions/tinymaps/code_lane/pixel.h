/* One pixel's class, by up to four yes-or-no questions: is it like the pixel to the left? If not, like the nearest other class around? And so on.
   For each question 81 counters say what followed the same surroundings so far: classes nearby, the last maps moved to now, where
   edges should be, the road drawn by road.h, vehicles expected. Mixers weigh them, APMs straighten the result, and
   if that isn't sure, the small networks (small.h) have the last word. */
#ifndef PIXEL_H
#define PIXEL_H
#include "small.h"

/* ---- the surroundings: name, a number that keeps equal values of different ones apart (the encoder's), size of the table (2^n cells) */

#define CONTEXTS(C) \
  /* S: classes nearby in this map */ \
  C(S0, 0, 12) C(S1, 1, 13) C(S2, 2, 15) C(S3, 3, 17) C(S4, 4, 17) C(S5, 5, 18) C(S6, 6, 16) \
  /* P, U: the same place in the last map, and in the one before */ \
  C(P3, 9, 17) C(PROW, 13, 18) C(PCOL, 14, 17) C(U1, 17, 18) \
  /* G, L: the last map shifted as a whole, and as the row above says */ \
  C(G0, 18, 18) C(L0, 20, 18) C(LE, 22, 21) \
  /* X, R: where an edge should be; the next edge in the row. Some with the place in the picture */ \
  C(X2, 27, 17) C(X3, 28, 20) C(X4, 29, 18) C(X5, 32, 21) C(X7, 34, 19) C(X8, 35, 21) C(X9, 36, 21) C(X10, 37, 21) C(X11, 38, 21) \
  C(X12, 39, 21) C(X13, 40, 21) C(X14, 41, 21) C(X15, 42, 21) C(X16, 43, 19) C(R1, 44, 18) \
  /* M: the last maps moved to now, in many ways */ \
  C(M1, 46, 18) C(M2, 47, 19) C(M3, 48, 15) C(M4, 49, 21) C(M5, 50, 21) C(M6, 51, 18) C(M7, 52, 19) C(M8, 53, 19) C(M9, 54, 18) \
  C(M10, 55, 20) C(M11, 56, 17) C(M12, 57, 17) C(M13, 58, 15) C(M14, 59, 17) C(M15, 60, 20) C(M16, 61, 19) \
  /* D: lane markings along a line to the vanishing point */ \
  C(D1, 62, 20) C(D2, 63, 20) C(D3, 64, 20) \
  /* O: vehicles moved on by themselves; B: nearness to a border */ \
  C(O1, 66, 20) C(O2, 67, 20) C(B1, 68, 20) C(B2, 69, 20) \
  C(M17, 70, 20) C(XM1, 71, 20) C(XM2, 72, 20) C(D4, 73, 20) \
  /* H: averages of the last maps */ \
  C(H1, 77, 20) C(H2, 78, 20) C(H3, 79, 20) C(H4, 80, 20) C(H5, 81, 20) C(H6, 82, 20) \
  /* Z: the lines (1..5) and the side of the road (10..13) as drawn by road.h */ \
  C(Z1, 83, 18) C(Z2, 84, 18) C(Z3, 85, 18) C(Z4, 86, 18) C(Z5, 87, 18) C(Z10, 92, 18) C(Z11, 93, 18) C(Z12, 94, 18) C(Z13, 95, 18) \
  /* T: the last map moved over the road in three dimensions */ \
  C(T1, 96, 18) C(T2, 97, 18) C(T3, 98, 18) C(T4, 99, 18) \
  /* V: vehicles expected */ \
  C(V1, 100, 18) C(V2, 101, 18) C(V3, 102, 18) C(V4, 103, 18) C(V5, 104, 18) C(V6, 105, 18)

enum {
#define C(name, number, bits) name,
    CONTEXTS(C)
#undef C
    CONTEXT_COUNT
};
static const struct { uint8_t number, bits; } context_layout[CONTEXT_COUNT] = {
#define C(name, number, bits) {number, bits},
    CONTEXTS(C)
#undef C
};
static Cell *table[CONTEXT_COUNT];

/* ---- the mixers. Each picks its weights by another view of the situation; a second layer mixes their results */

enum { INPUTS = CONTEXT_COUNT + 2 };              /* and a constant, and the GPU networks' guess */
enum { FIRST = 18, SECOND = 7, MIDDLE_INPUTS = 31 };
static const struct { int to, sets; } first_layout[FIRST] = {   /* its place among the second layer's inputs, and how many sets of weights */
    {0, 30}, {1, 20}, {2, 30}, {3, 80}, {5, 320}, {6, 192}, {8, 1280}, {10, 1024}, {11, 1296}, {14, 16384},
    {15, 4096}, {16, 4096}, {18, 4096}, {20, 4096}, {22, 4096}, {23, 4096}, {25, 80}, {29, 480}};
/* place 4 is always 256; the others not named are always 0: they belonged to mixers that are gone, but the small networks know
   the inputs by their places */
enum { CONSTANT = 4 };
static const int second_sets[SECOND] = {420, 1024, 4096, 4096, 4096, 4096, 4096};
static Mixer first_mixer[FIRST], second_mixer[SECOND];

enum { SITUATED = 4, FINAL = 3 };
static const int situated_sets[SITUATED] = {65536, 8000, 8000, 8000}, final_sets[FINAL] = {8192, POINTS * POINTS, POINTS * POINTS};
static APM situated[SITUATED], final[FINAL];   /* four side by side, then three one after the other */

static void open_pixels(void) {
  make_inverses();
  for (int i = 0; i < CONTEXT_COUNT; i++) {
    table[i] = calloc((size_t)1 << context_layout[i].bits, sizeof(Cell));
    if (!table[i]) die("out of memory");
  }
  for (int i = 0; i < FIRST; i++) open_mixer(&first_mixer[i], INPUTS, 4 * first_layout[i].sets, 20, 65536 * 40 / 100 / CONTEXT_COUNT * 4);
  for (int i = 0; i < SECOND; i++) open_mixer(&second_mixer[i], MIDDLE_INPUTS, 4 * second_sets[i], 24, 65536 / FIRST);
  for (int i = 0; i < SITUATED; i++) open_apm(&situated[i], 4 * situated_sets[i]);
  for (int i = 0; i < FINAL; i++) open_apm(&final[i], 4 * final_sets[i]);
}

/* ---- what is worked out once a map and once a row */

static struct {   /* the maps of this moment, all bordered */
  int k;
  uint8_t *now;   /* the one being decoded */
  const uint8_t *last, *before, *moved, *moved_all, *moved_twice, *hills, *vehicles;
} map;
static uint8_t last_distance[H * W], moved_distance[H * W];   /* to a border in the last map, and in the moved one */

static struct {   /* the nearest edge to be expected, going by... */
  /* the last map; the rows above going straight on; the last map a row further up or down; ... */
  Edges last, straight, last_up, last_down, before, moved, moved_all, objects, vehicles, average;
} edges;

static void pixels_map(int k) {   /* before map k, when all other maps are there */
  const int slot = k % KEPT;
  map.k = k;
  map.now = map_of(k);
  map.last = map_of(k - 1);
  map.before = map_of(k - 2);
  map.moved = moved[slot];
  map.moved_all = moved_all[slot];
  map.moved_twice = moved_twice[slot];
  map.hills = over_hills[slot];
  map.vehicles = expected_map[slot];
  border_distance(map.last, last_distance);
  border_distance(map.moved, moved_distance);
}
static void pixels_row(int y) {   /* before row y */
  next_edge_begin(map.last, y);
  find_shifts(map.now, map.last, y);
  if (y) find_whole_shift(map.now, map.last, y);
  expect_edges(map.now, map.last, y, 0, &edges.last, &edges.straight);
  edges_like(map.now, map.last, y, -1, &edges.last_up);
  edges_like(map.now, map.last, y, 1, &edges.last_down);
  edges_like(map.now, map.before, y, 0, &edges.before);
  edges_like(map.now, map.moved, y, 0, &edges.moved);
  edges_like(map.now, map.moved_all, y, 0, &edges.moved_all);
  edges_like(map.now, objects_moved, y, 0, &edges.objects);
  edges_like(map.now, map.vehicles, y, 0, &edges.vehicles);
  edges_like(map.now, likeliest[0], y, 0, &edges.average);
}

/* ---- lane markings along the line from the vanishing point through a pixel: in the world they repeat evenly. Depths are 2^20 /
   rows below the horizon; rows count in halves */

static inline int depth_step(int64_t d) {   /* a length in depth, in steps of half an octave */
  if (d <= 0) return 0;
  const int b = log2_65536((uint32_t)(d > 0xffffff ? 0xffffff : d)) >> 15;
  return b > 47 ? 47 : b;
}
static inline int column_on_line(int x, int64_t below, int64_t below_x) {   /* at another depth */
  return (int)(middle_now + floor_div((2 * x + 1 - 2 * middle_now) * below, 2 * below_x));
}

/* upwards from the pixel: is the first run a marking (2), or the second (+2); how many runs end in sight, their lengths; the
   first length against the third */
typedef struct { int start, runs, length[3], share; } Dashes;

static void look_up_line(const uint8_t *m, int y, int x, Dashes *d) {
  const int64_t below = 2 * y + 1 - horizon2;
  if (below < 8) return;
  int64_t from = ((int64_t)1 << 20) / below, length[3] = {0, 0, 0};
  int runs = 0, first = -1, second = -1, c = -1;
  for (int r = y - 1; r >= 0 && r >= y - 128; r--) {
    const int64_t b = 2 * r + 1 - horizon2;
    if (b < 4) break;
    const int u = column_on_line(x, b, below);
    if (u < 0 || u >= W) break;
    const int new = at(m, r, u);
    if (c < 0) { c = first = new; continue; }
    if (new == c) continue;
    const int64_t depth = ((int64_t)1 << 20) / b;
    length[runs] = depth - from;
    from = depth;
    c = new;
    if (runs == 0) second = c;
    if (++runs == 3) break;
  }
  if (first < 0) return;
  d->start = 1 + (first == LANE) + 2 * (second == LANE);
  d->runs = runs;
  for (int i = 0; i < 3; i++) d->length[i] = depth_step(length[i]);
  d->share = runs >= 3 && length[2] > 0 ? (int)(length[0] * 6 / length[2]) : 7;
  if (d->share > 7) d->share = 7;
}
/* How many rows it is to the next edge on this line: as in the moved map, corrected by how far the last edge above was off.
   0..18: -9..9; 20..22: nothing to go by */
static int next_edge_on_line(const uint8_t *m, const uint8_t *like, int y, int x) {
  const int64_t below = 2 * y + 1 - horizon2;
  if (below < 8) return 20;
  const int64_t here = ((int64_t)1 << 20) / below;
  int64_t edge = -1, like_edge[8];
  int n = 0, c = -1, l = -1;
  for (int r = y - 1; r >= 0 && r >= y - 96; r--) {
    const int64_t b = 2 * r + 1 - horizon2;
    if (b < 4) break;
    const int u = column_on_line(x, b, below);
    if (u < 0 || u >= W) break;
    const int new_c = at(m, r, u), new_l = at(like, r, u);
    const int64_t depth = ((int64_t)1 << 20) / b - here;
    if (c >= 0 && new_c != c && edge < 0) edge = depth;
    if (l >= 0 && new_l != l && n < 8) like_edge[n++] = depth;
    c = new_c;
    l = new_l;
    if (edge >= 0 && n >= 2) break;
  }
  if (edge < 0 || !n) return 21;
  int64_t nearest = like_edge[0], next = 1;
  for (int i = 1; i < n; i++) if (llabs(like_edge[i] - edge) < llabs(nearest - edge)) nearest = like_edge[i];
  l = at(like, y - 1, x);
  for (int r = y; r < H && r <= y + 32; r++) {
    const int64_t b = 2 * r + 1 - horizon2;
    const int u = column_on_line(x, b, below);
    if (u < 0 || u >= W) break;
    const int new_l = at(like, r, u);
    if (new_l != l) { next = ((int64_t)1 << 20) / b - here; break; }
  }
  if (next > 0) return 22;
  const int64_t rows = -(next + edge - nearest) * below * below / ((int64_t)1 << 21);
  return rows < -8 ? 0 : rows > 8 ? 18 : (int)rows + 9;
}

/* ---- the surroundings of one pixel */

/* classes side by side, 3 bits each */
#define K2(a, b) ((uint64_t)(a) << 3 | (uint64_t)(b))
#define K3(a, b, c) K2(K2(a, b), c)
#define K4(a, b, c, d) K2(K3(a, b, c), d)
#define K5(a, b, c, d, e) K2(K4(a, b, c, d), e)
#define K6(a, b, c, d, e, f) K2(K5(a, b, c, d, e), f)
#define K7(a, b, c, d, e, f, g) K2(K6(a, b, c, d, e, f), g)
#define K8(a, b, c, d, e, f, g, h) K2(K7(a, b, c, d, e, f, g), h)
#define AT_BIT(value, bit) ((uint64_t)(value) << (bit))

INLINE uint64_t square3(const uint8_t *m) { return K8(m[-PW - 1], m[-PW], m[-PW + 1], m[-1], m[0], m[1], m[PW - 1], m[PW]) << 3 | m[PW + 1]; }
INLINE uint64_t square5(const uint8_t *m) {   /* hashed */
  uint64_t h = 0;
  for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) h = (h ^ m[dy * PW + dx]) * 0x100000001b3ULL;
  return h & 0x3ffffffffffffffULL;
}
INLINE int hashed(uint64_t v, int bits) { return (int)(mix01(v) >> (64 - bits)); }

/* the road as drawn; 0 outside the picture */
INLINE int line_at(int y, int x) { return y < 0 || y >= H || x < 0 || x >= W ? 0 : lines[y * W + x]; }
INLINE int side_at(int y, int x) { return y < 0 || y >= H || x < 0 || x >= W ? 0 : side[y * W + x]; }

typedef struct {
  int y, x, i, o;                                      /* i: place in a map without border, o: with it */
  int w, n, nw, ne, ww, nn, nne, nee, nww, nnw;        /* classes nearby: w = left, n = above, ... */
  int edge1, edge2;                                    /* the nearest edge in the row above, and in the one above that */
  int run, run_up;                                     /* how long the left class goes on to the left, and the upper one upwards; at most 15 */
  int last, whole, local;                              /* class in the last map: here, shifted as a whole, shifted as the row above */
  int flat, shifted;                                   /* the last map has one class all round; which way the local shift goes */
  int moved;                                           /* class in the moved map */
  int e_last, e_straight, e_moved, e_moved_all;        /* where edges are expected */
  int last_starts, straight_starts;                    /* do they start with the left class? */
  int straight_more;
  uint64_t moved3, last3;                              /* 3 x 3 pixels */
  int line, side;                                      /* of the road as drawn */
  int average_set, dash_edge_set, agree_set;           /* sets for mixers and APMs */
  uint64_t context[CONTEXT_COUNT];
} Pixel;

INLINE void look_near(Pixel *p) {
  const uint8_t *c = map.now + p->o;
  uint64_t *cx = p->context;
  const int y = p->y, x = p->x;
  p->w = c[-1]; p->n = c[-PW]; p->nw = c[-PW - 1]; p->ne = c[-PW + 1];
  p->ww = c[-2]; p->nn = c[-2 * PW]; p->nne = c[-2 * PW + 1]; p->nee = c[-PW + 2]; p->nww = c[-PW - 2]; p->nnw = c[-2 * PW - 1];
  p->edge1 = edge_near(map.now, y - 1, x);
  p->edge2 = edge_near(map.now, y - 2, x);
  p->run = p->run_up = 0;
  while (p->run < 15 && x - 1 - p->run >= 0 && c[-1 - p->run] == p->w) p->run++;
  while (p->run_up < 15 && y - 1 - p->run_up >= 0 && c[-(1 + p->run_up) * PW] == p->n) p->run_up++;
  cx[S0] = K2(p->w, p->n);
  cx[S1] = K4(p->w, p->n, p->nw, p->ne);
  cx[S2] = K6(p->w, p->n, p->nw, p->ne, p->ww, p->nn);
  cx[S3] = K7(p->w, p->n, p->ne, p->nee, p->nne, p->nn, p->nww) << 4 | (uint64_t)p->nnw;
  cx[S4] = AT_BIT(p->edge1, 20) | AT_BIT(p->edge2, 16) | K4(p->w, p->n, p->ne, p->nee);
  cx[S5] = AT_BIT(p->run, 24) | AT_BIT(p->edge1, 16) | AT_BIT(p->run_up, 8) | K2(p->w, p->n);
  cx[S6] = AT_BIT(y >> 4, 20) | AT_BIT(x >> 6, 16) | K3(p->w, p->n, p->ne);
}
INLINE void look_at_last(Pixel *p) {
  const uint8_t *l = map.last + p->o, *b = map.before + p->o;
  uint64_t *cx = p->context;
  const uint64_t wn = K2(p->w, p->n);
  const int y = p->y, x = p->x, dy = shift_y[x], dx = shift_x[x];
  p->last = l[0];
  p->last3 = square3(l);
  p->flat = p->last3 == p->last * 0111111111ULL;   /* octal: nine times the same class */
  cx[P3] = p->last3;
  cx[PROW] = AT_BIT(K7(l[-3], l[-2], l[-1], l[0], l[1], l[2], l[3]), 12) | AT_BIT(l[PW], 9) | AT_BIT(l[2 * PW], 6) | wn;
  cx[PCOL] = AT_BIT(K6(l[-2 * PW], l[-PW], l[0], l[PW], l[2 * PW], l[3 * PW]), 9) | K3(p->w, p->n, p->ne);
  cx[U1] = square3(b) << 6 | K2(p->last, p->w);

  const uint8_t *g = l + whole_y * PW + whole_x, *s = l + dy * PW + dx;
  p->whole = g[0];
  p->local = s[0];
  p->shifted = (dx != 0) * 2 + (dy != 0);
  const int here = edge_near(map.last, y + dy, x + dx), below = edge_near(map.last, y + dy + 1, x + dx),
      above = edge_near(map.last, y + dy - 1, x + dx);
  cx[G0] = square3(g) << 6 | wn;
  cx[L0] = square3(s) << 6 | wn;
  cx[LE] = AT_BIT(here, 24) | AT_BIT(below, 20) | AT_BIT(above, 16) | AT_BIT(p->edge1, 12) | K4(p->local, p->w, p->n, p->ne);
}
INLINE int coarse(int e) { return e == NO_EDGE ? 0 : e >= 17 ? 1 : abs(e - 8) <= 1 ? 2 + (e - 7) : 5 + (e > 8); }   /* an Edges.off in 7 steps */

INLINE void look_for_edges(Pixel *p) {
  uint64_t *cx = p->context;
  const uint64_t wn = K2(p->w, p->n), wne = K3(p->w, p->n, p->ne);
  const int y = p->y, x = p->x, e = p->edge1;
  const int l = p->e_last = edges.last.off[x], s = p->e_straight = edges.straight.off[x];
  const int l_kind = edges.last.kind[x], s_kind = edges.straight.kind[x], l_more = edges.last.more[x],
      s_more = p->straight_more = edges.straight.more[x];
  const int up = edges.last_up.off[x], down = edges.last_down.off[x], b = edges.before.off[x];
  const int l_starts = p->last_starts = l_kind / 6 == p->w, s_starts = p->straight_starts = s_kind / 6 == p->w;
  cx[X2] = AT_BIT(s, 24) | AT_BIT(s_kind, 12) | wne;
  cx[X3] = AT_BIT(l, 24) | AT_BIT(s, 16) | AT_BIT(e, 8) | wn;
  cx[X4] = AT_BIT(y >> 5, 28) | AT_BIT(x >> 6, 24) | AT_BIT(l, 16) | AT_BIT(l_kind, 6) | (uint64_t)p->w;
  cx[X5] = AT_BIT(up, 40) | AT_BIT(edges.last_up.kind[x], 32) | AT_BIT(down, 24) | AT_BIT(edges.last_down.kind[x], 16) | wne;
  cx[X7] = AT_BIT(y >> 3, 32) | AT_BIT(x >> 5, 24) | AT_BIT(e, 16) | wne;
  cx[X8] = AT_BIT(l, 40) | AT_BIT(up, 32) | AT_BIT(down, 24) | AT_BIT(s, 16) | AT_BIT(e, 8) | wn;
  cx[X9] = AT_BIT(y, 32) | AT_BIT(x, 16) | wn;
  cx[X10] = AT_BIT(y >> 1, 32) | AT_BIT(x >> 1, 16) | AT_BIT(coarse(l), 8) | wne;
  cx[X11] = AT_BIT(y >> 2, 32) | AT_BIT(x >> 2, 16) | AT_BIT(e, 8) | wn;
  cx[X12] = AT_BIT(s, 32) | AT_BIT(s_more, 16) | AT_BIT(s_starts, 8) | wn;
  cx[X13] = AT_BIT(l, 32) | AT_BIT(s_more >> 9, 24) | AT_BIT(s_more & 7, 20) | AT_BIT(s, 12) | wn;
  cx[X14] = AT_BIT(l, 32) | AT_BIT(l_more, 16) | AT_BIT(l_starts, 8) | wn;
  cx[X15] = AT_BIT(l, 40) | AT_BIT(s, 32) | AT_BIT(l_more >> 3, 24) | AT_BIT(s_more & 63, 12) | wn;
  cx[X16] = AT_BIT(b, 32) | AT_BIT(l, 24) | AT_BIT(edges.before.kind[x] / 6 == p->w, 16) | AT_BIT(l_starts, 12) | wn;
  cx[R1] = AT_BIT(next_off(next_here, x), 32) | AT_BIT(next_here.kind, 20) | AT_BIT(next_off(next_best, x), 12) | wn;
}
INLINE void look_at_moved(Pixel *p) {
  const uint8_t *m = map.moved + p->o, *all = map.moved_all + p->o, *twice = map.moved_twice + p->o, *less = moved_less + p->o,
      *more = moved_more + p->o;
  uint64_t *cx = p->context;
  const uint64_t wn = K2(p->w, p->n);
  const int y = p->y, x = p->x, o = p->o, w = p->w, c = p->moved = m[0];
  const int e = p->e_moved = edges.moved.off[x], e_kind = edges.moved.kind[x], ea = p->e_moved_all = edges.moved_all.off[x],
      ea_kind = edges.moved_all.kind[x], s = p->e_straight;
  const uint64_t m3 = p->moved3 = square3(m);
  cx[M1] = m3 << 6 | wn;
  cx[M2] = AT_BIT(e, 32) | AT_BIT(e_kind, 20) | AT_BIT(p->e_last, 12) | AT_BIT(e_kind / 6 == w, 8) | wn;
  cx[M3] = AT_BIT(c != p->last, 24) | K6(c, p->last, w, p->n, p->nw, p->ne);
  cx[M4] = square5(m);
  cx[M5] = AT_BIT(e, 32) | AT_BIT(s, 24) | AT_BIT(p->straight_more & 63, 12) | wn;
  cx[M6] = square3(all) << 6 | wn;
  cx[M7] = AT_BIT(ea, 32) | AT_BIT(ea_kind, 20) | AT_BIT(e, 12) | AT_BIT(ea_kind / 6 == w, 8) | wn;
  cx[M8] = square3(twice) << 12 | AT_BIT(c, 6) | wn;
  cx[M9] = K6(twice[0], c, p->last, w, p->n, p->ne) | AT_BIT(e, 24);
  int below = 2 * y + 1 - horizon2, aside = (x - middle_now) >> 5;   /* the place, seen from the vanishing point */
  below = below < 0 ? 0 : below >> 4 > 31 ? 31 : below >> 4;
  aside = aside < -8 ? -8 : aside > 7 ? 7 : aside;
  cx[M10] = AT_BIT(below, 40) | AT_BIT(aside + 8, 32) | (m3 & 0x7ffffff) << 4 | (uint64_t)w;

  /* with the motion slightly changed */
  const uint8_t *a0 = altered[0] + o, *a1 = altered[1] + o;
  int a[ALTERED], agree = 0;
  for (int i = 0; i < ALTERED; i++) a[i] = altered[i][o];
  for (int i = 0; i < 8; i++) agree += a[i] == c;
  cx[M11] = K8(a[0], c, a[1], a0[1], a1[1], w, p->n, p->ne) | K2(a0[PW], a1[PW]) << 30;
  cx[M12] = K6(a[2], c, a[3], w, p->n, p->ne) | AT_BIT(e, 24);
  cx[M13] = K8(a[4], a[5], a[6], a[7], c, w, p->n, p->ne);
  cx[M14] = AT_BIT(agree, 20) | AT_BIT(e, 12) | K3(c, w, p->n);
  cx[M15] = ((square3(a0) << 27 | square3(a1)) & 0x3fffffffffffffULL) << 3 | (uint64_t)w;
  cx[M16] = K8(less[0], all[0], more[0], less[1], more[1], w, p->n, p->ne) | AT_BIT(ea, 32);
  cx[M17] = K8(a[8], a[9], a[10], a[11], c, w, p->n, p->ne) | AT_BIT(a[0] == c, 30) | AT_BIT(a[1] == c, 31);
  p->agree_set = ((agree * 20 + e) * 6 + c) * 6 + w;
  cx[XM1] = AT_BIT(s, 40) | AT_BIT(p->straight_more & 0x1ff, 28) | AT_BIT(e, 20) | AT_BIT(c, 12) | wn;
  cx[XM2] = AT_BIT(y >> 3, 40) | AT_BIT(x >> 5, 32) | AT_BIT(e, 20) | AT_BIT(c, 12) | wn;

  /* borders nearby */
  int near4 = 0, far4 = 0, gx = 0, gy = 0;
  static const int step[4] = {1, -1, PW, -PW};
  for (int i = 0; i < 4; i++) {
    near4 |= (m[step[i]] != c) << i;
    far4 |= (m[2 * step[i]] != c) << i;
  }
  /* the direction of the other classes, in eighths of a turn */
  for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) if (m[dy * PW + dx] != c) { gx += dx; gy += dy; }
  const int turn = gx == 0 && gy == 0 ? 8
      : gx >= 0 ? (gy >= 0 ? (gx >= gy ? 0 : 1) : (gx >= -gy ? 7 : 6))
      : gy >= 0 ? (-gx >= gy ? 3 : 2) : (-gx >= -gy ? 4 : 5);
  const int d = moved_distance[p->i];
  cx[B1] = AT_BIT(d, 32) | AT_BIT(near4, 24) | AT_BIT(far4, 16) | AT_BIT(c, 8) | wn;
  cx[B2] = AT_BIT(d, 32) | AT_BIT(turn, 24) | AT_BIT(e, 16) | AT_BIT(c, 8) | wn;

  const uint8_t *j = objects_moved + o;
  cx[O1] = square3(j) << 6 | wn;
  cx[O2] = AT_BIT(edges.objects.off[x], 32) | AT_BIT(edges.objects.kind[x], 20) | AT_BIT(p->e_last, 12) | AT_BIT(j[0] != p->last, 8) | wn;

  /* lane markings: only looked for if there are any nearby */
  Dashes f = {0, 0, {0, 0, 0}, 7};
  int le = 23;
  if (w == LANE || p->n == LANE || p->ne == LANE || p->nw == LANE || c == LANE || p->last == LANE || m[PW] == LANE || m[1] == LANE) {
    look_up_line(map.now, y, x, &f);
    le = next_edge_on_line(map.now, map.moved, y, x);
  }
  cx[D1] = AT_BIT(f.start, 40) | AT_BIT(f.runs, 36) | AT_BIT(f.length[0], 28) | AT_BIT(f.length[1], 20) | AT_BIT(f.length[2], 12) | wn;
  cx[D2] = AT_BIT(f.start, 40) | AT_BIT(f.share, 32) | AT_BIT(f.length[1], 24) | AT_BIT(c, 16) | AT_BIT(e, 8) | wn;
  cx[D3] = AT_BIT(le, 24) | AT_BIT(f.start, 16) | AT_BIT(c, 8) | wn;
  cx[D4] = AT_BIT(f.start, 40) | AT_BIT(f.length[0], 32) | AT_BIT(f.length[1], 24) | AT_BIT(y >> 4, 12) | AT_BIT(c, 4) | (uint64_t)w;
  p->dash_edge_set = le * 5 + f.start;
}
INLINE void look_at_average(Pixel *p) {
  const int y = p->y, x = p->x, i = p->i, right = x < W - 1 ? i + 1 : i, left = x ? i - 1 : i, down = y < H - 1 ? i + W : i,
      up = y ? i - W : i, up_right = y && x < W - 1 ? i - W + 1 : up;
  const uint8_t *first = first_class[0], *l = lead[0];
  const uint64_t wn = K2(p->w, p->n), two = (uint64_t)first[i] * 6 + second_class[0][i],
      two_all = (uint64_t)first_class[1][i] * 6 + second_class[1][i];
  uint64_t *cx = p->context;
  cx[H1] = AT_BIT(two, 20) | AT_BIT(l[i], 12) | wn;
  cx[H2] = AT_BIT(two, 32) | AT_BIT(l[left], 28) | AT_BIT(l[i], 24) | AT_BIT(l[right], 20) | AT_BIT(first[left], 16)
      | AT_BIT(first[right], 12) | (uint64_t)p->w;
  cx[H3] = AT_BIT(two, 32) | AT_BIT(l[down], 28) | AT_BIT(l[i], 24) | AT_BIT(first[down], 12) | wn;
  cx[H4] = AT_BIT(edges.average.off[x], 32) | AT_BIT(edges.average.kind[x] / 6 == p->w, 28) | AT_BIT(l[i], 24) | AT_BIT(first[i], 12) | wn;
  cx[H5] = AT_BIT(two_all, 20) | AT_BIT(lead[1][i], 12) | wn;
  cx[H6] = AT_BIT(two, 40) | AT_BIT(p->n == first[up], 36) | AT_BIT(l[up] >> 1, 32) | AT_BIT(p->ne == first[up_right], 30)
      | AT_BIT(l[up_right] >> 1, 26) | AT_BIT(l[i], 20) | wn;
  p->average_set = hashed(AT_BIT(two, 20) | AT_BIT(l[i], 12) | AT_BIT(lead[1][i] >> 2, 8) | wn, 12);
}
INLINE void look_at_road(Pixel *p) {
  const uint8_t *t = map.hills + p->o, *m = map.moved + p->o;
  uint64_t *cx = p->context;
  const uint64_t wn = K2(p->w, p->n), wne = K3(p->w, p->n, p->ne), wnm = K3(p->w, p->n, p->moved);
  const int y = p->y, x = p->x, i = p->i, l = p->line = line_at(y, x), s = p->side = side_at(y, x);
  cx[Z1] = AT_BIT(l, 12) | wnm;
  cx[Z2] = (AT_BIT(line_at(y, x + 1), 16) | AT_BIT(line_at(y + 1, x), 8) | (uint64_t)l) << 16 | K4(p->w, p->n, p->ne, p->nw);
  cx[Z3] = AT_BIT(l, 40) | p->moved3 << 8 | wn;
  cx[Z4] = AT_BIT(y >> 2, 24) | AT_BIT(l, 12) | wne;
  cx[Z5] = AT_BIT(line_at(y - 1, x), 40) | AT_BIT(line_at(y, x - 1), 32) | AT_BIT(l, 24) | AT_BIT(p->edge1, 12) | wnm;
  cx[Z10] = AT_BIT(s, 40) | K4(p->w, p->n, p->ne, p->moved);
  cx[Z11] = AT_BIT(s, 40) | AT_BIT(side_at(y, x + 2), 30) | AT_BIT(side_at(y + 1, x), 20) | K3(p->w, p->n, p->nw);
  cx[Z12] = AT_BIT(s, 40) | p->moved3 << 8 | (uint64_t)p->w;
  cx[Z13] = AT_BIT(s, 40) | AT_BIT(l, 32) | AT_BIT(p->last, 24) | AT_BIT(p->edge1, 12) | wn;

  const int lane = lane_over_hills[i], lane_right = x < W - 1 ? lane_over_hills[i + 1] : 0, lane_down = y < H - 1 ? lane_over_hills[i + W] : 0;
  const int agree = (t[-1] == p->w) << 3 | (t[-PW] == p->n) << 2 | (t[-PW + 1] == p->ne) << 1 | (t[-PW - 1] == p->nw);
  cx[T1] = square3(t) << 8 | wn;
  cx[T2] = AT_BIT(t[0], 36) | AT_BIT(t[1], 33) | AT_BIT(t[PW], 30) | AT_BIT(p->moved, 24) | AT_BIT(m[1], 21) | AT_BIT(m[PW], 18)
      | K4(p->w, p->n, p->ne, p->nw);
  cx[T3] = AT_BIT(t[0], 36) | AT_BIT(p->moved, 32) | AT_BIT(p->last, 28) | AT_BIT(agree, 20) | wne;
  cx[T4] = AT_BIT(lane, 40) | AT_BIT(lane_right >> 1, 36) | AT_BIT(lane_down >> 1, 32) | AT_BIT(t[0], 28) | AT_BIT(l, 20) | wnm;
}
INLINE void look_for_vehicles(Pixel *p) {   /* how much vehicle is expected, in 16 or 8 steps */
#define IN_16(v) (((v) + 8) >> 4)
#define IN_8(v) (((v) + 16) >> 5)
  const uint8_t *v = map.vehicles + p->o, *e = expected + p->i, *f = corrected[0] + p->x;
  uint64_t *cx = p->context;
  const uint64_t wn = K2(p->w, p->n);
  const int y = p->y, x = p->x, c = v[0], here = IN_16(e[0]);
  const int right = IN_8(x < W - 1 ? e[1] : 0), left = IN_8(x ? e[-1] : 0), down = IN_8(y < H - 1 ? e[W] : 0), up = IN_8(y ? e[-W] : 0);
  const int f_here = IN_16(f[0]), f_right = IN_8(x < W - 1 ? f[1] : 0), f_left = IN_8(x ? f[-1] : 0), f_down = IN_8(corrected[1][x]);
#undef IN_16
#undef IN_8
  cx[V1] = square3(v) << 6 | wn;
  cx[V2] = AT_BIT(edges.vehicles.off[x], 32) | AT_BIT(edges.vehicles.kind[x], 20) | AT_BIT(here, 12) | AT_BIT(c != p->last, 8) | wn;
  cx[V3] = AT_BIT(here, 40) | AT_BIT(right, 35) | AT_BIT(down, 30) | AT_BIT(c, 24) | K4(p->w, p->n, p->ne, p->nw);
  cx[V4] = AT_BIT(here, 40) | AT_BIT(left, 35) | AT_BIT(up, 30) | AT_BIT(c, 24) | K4(p->w, p->n, p->ne, p->ww);
  cx[V5] = AT_BIT(f_here, 40) | AT_BIT(f_right, 35) | AT_BIT(f_down, 30) | K4(p->w, p->n, p->ne, p->nw);
  cx[V6] = AT_BIT(f_here, 40) | AT_BIT(f_left, 35) | AT_BIT(here >> 1, 30) | AT_BIT(p->last, 24) | K4(p->w, p->n, p->ww, p->ne);
}

/* ---- in which order to ask for the classes */

INLINE void order_classes(const Pixel *p, int *order) {
  const int near[8] = {p->w, p->n, p->ne, p->nw, p->last, p->local, p->ww, p->nn};
  const int a = p->w != OUTSIDE ? p->w : p->n != OUTSIDE ? p->n : ROAD;
  int b = -1, n = 2;
  for (int i = 0; i < 8 && b < 0; i++) if (near[i] != OUTSIDE && near[i] != a) b = near[i];
  if (b < 0) b = a == 0 ? 1 : 0;
  order[0] = a;
  order[1] = b;
  for (int c = 0; c < 5; c++) if (c != a && c != b) order[n++] = c;
}

/* ---- the set of weights each mixer takes, and the row each APM looks in */

typedef struct { int first[FIRST], second[SECOND], situated[SITUATED], final; } Sets;

INLINE void choose_sets(const Pixel *p, int a, Sets *s) {   /* a: the class asked for first */
  const int y = p->y, x = p->x, w = p->w, n = p->n, e = p->edge1, same = w == n, d = last_distance[p->i];
  const int l = p->e_last, st = p->e_straight, more = p->straight_more;
  const uint64_t wn = K2(w, n), wnnn = K4(w, n, p->nw, p->ne);
  const uint8_t *c = map.now + p->o;
  const int near = (w == a) + (n == a) + (p->nw == a) + (p->ne == a);
  int past = (p->last == a) + (p->local == a) + (p->whole == a);
  if (past > 2) past = 2;

  int *f = s->first;
  f[0] = (p->flat * 5 + near) * 3 + past;
  f[1] = (d * 2 + same) * 2 + (w == a);
  f[2] = e * 3 + (p->shifted ? 1 + (p->shifted & 1) : 0);
  f[3] = (l * 2 + p->last_starts) * 2 + (st == 8);
  f[4] = (st * 8 + (more & 7)) * 2 + p->straight_starts;
  f[5] = (y >> 4) * 8 + (x >> 6);
  f[6] = (st * 8 + (more & 7)) * 8 + (more >> 3 & 7);
  f[7] = hashed(p->moved3, 10);
  f[8] = ((w * 6 + n) * 6 + p->nw) * 6 + p->ne;
  f[9] = hashed(K8(w, n, p->nw, p->ne, p->ww, p->nn, p->nne, p->nee), 14);
  f[10] = hashed(AT_BIT(st, 32) | AT_BIT(more, 8) | (uint64_t)(p->straight_starts * 2 + same), 12);
  f[11] = p->average_set;
  f[12] = hashed(K5(K8(w, n, p->nw, p->ne, p->ww, p->nn, p->nne, p->nee), p->nww, p->nnw, c[-3], c[-3 * PW]) * 3 + 1, 12);
  f[13] = hashed(AT_BIT(y >> 3, 24) | AT_BIT(x >> 4, 12) | wn, 12);
  f[14] = p->line == 0 && p->side ? 2160 + (p->side - 1) * 6 + p->moved : ((p->line * 6 + p->moved) * 3 + (w == LANE) + (n == LANE)) * 6 + a;
  f[15] = hashed(AT_BIT(d, 40) | AT_BIT(e, 32) | AT_BIT(p->edge2, 24) | AT_BIT(p->run_up, 16) | AT_BIT(p->run > 7 ? 7 : p->run, 8) | wn, 12);
  f[16] = (p->e_moved * 2 + (p->moved == w)) * 2 + (p->moved != p->last);
  f[17] = p->dash_edge_set;

  int *g = s->second;
  g[0] = (coarse(l) * 2 + same) * 6 + p->flat * 3 + past;
  g[1] = hashed(AT_BIT(l, 16) | K3(w, n, p->ne) | AT_BIT(st, 24), 10);
  g[2] = hashed(AT_BIT(y >> 4, 20) | AT_BIT(x >> 5, 12) | AT_BIT(a, 4) | (uint64_t)same, 12);
  g[3] = hashed(p->last3 << 8 | AT_BIT(a, 4) | AT_BIT(w == a, 1) | (uint64_t)(n == a), 12);
  g[4] = hashed(AT_BIT(y >> 4, 40) | AT_BIT(x >> 5, 32) | AT_BIT(l, 16) | AT_BIT(st, 8) | (uint64_t)w, 12);
  g[5] = hashed(p->moved3 << 12 | AT_BIT(a, 4) | (uint64_t)w, 12);
  g[6] = hashed(AT_BIT(d, 32) | AT_BIT(e, 24) | AT_BIT(p->run_up, 16) | AT_BIT(same, 8) | (uint64_t)a, 12);

  s->situated[0] = hashed(p->moved3 << 12 | wnnn, 16);
  s->situated[1] = ((y >> 3) * 32 + (x >> 4)) * 5 + a;
  s->situated[2] = (((l * 2 + p->last_starts) * 20 + st) * 2 + same) * 5 + a;
  s->situated[3] = p->agree_set;
  s->final = hashed(AT_BIT(st, 32) | AT_BIT(more, 12) | AT_BIT(same, 8) | AT_BIT(a, 4) | (uint64_t)w, 13);
}

/* ---- one question */

INLINE uint32_t final_apm(int i, int set, uint32_t p) {   /* an eighth of it */
  const uint32_t q = refine(&final[i], set, stretch(clamp_prob(p)));
  return (uint32_t)(((uint64_t)p * 7 + q) >> 3);
}
/* all that the small networks get from the coder */
static void fill_question(Question *q, const Pixel *p, const int *order, int node, int own, const int *in, const int *middle, int fix) {
  q->map = (int16_t)map.k;
  q->y = (int16_t)p->y;
  q->x = (int16_t)p->x;
  q->c1 = (uint8_t)order[0];
  q->c2 = (uint8_t)order[1];
  q->node = (uint8_t)node;
  q->bit = 0;
  q->own = (int16_t)own;
  int16_t *to = q->in;
  for (int i = 0; i < CONTEXT_COUNT; i++) *to++ = (int16_t)in[i];
  *to++ = (int16_t)in[CONTEXT_COUNT + 1];
  for (int i = 0; i < MIDDLE_INPUTS; i++) if (i != CONSTANT) *to++ = (int16_t)middle[i];
  for (int i = 0; i < HIDDEN; i++) {
    const float v = mean_hidden[i] * 32;
    *to++ = (int16_t)(16 * ((int)((v < -128 ? -128 : v > 127 ? 127 : v) + 256.5f) - 256));
  }
  *to++ = (int16_t)fix;
  for (int d = -1; d <= 2; d++) *to++ = (int16_t)networks_rows_guess(p->x + d, order, node);
}
_Static_assert(CONTEXT_COUNT + 1 + MIDDLE_INPUTS - 1 + HIDDEN + 1 + 4 == CODER_INPUTS, "numbers handed over by the coder");

INLINE int ask(Stream *stream, const Pixel *p, const Sets *sets, Cell *const *cell, const int *order, int node) {   /* is the class order[node]? */
  /* the counters' answers */
  int in[INPUTS], middle[MIDDLE_INPUTS] = {0}, first_set[FIRST], second_set[SECOND], second[SECOND], sum = 0;
  for (int i = 0; i < CONTEXT_COUNT; i++) in[i] = cell[i]->n[node] ? stretch(cell[i]->p[node]) : 0;
  in[CONTEXT_COUNT] = 256;
  in[CONTEXT_COUNT + 1] = networks_guess(order, node);

  /* two layers of mixers */
  middle[CONSTANT] = 256;
  for (int i = 0; i < FIRST; i++) {
    first_set[i] = node * first_layout[i].sets + sets->first[i];
    middle[first_layout[i].to] = mix(&first_mixer[i], INPUTS, first_set[i], in);
  }
  for (int i = 0; i < SECOND; i++) {
    second_set[i] = node * second_sets[i] + sets->second[i];
    sum += second[i] = mix(&second_mixer[i], MIDDLE_INPUTS, second_set[i], middle);
  }
  const int mixed = sum / SECOND;

  /* APMs */
  uint64_t c[SITUATED];
  for (int i = 0; i < SITUATED; i++) c[i] = refine(&situated[i], node * situated_sets[i] + sets->situated[i], mixed);
  uint32_t prob = (uint32_t)(((uint64_t)squash(mixed) * 2 + c[0] * 2 + c[1] * 2 + c[2] + c[3]) >> 3);
#define POINT(context) ((in[context] + 4096) >> 8)
  prob = final_apm(0, node * final_sets[0] + sets->final, prob);
  prob = final_apm(1, node * final_sets[1] + POINT(X12) * POINTS + POINT(M1), prob);
  prob = final_apm(2, node * final_sets[2] + POINT(X7) * POINTS + POINT(M1), prob);
#undef POINT
  prob = clamp_prob(prob);

  /* the small networks, if it isn't sure yet */
  enum { SURE = 2300 };
  const int own = stretch(prob), asked = own > -SURE && own < SURE;
  Question *q = question_at(question_count);
  double without_fix = 0;
  if (asked) {
    const int fix = networks_fix(order, node);
    fill_question(q, p, order, node, own, in, middle, fix);
    prob = small_answer(q, in[CONTEXT_COUNT + 1] * (1.0 / 256), fix * (1.0 / 256), &without_fix);
  }

  const int bit = read_bit(stream, prob);

  /* all learn from the answer */
  if (asked) {
    tell_networks(p->y, p->x, order, node, bit, without_fix);
    small_learn(q, bit);
  }
  for (int i = 0; i < FIRST; i++) learn_mixer(&first_mixer[i], INPUTS, first_set[i], in, bit, squash(middle[first_layout[i].to]));
  for (int i = 0; i < SECOND; i++) learn_mixer(&second_mixer[i], MIDDLE_INPUTS, second_set[i], middle, bit, squash(second[i]));
  for (int i = 0; i < SITUATED; i++) learn_apm(&situated[i], bit);
  for (int i = 0; i < FINAL; i++) learn_apm(&final[i], bit);
  for (int i = 0; i < CONTEXT_COUNT; i++) learn_counter(&cell[i]->p[node], &cell[i]->n[node], bit);
  return bit;
}

static int read_pixel(Stream *stream, int y, int x) {
  Pixel p = {.y = y, .x = x, .i = y * W + x, .o = y * PW + x};
  look_near(&p);
  look_at_last(&p);
  look_for_edges(&p);
  look_at_moved(&p);
  look_at_average(&p);
  look_at_road(&p);
  look_for_vehicles(&p);

  int order[5];
  Sets sets;
  order_classes(&p, order);
  choose_sets(&p, order[0], &sets);

  uint64_t hash[CONTEXT_COUNT];
  Cell *cell[CONTEXT_COUNT];
  for (int i = 0; i < CONTEXT_COUNT; i++) {
    hash[i] = mix01((uint64_t)context_layout[i].number << 58 | p.context[i]);
    __builtin_prefetch(&table[i][hash[i] >> (64 - context_layout[i].bits)], 1, 3);
  }
  for (int i = 0; i < CONTEXT_COUNT; i++) cell[i] = find_cell(table[i], context_layout[i].bits, hash[i]);

  ask_networks(y, x, map.now + y * PW);
  for (int node = 0; node < 4; node++) if (ask(stream, &p, &sets, cell, order, node)) return order[node];
  return order[4];
}
#endif

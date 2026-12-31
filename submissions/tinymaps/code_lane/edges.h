/* Where the class changes along a row ("edges"), and where the edges of the next row should be: those of the row above go on as
   they did in another map, or straight on.
   An edge's kind is its two classes, left * 6 + right */
#ifndef EDGES_H
#define EDGES_H
#include "common.h"

enum { NO_KIND = 36, MANY = 512 };

/* For every column of a row, the nearest expected edge: how far off (0..16: -8..8, 17 and 18: further left or right, 19: none)
   and its kind. `more` holds how the edge moved lately, in steps of 3 bits */
enum { NO_EDGE = 19 };
typedef struct { uint8_t off[W], kind[W]; uint16_t more[W]; } Edges;

typedef struct { int n, x[2 * MANY], kind[2 * MANY]; } EdgeList;

static void add_edge(EdgeList *l, int x, int kind) {
  l->x[l->n] = x;
  l->kind[l->n++] = kind;
}
static void list_edges(EdgeList *l, const uint8_t *m, int y) {
  l->n = 0;
  if (y < 0 || y >= H) return;
  const uint8_t *r = m + y * PW;
  for (int x = 1; x < W; x++) if (r[x] != r[x - 1]) add_edge(l, x, r[x - 1] * 6 + r[x]);
}
static int nearest_edge(const EdgeList *l, int x, int kind, int within) {   /* its place in the list, or -1 */
  int best = -1, least = within + 1;
  for (int i = 0; i < l->n; i++) if (l->kind[i] == kind && abs(l->x[i] - x) < least) { least = abs(l->x[i] - x); best = i; }
  return best;
}
static void sort_edges(EdgeList *l) {   /* left to right */
  for (int i = 1; i < l->n; i++) {
    const int x = l->x[i], kind = l->kind[i];
    int j = i - 1;
    for (; j >= 0 && l->x[j] > x; j--) { l->x[j + 1] = l->x[j]; l->kind[j + 1] = l->kind[j]; }
    l->x[j + 1] = x;
    l->kind[j + 1] = kind;
  }
}

static int off_by(int d) { return d < -8 ? 17 : d > 8 ? 18 : d + 8; }
static int small_step(int d) { return d < -3 ? 0 : d > 3 ? 6 : d + 3; }
enum { NO_STEP = 7 };

static void no_edges(Edges *e, int more) {
  memset(e->off, NO_EDGE, W);
  memset(e->kind, NO_KIND, W);
  for (int x = 0; x < W; x++) e->more[x] = (uint16_t)more;
}
static void spread_edges(const EdgeList *l, Edges *e, int more_too) {   /* list -> every column's nearest */
  if (!l->n) { no_edges(e, 0xfff); return; }
  int k = 0;
  for (int x = 0; x < W; x++) {
    while (k + 1 < l->n && abs(l->x[k + 1] - x) <= abs(l->x[k] - x)) k++;
    e->off[x] = (uint8_t)off_by(l->x[k] - x);
    e->kind[x] = (uint8_t)(l->kind[k] & 63);
    if (more_too) e->more[x] = (uint16_t)(l->kind[k] >> 6);
  }
}

/* Edges of row y as in map `like`, read `dy` rows further down: each edge of the row above is found in `like` (k1), then the same
   edge a row on (k0). It should move by as much.
   With `straight`: also `more`, and the edges that simply go straight on from the two rows above */
INLINE void expect_edges(const uint8_t *now, const uint8_t *like, int y, int dy, Edges *out, Edges *straight) {
  static EdgeList above, above2, above3, above4, like_above, like_here, like_above2, like_below, found, ahead;
  static int used[MANY];
  if (y == 0) {
    no_edges(out, 0x1ff);
    if (straight) no_edges(straight, 0xfff);
    return;
  }
  list_edges(&above, now, y - 1);
  list_edges(&above2, now, y - 2);
  list_edges(&like_above, like, y - 1 + dy);
  list_edges(&like_here, like, y + dy);
  if (straight) {
    list_edges(&above3, now, y - 3);
    list_edges(&above4, now, y - 4);
    list_edges(&like_above2, like, y - 2);
    list_edges(&like_below, like, y + 1);
  }
  memset(used, 0, sizeof(int) * (size_t)like_here.n);
  found.n = ahead.n = 0;
  int last_shift = 0;
  for (int i = 0; i < above.n; i++) {
    const int x = above.x[i], kind = above.kind[i];
    int like_step = NO_STEP;
    const int i1 = nearest_edge(&like_above, x, kind, 16);
    if (i1 >= 0) {
      const int k1 = like_above.x[i1], i0 = nearest_edge(&like_here, k1, kind, 24);
      if (i0 >= 0) {
        const int k0 = like_here.x[i0], shift = x - k1;
        int more = 0;
        if (straight) {   /* the shift, how it changed, and the edge's next step in `like` */
          const int a = nearest_edge(&above2, x, kind, 8), b = a >= 0 ? nearest_edge(&like_above2, k1, kind, 8) : -1,
              c = nearest_edge(&like_below, k0, kind, 8);
          more = small_step(shift);
          more |= (b >= 0 ? small_step(shift - (above2.x[a] - like_above2.x[b])) : NO_STEP) << 3;
          more |= (c >= 0 ? small_step(like_below.x[c] - k0) : NO_STEP) << 6;
        }
        add_edge(&found, k0 + shift, kind | more << 6);
        used[i0] = 1;
        last_shift = shift;
        like_step = small_step(k0 - k1);
      }
    }
    if (!straight) continue;
    const int i2 = nearest_edge(&above2, x, kind, 24);
    int step1 = NO_STEP, step2 = NO_STEP, step3 = NO_STEP;   /* the edge's last steps from row to row */
    if (i2 >= 0) {
      const int x2 = above2.x[i2], i3 = nearest_edge(&above3, x2, kind, 8);
      step1 = small_step(x - x2);
      if (i3 >= 0) {
        const int x3 = above3.x[i3], i4 = nearest_edge(&above4, x3, kind, 8);
        step2 = small_step(x2 - x3);
        if (i4 >= 0) step3 = small_step(x3 - above4.x[i4]);
      }
    }
    add_edge(&ahead, i2 >= 0 ? 2 * x - above2.x[i2] : x, kind | (step1 | step2 << 3 | step3 << 6 | like_step << 9) << 6);
  }
  /* edges that start here */
  for (int i = 0; i < like_here.n; i++) if (!used[i]) add_edge(&found, like_here.x[i] + last_shift, like_here.kind[i] | 0x1ff << 6);
  sort_edges(&found);
  spread_edges(&found, out, straight != NULL);
  if (straight) {
    sort_edges(&ahead);
    spread_edges(&ahead, straight, 1);
  }
}
static void edges_like(const uint8_t *now, const uint8_t *like, int y, int dy, Edges *out) { expect_edges(now, like, y, dy, out, NULL); }

/* ---- the same within a row: after an edge, how far on the next one was in the last map, in the row above, this one and the one below */

typedef struct { int x, kind; } Next;   /* where it should be */
enum { UNKNOWN = -999, NO_MORE = 2000 };
static EdgeList last_rows[3];
static Next next_here, next_best;   /* from the last map's same row; from the row that fits best */

static void next_edge_begin(const uint8_t *last, int y) {
  for (int d = 0; d < 3; d++) list_edges(&last_rows[d], last, y - 1 + d);
  next_here = last_rows[1].n ? (Next){last_rows[1].x[0], last_rows[1].kind[0]} : (Next){UNKNOWN, NO_KIND};
  next_best = next_here;
}
static inline void next_edge_step(const uint8_t *row, int x) {   /* pixel x of the row is known now */
  if (x < 1 || row[x] == row[x - 1]) return;
  const int kind = row[x - 1] * 6 + row[x];
  int least = 1 << 30;
  next_here = next_best = (Next){UNKNOWN, NO_KIND};
  for (int d = 0; d < 3; d++) {
    const EdgeList *l = &last_rows[d];
    const int i = nearest_edge(l, x, kind, 16);
    if (i < 0) continue;
    const Next next = i + 1 < l->n ? (Next){l->x[i + 1] + x - l->x[i], l->kind[i + 1]} : (Next){NO_MORE, NO_KIND};
    const int cost = abs(l->x[i] - x) * 4 + (d != 1);
    if (d == 1) next_here = next;
    if (cost < least) { least = cost; next_best = next; }
  }
}
static int next_off(Next n, int x) { return n.x == UNKNOWN ? NO_EDGE : n.x >= NO_MORE ? 20 : off_by(n.x - x); }

/* ---- simpler views of edges */

enum { FAR = 9 };
static inline int edge_near(const uint8_t *m, int y, int x) {   /* the nearest edge of a row within 4 pixels, 0..8, else FAR */
  if (y < 0 || y >= H) return FAR;
  const uint8_t *r = m + y * PW;
  for (int d = 0; d <= 4; d++) {
    int j = x + d;
    if (j >= 1 && j < W && r[j] != r[j - 1]) return d + 4;
    j = x - d;
    if (d && j >= 1 && j < W && r[j] != r[j - 1]) return -d + 4;
  }
  return FAR;
}

static void border_distance(const uint8_t *m, uint8_t *out) {   /* 0 at a change of class (in any direction), then 1 .. 3, else 4. out: H x W */
  static uint8_t reached[H * W], next[H * W];
  for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
    const int c = at(m, y, x);
    int e = 0;
    if (y > 0 && at(m, y - 1, x) != c) e = 1;
    if (y < H - 1 && at(m, y + 1, x) != c) e = 1;
    if (x > 0 && at(m, y, x - 1) != c) e = 1;
    if (x < W - 1 && at(m, y, x + 1) != c) e = 1;
    reached[y * W + x] = (uint8_t)e;
    out[y * W + x] = e ? 0 : 4;
  }
  for (int d = 1; d < 4; d++) {
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
      const int i = y * W + x;
      next[i] = reached[i] | (y > 0 && reached[i - W]) | (y < H - 1 && reached[i + W]) | (x > 0 && reached[i - 1])
          | (x < W - 1 && reached[i + 1]);
    }
    for (int i = 0; i < H * W; i++) {
      if (out[i] == 4 && next[i]) out[i] = (uint8_t)d;
      reached[i] = next[i];
    }
  }
}
#endif

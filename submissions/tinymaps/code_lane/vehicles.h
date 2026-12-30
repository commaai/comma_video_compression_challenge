/* Each vehicle followed through the maps already decoded, and its outline drawn where it should be in the next one.
   Known at that time: the maps before, and the motion numbers. While the map is being decoded, the rows that are there show how
   far the guess is off, and the rows below are corrected to match. */
#ifndef VEHICLES_H
#define VEHICLES_H
#include "motion.h"

enum { TOP = 90, BOTTOM = 330,       /* rows with vehicles: TOP .. BOTTOM - 1 */
       MOST_VEHICLES = 64, SMALLEST = 10,   /* pixels: smaller ones are not followed */
       REACH = 12,                   /* pixels this near to a vehicle move with it */
       FOLLOWED = 11, LINE = 6,      /* maps back a vehicle is followed; and those used for its speed and outline */
       BLURRED = 14 };               /* blurred maps kept */

/* a point p of the vehicle in the last map, from its centre, is at (1 + grow) * p + (x, y) in another map */
typedef struct { double grow, x, y; } Track;
typedef struct {
  int n;
  double x, y, radius;             /* centre and size in the last map */
  Track back[FOLLOWED + 1];        /* to the map j before the last */
  Track now;                       /* to the present map, expected */
} Vehicle;
static Vehicle vehicles[MOST_VEHICLES];
static int vehicle_count;

static uint8_t expected[H * W];      /* 0..255: how much vehicle to expect at a pixel */
static int16_t vehicle_at[H * W];    /* the vehicle it moves with, or -1 */
static uint8_t *expected_map[KEPT];  /* bordered: `moved` with the vehicles where they are expected */
static float *blurred[2][BLURRED];   /* the vehicles of the last maps, a little and much blurred */

static void blur_vehicles(const uint8_t *m, float *out, int rounds) {
  static float a[H * W], b[H * W];
  for (int y = TOP; y < BOTTOM; y++) for (int x = 0; x < W; x++) a[y * W + x] = at(m, y, x) == VEHICLE;
  for (int r = 0; r < rounds; r++) {
    for (int y = TOP; y < BOTTOM; y++) {
      const float *p = a + y * W;
      float *q = b + y * W;
      for (int x = 0; x < W; x++) q[x] = p[x] * 0.5f + (p[x ? x - 1 : 0] + p[x < W - 1 ? x + 1 : x]) * 0.25f;
    }
    for (int y = TOP; y < BOTTOM; y++) {
      const float *p = b + y * W, *up = y > TOP ? p - W : p, *down = y < BOTTOM - 1 ? p + W : p;
      float *q = a + y * W;
      for (int x = 0; x < W; x++) q[x] = p[x] * 0.5f + (up[x] + down[x]) * 0.25f;
    }
  }
  memcpy(out + TOP * W, a + TOP * W, sizeof(float) * (BOTTOM - TOP) * W);
}

/* ---- places between pixels */

typedef struct { int i; double fy, fx; } Place;   /* pixel y * W + x, and how far on towards the next ones, 0..1 */
static inline int place_at(double v, double u, Place *p) {   /* pixel centres are whole numbers here. 0: outside, and held at the edge */
  int inside = 1;
  if (v < TOP) { v = TOP; inside = 0; }
  if (v > BOTTOM - 1.001) { v = BOTTOM - 1.001; inside = 0; }
  if (u < 0) { u = 0; inside = 0; }
  if (u > W - 1.001) { u = W - 1.001; inside = 0; }
  const int y = (int)v, x = (int)u;
  *p = (Place){y * W + x, v - y, u - x};
  return inside;
}
static inline double between(double a, double b, double c, double d, const Place *p) {   /* a b over c d */
  return (a * (1 - p->fx) + b * p->fx) * (1 - p->fy) + (c * (1 - p->fx) + d * p->fx) * p->fy;
}
static inline int track_place(const Vehicle *o, const Track *t, double dy, double dx, Place *p) {
  return place_at(o->y + (1 + t->grow) * dy + t->y, o->x + (1 + t->grow) * dx + t->x, p);
}
/* where pixel (y, x) of the present map was in the last one, from the vehicle's centre */
static inline double last_dy(const Vehicle *o, int y) { return (y - o->y - o->now.y) / (1 + o->now.grow); }
static inline double last_dx(const Vehicle *o, int x) { return (x - o->x - o->now.x) / (1 + o->now.grow); }

/* for the small networks' averages: where pixel i of the present map was in the map j before the last, as in split_place */
static inline void vehicle_past(int i, int j, int *corner, float *part) {
  const Vehicle *o = &vehicles[vehicle_at[i]];
  Place p;
  track_place(o, &o->back[j], last_dy(o, i / W), last_dx(o, i % W), &p);
  *corner = bordered(p.i);
  part[0] = (float)((1 - p.fx) * (1 - p.fy));
  part[1] = (float)(p.fx * (1 - p.fy));
  part[2] = (float)((1 - p.fx) * p.fy);
  part[3] = (float)(p.fx * p.fy);
}

/* ---- following: least squares, a few steps from a first guess */

static void solve3(double M[3][4], double *x) {   /* three equations; the fourth column is the right side. The results are held within +-3 */
  for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) if (b != a) {
    const double f = M[b][a] / M[a][a];
    for (int c = a; c < 4; c++) M[b][c] -= f * M[a][c];
  }
  for (int a = 0; a < 3; a++) {
    const double v = M[a][3] / M[a][a];
    x[a] = v > 3 ? 3 : v < -3 ? -3 : v;
  }
}
static Track fit_track(const float *last, const float *older, const int32_t *pixels, int n, const Vehicle *o, Track t, int steps) {
  const Track first = t;
  for (int r = 0; r < steps; r++) {
    double M[3][4] = {{0}};
    for (int k = 0; k < n; k++) {
      const double dy = pixels[k] / W - o->y, dx = pixels[k] % W - o->x;
      Place p;
      if (!track_place(o, &t, dy, dx, &p)) continue;
      const float *b = older + p.i;
      const double e = last[pixels[k]] - between(b[0], b[1], b[W], b[W + 1], &p);
      const double gx = (b[1] - b[0]) * (1 - p.fy) + (b[W + 1] - b[W]) * p.fy, gy = (b[W] - b[0]) * (1 - p.fx) + (b[W + 1] - b[1]) * p.fx;
      if (gx == 0 && gy == 0) continue;
      const double g[3] = {(gx * dx + gy * dy) / o->radius, gx, gy};
      for (int a = 0; a < 3; a++) {
        for (int c = 0; c < 3; c++) M[a][c] += g[a] * g[c];
        M[a][3] += g[a] * e;
      }
    }
    /* held a little to the first guess */
    const double hold[3] = {1, 0.25, 0.25}, so_far[3] = {(t.grow - first.grow) * o->radius, t.x - first.x, t.y - first.y};
    for (int a = 0; a < 3; a++) {
      M[a][a] += hold[a] + 1e-6;
      M[a][3] -= hold[a] * so_far[a];
    }
    double d[3];
    solve3(M, d);
    t.grow += d[0] / o->radius;
    t.x += d[1];
    t.y += d[2];
    if (t.grow > 0.5) t.grow = 0.5;
    if (t.grow < -0.5) t.grow = -0.5;
  }
  return t;
}
/* what the camera's own motion did at a place */
static inline double camera_x(const Motion *m, double y) { return m->sideways - m->roll * (y - m->horizon); }
static inline double camera_y(const Motion *m, double x) { return ((double)m->horizon - m->horizon_before) + m->roll * (x - MIDDLE); }

static int32_t near_pixels[H * W];   /* all pixels that belong to a vehicle, those of the vehicles themselves first */
static uint8_t distance[H * W];      /* to the vehicle, in steps */

static int find_vehicles(const uint8_t *last) {   /* connected pieces, corners count. Returns the length of near_pixels */
  int end = 0;
  vehicle_count = 0;
  for (int i = 0; i < H * W; i++) vehicle_at[i] = -1;
  for (int y = TOP; y < BOTTOM; y++) for (int x = 0; x < W; x++) {
    if (at(last, y, x) != VEHICLE || vehicle_at[y * W + x] >= 0 || vehicle_count >= MOST_VEHICLES) continue;
    const int start = end;
    double sum_x = 0, sum_y = 0;
    near_pixels[end++] = y * W + x;
    vehicle_at[y * W + x] = (int16_t)vehicle_count;
    for (int h = start; h < end; h++) {
      const int yy = near_pixels[h] / W, xx = near_pixels[h] % W;
      sum_x += xx;
      sum_y += yy;
      for (int ny = yy - 1; ny <= yy + 1; ny++) for (int nx = xx - 1; nx <= xx + 1; nx++) {
        if (ny < TOP || ny >= BOTTOM || nx < 0 || nx >= W) continue;
        const int j = ny * W + nx;
        if (at(last, ny, nx) == VEHICLE && vehicle_at[j] < 0) { vehicle_at[j] = (int16_t)vehicle_count; near_pixels[end++] = j; }
      }
    }
    Vehicle *o = &vehicles[vehicle_count++];
    o->n = end - start;
    o->x = sum_x / o->n;
    o->y = sum_y / o->n;
  }
  /* pixels round them go to the nearest one */
  static const int dy[4] = {-1, 1, 0, 0}, dx[4] = {0, 0, -1, 1};
  memset(distance, 255, sizeof distance);
  for (int i = 0; i < end; i++) distance[near_pixels[i]] = 0;
  for (int h = 0; h < end; h++) {
    const int i = near_pixels[h];
    if (distance[i] >= REACH) continue;
    for (int d = 0; d < 4; d++) {
      const int ny = i / W + dy[d], nx = i % W + dx[d], j = ny * W + nx;
      if (ny < TOP || ny >= BOTTOM || nx < 0 || nx >= W || vehicle_at[j] >= 0) continue;
      vehicle_at[j] = vehicle_at[i];
      distance[j] = (uint8_t)(distance[i] + 1);
      near_pixels[end++] = j;
    }
  }
  return end;
}

static void follow(int t, int a, int near_count) {   /* vehicle a back through the maps, and on to map t */
  static int32_t pixels[H * W];
  Vehicle *o = &vehicles[a];
  int n = 0, x0 = 999, x1 = 0, y0 = 999, y1 = 0;
  for (int k = 0; k < near_count; k++) {
    const int i = near_pixels[k], y = i / W, x = i % W;
    if (vehicle_at[i] != a) continue;
    pixels[n++] = i;
    if (distance[i]) continue;
    if (x < x0) x0 = x;
    if (x > x1) x1 = x;
    if (y < y0) y0 = y;
    if (y > y1) y1 = y;
  }
  o->radius = ((x1 - x0) + (y1 - y0)) * 0.25 + 1.0;
  o->back[0] = (Track){0, 0, 0};

  const int back = t - 1 < FOLLOWED ? t - 1 : FOLLOWED, line = t - 1 < LINE ? t - 1 : LINE;
  double ahead[3] = {0, 0, 0};   /* the vehicle's own next step */
  if (o->n >= SMALLEST) {
    const float *narrow = blurred[0][(t - 1) % BLURRED], *wide = blurred[1][(t - 1) % BLURRED];
    /* sums for a weighted straight line through its own motion */
    double camera[2] = {0, 0}, s0 = 1, s1 = 0, s2 = 0, m0[3] = {0}, m1[3] = {0}, weight = 1;
    Track d = {0, 0, 0}, step = {0, 0, 0};
    for (int j = 1; j <= back; j++) {
      const Motion *m = &motion[t - j];
      const double cx = camera_x(m, o->y), cy = camera_y(m, o->x);
      d.x += -cx + step.x;
      d.y += -cy + step.y;
      d.grow += step.grow;
      camera[0] -= cx;
      camera[1] -= cy;
      if (j <= 2) d = fit_track(wide, blurred[1][(t - 1 - j) % BLURRED], pixels, n, o, d, 4);
      d = fit_track(narrow, blurred[0][(t - 1 - j) % BLURRED], pixels, n, o, d, 3);
      o->back[j] = d;
      step = (Track){d.grow / j, (d.x - camera[0]) / j, (d.y - camera[1]) / j};
      if (j > line) continue;
      const double own[3] = {d.grow, d.x - camera[0], d.y - camera[1]};
      weight *= 0.7;
      s0 += weight;
      s1 += weight * j;
      s2 += weight * j * j;
      for (int c = 0; c < 3; c++) { m0[c] += weight * own[c]; m1[c] += weight * j * own[c]; }
    }
    if (line >= 1) for (int c = 0; c < 3; c++) {
      const double slope = (s0 * m1[c] - s1 * m0[c]) / (s0 * s2 - s1 * s1), start = (m0[c] - slope * s1) / s0;
      ahead[c] = start - slope;
    }
  } else for (int j = 1; j <= back; j++) {   /* too small: as if it stood still */
    const Motion *m = &motion[t - j];
    o->back[j] = (Track){0, o->back[j - 1].x - camera_x(m, o->y), o->back[j - 1].y - camera_y(m, o->x)};
  }
  o->now = (Track){ahead[0], ahead[1] + camera_x(&motion[t], o->y), ahead[2] + camera_y(&motion[t], o->x)};
}

static void expect_vehicles(int t) {   /* fills vehicle_at (from here on for map t) and expected */
  static int16_t before[H * W];
  const int line = t - 1 < LINE ? t - 1 : LINE;
  memcpy(before, vehicle_at, sizeof before);
  memset(expected, 0, sizeof expected);
  for (int i = 0; i < H * W; i++) vehicle_at[i] = -1;
  for (int y = TOP; y < BOTTOM; y++) for (int x = 0; x < W; x++) {
    const int i = y * W + x;
    int a = before[i];
    if (a < 0) continue;
    Place p;
    for (int g = 0; g < 2; g++) {   /* the pixel's vehicle is the nearest one once that has moved */
      const Vehicle *o = &vehicles[a];
      double v = o->y + last_dy(o, y), u = o->x + last_dx(o, x);
      place_at(v, u, &p);
      v = p.i / W + p.fy;
      u = p.i % W + p.fx;
      const int b = before[(int)(v + 0.5) * W + (int)(u + 0.5)];
      if (b < 0 || b == a) break;
      a = b;
    }
    const Vehicle *o = &vehicles[a];
    const double dy = last_dy(o, y), dx = last_dx(o, x);
    double sum = 0, weight = 1, weights = 0;
    for (int j = 0; j <= line; j++, weight *= 0.6) {
      track_place(o, &o->back[j], dy, dx, &p);
      const uint8_t *m = map_of(t - 1 - j) + bordered(p.i);
      sum += weight * between(m[0] == VEHICLE, m[1] == VEHICLE, m[PW] == VEHICLE, m[PW + 1] == VEHICLE, &p);
      weights += weight;
    }
    vehicle_at[i] = (int16_t)a;
    expected[i] = (uint8_t)(sum / weights * 255.0 + 0.5);
  }
}

static void draw_vehicles(int t) {   /* expected_map: also fills the road behind the old places, with the nearest other class */
  static const int dy[4] = {0, 0, -1, 1}, dx[4] = {-1, 1, 0, 0};
  const uint8_t *last = map_of(t - 1);
  uint8_t *out = expected_map[t % KEPT];
  for (int y = TOP; y < BOTTOM; y++) for (int x = 0; x < W; x++) {
    uint8_t *o = out + y * PW + x;
    if (expected[y * W + x] >= 128) { *o = VEHICLE; continue; }
    if (at(last, y, x) != VEHICLE) continue;
    *o = ROAD;
    for (int d = 1, found = 0; d < 32 && !found; d++) for (int e = 0; e < 4; e++) {
      const int ny = y + dy[e] * d, nx = x + dx[e] * d;
      if (ny < 0 || ny >= H || nx < 0 || nx >= W || at(last, ny, nx) == VEHICLE) continue;
      *o = (uint8_t)at(last, ny, nx);
      found = 1;
      break;
    }
  }
}

/* ---- the correction while a map is decoded */

static double seen_M[MOST_VEHICLES][3][3], seen_g[MOST_VEHICLES][3];   /* sums over the rows seen */
static Track off[MOST_VEHICLES];                                       /* how far each vehicle is off its place */
static uint8_t corrected[2][W];                                        /* `expected`, corrected, for the next row and the one below it */

static void correct_vehicles(int y, const uint8_t *now) {   /* rows above y are decoded */
  if (y - 1 > TOP + 1 && y - 1 < BOTTOM - 2) {
    const int r = y - 1;
    int touched[MOST_VEHICLES] = {0};
    for (int x = 1; x < W - 1; x++) {
      const int i = r * W + x, a = vehicle_at[i];
      if (a < 0) continue;
      const Vehicle *o = &vehicles[a];
      const double gx = (expected[i + 1] - expected[i - 1]) / 510.0, gy = (expected[i + W] - expected[i - W]) / 510.0;
      if (gx == 0 && gy == 0) continue;
      const double e = (at(now, r, x) == VEHICLE) - expected[i] / 255.0;
      const double px = x - o->x - o->now.x, py = r - o->y - o->now.y, g[3] = {(gx * px + gy * py) / o->radius, gx, gy};
      touched[a] = 1;
      for (int p = 0; p < 3; p++) {
        for (int q = 0; q < 3; q++) seen_M[a][p][q] += g[p] * g[q];
        seen_g[a][p] += g[p] * e;
      }
    }
    for (int a = 0; a < vehicle_count; a++) if (touched[a]) {
      double M[3][4], d[3];
      for (int p = 0; p < 3; p++) {
        for (int q = 0; q < 3; q++) M[p][q] = seen_M[a][p][q];
        M[p][p] += 1;
        M[p][3] = seen_g[a][p];
      }
      solve3(M, d);
      off[a] = (Track){d[0] / vehicles[a].radius, d[1], d[2]};
    }
  }
  for (int k = 0; k < 2; k++) {
    const int r = y + k;
    memset(corrected[k], 0, W);
    if (r < TOP || r >= BOTTOM) continue;
    for (int x = 0; x < W; x++) {
      const int a = vehicle_at[r * W + x];
      if (a < 0) continue;
      const Vehicle *o = &vehicles[a];
      const double px = x - o->x - o->now.x, py = r - o->y - o->now.y;
      Place p;
      place_at(r + off[a].grow * py + off[a].y, x + off[a].grow * px + off[a].x, &p);
      const uint8_t *e = expected + p.i;
      corrected[k][x] = (uint8_t)(between(e[0], e[1], e[W], e[W + 1], &p) + 0.5);
    }
  }
}

/* ---- before each map, and at the start */

static void vehicles_begin(int t) {   /* before map t */
  const uint8_t *last = map_of(t - 1);
  copy_map(expected_map[t % KEPT], t ? moved[t % KEPT] : last);
  memset(seen_M, 0, sizeof seen_M);
  memset(seen_g, 0, sizeof seen_g);
  memset(off, 0, sizeof off);
  if (t == 0) {
    for (int i = 0; i < H * W; i++) vehicle_at[i] = -1;
    return;
  }
  blur_vehicles(last, blurred[0][(t - 1) % BLURRED], 2);
  blur_vehicles(last, blurred[1][(t - 1) % BLURRED], 10);
  const int n = find_vehicles(last);
  for (int a = 0; a < vehicle_count; a++) follow(t, a, n);
  expect_vehicles(t);
  draw_vehicles(t);
}
static void open_vehicles(void) {
  for (int i = 0; i < KEPT; i++) expected_map[i] = new_map(OUTSIDE);
  for (int j = 0; j < 2; j++) for (int i = 0; i < BLURRED; i++) blurred[j][i] = alloc_zeroed(sizeof(float) * H * W);
}
#endif

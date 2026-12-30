/* The lane lines, drawn by the decoder itself. The archive holds the road (here flat and straight, with a constant tilt, and
   where its five lines run); a camera is driven over it, corrected again and again against the maps as they are decoded.
   Out of it come two pictures per map: lines (where a lane marking should be, 0..19) and side (how far a pixel is from the edge
   of the road, 0..192); and a third way to move the last map: over this road in three dimensions.
   Whole numbers for everything that is searched or learned; for the rest + - * / on doubles only, and always in this order.
   Lengths are metres, but mm and thousandths of a degree in the camera's numbers. */
#ifndef ROAD_H
#define ROAD_H
#include "motion.h"

enum { LANE_LINES = 5,        /* 0 left edge, 1..3 dashed, 4 right edge. The road's own line is number 2 */
       LINES = 7,             /* and 5, 6: the borders of the road */
       BAND = 3,              /* rows fitted and drawn at a time while a map is decoded, */
       FIRST_BAND = 150,      /* from this row on */
       MOST_STEPS = 2048 };
#define MILLIDEGREE 1.7453292519943295e-05
#define DEGREE 0.017453292519943295
#define FAR_AHEAD 36.0        /* from here on a dashed line is just a line */
static const int DASHED[LINES] = {0, 1, 1, 1, 0, 0, 0};

static inline double own_sin(double x) {
  const double q = x * x;
  return x * (1.0 + q * (-0.16666666666666666 + q * (0.008333333333333333 + q * (-0.0001984126984126984
      + q * (2.7557319223985893e-06 + q * (-2.505210838544172e-08 + q * (1.6059043836821613e-10
      + q * (-7.647163731819816e-13 + q * 2.8114572543455206e-15))))))));
}
static inline double own_cos(double x) {
  const double q = x * x;
  return 1.0 + q * (-0.5 + q * (0.041666666666666664 + q * (-0.001388888888888889 + q * (2.48015873015873e-05
      + q * (-2.755731922398589e-07 + q * (2.08767569878681e-09 + q * (-1.1470745597729725e-11 + q * 4.779477332387385e-14)))))));
}

/* ---- the road, one value a metre. Table i holds what lies start + i metres along it */

/* sine and cosine of the heading; tilt: tangent of the bank; the lines' distance from line 2 */
enum { HEADING, EAST, NORTH, HEIGHT, SINE, COSINE, TILT, SLOPE, BANK, LINE0, LINE1, LINE2, LINE3, LINE4, TABLES };
static struct {
  double focal, middle_x, middle_y, camera_height, line_width, line_blur;   /* a line is line_width + line_blur / distance pixels wide */
  int64_t start;
  int n;
  double *table[TABLES];
  /* the distances ahead at which lines are drawn, borders are drawn, and lines are fitted */
  int near_steps, border_steps, fit_steps;
  double near_at[MOST_STEPS], border_at[MOST_STEPS], fit_at[MOST_STEPS];
} road;

static inline double road_at(int table, double s) {   /* straight between the metres; held at both ends */
  const double *t = road.table[table], u = s - (double)road.start, whole = floor(u);
  double part = u - whole;
  int64_t i = (int64_t)whole;
  if (whole < 0.0) { i = 0; part = 0.0; }
  else if (whole >= (double)(road.n - 1)) { i = road.n - 2; part = 1.0; }
  return t[i] + part * (t[i + 1] - t[i]);
}

/* ---- the camera: metres along the road and to the right of its line in mm; turned right, down and round in millidegrees */

enum { ALONG, ASIDE, YAW, PITCH, ROLL, CAMERA };
typedef struct {
  double s, cos_h, sin_h, east, north, height;   /* the road below it */
  double px, pz;                                 /* the camera from there */
  double M[3][3];                                /* right, down, ahead */
} Camera;

static Camera make_camera(const int *c) {
  Camera K;
  K.s = (double)c[ALONG] / 1000.0;
  const double heading = road_at(HEADING, K.s);
  K.cos_h = own_cos(heading);
  K.sin_h = own_sin(heading);
  K.east = road_at(EAST, K.s);
  K.north = road_at(NORTH, K.s);
  K.height = road_at(HEIGHT, K.s);
  K.px = (double)c[ASIDE] / 1000.0;
  K.pz = road.camera_height - K.px * road_at(TILT, K.s);
  const double yaw = (double)c[YAW] * MILLIDEGREE;
  const double pitch = road_at(SLOPE, K.s) * DEGREE + (double)c[PITCH] * MILLIDEGREE;
  const double roll = road_at(BANK, K.s) * DEGREE + (double)c[ROLL] * MILLIDEGREE;
  const double sy = own_sin(yaw), cy = own_cos(yaw), sp = own_sin(pitch), cp = own_cos(pitch), sr = own_sin(roll), cr = own_cos(roll);
  const double right[3] = {cy, -sy, 0.0}, down[3] = {-sy * sp, -cy * sp, -cp}, ahead[3] = {sy * cp, cy * cp, -sp};
  for (int j = 0; j < 3; j++) {
    K.M[0][j] = right[j] * cr + down[j] * sr;
    K.M[1][j] = -right[j] * sr + down[j] * cr;
    K.M[2][j] = ahead[j];
  }
  return K;
}
/* a point of the world, from the road below the camera -> pixel (u, v), distance. 0: behind the camera */
static inline int to_picture(const Camera *K, double gx, double gy, double gz, double *u, double *v, double *z) {
  const double dx = (K->cos_h * gx - K->sin_h * gy) - K->px, dy = K->sin_h * gx + K->cos_h * gy, dz = gz - K->pz;
  const double a = K->M[0][0] * dx + K->M[0][1] * dy + K->M[0][2] * dz;
  const double b = K->M[1][0] * dx + K->M[1][1] * dy + K->M[1][2] * dz;
  *z = K->M[2][0] * dx + K->M[2][1] * dy + K->M[2][2] * dz;
  const int ok = *z > 0.5;
  const double d = ok ? *z : 1.0;
  *u = road.middle_x + road.focal * a / d;
  *v = road.middle_y + road.focal * b / d;
  return ok;
}
/* a point s metres along the road and o to the right of its line, from the road below the camera */
static inline void road_point(const Camera *K, double s, double o, double *gx, double *gy, double *gz) {
  *gx = (road_at(EAST, s) + o * road_at(COSINE, s)) - K->east;
  *gy = (road_at(NORTH, s) - o * road_at(SINE, s)) - K->north;
  *gz = (road_at(HEIGHT, s) - o * road_at(TILT, s)) - K->height;
}

/* ---- what is learned from map to map: whole numbers, moved a part of the way each time */

enum { NODES = 10 };
static const double node_at[NODES] = {5.0, 6.5, 8.0, 10.0, 12.5, 16.0, 21.0, 28.0, 40.0, 65.0};   /* metres ahead */
static int64_t aside_learned[LINES][NODES], width_learned[LANE_LINES][NODES];   /* sixteenths of a pixel */
static int64_t border_out[2];                                                   /* mm: the road's borders beyond lines 0 and 4 */

static inline double learned_at(const int64_t *t, double a) {
  if (a <= node_at[0]) return (double)t[0] / 16.0;
  if (a >= node_at[NODES - 1]) return (double)t[NODES - 1] / 16.0;
  int i = 0;
  while (a >= node_at[i + 1]) i++;
  const double f = (a - node_at[i]) / (node_at[i + 1] - node_at[i]), v0 = (double)t[i] / 16.0, v1 = (double)t[i + 1] / 16.0;
  return v0 + f * (v1 - v0);
}
static inline int nearest_node(double a) {
  int i = 0;
  while (i + 1 < NODES && a >= 0.5 * (node_at[i] + node_at[i + 1])) i++;
  return i;
}

/* where a line is, `ahead` metres further */
static inline int project_line(const Camera *K, int line, double ahead, double *u, double *v, double *z) {
  const double s = K->s + ahead;
  const double o = line == 5 ? road_at(LINE0, s) - (double)border_out[0] / 1000.0
      : line == 6 ? road_at(LINE4, s) + (double)border_out[1] / 1000.0
      : line != 2 ? road_at(LINE0 + line, s) : 0.0;
  double gx, gy, gz;
  road_point(K, s, o, &gx, &gy, &gz);
  return to_picture(K, gx, gy, gz, u, v, z);
}

/* ---- drawing */

/* 0 no line; else how near to its middle, in four steps: 1..4 an unbroken line, 5..8 a dashed one; 19 a dashed one far ahead */
static uint8_t lines[H * W];
static uint8_t side[H * W];     /* 0 no road in this row; else 1 + band of distance * 24 + (nearer border: 0 left, 1 right) * 12 + how far from it */
typedef struct { uint8_t there, near; double x, half, ahead; } Drawn;
static Drawn drawn[LINES][H];   /* where a line went through a row, to learn from later. near: not one of value 19 */

static int border_steps(double d) {   /* pixels inside the road -> 0..11 */
  static const double limit[5] = {1.0, 2.0, 4.0, 8.0, 16.0};
  if (d >= 0.0) {
    for (int i = 4; i >= 0; i--) if (d >= limit[i]) return 4 - i;
    return 5;
  }
  for (int i = 4; i >= 0; i--) if (d < -limit[i]) return 7 + i;
  return 6;
}
static void draw_road(const Camera *K, int r0, int r1) {   /* rows r0 .. r1 - 1 */
  static double least[H * W], u[MOST_STEPS], v[MOST_STEPS], half[MOST_STEPS];
  static int ok[MOST_STEPS];
  if (r1 > H) r1 = H;
  for (int i = 0; i < (r1 - r0) * W; i++) least[i] = 1e9;
  memset(lines + r0 * W, 0, (size_t)(r1 - r0) * W);
  for (int k = 0; k < LINES; k++) for (int r = r0; r < r1; r++) drawn[k][r].there = 0;

  for (int k = 0; k < LINES; k++) {
    const int is_border = k >= LANE_LINES, n = is_border ? road.border_steps : road.near_steps;
    const double *ahead = is_border ? road.border_at : road.near_at;
    for (int j = 0; j < n; j++) {
      double z;
      ok[j] = project_line(K, k, ahead[j], &u[j], &v[j], &z);
      half[j] = 0.5 * (road.line_width + road.line_blur / (ok[j] ? z : 1.0));
    }
    for (int j = 0; j + 1 < n; j++) {   /* a straight piece from each step to the next */
      if (!ok[j] || !ok[j + 1]) continue;
      const double low = v[j] < v[j + 1] ? v[j] : v[j + 1], high = v[j] < v[j + 1] ? v[j + 1] : v[j];
      double from = ceil(low - 0.5), to = ceil(high - 0.5) - 1.0;
      if (from < (double)r0) from = (double)r0;
      if (to >= (double)r1) to = (double)(r1 - 1);
      if (from > to) continue;
      for (int r = (int)from; r <= (int)to; r++) {
        const double t = (((double)r + 0.5) - v[j]) / (v[j + 1] - v[j]);
        const double a = ahead[j] + t * (ahead[j + 1] - ahead[j]);
        const double x = u[j] + t * (u[j + 1] - u[j]) + learned_at(aside_learned[k], a);
        const int far = DASHED[k] && a >= FAR_AHEAD;
        double hw = is_border ? 0.0 : half[j] + t * (half[j + 1] - half[j]) + 0.5 * learned_at(width_learned[k], a);
        if (!is_border && hw < 0.25) hw = 0.25;
        Drawn *d = &drawn[k][r];
        if (!d->there || a < d->ahead) *d = (Drawn){1, (uint8_t)!far, x, hw, a};
        if (is_border) continue;

        double left = floor(x - hw - 3.0), right = floor(x + hw + 3.0);
        if (left < 0.0) left = 0.0;
        if (right > (double)(W - 1)) right = (double)(W - 1);
        if (left > right) continue;
        double *l = least + (size_t)(r - r0) * W;
        uint8_t *o = lines + (size_t)r * W;
        for (int c = (int)left; c <= (int)right; c++) {
          const double e = fabs(((double)c + 0.5) - x) - hw;   /* pixels outside the line */
          if (e >= l[c]) continue;
          const int step = e < -0.5 ? 1 : e < 0.5 ? 2 : e < 1.5 ? 3 : e < 2.5 ? 4 : 0;
          l[c] = e;
          o[c] = (uint8_t)(!step ? 0 : far ? 19 : DASHED[k] ? 4 + step : step);
        }
      }
    }
  }

  static const double bands[7] = {8.0, 12.0, 18.0, 27.0, 40.0, 60.0, 100.0};
  for (int r = r0; r < r1; r++) {
    uint8_t *o = side + (size_t)r * W;
    const Drawn *left = &drawn[LANE_LINES][r], *right = &drawn[LANE_LINES + 1][r];
    if (!left->there && !right->there) { memset(o, 0, W); continue; }
    const double a = left->there && right->there ? 0.5 * (left->ahead + right->ahead) : left->there ? left->ahead : right->ahead;
    int band = 0;
    while (band < 7 && a >= bands[band]) band++;
    for (int c = 0; c < W; c++) {
      const double x = (double)c + 0.5, dl = left->there ? x - left->x : 1e9, dr = right->there ? right->x - x : 1e9;
      const int nearer = fabs(dl) <= fabs(dr) ? 0 : 1;
      o[c] = (uint8_t)(1 + band * 24 + nearer * 12 + border_steps(nearer ? dr : dl));
    }
  }
}

/* ---- finding the camera: the one from which most points of the lines fall on lane markings. A search in ever smaller steps,
   held to a first guess */

enum { NOT_NEAR = 7 };
static uint8_t lane_distance[H * W];   /* columns to the nearest lane marking in the row, up to 6; else NOT_NEAR */

static void lane_distances(const uint8_t *row, uint8_t *out) {
  uint8_t p[W + 2 * 32];
  memset(p, 0, sizeof p);
  for (int x = 0; x < W; x++) p[32 + x] = row[x] == LANE ? 255 : 0;
  for (int x = 0; x < W; x += 32) {
    __m256i d = _mm256_set1_epi8(NOT_NEAR);
    for (int e = NOT_NEAR - 1; e >= 0; e--) {   /* the nearest is written last */
      const __m256i there = _mm256_or_si256(_mm256_loadu_si256((const __m256i *)(p + 32 + x - e)),
          _mm256_loadu_si256((const __m256i *)(p + 32 + x + e)));
      d = _mm256_blendv_epi8(d, _mm256_set1_epi8((char)e), there);
    }
    _mm256_storeu_si256((__m256i *)(out + x), d);
  }
}
static int64_t count_hits(const Camera *K, int rows) {
  static const int points[NOT_NEAR + 1] = {10, 8, 6, 4, 3, 2, 1, 0};
  int64_t sum = 0;
  for (int k = 0; k < LANE_LINES; k++) for (int j = 0; j < road.fit_steps; j++) {
    double u, v, z;
    if (!project_line(K, k, road.fit_at[j], &u, &v, &z)) continue;
    if (v >= (double)FIRST_BAND && v < (double)rows && u >= 0.0 && u < (double)W)
        sum += points[lane_distance[(size_t)(int)floor(v) * W + (int)floor(u)]];
  }
  return sum;
}
static int resting[CAMERA];   /* the camera's usual angles */
static double camera_worth(const int *c, const int *guess, int rows, double hold) {
  static const int step[CAMERA] = {300, 100, 150, 150, 400}, wide[CAMERA] = {0, 0, 800, 700, 2500};
  double from_guess = 0.0, from_rest = 0.0;
  for (int i = 0; i < CAMERA; i++) {
    const double e = (double)(c[i] - guess[i]) / (double)step[i];
    from_guess = from_guess + e * e;
  }
  for (int i = YAW; i < CAMERA; i++) {
    const double e = (double)(c[i] - resting[i]) / (double)wide[i];
    from_rest = from_rest + e * e;
  }
  const Camera K = make_camera(c);
  return (double)count_hits(&K, rows) - hold * from_guess - 5.0 * from_rest;
}
static double fit_camera(int *c, const int *guess, int rows, double hold) {   /* betters c, returns its worth */
  static const int steps[CAMERA][6] = {{1200, 600, 300, 150, 80, 40}, {400, 200, 100, 50, 25, 12}, {400, 200, 100, 50, 25, 12},
      {200, 100, 50, 25, 12, 6}, {1000, 500, 250, 120, 60, 30}};
  double best = camera_worth(c, guess, rows, hold);
  for (int level = 0; level < 6; level++) for (int i = 0; i < CAMERA; i++) for (int times = 0; times < 3; times++) {
    int better = 0;
    for (int sign = 1; sign >= -1 && !better; sign -= 2) {
      int e[CAMERA];
      memcpy(e, c, sizeof e);
      e[i] += sign * steps[i][level];
      const double w = camera_worth(e, guess, rows, hold);
      if (w > best) {
        best = w;
        memcpy(c, e, sizeof e);
        better = 1;
      }
    }
    if (!better) break;
  }
  return best;
}
static void fit_from_seven(int *out, const int *guess) {   /* for a whole map */
  static const int starts[7][CAMERA] = {{0}, {0, 500}, {0, -500}, {0, 0, 800}, {0, 0, -800}, {0, 0, 0, 0, 1500}, {0, 0, 0, 0, -1500}};
  double best = 0;
  for (int s = 0; s < 7; s++) {
    int c[CAMERA];
    for (int i = 0; i < CAMERA; i++) c[i] = guess[i] + starts[s][i];
    const double w = fit_camera(c, guess, H, 5.0);
    if (s == 0 || w > best) {
      best = w;
      memcpy(out, c, sizeof c);
    }
  }
}

/* ---- learning from the last map: the lines as drawn against the markings as decoded */

static inline int sixteenths(double v) {   /* held within 6 pixels */
  if (v > 6.0) v = 6.0;
  if (v < -6.0) v = -6.0;
  return (int)floor(v * 16.0 + 0.5);
}
typedef struct { int64_t sum, n; } Mean;
static void add(Mean *m, int64_t v) { m->sum += v; m->n++; }
static void learn_from(int64_t *to, const Mean *m, int part) { if (m->n >= 4) *to += floor_div(floor_div(m->sum, m->n), part); }

static void learn_lines(const uint8_t *last) {
  Mean aside[LINES][NODES] = {{{0, 0}}}, width[LANE_LINES][NODES] = {{{0, 0}}}, out[2] = {{0, 0}};
  int from[W], to[W], borders[2][W];   /* the row's runs of lane marking; where the road begins and where it ends */
  for (int r = 150; r < 300; r++) {
    const uint8_t *row = last + r * PW;
    int runs = 0, n[2] = {0, 0};
    for (int x = 0; x < W; x++) {
      if (row[x] == LANE && (x == 0 || row[x - 1] != LANE)) {
        int e = x;
        while (e < W && row[e] == LANE) e++;
        from[runs] = x;
        to[runs++] = e;
      }
      if (x > 0 && row[x - 1] == BEYOND && row[x] <= LANE) borders[0][n[0]++] = x;
      if (x > 0 && row[x - 1] <= LANE && row[x] == BEYOND) borders[1][n[1]++] = x;
    }
    for (int k = 0; k < LANE_LINES; k++) {
      const Drawn *d = &drawn[k][r];
      if (!d->there || d->x - d->half - 1.0 < 0.0 || d->x + d->half + 1.0 > (double)W) continue;
      /* the nearest run, if no other line is nearer to it */
      int i = -1;
      double least = 1e9, middle = 0;
      for (int j = 0; j < runs; j++) {
        const double m = 0.5 * (double)(from[j] + to[j]), e = fabs(m - d->x);
        if (e < least) { least = e; i = j; middle = m; }
      }
      int mine = i >= 0 && least <= d->half + 5.0;
      for (int o = 0; mine && o < LANE_LINES; o++) if (o != k && drawn[o][r].there && fabs(middle - drawn[o][r].x) < least) mine = 0;
      if (!mine || !d->near) continue;
      const int b = nearest_node(d->ahead);
      add(&aside[k][b], sixteenths(middle - d->x));
      add(&width[k][b], sixteenths((double)(to[i] - from[i]) - 2.0 * d->half));
    }
    for (int s = 0; s < 2; s++) {
      const Drawn *d = &drawn[LANE_LINES + s][r];
      if (!d->there) continue;
      int i = -1;
      double least = 1e9;
      for (int j = 0; j < n[s]; j++) {
        const double e = fabs((double)borders[s][j] - d->x);
        if (e < least) { least = e; i = j; }
      }
      if (i < 0 || least > 12.0) continue;
      const double off = (double)borders[s][i] - d->x;
      add(&aside[LANE_LINES + s][nearest_node(d->ahead)], sixteenths(off));
      if (d->ahead >= 12.0 && d->ahead < 45.0) {   /* the same in metres on the road, outwards */
        double m = off * d->ahead / road.focal;
        if (!s) m = -m;
        if (m > 1.5) m = 1.5;
        if (m < -1.5) m = -1.5;
        add(&out[s], (int64_t)floor(m * 1000.0 + 0.5));
      }
    }
  }
  for (int k = 0; k < LINES; k++) for (int b = 0; b < NODES; b++) {
    learn_from(&aside_learned[k][b], &aside[k][b], 3);
    if (k < LANE_LINES) learn_from(&width_learned[k][b], &width[k][b], 4);
  }
  for (int s = 0; s < 2; s++) learn_from(&border_out[s], &out[s], 4);
}

/* ---- from map to map */

static int first_camera[CAMERA], camera_now[CAMERA];
static int guessed[MAPS][CAMERA], fitted[MAPS][CAMERA];   /* before a map is decoded, and after */
static int64_t step_length;                               /* the first motion number times this: thousandths of a mm along the road */
static int markings_before;                               /* pixels of lane marking at the last fit */

static void guess_camera(int t, int forward, int down, int *c) {   /* the last one, moved on by the map's first and third motion numbers */
  memcpy(c, t ? fitted[t - 1] : first_camera, sizeof first_camera);
  if (t == 0) return;
  int64_t step = forward > 0 ? ((int64_t)forward * step_length + 500) / 1000 : 0;
  if (step > 8000) step = 8000;
  const double slope = road_at(SLOPE, (double)(c[ALONG] + step) / 1000.0) - road_at(SLOPE, (double)c[ALONG] / 1000.0);
  const double pitch = -((double)down * 0.16) / road.focal / MILLIDEGREE - slope * 1000.0;
  c[ALONG] += (int)step;
  c[PITCH] += (int)floor(pitch + 0.5);
}
enum { AHEAD = BAND + 4 };   /* each band is drawn with some rows more, which are looked at from above. The next band draws them again */
static void road_begin(int t, const uint8_t *last, int forward, int down) {
  if (t) {
    for (int y = 0; y < H; y++) lane_distances(last + y * PW, lane_distance + y * W);
    fit_from_seven(fitted[t - 1], guessed[t - 1]);
    learn_lines(last);
  }
  guess_camera(t, forward, down, guessed[t]);
  memcpy(camera_now, guessed[t], sizeof camera_now);
  markings_before = 0;
  memset(lines, 0, sizeof lines);
  memset(side, 0, sizeof side);
  const Camera K = make_camera(camera_now);
  draw_road(&K, 0, FIRST_BAND + AHEAD);
}
/* rows above y are decoded. At the start of a band: fit again if there is more to fit to, and draw it */
static void road_row(int t, int y, const uint8_t *now) {
  if (y < FIRST_BAND || (y - FIRST_BAND) % BAND) return;
  int n = 0;
  for (int r = FIRST_BAND; r < y; r++) for (int x = 0; x < W; x++) n += now[r * PW + x] == LANE;
  if (n >= 12 && n > markings_before) {
    for (int r = 0; r < y; r++) lane_distances(now + r * PW, lane_distance + r * W);
    memset(lane_distance + y * W, NOT_NEAR, (size_t)(H - y) * W);
    fit_camera(camera_now, guessed[t], y, 10.0);
    markings_before = n;
  }
  const Camera K = make_camera(camera_now);
  draw_road(&K, y, y + AHEAD);
}

/* ---- the last map seen from the new camera, over the road in three dimensions */

typedef struct { float x, y; } Source;
static Source source[H * W];   /* where a pixel was in the last map; y < 0: not known (above the road, or outside the last map) */

/* how high the ray is above the road after `far`; and the place on the road below */
static inline double above_road(const Camera *K, const double *ray, double far, double *s, double *o, double *ahead) {
  const double lx = K->px + far * ray[0], ly = far * ray[1], gz = K->pz + far * ray[2];
  const double x = K->east + (K->cos_h * lx + K->sin_h * ly), y = K->north + (-K->sin_h * lx + K->cos_h * ly);
  double q = K->s + ly;
  for (int i = 0; i < 3; i++) q = q + ((x - road_at(EAST, q)) * road_at(SINE, q) + (y - road_at(NORTH, q)) * road_at(COSINE, q));
  *s = q;
  *o = (x - road_at(EAST, q)) * road_at(COSINE, q) - (y - road_at(NORTH, q)) * road_at(SINE, q);
  *ahead = ly;
  return gz - ((road_at(HEIGHT, q) - *o * road_at(TILT, q)) - K->height);
}
static double held_far(double far) { return far < 0.5 ? 0.5 : far > 400.0 ? 400.0 : far; }

static void find_sources(int t) {
  const Camera now = make_camera(guessed[t]), then = make_camera(fitted[t - 1]);
  for (int i = 0; i < H * W; i++) source[i] = (Source){0.0f, -1.0f};
  for (int r = 130; r < H; r++) for (int c = 0; c < W; c++) {
    const double a = ((double)c + 0.5 - road.middle_x) / road.focal, b = ((double)r + 0.5 - road.middle_y) / road.focal;
    double ray[3];
    for (int j = 0; j < 3; j++) ray[j] = now.M[0][j] * a + now.M[1][j] * b + now.M[2][j];
    if (!(ray[2] < -0.0001)) continue;
    /* where it meets the road: from a flat one on, a few steps along the secant */
    const double fall = ray[2] < -0.001 ? ray[2] : -0.001;
    double s, o, ahead, far0 = -now.pz / fall;
    if (far0 > 300.0) far0 = 300.0;
    double h0 = above_road(&now, ray, far0, &s, &o, &ahead), far1 = held_far(far0 - h0 / fall);
    double h1 = above_road(&now, ray, far1, &s, &o, &ahead);
    for (int i = 0; i < 6 && fabs(h1) >= 0.002; i++) {
      const double d = h1 - h0, far2 = held_far(fabs(d) > 1e-9 ? far1 - h1 * (far1 - far0) / d : far1);
      far0 = far1;
      h0 = h1;
      far1 = far2;
      h1 = above_road(&now, ray, far1, &s, &o, &ahead);
    }
    if (!(fabs(h1) < 0.01 && ahead > 1.0 && ahead < 250.0)) continue;
    double gx, gy, gz, u, v, z;
    road_point(&then, s, o, &gx, &gy, &gz);
    if (!to_picture(&then, gx, gy, gz, &u, &v, &z)) continue;
    if (u >= 0.0 && u < (double)W && v >= 0.0 && v < (double)H) source[r * W + c] = (Source){(float)u, (float)v};
  }
}

/* instead of a class: no place in the last map; or a vehicle or our own car was in front of the road there */
enum { NOT_KNOWN = 7, HIDDEN_ROAD = 6 };
static uint8_t *over_hills[KEPT];          /* bordered: the last map moved this way. Vehicles and our own car don't move with the road: not known */
static uint8_t lane_over_hills[H * W];     /* how much lane marking it was, 0..15 */

static void move_over_hills(int k) {
  uint8_t *out = over_hills[k % KEPT];
  const uint8_t *last = map_of(k - 1);
  memset(out - ORIGIN, NOT_KNOWN, BORDERED);
  memset(lane_over_hills, 0, sizeof lane_over_hills);
  if (k == 0) return;
  find_sources(k);
  for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
    const int i = y * W + x;
    if (at(last, y, x) > BEYOND || source[i].y < 0) continue;
    const double v = source[i].y, u = source[i].x;
    const int c = at(last, (int)v < H ? (int)v : H - 1, (int)u < W ? (int)u : W - 1);
    out[y * PW + x] = (uint8_t)(c > BEYOND ? HIDDEN_ROAD : c);
    /* the four pixels round the place */
    double pv = v - 0.5, pu = u - 0.5;
    pv = pv < 0 ? 0 : pv > H - 1.001 ? H - 1.001 : pv;
    pu = pu < 0 ? 0 : pu > W - 1.001 ? W - 1.001 : pu;
    const int iy = (int)pv, ix = (int)pu;
    const float fy = (float)(pv - iy), fx = (float)(pu - ix), part[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
    const int four[4] = {at(last, iy, ix), at(last, iy, ix + 1), at(last, iy + 1, ix), at(last, iy + 1, ix + 1)};
    float lane = 0;
    for (int j = 0; j < 4; j++) if (four[j] == LANE) lane += part[j];
    lane_over_hills[i] = (uint8_t)(lane * 15.0f + 0.5f);
  }
}

/* ---- reading the road from the archive */

static const uint8_t *record, *record_end;
static int64_t read_number(void) {   /* 7 bits a byte, the lowest first; the sign is the lowest bit */
  uint64_t z = 0;
  int shift = 0;
  for (;;) {
    if (record == record_end || shift > 63) die("the road's record is broken");
    const uint8_t c = *record++;
    z |= (uint64_t)(c & 0x7f) << shift;
    shift += 7;
    if (!(c & 0x80)) return (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
  }
}
static double scaled(int64_t v, int64_t scale, double unit) { return (double)(v * scale) / unit; }
/* knots, each stored as the step from the one before -> a value every metre. A single knot: the same everywhere */
static void read_table(double *out, int64_t knots, int64_t apart, int64_t scale, double unit) {
  int64_t q = read_number();
  for (int i = 0; i < road.n && knots == 1; i++) out[i] = scaled(q, scale, unit);
  if (knots > 1) out[0] = scaled(q, scale, unit);
  for (int64_t k = 1; k < knots; k++) {
    const double a = scaled(q, scale, unit);
    q += read_number();
    const double b = scaled(q, scale, unit);
    for (int64_t j = 1; j <= apart; j++) {
      const double f = (double)j / (double)apart;
      out[(k - 1) * apart + j] = j == apart ? b : a + f * (b - a);
    }
  }
}
static double *new_table(void) {
  double *t = calloc((size_t)road.n, sizeof(double));
  if (!t) die("out of memory");
  return t;
}
/* distances ahead, further and further apart */
static int list_steps(double first, double last, double divisor, double least, double most, double *out) {
  int n = 0;
  for (double a = first; a < last && n < MOST_STEPS; ) {
    double step = a * a / divisor;
    out[n++] = a;
    step = step < least ? least : step > most ? most : step;
    a = a + step;
  }
  return n;
}
static void check_span(int64_t knots, int64_t apart) {
  if (knots < 1 || apart < 1 || (knots > 1 && (knots - 1) * apart != road.n - 1)) die("the road's tables differ in length");
}

static void open_road(const uint8_t *part, size_t size) {
  for (int i = 0; i < KEPT; i++) over_hills[i] = new_map(NOT_KNOWN);
  record = part + 1;
  record_end = part + size;
  /* its version, and which parts of the encoder it was made with */
  if (size < 2 || part[0] != 1 || read_number() != 28 || read_number() != 11) die("not the lane part this decoder was made for");
  if (record == record_end || *record++ != 2) die("the road's record is of another version");

  road.focal = (double)read_number() / 256.0;
  road.middle_x = (double)read_number() / 256.0;
  road.middle_y = (double)read_number() / 256.0;
  road.camera_height = (double)read_number() / 1000.0;
  road.line_width = (double)read_number() / 64.0;
  road.line_blur = (double)read_number() / 64.0;
  road.start = read_number();
  for (int i = 0; i < CAMERA; i++) first_camera[i] = (int)read_number();
  for (int i = YAW; i < CAMERA; i++) resting[i] = first_camera[i];
  read_number();   /* the first map's step along the road: only dashes were blurred by it */
  step_length = read_number();

  int64_t apart = read_number(), knots = read_number();
  const int64_t curve_scale = read_number(), slope_scale = read_number();
  if (apart < 1 || knots < 2 || knots > 100000 || (knots - 1) * apart < 2 || (knots - 1) * apart > 100000) die("the road's length makes no sense");
  road.n = (int)((knots - 1) * apart + 1);
  for (int i = 0; i < TABLES; i++) road.table[i] = new_table();
  double *curve = new_table(), *fall = new_table();
  read_table(curve, knots, apart, curve_scale, 1e7);
  read_table(road.table[SLOPE], knots, apart, slope_scale, 1000.0);
  apart = read_number();
  knots = read_number();
  check_span(knots, apart);
  const int64_t bank_scale = read_number();
  read_table(road.table[BANK], knots, apart, bank_scale, 1000.0);
  apart = read_number();
  knots = read_number();
  check_span(knots, apart);
  const int64_t line_scale = read_number();
  static const int stored[4] = {LINE0, LINE1, LINE3, LINE4};
  for (int i = 0; i < 4; i++) read_table(road.table[stored[i]], knots, apart, line_scale, 1000.0);
  int64_t dashes[7];   /* of a pattern of dashes, which this archive does without: period, three lengths, distance and number of knots, scale */
  for (int i = 0; i < 7; i++) dashes[i] = read_number();
  if (dashes[5]) die("this decoder draws no dashes");
  border_out[0] = read_number();
  border_out[1] = read_number();
  if (record != record_end) die("the road's record is too long");

  double **t = road.table;
  for (int i = 0; i < road.n; i++) {
    const double bank = t[BANK][i] * DEGREE, slope = t[SLOPE][i] * DEGREE;
    t[TILT][i] = own_sin(bank) / own_cos(bank);
    fall[i] = own_sin(slope) / own_cos(slope);
  }
  for (int i = 0; i < road.n; i++) {   /* from curves to places: summed up metre by metre */
    t[HEADING][i] = i ? t[HEADING][i - 1] + 0.5 * (curve[i - 1] + curve[i]) : 0.0;
    t[SINE][i] = own_sin(t[HEADING][i]);
    t[COSINE][i] = own_cos(t[HEADING][i]);
    if (i == 0) continue;
    t[EAST][i] = t[EAST][i - 1] + 0.5 * (t[SINE][i - 1] + t[SINE][i]);
    t[NORTH][i] = t[NORTH][i - 1] + 0.5 * (t[COSINE][i - 1] + t[COSINE][i]);
    t[HEIGHT][i] = t[HEIGHT][i - 1] - 0.5 * (fall[i - 1] + fall[i]);
  }
  free(curve);
  free(fall);
  road.near_steps = list_steps(2.5, 150.0, 800.0, 0.02, 1.0, road.near_at);
  road.fit_steps = list_steps(4.0, 70.0, 300.0, 0.25, 2.0, road.fit_at);
  road.border_steps = list_steps(2.5, 400.0, 800.0, 0.02, 4.0, road.border_at);
}
#endif

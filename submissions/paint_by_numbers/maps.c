// Lossless coder for the SegNet class maps.
//
//   maps e <maps.u8> <order.txt> <out>
//   maps d <in> <order.txt> <maps.u8>
//
// order.txt has one line per map, "index refA refB", with -1 for no reference.
//
// Every pixel is predicted from its coded neighbours and from the four previous maps.
// Most pixels sit inside a uniform area and take a cheap path. The rest mix many
// context predictions with a small network that is trained while coding, so nothing
// about it is stored in the file.
//
// The decoder has to repeat the encoder's floats exactly. Predictions therefore use
// only + - * / and sqrt, and the build must pass -ffp-contract=off.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  HEIGHT = 384, WIDTH = 512, PAD = 24,
  STRIDE = WIDTH + 2 * PAD, ROWS = HEIGHT + 2 * PAD,
  CLASSES = 5, OUTSIDE = 7,  // OUTSIDE marks pixels beyond the map
  MAX_MAPS = 4096,
};

// ---- arithmetic coder ----
// Turns yes/no answers into bytes. An answer we predicted well costs almost nothing,
// a surprise costs a lot, so better predictions mean a smaller file.
// Probabilities are whole numbers out of 65536.

static int decoding;
static uint32_t low = 0, high = 0xffffffffu, code;
static uint8_t *stream;
static size_t stream_pos, stream_len;

static int code_bit(int bit, uint32_t p_one) {
  uint32_t mid = low + (uint32_t)(((uint64_t)(high - low) * p_one) >> 16);
  if (decoding) bit = code <= mid;
  if (bit) high = mid;
  else low = mid + 1;
  while (((low ^ high) >> 24) == 0) {
    if (decoding) code = (code << 8) | (stream_pos < stream_len ? stream[stream_pos] : 0);
    else stream[stream_pos] = high >> 24;
    stream_pos++;
    low <<= 8;
    high = (high << 8) | 255;
  }
  return bit;
}

// ---- portable logistic functions ----
// Predictions are combined as logits: log(p / (1 - p)). 0 means 50/50, large means sure.
// The system's exp and log can differ between machines, so we build our own tables.

static float squash_table[4097], log_table[2049];

static double exact_exp(double x) {
  double r = 1, t = x / 1024;
  for (int k = 12; k > 0; k--) r = 1 + r * t / k;
  for (int i = 0; i < 10; i++) r *= r;
  return r;
}

static double exact_log(double x) {
  double y = 0;
  for (int i = 0; i < 60; i++) {
    double e = exact_exp(y);
    y += 2 * (x - e) / (x + e);
  }
  return y;
}

static void init_tables(void) {
  for (int i = 0; i < 4097; i++) squash_table[i] = (float)(1 / (1 + exact_exp(-(-12 + 24.0 * i / 4096))));
  for (int i = 0; i < 2049; i++) log_table[i] = (float)exact_log(1 + i / 2048.0);
}

static float clampf(float x, float lo, float hi) { return x < lo ? lo : x > hi ? hi : x; }

// logit to probability
static float squash(float x) {
  float f = (clampf(x, -11.99f, 11.99f) + 12.0f) * (4096.0f / 24.0f);
  int i = (int)f;
  f -= i;
  return squash_table[i] + (squash_table[i + 1] - squash_table[i]) * f;
}

static float fast_log(float v) {
  union { float f; uint32_t u; } bits = { v };
  int exponent = (int)(bits.u >> 23) - 127;
  uint32_t mantissa = bits.u & 0x7fffff;
  float f = (float)(mantissa & 4095) * (1.0f / 4096);
  int i = mantissa >> 12;
  return exponent * 0.69314718f + log_table[i] + (log_table[i + 1] - log_table[i]) * f;
}

// probability to logit
static float stretch(float p) { return fast_log(p) - fast_log(1.0f - p); }

// ---- small network over the neighbourhood, trained while coding ----
// Looks at about 100 nearby pixels and guesses the class of this one. After each pixel
// it sees the right answer and improves. The decoder learns in the same way from the
// same pixels, so both sides always have the same network.

enum {
  HIDDEN1 = 128, HIDDEN2 = 64, REPLAYS = 6,
  NEAR_CUR = 24, NEAR_A = 37, NEAR_B = 21, NEAR_C = 9, NEAR_D = 5, NEAR_SHIFTED = 9,
  FEATURES = NEAR_CUR + NEAR_A + NEAR_B + NEAR_C + NEAR_D + NEAR_SHIFTED + 2,
  FEATURE_VALUES = 64, REPLAY_SIZE = 1 << 20,
};
static const float NET_RATE = 0.0003f;

typedef struct { float w, g2; } Weight;  // value and running mean of its squared gradient

static float embed[FEATURES][FEATURE_VALUES][HIDDEN1], embed_g2[FEATURES][FEATURE_VALUES][HIDDEN1];
static float mid[HIDDEN1][HIDDEN2], mid_g2[HIDDEN1][HIDDEN2], mid_bias[HIDDEN2], mid_bias_g2[HIDDEN2];
static Weight out[HIDDEN2][CLASSES], out_bias[CLASSES];
static float hidden1[HIDDEN1], hidden2[HIDDEN2], class_prob[CLASSES];
static int feature[FEATURES];
static uint32_t random_state = 1;

static uint32_t next_random(void) { return random_state = random_state * 1664525u + 1013904223u; }
static float random_weight(void) { return (float)(int32_t)next_random() * (1.0f / 2147483648.0f); }
static float leaky(float x) { return x > 0 ? x : x * 0.05f; }

static void net_init(void) {
  const float g2 = 1e-4f;
  float scale = 1;
  while (scale * scale * HIDDEN1 > 1) scale *= 0.9f;
  for (int i = 0; i < FEATURES; i++)
    for (int v = 0; v < FEATURE_VALUES; v++)
      for (int k = 0; k < HIDDEN1; k++) {
        embed[i][v][k] = random_weight() * 0.12f;
        embed_g2[i][v][k] = g2;
      }
  for (int j = 0; j < HIDDEN1; j++)
    for (int k = 0; k < HIDDEN2; k++) {
      mid[j][k] = random_weight() * scale;
      mid_g2[j][k] = g2;
    }
  for (int k = 0; k < HIDDEN2; k++) {
    mid_bias_g2[k] = g2;
    for (int c = 0; c < CLASSES; c++) out[k][c].g2 = g2;
  }
  for (int c = 0; c < CLASSES; c++) out_bias[c].g2 = g2;
}

static void net_predict(void) {
  memset(hidden1, 0, sizeof hidden1);
  for (int i = 0; i < FEATURES; i++) {
    const float *e = embed[i][feature[i]];
    for (int k = 0; k < HIDDEN1; k++) hidden1[k] += e[k];
  }
  for (int k = 0; k < HIDDEN1; k++) hidden1[k] = leaky(hidden1[k]);

  memcpy(hidden2, mid_bias, sizeof hidden2);
  for (int j = 0; j < HIDDEN1; j++)
    for (int k = 0; k < HIDDEN2; k++) hidden2[k] += hidden1[j] * mid[j][k];
  for (int k = 0; k < HIDDEN2; k++) hidden2[k] = leaky(hidden2[k]);

  float logit[CLASSES];
  for (int c = 0; c < CLASSES; c++) logit[c] = out_bias[c].w;
  for (int k = 0; k < HIDDEN2; k++)
    for (int c = 0; c < CLASSES; c++) logit[c] += hidden2[k] * out[k][c].w;

  // turn the five scores into probabilities (softmax), using squash(d) / (1 - squash(d)) = exp(d)
  float top = logit[0], sum = 0;
  for (int c = 1; c < CLASSES; c++) if (logit[c] > top) top = logit[c];
  for (int c = 0; c < CLASSES; c++) {
    float d = logit[c] - top;
    float q = squash(d < -11.9f ? -11.9f : d);
    class_prob[c] = q / (1.0000001f - q);
    sum += class_prob[c];
  }
  for (int c = 0; c < CLASSES; c++) class_prob[c] /= sum;
}

// Move a weight against its gradient, with smaller moves where gradients are usually large (RMSprop).
static inline void step(float *w, float *g2, float grad, float rate) {
  *g2 = *g2 * 0.9995f + grad * grad * 0.0005f;
  *w -= rate * grad / (__builtin_sqrtf(*g2) + 1e-4f);
}

// The sum order is fixed so that every compiler gives the same result.
static float dot_hidden2(const float *a, const float *b) {
  float s[8] = { 0 };
  for (int k = 0; k < HIDDEN2; k += 8)
    for (int l = 0; l < 8; l++) s[l] += a[k + l] * b[k + l];
  return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

static void net_learn(int truth, float rate) {
  if (class_prob[truth] > 0.995f) return;  // already sure, nothing to learn
  float grad_out[CLASSES], grad2[HIDDEN2], grad1[HIDDEN1];
  for (int c = 0; c < CLASSES; c++) grad_out[c] = class_prob[c] - (c == truth);
  for (int k = 0; k < HIDDEN2; k++) {
    float g = 0;
    for (int c = 0; c < CLASSES; c++) g += grad_out[c] * out[k][c].w;
    grad2[k] = hidden2[k] > 0 ? g : g * 0.05f;
  }
  for (int j = 0; j < HIDDEN1; j++) {
    float g = dot_hidden2(mid[j], grad2);
    grad1[j] = hidden1[j] > 0 ? g : g * 0.05f;
  }

  for (int k = 0; k < HIDDEN2; k++)
    for (int c = 0; c < CLASSES; c++) step(&out[k][c].w, &out[k][c].g2, grad_out[c] * hidden2[k], rate);
  for (int c = 0; c < CLASSES; c++) step(&out_bias[c].w, &out_bias[c].g2, grad_out[c], rate);
  for (int j = 0; j < HIDDEN1; j++)
    for (int k = 0; k < HIDDEN2; k++) step(&mid[j][k], &mid_g2[j][k], grad2[k] * hidden1[j], rate);
  for (int k = 0; k < HIDDEN2; k++) step(&mid_bias[k], &mid_bias_g2[k], grad2[k], rate);
  for (int i = 0; i < FEATURES; i++) {
    float *w = embed[i][feature[i]], *g2 = embed_g2[i][feature[i]];
    for (int k = 0; k < HIDDEN1; k++) step(&w[k], &g2[k], grad1[k], rate);
  }
}

// Learn from this pixel, then again from a few random earlier pixels that were hard.
static void net_update(int truth, float rate) {
  static uint8_t (*memory)[FEATURES + 1];
  static uint32_t seen = 0;
  if (!memory) memory = malloc((size_t)REPLAY_SIZE * sizeof *memory);

  float confidence = class_prob[truth];
  net_learn(truth, rate);
  if (confidence < 0.99f) {
    uint8_t *m = memory[seen++ % REPLAY_SIZE];
    for (int i = 0; i < FEATURES; i++) m[i] = feature[i];
    m[FEATURES] = truth;
  }
  if (seen < 2000 || confidence > 0.98f) return;
  for (int n = 0; n < REPLAYS; n++) {
    uint32_t count = seen < REPLAY_SIZE ? seen : REPLAY_SIZE;
    const uint8_t *m = memory[(next_random() >> 8) % count];
    for (int i = 0; i < FEATURES; i++) feature[i] = m[i];
    net_predict();
    net_learn(m[FEATURES], rate);
  }
}

// ---- neighbourhood of the pixel being coded ----

typedef struct { const uint8_t *cur, *a, *b, *c, *d; } View;  // a, b: references; c, d: older maps

static inline int at(const uint8_t *p, int dx, int dy) { return p[dy * STRIDE + dx]; }

// already coded pixels of the current map
static const int8_t CODED[NEAR_CUR][2] = {
  {-1,0}, {-2,0}, {-3,0}, {-4,0}, {-6,0},
  {0,-1}, {1,-1}, {2,-1}, {3,-1}, {4,-1}, {6,-1}, {-1,-1}, {-2,-1}, {-3,-1},
  {0,-2}, {1,-2}, {2,-2}, {3,-2}, {-1,-2}, {-2,-2}, {0,-3}, {2,-3}, {-2,-3}, {0,-5},
};
// pixels of an earlier map, nearest first
static const int8_t AROUND[NEAR_A][2] = {
  {0,0}, {1,0}, {0,1}, {-1,0}, {0,-1}, {1,1}, {-1,1}, {1,-1}, {-1,-1},
  {2,0}, {0,2}, {-2,0}, {0,-2}, {2,1}, {1,2}, {-2,1}, {-1,2}, {2,-1}, {-2,-1}, {1,-2}, {-1,-2},
  {3,0}, {-3,0}, {0,3}, {0,-3}, {2,2}, {-2,2}, {4,0}, {-4,0}, {0,4},
  {3,1}, {-3,1}, {1,3}, {-1,3}, {6,0}, {-6,0}, {0,6},
};

// True when every nearby pixel has class c, here and in both references.
static int is_uniform(const View *v, int c) {
  if (c >= CLASSES) return 0;
  static const int8_t cur[6][2] = { {0,-1}, {-1,-1}, {1,-1}, {-2,0}, {0,-2}, {2,-1} };
  static const int8_t ref[9][2] = { {0,0}, {1,0}, {-1,0}, {0,1}, {0,-1}, {1,1}, {-1,1}, {2,0}, {0,2} };
  for (int i = 0; i < 6; i++) if (at(v->cur, cur[i][0], cur[i][1]) != c) return 0;
  for (int i = 0; i < 9; i++) if (at(v->a, ref[i][0], ref[i][1]) != c) return 0;
  for (int i = 0; i < 9; i++) if (at(v->b, ref[i][0], ref[i][1]) != c) return 0;
  return 1;
}

// How many pixels until the class changes, walking left (-1) or right (+1).
static int run_length(const uint8_t *p, int dir) {
  int n = 1;
  while (n < 16 && p[n * dir] == p[0]) n++;
  return n;
}

// Offset of the closest class change in this row, or 99 if there is none nearby.
static int nearest_edge(const uint8_t *p) {
  for (int d = 0; d < 9; d++) {
    if (p[d] != p[d + 1]) return d;
    if (p[-d] != p[-d - 1]) return -d - 1;
  }
  return 99;
}

// How far edges moved sideways since a reference, judged from the row above.
static int edge_shift(const uint8_t *cur, const uint8_t *ref) {
  int now = nearest_edge(cur - STRIDE), then = nearest_edge(ref - STRIDE);
  if (now == 99 || then == 99) return 0;
  int s = now - then;
  return s > 7 ? 7 : s < -7 ? -7 : s;
}

// ---- context predictions and their mixer ----
// A context is a pattern of nearby pixels. For each pattern we remember how often each
// answer followed it. The mixer weighs the 27 patterns and the network into one
// prediction, and learns which of them to trust.

enum { CONTEXTS = 27, TABLE_BITS = 20, INPUTS = CONTEXTS + 2, MIXERS = 3 };

typedef struct { float p, n; } Counter;  // probability and number of updates
static Counter *table[CONTEXTS], uniform_table[CLASSES + 3][8][HEIGHT / 8];
static float mixer[MIXERS][4096][INPUTS];

// Last correction: when the mixer says 90%, how often is the answer really yes? Kept per situation,
// at 33 evenly spaced logits from -8 to 8, with straight lines in between.
enum { SITUATIONS = CLASSES * 5 * 64, POINTS = 33 };
static float correction[SITUATIONS][POINTS];

static uint32_t slot_index(uint64_t key, int context) {
  uint64_t h = (key + 1 + context) * 0x9E3779B97F4A7C15ull;
  h ^= h >> 29;
  h *= 0xBF58476D1CE4E5B9ull;
  return (uint32_t)(h >> (64 - TABLE_BITS));
}

// Packs a list of classes into one number, 3 bits each, so a pattern can be looked up in a table.
static uint64_t append(uint64_t key, const int *values, int count) {
  for (int i = 0; i < count; i++) key = key * 8 + values[i];
  return key;
}
#define KEY(start, ...) append(start, (int[]){ __VA_ARGS__ }, sizeof (int[]){ __VA_ARGS__ } / sizeof(int))

typedef struct {
  int x, y;
  int shift_a, shift_b;          // sideways edge movement since each reference
  int moved_a, moved_b;          // reference pixels after undoing that movement
  int run_up, run_a, run_b;      // distance to the next edge on the right
  uint64_t key[CONTEXTS];
} Context;

// Builds the 27 patterns. w, n, ne... are neighbours by compass direction; a and b are the reference pixels.
static void find_context(Context *ctx, const View *v, int x, int y) {
  #define C(dx, dy) at(v->cur, dx, dy)
  #define A(dx, dy) at(v->a, dx, dy)
  #define B(dx, dy) at(v->b, dx, dy)
  int w = C(-1, 0), n = C(0, -1), nw = C(-1, -1), ne = C(1, -1), ww = C(-2, 0), nn = C(0, -2);
  int a = A(0, 0), b = B(0, 0);

  ctx->x = x;
  ctx->y = y;
  int sa = ctx->shift_a = edge_shift(v->cur, v->a);
  int sb = ctx->shift_b = edge_shift(v->cur, v->b);
  int ma = ctx->moved_a = A(-sa, 0), mb = ctx->moved_b = B(-sb, 0);
  int run_up = ctx->run_up = run_length(v->cur - STRIDE, 1);
  int run_a = ctx->run_a = run_length(v->a, 1), run_b = ctx->run_b = run_length(v->b, 1);
  int run_left = run_length(v->cur - 1, -1);
  int run_a_left = run_length(v->a, -1), run_b_left = run_length(v->b, -1);

  uint64_t box_a = KEY(0, A(-1,-1), A(0,-1), A(1,-1), A(-1,0), a, A(1,0), A(-1,1), A(0,1), A(1,1));
  uint64_t box_b = KEY(0, B(-1,-1), B(0,-1), B(1,-1), B(-1,0), b, B(1,0), B(-1,1), B(0,1), B(1,1));
  uint64_t *k = ctx->key;

  // coded neighbours
  *k++ = KEY(0, w, n, nw, ne, a, b);
  *k++ = KEY(0, w, n, nw, ne, ww, nn, C(1,-2), C(2,-1));
  // references, alone and with neighbours
  *k++ = box_a;
  *k++ = box_b;
  *k++ = KEY(0, a, A(1,0), A(0,1), A(-1,0), A(0,-1), b, B(1,0), B(0,1), B(-1,0), B(0,-1));
  *k++ = KEY(0, w, n, ne, nw, a, A(1,0), A(0,1), A(1,1));
  *k++ = KEY(0, w, n, ne, nw, b, B(1,0), B(0,1), B(1,1));
  *k++ = KEY(0, w, n, a, A(1,0), A(0,1), A(-1,1), b, B(1,0), B(0,1), B(-1,1));
  *k++ = KEY(box_a * 8, w, n, nw, ne, b, ww);
  *k++ = KEY(box_b * 8, w, n, nw, ne, a, ww);
  *k++ = KEY(0, w, n, a, A(3,0), A(-3,0), A(0,3), A(0,-3), b, B(3,0), B(-3,0), B(0,3), B(0,-3));
  *k++ = KEY(x / 16 * 32 + y / 16, w, a, b);
  *k++ = KEY(0, w, n, nw, ne, a, A(1,0), A(0,1), A(1,1), A(-1,0), A(-1,1), b, B(1,0), B(0,1), B(1,1), B(-1,0), B(-1,1));
  *k++ = KEY(y / 4, w, n, a, b);
  // distances to the next edge
  *k++ = KEY(((run_left * 16 + run_up) * 16 + run_a) * 16 + run_b, w, n, a, b);
  *k++ = KEY(((run_a * 16 + run_a_left) * 16 + run_b) * 16 + run_b_left, w, a, b);
  // which neighbours stayed the same since each reference
  *k++ = KEY(0, w == A(-1,0), n == A(0,-1), ne == A(1,-1), nw == A(-1,-1),
             w == B(-1,0), n == B(0,-1), ne == B(1,-1), nw == B(-1,-1), a, b, w);
  // references after undoing the sideways movement
  *k++ = KEY(0, ma, A(1 - sa, 0), A(-1 - sa, 0), mb, B(1 - sb, 0), B(-1 - sb, 0), w, n, ne);
  *k++ = KEY((sa + 8) * 16 + sb + 8, ma, mb, w, n, a, b);
  *k++ = KEY(0, ma, mb, w, n, nw, ne, A(0,1), B(0,1), A(1,1), B(1,1));
  *k++ = KEY(run_a * 16 + run_up, w, n, nw, ne, a, A(0,1));
  *k++ = KEY(run_b * 16 + run_up, w, n, nw, ne, b, B(0,1));
  // wider neighbourhoods
  *k++ = KEY(0, w, n, nw, ne, ww, nn, C(2,-1), C(-2,-1), C(3,-1), C(-3,0), a, b);
  *k++ = KEY(0, a, A(1,0), A(2,0), A(-1,0), A(-2,0), A(0,1), A(0,2), b, B(1,0), B(2,0), B(-1,0), B(-2,0), B(0,1), B(0,2), w, n);
  // four maps of history
  *k++ = KEY(0, a, b, at(v->c, 0, 0), at(v->d, 0, 0), w, n, ne, A(1,0), A(0,1));
  *k++ = KEY(0, a, A(1,0), A(0,1), b, B(1,0), B(0,1), at(v->c, 0, 0), at(v->c, 1, 0), at(v->c, 0, 1), at(v->d, 0, 0), w, n);
  *k++ = KEY(0, w == A(-1,0), n == A(0,-1), ne == A(1,-1), nw == A(-1,-1), ww == A(-2,0), nn == A(0,-2),
             C(2,-1) == A(2,-1), C(3,-1) == A(3,-1), a, A(1,0), A(0,1), A(-1,0), w);
  #undef C
  #undef A
  #undef B
}

static void find_features(const View *v, const Context *ctx) {
  int *f = feature;
  for (int i = 0; i < NEAR_CUR; i++) *f++ = at(v->cur, CODED[i][0], CODED[i][1]);
  for (int i = 0; i < NEAR_A; i++) *f++ = at(v->a, AROUND[i][0], AROUND[i][1]);
  for (int i = 0; i < NEAR_B; i++) *f++ = at(v->b, AROUND[i][0], AROUND[i][1]);
  for (int i = 0; i < NEAR_C; i++) *f++ = at(v->c, AROUND[i][0], AROUND[i][1]);
  for (int i = 0; i < NEAR_D; i++) *f++ = at(v->d, AROUND[i][0], AROUND[i][1]);
  for (int i = 0; i < NEAR_SHIFTED; i++) *f++ = at(v->a, AROUND[i][0] - ctx->shift_a, AROUND[i][1]);
  *f++ = ctx->y / 8;
  *f++ = ctx->x / 8;
}

// ---- coding one pixel ----

static long uniform_pixels, mixed_pixels;
static double uniform_bits, mixed_bits;

static double cost(int hit, uint32_t p) { return -log2((hit ? p : 65536 - p) / 65536.0); }

// Yes/no question "is it still class c?" for a pixel in a uniform area.
static int code_uniform(const View *v, int c, int y, int truth) {
  int far = (c == at(v->a, 4, 0)) + (c == at(v->a, 0, 4)) + (c == at(v->a, -4, 0))
          + (c == at(v->b, 4, 0)) + (c == at(v->b, 0, 4)) + (c == at(v->b, -4, 0)) + (c == at(v->cur, 4, -1));
  Counter *s = &uniform_table[c][far][y / 8];
  uint32_t p = (uint32_t)((s->p > 0.99998f ? 0.99998f : s->p) * 65536.0f);
  if (p < 1) p = 1;
  int hit = code_bit(truth == c, p);
  uniform_bits += cost(hit, p);
  uniform_pixels++;

  s->n += 1;
  float rate = 1.0f / (s->n + 1.5f);
  s->p += ((float)hit - s->p) * (rate < 0.0002f ? 0.0002f : rate);
  return hit;
}

// Classes in the order they get asked about, most likely first.
static int list_candidates(int *candidate, const View *v, const Context *ctx, int ruled_out) {
  int likely[6] = { ctx->moved_a, ctx->moved_b, at(v->cur, -1, 0), at(v->a, 0, 0), at(v->b, 0, 0), at(v->cur, 0, -1) };
  int used = ruled_out < 0 ? 0 : 1 << ruled_out, count = 0;
  for (int i = 0; i < 6 + CLASSES; i++) {
    int c = i < 6 ? likely[i] : i - 6;
    if (c >= CLASSES || used >> c & 1) continue;
    used |= 1 << c;
    candidate[count++] = c;
  }
  return count;
}

// Yes/no question "is it class c?", asked as number `turn`. net_p is the network's answer.
static int code_candidate(const Context *ctx, int c, int turn, int agreement, float net_p, int truth) {
  Counter *slot[CONTEXTS];
  float input[INPUTS];
  for (int i = 0; i < CONTEXTS; i++) {
    Counter *s = slot[i] = &table[i][slot_index(ctx->key[i] * 32 + c * 5 + turn, i)];
    input[i] = stretch(s->p) * (s->n < 1 ? 0.0f : s->n < 3 ? 0.6f : 1.0f);
  }
  input[CONTEXTS] = 0.4f;
  input[CONTEXTS + 1] = stretch(clampf(net_p, 0.0002f, 0.9998f));

  #define CAP7(n) ((n) < 8 ? (n) : 7)
  float *weights[MIXERS] = {
    mixer[0][agreement * 5 + turn],
    mixer[1][(c * 5 + turn) * 48 + ctx->y / 8],
    mixer[2][(CAP7(ctx->run_a) * 8 + CAP7(ctx->run_b)) * 8 + CAP7(ctx->run_up)],
  };
  float guess[MIXERS], total = 0;
  for (int m = 0; m < MIXERS; m++) {
    float sum = 0;
    for (int i = 0; i < INPUTS; i++) sum += weights[m][i] * input[i];
    guess[m] = squash(sum);
    total += sum;
  }
  float mixed = total * (1.0f / 3), where = (clampf(mixed, -7.99f, 7.99f) + 8.0f) * 2.0f;
  int point = (int)where;
  float right = where - point, left = 1 - right;
  float *seen = correction[(c * 5 + turn) * 64 + agreement] + point;
  uint32_t p = (uint32_t)((squash(mixed) * 0.5f + (seen[0] * left + seen[1] * right) * 0.5f) * 65536.0f);
  p = p < 2 ? 2 : p > 65534 ? 65534 : p;
  int hit = code_bit(truth == c, p);
  mixed_bits += cost(hit, p);

  seen[0] += ((float)hit - seen[0]) * 0.01f * left;
  seen[1] += ((float)hit - seen[1]) * 0.01f * right;

  for (int m = 0; m < MIXERS; m++) {
    float error = ((float)hit - guess[m]) * 0.004f;
    for (int i = 0; i < INPUTS; i++) weights[m][i] += error * input[i];
  }
  for (int i = 0; i < CONTEXTS; i++) {
    Counter *s = slot[i];
    s->n += 1;
    float rate = 1.0f / (s->n + 0.6f);
    s->p = clampf(s->p + ((float)hit - s->p) * (rate < 0.003f ? 0.003f : rate), 0.0002f, 0.9998f);
  }
  return hit;
}

// Returns the pixel's class. truth is only used when encoding.
static int code_pixel(const View *v, int x, int y, int truth, float rate) {
  int w = at(v->cur, -1, 0), ruled_out = -1;
  if (is_uniform(v, w)) {
    if (code_uniform(v, w, y, truth)) return w;
    ruled_out = w;
  }

  Context ctx;
  find_context(&ctx, v, x, y);
  find_features(v, &ctx);
  net_predict();

  int candidate[CLASSES];
  int count = list_candidates(candidate, v, &ctx, ruled_out);
  int n = at(v->cur, 0, -1), ma = ctx.moved_a, mb = ctx.moved_b;
  int agreement = (ma == mb) + 2 * (ma == w) + 4 * (ma == n) + 8 * (mb == w) + 16 * (mb == n)
                + 32 * (at(v->a, 0, 0) == at(v->b, 0, 0));

  int found = candidate[count - 1];  // the last one needs no question
  float left = 1.0f;                 // probability not ruled out yet
  for (int turn = 0; turn < count - 1; turn++) {
    int c = candidate[turn];
    if (code_candidate(&ctx, c, turn, agreement, class_prob[c] / (left + 1e-6f), truth)) {
      found = c;
      break;
    }
    left -= class_prob[c];
    if (left < 1e-6f) left = 1e-6f;
  }
  mixed_pixels++;
  net_update(found, rate);
  return found;
}

// ---- whole maps ----

static uint8_t *maps, blank[ROWS * STRIDE];

static uint8_t *get_map(int i) { return i < 0 ? blank : maps + (size_t)i * ROWS * STRIDE; }
static uint8_t *get_row(int i, int y) { return get_map(i) + (y + PAD) * STRIDE + PAD; }

static void code_map(int index, int ref_a, int ref_b, float rate) {
  for (int y = 0; y < HEIGHT; y++) {
    uint8_t *row = get_row(index, y);
    memset(row - PAD, y ? row[-STRIDE] : OUTSIDE, PAD);
    View v = { row, get_row(ref_a, y), get_row(ref_b, y), get_row(index - 3, y), get_row(index - 4, y) };
    for (int x = 0; x < WIDTH; x++) {
      row[x] = code_pixel(&v, x, y, row[x], rate);
      v.cur++, v.a++, v.b++, v.c++, v.d++;
    }
    memset(row + WIDTH, row[WIDTH - 1], PAD);
  }
  uint8_t *map = get_map(index);
  for (int i = 0; i < PAD; i++) memcpy(map + (HEIGHT + PAD + i) * STRIDE, map + (HEIGHT + PAD - 1) * STRIDE, STRIDE);
}

static void init_model(void) {
  init_tables();
  for (int i = 0; i < CONTEXTS; i++) {
    table[i] = malloc(sizeof(Counter) << TABLE_BITS);
    for (int j = 0; j < 1 << TABLE_BITS; j++) table[i][j] = (Counter){ 0.5f, 0 };
  }
  Counter *u = &uniform_table[0][0][0];
  for (size_t i = 0; i < sizeof uniform_table / sizeof *u; i++) u[i] = (Counter){ 0.999f, 8 };
  for (int m = 0; m < MIXERS; m++)
    for (int j = 0; j < 4096; j++)
      for (int i = 0; i < INPUTS; i++) mixer[m][j][i] = i == CONTEXTS + 1 ? 0.4f : 0.08f;
  for (int i = 0; i < SITUATIONS; i++)
    for (int j = 0; j < POINTS; j++) correction[i][j] = squash(j * 0.5f - 8);
  net_init();
}

static FILE *open_file(const char *path, const char *mode) {
  FILE *f = fopen(path, mode);
  if (!f) {
    perror(path);
    exit(1);
  }
  return f;
}

static void check(int ok, const char *what) {
  if (ok) return;
  fprintf(stderr, "%s\n", what);
  exit(1);
}

int main(int argc, char **argv) {
  check(argc == 5, "usage: maps e|d <in> <order.txt> <out>");
  decoding = argv[1][0] == 'd';

  static int index[MAX_MAPS], ref_a[MAX_MAPS], ref_b[MAX_MAPS];
  int count = 0;
  FILE *f = open_file(argv[3], "r");
  while (count < MAX_MAPS && fscanf(f, "%d %d %d", &index[count], &ref_a[count], &ref_b[count]) == 3) count++;
  fclose(f);

  size_t size = (size_t)count * ROWS * STRIDE;
  maps = malloc(size);
  memset(maps, OUTSIDE, size);
  memset(blank, OUTSIDE, sizeof blank);
  init_model();

  f = open_file(argv[2], "rb");
  if (decoding) {
    fseek(f, 0, SEEK_END);
    stream_len = ftell(f);
    rewind(f);
    stream = malloc(stream_len);
    check(stream_len > 4 && fread(stream, 1, stream_len, f) == stream_len, "could not read the compressed maps");
    while (stream_pos < 4) code = code << 8 | stream[stream_pos++];
  } else {
    stream = malloc((size_t)count * HEIGHT * WIDTH + 16);
    for (int i = 0; i < count; i++)
      for (int y = 0; y < HEIGHT; y++) check(fread(get_row(i, y), 1, WIDTH, f) == WIDTH, "too few maps in the input");
  }
  fclose(f);

  // the learning rate falls as the network settles
  for (int i = 0; i < count; i++)
    code_map(index[i], ref_a[i], ref_b[i], NET_RATE * (0.08f + 1.0f / (1.0f + i * 0.08f)));

  f = open_file(argv[4], "wb");
  if (decoding) {
    for (int i = 0; i < count; i++)
      for (int y = 0; y < HEIGHT; y++) fwrite(get_row(i, y), 1, WIDTH, f);
  } else {
    for (int i = 0; i < 4; i++, high <<= 8) stream[stream_pos++] = high >> 24;
    fwrite(stream, 1, stream_pos, f);
    printf("%zu bytes: %ld uniform pixels %.0f B, %ld mixed pixels %.0f B\n",
           stream_pos, uniform_pixels, uniform_bits / 8, mixed_pixels, mixed_bits / 8);
  }
  fclose(f);
  return 0;
}

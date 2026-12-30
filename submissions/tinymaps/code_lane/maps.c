/* maps STREAM OUT LANE MOTION LINK   decodes the 600 class maps (384 x 512, one byte a pixel) and adds each to OUT as soon as it is done.
   STREAM: the coded maps. LANE: the road, see road.h. MOTION: five whole numbers for each map, see motion.h. LINK: the file
   shared with the GPU networks, see link.h.

   The encoder was the same program: at every question it had the same chances, because it knew the same past. So all arithmetic
   here is part of the archive. Changing the order of a sum of floats, or the type of a number, breaks it.
   Compile with -ffp-contract=off -mavx2 -mfma -mbmi2, as inflate.sh does. */
#define _GNU_SOURCE
#include "common.h"
#include "threads.h"
#include "coder.h"     /* range decoder, counters, mixers, APMs */
#include "motion.h"    /* the last maps moved to now */
#include "edges.h"     /* where the edges of the next row should be */
#include "history.h"   /* averages; vehicles moved on; pixels that are nearly certain */
#include "vehicles.h"  /* vehicles followed */
#include "road.h"      /* the lane lines, drawn from a model of the road */
#include "link.h"      /* the GPU networks' part that runs here */
#include "small.h"     /* four small networks trained here */
#include "pixel.h"     /* one pixel, with all of that */

static uint8_t *read_file(const char *path, size_t *size) {
  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); exit(1); }
  fseek(f, 0, SEEK_END);
  *size = (size_t)ftell(f);
  rewind(f);
  uint8_t *b = malloc(*size ? *size : 1);
  if (!b || fread(b, 1, *size, f) != *size) { perror(path); exit(1); }
  fclose(f);
  return b;
}

static void begin_map(int k) {   /* everything that can be known before the first pixel */
  const uint8_t *last = map_of(k - 1), *before = map_of(k - 2);
  memset(map_of(k) - ORIGIN, OUTSIDE, BORDERED);
  if (k) set_motion(k);
  road_begin(k, last, k ? motion_numbers[k][0] : 0, k ? motion_numbers[k][2] : 0);
  move_over_hills(k);
  move_maps(k);
  if (k >= 2) move_objects(last, before, moved[k % KEPT]);
  else copy_map(objects_moved, moved[k % KEPT]);
  vehicles_begin(k);
  average_begin(k);
  if (k >= 2) find_sure(k);
  whole_shift_begin();
  small_begin(k);
  pixels_map(k);
  link_map(k);
}
static void decode_row(Stream *s, int k, int y) {
  uint8_t *now = map_of(k), *row = now + y * PW;
  const int some_sure = k >= 2;
  link_row(y);
  correct_vehicles(y, now);
  small_row(k, y);
  road_row(k, y, now);
  pixels_row(y);
  if (some_sure) sure_row(now, y);
  for (int x = 0; x < W; x++) {
    row[x] = (uint8_t)(some_sure && is_sure(row, y, x) ? read_sure(s, y, x) : read_pixel(s, y, x));
    next_edge_step(row, x);
    if ((x & 15) == 15) link_pixels(row, y, x + 1);
  }
}

int main(int argc, char **argv) {
  if (argc != 6) die("use: maps STREAM OUT LANE MOTION LINK");
  size_t size, lane_size, motion_size;
  const uint8_t *in = read_file(argv[1], &size), *lane = read_file(argv[3], &lane_size), *numbers = read_file(argv[4], &motion_size);
  if (motion_size != sizeof motion_numbers) die("the motion file has the wrong length");
  memcpy(motion_numbers, numbers, sizeof motion_numbers);
  open_link(argv[5]);
  open_road(lane, lane_size);
  open_motion();
  open_history();
  open_vehicles();
  open_pixels();
  open_small();
  FILE *out = fopen(argv[2], "wb");
  if (!out) die("cannot write the maps");
  Stream s;
  open_stream(&s, in, size);
  for (int k = 0; k < MAPS; k++) {
    begin_map(k);
    for (int y = 0; y < H; y++) decode_row(&s, k, y);
    end_chunk(k);
    for (int y = 0; y < H; y++) if (fwrite(map_of(k) + y * PW, 1, W, out) != W) die("cannot write the maps");
    if (fflush(out)) die("cannot write the maps");   /* map by map: the pictures are painted while the next maps are decoded */
  }
  if (fclose(out)) die("cannot write the maps");
  return 0;   /* the other threads end with the program */
}

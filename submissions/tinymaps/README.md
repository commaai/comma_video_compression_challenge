# The decoder

`inflate.sh ARCHIVE_FOLDER OUT_FOLDER FILE_LIST` turns the archive (one file `p`, 84,908 bytes) into `OUT_FOLDER/0.raw`: 600 pairs
of frames of 874 x 1164.

The archive holds no pictures. It holds a **class map** for every pair (384 x 512 pixels, each one of: road, lane marking, beyond
the road, vehicle, our own car) and a small network, the **painter**, that turns a class map into a picture. The rest is about
storing those two in as few bytes as possible.

## What happens

1. `inflate.sh` compiles the map decoder (`code_lane/maps.c`) in the background and starts `inflate_lane.py`.
2. `inflate_lane.py` starts the GPU networks (`live.py`). For the first minutes they train on made-up roads.
3. It cuts `p` into its parts and reads the packed one (`packed.py`): how the car moved, some brightness boxes, and the painter's
   weights. Some bytes of the weights aren't stored: they are a hash of the maps, so the painter has to wait for those.
4. The map decoder starts. For every map, the GPU networks tell it what they expect, it decodes the map, and they learn from it.
5. As maps come in, the painter paints the second frame of each pair. The first frame is the second one, moved by the car's
   motion. Both are enlarged to 874 x 1164.

| Part of `p` | Bytes | Read by |
|---|---|---|
| size of the packed part | 2 | `inflate_lane.py` |
| the road, for the lane lines | 68 | `code_lane/road.h` |
| packed: motion, boxes, painter | 10,860 | `packed.py` |
| the maps | 73,978 | `code_lane/maps.c` |

## Where to start reading

`inflate_lane.py`, from `main()` down. Then either the pictures (`drawnet.py`, `dz_motion.py`, `dz_dither.py`: short) or the maps
(`code_lane/maps.c`, then `pixel.h`).

| File | What it does |
|---|---|
| `inflate_lane.py` | starts everything, waits for maps, writes `0.raw` |
| `packed.py` | the packed part: range decoder, predictors, the painter's weights |
| `drawnet.py` | the painter |
| `dz_motion.py` | the first frame of a pair from the second |
| `dz_dither.py` | enlarges a picture so that shrinking it gives it back |
| `live.py` | the GPU networks' main loop, and their side of the link to the map decoder |
| `gpunet.py` | those networks and how they learn |
| `dreams.py` | the made-up roads |
| `kernels.py` | GPU code for the training step |
| `sizes.py` | sizes that several of these files share |

In `code_lane/`, in the order they are included:

| File | What it does |
|---|---|
| `maps.c` | the main program: map after map, row after row |
| `common.h` | sizes, maps with a border, exp and log of our own |
| `coder.h`, `tables.h` | range decoder, counters, mixers, APMs (adaptive probability maps) |
| `threads.h` | sharing out work |
| `motion.h` | the last maps moved to now |
| `edges.h` | where the edges of the next row should be |
| `history.h` | averages of the last maps, moved vehicles, and pixels so certain that one question is enough |
| `vehicles.h` | each vehicle followed from map to map |
| `road.h` | a model of the road, and the lane lines drawn from it |
| `link.h` | the link to the GPU networks, and their last layers, which run on the processor |
| `small.h` | four small networks that learn during decoding |
| `pixel.h` | one pixel, with all of the above |

## How a map is coded

Pixel after pixel, row after row, as in a context-mixing compressor of the paq family, with yes-or-no questions instead of bits:

1. Where every view of the past agrees and so do the rows above, one question nearly always settles the pixel, with a chance that
   is counted by place (`history.h`). Most pixels are of this kind.
2. Else the classes are asked for one by one: is it the class to the left? Is it the nearest other class around? And so on, four
   questions at most (`pixel.h`).
3. For each question, 81 counters say what followed the same surroundings so far. The surroundings are classes nearby, the last
   maps moved to now, expected edges, vehicles and lane lines.
4. Two layers of mixers weigh the counters and the GPU networks' guess, and seven APMs straighten the result.
5. If that still isn't sure, four small networks answer too, and a last mixing makes one chance out of all of it (`small.h`).
6. The range decoder reads the answer, and everything that took part learns from it.

The GPU networks have three parts. The first looks at the twelve maps before and runs on the GPU once a map. The second looks at
the rows above, the third at the pixels to the left. These two need pixels that have only just been decoded, so they run on the
processor (`link.h`), with weights that `live.py` hands over for every map.

## Why much of it can't be changed

The map decoder guesses every pixel, and the archive only says where the guess was wrong. The encoder made the same guesses with
the same arithmetic. If one float comes out different in its last bit, all that follows is nonsense. So the order of sums, float
or double, the order in which random numbers are drawn, compiler flags, and even which torch function does a job are part of the
archive. That is also why there are functions for exp, log and sine here: those of a library may differ from machine to machine.

`NOTICE.txt` has the credits and licences.

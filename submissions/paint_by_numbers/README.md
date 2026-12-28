# paint_by_numbers

**Scores 0.118 with a 131,911 byte archive, and evaluates in under 9 minutes on a T4.** Built from the ground up, with
no code, weights or data from other entries.

The scorer never compares pixels. SegNet looks at the second frame of each pair and gives every pixel one of five
classes. PoseNet looks at both frames and gives six numbers about how the car moved. So this entry does not store
video. It stores what those two models should see, and paints frames that make them see it. SegNet ends up agreeing with
the original on 99.97% of pixels, and the PoseNet distortion is 0.00000081.

| part of the archive | bytes | what it is |
|---|---|---|
| class maps | 107,836 | SegNet's answer for all 600 pairs, lossless |
| renderer | 14,870 | a small network that paints a class map as an image |
| motion | 9,101 | one warp, seven color patterns and six numbers per pair |

## Unpacking

1. `maps.c` decodes the class maps. Every pixel is predicted from its neighbours and from the maps before it. A small
   network mixes many such predictions and learns while decoding, so it costs zero bytes.
2. `render.py` paints frame 2 from its class map.
3. Frame 1 is frame 2 moved by one fixed warp, plus a mix of color patterns. SegNet never sees frame 1, so the
   patterns are free to look like anything. Six numbers per pair set how much of each pattern goes in, and that is
   enough to steer the motion PoseNet sees. All the motion in the video fits in 9,101 bytes.

The map decoder has to repeat the encoder's floats exactly. It uses only `+ - * /` and `sqrt`, builds its own log and
exp tables, and is compiled with `-ffp-contract=off`. It gives the same output on arm and x86.

All it needs beyond the usual Python packages is a C compiler.

## Compressing

`compress.sh` rebuilds the archive from the video: save what both models see, train the renderer, train the patterns,
pack the maps. The training is repeatable: patterns retrained from zero landed within 0.0002 of the submitted score.

The color patterns were inspired by the "small RGB basis images" described in
[#152](https://github.com/commaai/comma_video_compression_challenge/pull/152). The implementation here is new.

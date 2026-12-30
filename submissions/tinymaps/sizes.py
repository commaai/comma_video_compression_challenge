"""Sizes that several files share. This must not load torch: inflate_lane.py starts the GPU networks before it does"""
PAIRS = 600                    # of frames, and so class maps
H, W = 384, 512                # of a class map
FRAME_H, FRAME_W = 874, 1164
TOP_ROW, ROWS = 152, 144       # the GPU networks see these rows of a map; elsewhere hardly anything costs a bit

# Of those networks; code_lane/link.h has the same
PAST, CAUSAL = 32, 64          # channels of the past part's result and of the rows part
UP = 1, 2, 4, 8, 1, 2          # the rows part's layers: each looks at its own row and this many rows up,
APART = 1, 2, 4, 8, 1, 2       # at TAPS columns this far apart
TAPS = 7
HIDDEN = 64                    # units of the pixel part
LEFT = 16                      # pixels to the left that it sees
LOOK = 8                       # it sees the guess from the rows above this many pixels to either side
GATE = 32                      # units of the last layer, which also knows the question and the coder's own answer

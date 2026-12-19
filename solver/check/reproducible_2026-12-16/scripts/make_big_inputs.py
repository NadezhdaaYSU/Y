#!/usr/bin/env python3
"""make_big_inputs.py DIR: the random inputs of cost_gpu_big.sh (seed 12345):
big_terms.bin, 32,000,000 F32 in [-1, 1); bx.bin and by.bin, 4,000,000 F32
(x in [-4, 4), y in [0.5, 4)); bk.bin, 4,000,000 I32 in [-128, 128); bxd.bin
and byd.bin, 4,000,000 F64 likewise."""
import os
import sys

import numpy as np

d = sys.argv[1]
r = np.random.default_rng(12345)
r.uniform(-1, 1, 32_000_000).astype("<f4").tofile(os.path.join(d, "big_terms.bin"))
n = 4_000_000
r.uniform(-4, 4, n).astype("<f4").tofile(os.path.join(d, "bx.bin"))
r.uniform(0.5, 4, n).astype("<f4").tofile(os.path.join(d, "by.bin"))
r.integers(-128, 128, n).astype("<i4").tofile(os.path.join(d, "bk.bin"))
r.uniform(-4, 4, n).astype("<f8").tofile(os.path.join(d, "bxd.bin"))
r.uniform(0.5, 4, n).astype("<f8").tofile(os.path.join(d, "byd.bin"))

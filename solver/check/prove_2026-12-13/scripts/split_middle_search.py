#!/usr/bin/env python3
"""Searches for a piece side [l, h] of F64s with an F64 strictly between
them where l / 2 + h / 2, computed in F64 as the prover does
(src/prove.rs, split_point), is not strictly inside. If none exists the
prover's fallback (the F64 after l) is never used, which is why the break
P6 (removing it) changes no test.

Python floats are F64 with round to nearest even, the prover's arithmetic.
Three sets of pairs:
  1. every pair of multiples of the least subnormal 2^-1074 from -1500 to
     1500 such units;
  2. at every power of two 2^e (e from -1074 to 1023) and its negative,
     every pair among the 13 F64s from 6 below to 6 above it;
  3. 2,000,000 pairs of random bit patterns (seeded), each sorted, and
     2,000,000 pairs a random 2 to 9 F64s apart.
Prints the number of pairs checked and every failing pair.
"""
import math
import random
import struct


def bits(x):
    return struct.unpack("<q", struct.pack("<d", x))[0]


def from_bits(b):
    return struct.unpack("<d", struct.pack("<q", b))[0]


def step(x, k):
    """The F64 k places above x (k may be negative), within the finite F64s."""
    for _ in range(abs(k)):
        x = math.nextafter(x, math.inf if k > 0 else -math.inf)
    return x


def between(l, h):
    return math.nextafter(l, math.inf) < h


checked = 0
bad = []


def check(l, h):
    global checked
    if not (l < h) or not between(l, h) or math.isinf(l) or math.isinf(h):
        return
    checked += 1
    m = l / 2.0 + h / 2.0
    if m == 0.0:
        m = 0.0
    if not (l < m < h):
        bad.append((l, h, m))


tiny = math.ldexp(1.0, -1074)
units = [k * tiny for k in range(-1500, 1501)]
for i in range(len(units)):
    for j in range(i + 2, len(units)):
        check(units[i], units[j])
print("set 1 done:", checked)

for e in range(-1074, 1024):
    for s in (1.0, -1.0):
        c = s * math.ldexp(1.0, e)
        near = [step(c, k) for k in range(-6, 7)]
        for a in near:
            for b in near:
                check(a, b)
for x in (0.0, 1.7976931348623157e308, -1.7976931348623157e308):
    near = [step(x, k) for k in range(-6, 7)]
    for a in near:
        for b in near:
            check(a, b)
print("sets 1-2 done:", checked)

rng = random.Random(20261213)
for _ in range(2_000_000):
    a = from_bits(rng.getrandbits(64) - (1 << 63))
    b = from_bits(rng.getrandbits(64) - (1 << 63))
    if math.isnan(a) or math.isnan(b):
        continue
    check(min(a, b), max(a, b))
for _ in range(2_000_000):
    a = from_bits(rng.getrandbits(64) - (1 << 63))
    if math.isnan(a) or math.isinf(a):
        continue
    check(a, step(a, rng.randint(2, 9)))
print("all sets done:", checked, "pairs with an F64 strictly between")
print("pairs whose middle is not strictly inside:", len(bad))
for l, h, m in bad[:20]:
    print(repr(l), repr(h), repr(m))

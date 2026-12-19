#!/usr/bin/env python3
"""The oracle of tests/reproducible.rs. It shares nothing with the compiler.

`values N` prints, for each i in 0..N, the nine results of the test
functions in tests/reproducible.rs (one per line, as `print_int` prints them):
each float operation is one IEEE operation rounding to nearest in the
operands' type (numpy float32 and float64 scalars, one Python operation at a
time, so nothing is fused), a NaN's bits are 0x7FC00000 or
0x7FF8000000000000, a float converted to an integer is truncated toward zero
and saturated (a NaN gives 0), and integers wrap at 64 bits.

`sum FILE` prints the exact total of the float32 values in FILE, each rounded
to a multiple of 2^-32 (to nearest, ties away from zero, as a Q32.32
accumulator adds a term), then rounded to float64 and that to float32 (the
total is converted through a double), as the bits of that float32.

The functions are written in tests/reproducible.rs; this file repeats them
in Python from their Y text, not from anything the compiler emits.
"""
import struct
import sys
from fractions import Fraction

import numpy as np

M64 = (1 << 64) - 1
F32 = np.float32
F64 = np.float64


def mix(z):
    z = (z * 6364136223846793005 + 1442695040888963407) & M64
    z ^= z >> 33
    z = (z * 3935559000370003845) & M64
    z ^= z >> 29
    return z


def f32_from_bits(b):
    return np.frombuffer(struct.pack("<I", b & 0xFFFFFFFF), dtype=np.float32)[0]


def f64_from_bits(b):
    return np.frombuffer(struct.pack("<Q", b & M64), dtype=np.float64)[0]


def bits32(x):
    if np.isnan(x):
        return 0x7FC00000
    return struct.unpack("<I", np.float32(x).tobytes())[0]


def bits64(x):
    if np.isnan(x):
        return 0x7FF8000000000000
    return struct.unpack("<Q", np.float64(x).tobytes())[0]


SPECIAL32 = [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00123, 0x00000001, 0x807FFFFF, 0x7F7FFFFF]
SPECIAL64 = [
    0x0000000000000000,
    0x8000000000000000,
    0x7FF0000000000000,
    0xFFF0000000000000,
    0x7FF8000000000123,
    0x0000000000000001,
    0x800FFFFFFFFFFFFF,
    0x7FEFFFFFFFFFFFFF,
]


def f32_of(z):
    sel = z & 15
    r = (z >> 32) & 0xFFFFFFFF
    if sel == 0:
        return f32_from_bits(SPECIAL32[(z >> 4) & 7])
    if sel < 8:
        e = ((r >> 23) & 15) + 120
        return f32_from_bits((r & 0x807FFFFF) | (e << 23))
    return f32_from_bits(r)


def f64_of(z):
    sel = z & 15
    if sel == 0:
        return f64_from_bits(SPECIAL64[(z >> 4) & 7])
    if sel < 8:
        e = ((z >> 52) & 31) + 1008
        return f64_from_bits((z & 0x800FFFFFFFFFFFFF) | (e << 52))
    return f64_from_bits(z)


def to_int(x, bits):
    """A float converted to a signed integer: toward zero, saturated, NaN 0."""
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if np.isnan(x):
        return 0
    if np.isinf(x):
        return hi if x > 0 else lo
    v = int(Fraction(float(x)))  # int() of a Fraction truncates toward zero
    return max(lo, min(hi, v))


def poly(T, x, y):
    t = T(T(x * T(0.1)) + y)
    return T(T(t * t) - T(T(3.0) * x))


def quot(T, x, y):
    return T(T(x + T(1.0)) / y)


def horner(T, x):
    acc = T(0.5)
    for _ in range(6):
        acc = T(T(acc * x) + T(0.25))
    return acc


def conv(T, bits, x, n):
    k = to_int(x, bits)
    return T(T(T(n) * x) - T(k))


def cmp(x, y):
    r = 0
    if x < y:
        r += 1
    if x != y:
        r += 2
    if x == x:
        r += 4
    if x >= y:
        r += 8
    return r


def signed64(u):
    return u - (1 << 64) if u >> 63 else u


def values(n):
    out = []
    for i in range(n):
        z = [mix(5 * i + k) for k in range(5)]
        x, y = f32_of(z[0]), f32_of(z[1])
        k = (z[2] & 255) - 128
        xd, yd = f64_of(z[3]), f64_of(z[4])
        out.append(bits32(poly(F32, x, y)))
        out.append(bits32(quot(F32, x, y)))
        out.append(bits32(horner(F32, x)))
        out.append(bits32(conv(F32, 32, x, k)))
        out.append(cmp(x, y))
        out.append(signed64(bits64(poly(F64, xd, yd))))
        out.append(signed64(bits64(quot(F64, xd, yd))))
        out.append(signed64(bits64(horner(F64, xd))))
        out.append(signed64(bits64(conv(F64, 64, xd, k))))
    return out


def exact_sum(path):
    data = open(path, "rb").read()
    xs = struct.unpack("<%df" % (len(data) // 4), data)
    total = 0
    for x in xs:
        v = Fraction(x) * (1 << 32)
        m = int(abs(v) + Fraction(1, 2))
        total += m if v >= 0 else -m
    f = np.float32(float(Fraction(total, 1 << 32)))
    return bits32(f)


def main():
    with np.errstate(all="ignore"):
        if sys.argv[1] == "values":
            for v in values(int(sys.argv[2])):
                print(v)
        elif sys.argv[1] == "sum":
            print(exact_sum(sys.argv[2]))
        else:
            sys.exit("usage: values N | sum FILE")


if __name__ == "__main__":
    main()

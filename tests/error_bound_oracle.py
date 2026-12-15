#!/usr/bin/env python3
"""The exact oracle for tests/error_bound.rs.

It shares nothing with the compiler: each test function is written again
here, over Python's exact `fractions.Fraction`, with every literal taken from
its decimal (`Fraction("331.4")`), and each bound and each parameter's
@bounds written again as well.

    error_bound_oracle.py check CASES RESULTS...

CASES has one line per input: `FUNCTION INDEX BITS...`, each argument as the
bits of an F64 (an F32 argument is an F64 that is exactly an F32). Each
RESULTS file has one line per result: `BACKEND FUNCTION INDEX BITS`, the
result as the bits of an F64. For every result the oracle computes the exact
value of the function at the input and the result's error, and fails if the
error is above the function's `abs` bound, or above its `rel` bound times the
exact value's magnitude, or if a result is missing, not finite, or an input
is not a float of its parameter's type inside its @bounds. It prints, per
function and backend, the number of results, the largest error, and the
bound.
"""
import struct
import sys
from fractions import Fraction as Q


def f64(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def is_f32(x):
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0] == x
    except OverflowError:
        return False


# name: (parameters [(type, lo, hi)], exact function, abs bound, rel bound)
FUNCS = {
    "doppler": (
        [("F64", "-100", "100"), ("F64", "20", "20000"), ("F64", "-30", "50")],
        lambda u, v, t: (-(Q("331.4") + Q("0.6") * t) * v)
        / ((Q("331.4") + Q("0.6") * t + u) * (Q("331.4") + Q("0.6") * t + u)),
        "3e-13",
        None,
    ),
    "rigid": (
        [("F64", "-15", "15"), ("F64", "-15", "15"), ("F64", "-15", "15")],
        lambda a, b, c: -a * b - Q(2) * b * c - a - c,
        "1e-12",
        None,
    ),
    "poly32": (
        [("F32", "-2", "2")],
        lambda x: x * x * x - Q(2) * x + Q(1),
        "1e-5",
        None,
    ),
    "ratio32": (
        [("F32", "-10", "10"), ("F32", "-10", "10")],
        lambda x, y: (x + Q(1)) / (y * y + Q(1)),
        "1e-5",
        None,
    ),
    "mixed": (
        [("F32", "0.5", "4"), ("F32", "-3", "3")],
        lambda x, y: x * y - Q("0.1") * x,
        "2e-6",
        None,
    ),
    "relfma": (
        [("F64", "1", "2"), ("F64", "1", "2"), ("F64", "1", "2")],
        lambda a, b, c: a * b + c,
        None,
        "1e-15",
    ),
    "tiny32": (
        [("F32", "1e-22", "1e-20"), ("F32", "1e-22", "1e-20")],
        lambda x, y: x * y,
        "1e-45",
        None,
    ),
    "chain": (
        [("F64", "1", "1.001"), ("F64", "1", "1.002"), ("F64", "-0.001", "0.001")],
        lambda x, y, z: (z + (y - x * x)) * x + z,
        "2e-16",
        None,
    ),
    "tinydiv32": (
        [("F32", "1e-44", "1e-41"), ("F32", "1", "2")],
        lambda x, y: x / y,
        "5e-45",
        None,
    ),
    "tiny64": (
        [("F64", "1e-160", "1e-155"), ("F64", "1e-160", "1e-155")],
        lambda x, y: x * y,
        "1e-322",
        None,
    ),
}


def sci(q):
    """A non-negative Fraction in scientific notation, 7 digits, rounded up
    (a float would turn an error below the least F64 into 0)."""
    if q == 0:
        return "0.000000e+00"
    e = 0
    while q >= 10 * Q(10) ** e:
        e += 1
    while q < Q(10) ** e:
        e -= 1
    m = q / Q(10) ** e  # in [1, 10)
    digits = -(-m.numerator * 10**6 // m.denominator)  # rounded up
    if digits >= 10**7:
        digits //= 10
        e += 1
    d = str(digits)
    return f"{d[0]}.{d[1:]}e{e:+03d}"


def bounds_of(name):
    _, _, a, r = FUNCS[name]
    return (Q(a) if a else None, Q(r) if r else None)


def check(cases_path, results_paths):
    cases = {}
    for line in open(cases_path):
        w = line.split()
        if not w:
            continue
        name, idx = w[0], int(w[1])
        params = FUNCS[name][0]
        xs = [f64(int(b, 16)) for b in w[2:]]
        if len(xs) != len(params):
            raise SystemExit(f"case {name} {idx}: {len(xs)} arguments, {len(params)} parameters")
        for x, (ty, lo, hi) in zip(xs, params):
            if x != x or x in (float("inf"), float("-inf")):
                raise SystemExit(f"case {name} {idx}: argument {x} is not finite")
            if ty == "F32" and not is_f32(x):
                raise SystemExit(f"case {name} {idx}: argument {x!r} is not an F32")
            if not (Q(lo) <= Q(x) <= Q(hi)):
                raise SystemExit(f"case {name} {idx}: argument {x!r} is outside @bounds({lo}, {hi})")
        cases[(name, idx)] = xs
    bad = []
    stats = {}
    for path in results_paths:
        seen = set()
        for line in open(path):
            w = line.split()
            if not w:
                continue
            backend, name, idx, bits = w[0], w[1], int(w[2]), int(w[3], 16)
            xs = cases[(name, idx)]
            r = f64(bits)
            key = (name, backend)
            seen.add((name, idx))
            if r != r or r in (float("inf"), float("-inf")):
                bad.append(f"{backend} {name} {idx}: the result {r} is not finite")
                continue
            exact = FUNCS[name][1](*[Q(x) for x in xs])
            err = abs(Q(r) - exact)
            ab, rb = bounds_of(name)
            s = stats.setdefault(key, [0, Q(0), Q(0)])
            s[0] += 1
            s[1] = max(s[1], err)
            if exact != 0:
                s[2] = max(s[2], err / abs(exact))
            if ab is not None and err > ab:
                bad.append(f"{backend} {name} {idx}: error {float(err):.6g} is above abs = {FUNCS[name][2]} "
                           f"(inputs {xs}, result {r!r}, exact {float(exact)!r})")
            if rb is not None and err > rb * abs(exact):
                bad.append(f"{backend} {name} {idx}: error {float(err):.6g} is above rel = {FUNCS[name][3]} "
                           f"times |exact| = {float(abs(exact)):.6g} (inputs {xs}, result {r!r})")
        missing = [k for k in cases if k not in seen]
        if missing:
            bad.append(f"{path}: {len(missing)} results missing (first {missing[0]})")
    for (name, backend), (n, ea, er) in sorted(stats.items()):
        ab, rb = bounds_of(name)
        bound = f"abs = {FUNCS[name][2]}" if ab is not None else f"rel = {FUNCS[name][3]}"
        print(f"{backend:12} {name:8} {n:6} results  largest error {sci(ea)}  "
              f"largest relative error {sci(er)}  bound {bound}")
    if bad:
        print(f"{len(bad)} results above their bound or invalid:")
        for b in bad[:40]:
            print("  " + b)
        sys.exit(1)
    print("every result is within its bound")


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "check":
        check(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

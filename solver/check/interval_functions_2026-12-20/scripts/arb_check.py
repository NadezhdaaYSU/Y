#!/usr/bin/env python3
"""A second oracle for Y's interval sin, cos, tan, log, exp and pi(), with
Arb (python-flint), written from the manual's rules (20.8) without reading
tests/interval_functions_oracle.py's code. Each comparison is made at 1,200
bits and, while Arb cannot decide it (cos of 2^-1074 is within 2^-2149 of
1), again at twice the precision, up to 40,000 bits; past that it is a
failure.

Usage: arb_check.py CASES RESULTS...   (the files IVF_KEEP keeps)

For every result it decides what the rules ask (NaI, the empty set, exact
bits, or a range holding the function's true range over the operand), checks
the result against it, and measures how many F64s each end is beyond the
tightest end ("excess"). Prints per backend and function: results, NaI
count, largest excess; then every failure; exits 1 on any failure.
"""
import math
import struct
import sys

from flint import arb, ctx

BASE_PREC = 1200
MAX_PREC = 40000


class Undecided(Exception):
    pass


NAI = 0x7FF8000000000000
PINF = 0x7FF0000000000000
NINF = 0xFFF0000000000000
MINUS_ZERO = 0x8000000000000000
LIMIT = 2.0 ** 50


def f(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def ordinal(b):
    """F64 bits to an integer that grows with the value (-0 and +0 equal)."""
    return -(b & 0x7FFFFFFFFFFFFFFF) if b >> 63 else b


def le(a, b):
    """a <= b, decided, for arb balls (Undecided if Arb cannot tell)."""
    if a <= b:
        return True
    if a > b:
        return False
    raise Undecided


def tight_down(v):
    """The greatest F64 at or below the real `v` (an arb ball)."""
    c = float(v.mid())
    if math.isinf(c):
        c = math.copysign(sys.float_info.max, c)
    while not le(arb(c), v):
        c = math.nextafter(c, -math.inf)
    while True:
        n = math.nextafter(c, math.inf)
        if math.isinf(n) or not le(arb(n), v):
            return c
        c = n


def tight_up(v):
    return -tight_down(-v)


def decided(fn):
    """fn() at 1,200 bits, then at twice the precision while undecided."""
    prec = BASE_PREC
    while prec <= MAX_PREC:
        ctx.prec = prec
        try:
            return fn()
        except Undecided:
            prec *= 2
    raise RuntimeError("undecided at %d bits" % MAX_PREC)


def holds_point(xl, xh, start, period):
    """Some start + m * period (m an integer) lies in [xl, xh]."""
    lo = (arb(xl) - start) / period
    hi = (arb(xh) - start) / period
    m = lo.ceil()
    if not m.is_exact():
        raise Undecided
    return le(m, hi)


def expect(op, xlb, xhb):
    """('nai',), ('empty',), ('bits', lo, hi) or ('range', tl, th) with tl,
    th reals as arb (or +-inf as float)."""
    if op == "pi":
        p = arb.pi()
        return ("bits", bits(tight_down(p)), bits(tight_up(p)))
    if (xlb, xhb) == (PINF, NINF):
        return ("empty",)
    xl, xh = f(xlb), f(xhb)
    if math.isnan(xl) or math.isnan(xh) or not xl <= xh or xl == math.inf or xh == -math.inf:
        return ("nai",)
    if op in ("sin", "cos", "tan"):
        if max(abs(xl), abs(xh)) > LIMIT:
            return ("nai",) if op == "tan" else ("bits", bits(-1.0), bits(1.0))
        half_pi = arb.pi() / 2
        if op == "tan":
            if holds_point(xl, xh, half_pi, 2 * half_pi):
                return ("nai",)
            return ("range", arb(xl).tan(), arb(xh).tan())
        g = (lambda t: t.sin()) if op == "sin" else (lambda t: t.cos())
        # The two ends' values are not compared (cos(-a) is cos(a)
        # exactly, which Arb cannot decide): the tightest low end is the
        # lower of the two values' tightest low ends, and so on.
        tl = th = [g(arb(xl)), g(arb(xh))]
        peak, dip = (half_pi, 3 * half_pi) if op == "sin" else (arb(0), 2 * half_pi)
        if holds_point(xl, xh, peak, 4 * half_pi):
            th = [arb(1)]
        if holds_point(xl, xh, dip, 4 * half_pi):
            tl = [arb(-1)]
        return ("range", tl, th)
    if op == "log":
        if not xl > 0:
            return ("nai",)
        return ("range", arb(xl).log(), math.inf if xh == math.inf else arb(xh).log())
    if op == "exp":
        tl = arb(0) if xl == -math.inf else arb(xl).exp()
        th = math.inf if xh == math.inf else arb(xh).exp()
        return ("range", tl, th)
    raise ValueError(op)


def tighten(e):
    """A range's ends as the tightest F64s (at this precision)."""
    if e[0] != "range":
        return e
    tl, th = e[1], e[2]
    lo = tl if isinstance(tl, float) else min(tight_down(v) for v in tl) if isinstance(tl, list) else tight_down(tl)
    hi = th if isinstance(th, float) else max(tight_up(v) for v in th) if isinstance(th, list) else tight_up(th)
    return ("range", lo, hi)


def judge(e, lob, hib):
    if e[0] == "nai":
        return (None if (lob, hib) == (NAI, NAI) else "should be NaI"), None
    if e[0] == "empty":
        return (None if (lob, hib) == (PINF, NINF) else "should be empty"), None
    if e[0] == "bits":
        return (None if (lob, hib) == e[1:] else "should be %016x %016x" % e[1:]), (0, 0)
    if MINUS_ZERO in (lob, hib):
        return "an end is -0", None
    lo, hi = f(lob), f(hib)
    if math.isnan(lo) or math.isnan(hi):
        return "NaI where the function has a value", None
    want_lo, want_hi = e[1], e[2]
    if ordinal(lob) > ordinal(bits(want_lo)):
        return "low end above the true value", None
    if ordinal(hib) < ordinal(bits(want_hi)):
        return "high end below the true value", None
    return None, (ordinal(bits(want_lo)) - ordinal(lob), ordinal(hib) - ordinal(bits(want_hi)))


def main():
    cases = {}
    for line in open(sys.argv[1]):
        i, a, b = line.split()
        cases[int(i)] = (int(a, 16), int(b, 16))
    stats, fails = {}, []
    memo = {}
    for path in sys.argv[2:]:
        for line in open(path):
            backend, op, i, lo, hi = line.split()
            key = (op, int(i))
            if key not in memo:
                try:
                    memo[key] = decided(lambda: tighten(expect(op, *cases[int(i)])))
                except RuntimeError as err:
                    memo[key] = ("undecided", str(err))
            if memo[key][0] == "undecided":
                why, ex = memo[key][1], None
            else:
                why, ex = judge(memo[key], int(lo, 16), int(hi, 16))
            s = stats.setdefault((backend, op), [0, 0, 0])
            s[0] += 1
            s[1] += int(lo, 16) == NAI
            if ex:
                s[2] = max(s[2], *ex)
            if why:
                fails.append(f"{backend} {op} case {i} [{cases[int(i)][0]:016x}, {cases[int(i)][1]:016x}]: "
                             f"{lo} {hi}: {why}")
    for (backend, op), (n, nai, worst) in sorted(stats.items()):
        print(f"{backend} {op}: {n} results, {nai} NaI, largest excess {worst} F64s")
    for line in fails[:50]:
        print("FAIL", line)
    print(f"{len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

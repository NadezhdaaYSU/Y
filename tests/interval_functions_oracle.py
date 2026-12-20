#!/usr/bin/env python3
"""The oracle for Y's interval functions sin, cos, tan, log, exp and pi()
(tests/interval_functions.rs runs it).

Written from the rules in the manual (20.8) and the doc comment of
src/interval/elementary.rs, not from the emitters. Each true value is worked
out with mpmath at 600 bits (1200 bits as a second opinion for arguments
above 2^30), then rounded to the F64s just below and just above it: the
tightest result there could be. A result passes if it holds the true range
of the function over its operand; how many F64s it is wider than the
tightest result on each side ("excess") is measured and held to a budget.

Usage:
    interval_functions_oracle.py check CASES RESULTS...
    interval_functions_oracle.py series SERIES_CASES RESULTS...
    interval_functions_oracle.py constants ELEMENTARY_RS
    interval_functions_oracle.py near_pio2 COUNT KMAX

CASES lines:   idx xl xh          (F64s as 16 hex digits; +inf -inf is
                                   the empty set)
RESULTS lines: backend op idx lo hi

`check` prints, per backend and function, the count, the NaI count and the
largest excess, then every failure; then whether every backend gave the
same bits. Exits 1 on any failure, missing result or disagreement.
`series` checks `series(k, n, first, ratio)` results (SERIES_CASES lines:
`idx xl xh n`; RESULTS lines: `backend name idx lo hi`) for the sums named
in SERIES below: each must hold the sum's true value for every x in
[xl, xh], be NaI exactly when the ratio's bound from term n on is 1 or
more (either way within 2^-30 of 1), and, for the sums marked tight and
a point x, be within 2^-40 (relative) of the true value on each side.
`constants` checks each constant pair in elementary.rs brackets its real.
`near_pio2` prints the F64s nearest to k*pi/2 for k <= KMAX that are
closest to it (the hardest arguments for reducing sin, cos and tan).
"""
import math
import re
import struct
import sys

import mpmath
from mpmath import mp, mpf

PREC = 600
mp.prec = PREC

INF = float("inf")
MAX = 1.7976931348623157e308
NAI_BITS = 0x7FF8000000000000
POS_INF_BITS = 0x7FF0000000000000
NEG_INF_BITS = 0xFFF0000000000000
SIGN = 0x8000000000000000
OPS = ["sin", "cos", "tan", "log", "exp", "pi"]

# Past this |x|, sin and cos are [-1, 1] and tan is NaI (the rule).
TRIG_X_MAX = 2.0 ** 50

# The largest excess, in F64s on either side, a result may have. Measured
# on the cases of tests/interval_functions.rs and given room; the record
# lists the measured values. A function returning [-1, 1] or [-inf, +inf]
# for a point fails these by many orders of magnitude.
BUDGET = {"sin": 16, "cos": 16, "tan": 48, "log": 8, "exp": 8, "pi": 0}


def f_of(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def bits_of(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def ordinal(bits):
    """A number that orders F64s as their values do; -0 and +0 are 0."""
    if bits & SIGN:
        return -(bits & ~SIGN)
    return bits


def down(v):
    """The largest F64 at or below v (v an mpf or +-inf)."""
    if v == mpmath.inf:
        return INF
    if v == -mpmath.inf:
        return -INF
    try:
        d = float(v)
    except OverflowError:
        d = INF if v > 0 else -INF
    if d == INF:
        d = MAX
    if d == -INF and v >= -MAX:
        d = -MAX
    while d != -INF and mpf(d) > v:
        d = math.nextafter(d, -INF)
    while True:
        n = math.nextafter(d, INF)
        if n == INF or mpf(n) > v:
            break
        d = n
    return d


def up(v):
    return -down(-v)


def exact_f(x):
    """A finite F64 as an mpf: exact at any precision of 53 bits or more."""
    return mpf(x)


def hi_prec(fn, x):
    """fn(x) at PREC bits, checked at 2 * PREC bits for |x| > 2^30."""
    v = fn(exact_f(x))
    if abs(x) > 2.0 ** 30:
        with mp.workprec(2 * PREC):
            w = fn(exact_f(x))
        assert abs(v - w) <= abs(w) * mpf(2) ** (-PREC + 8) + mpf(2) ** (-PREC), f"oracle unstable at {x!r}"
    return v


def holds(xl, xh, start, period):
    """[xl, xh] holds start + m * period for some integer m (exact enough:
    PREC bits against F64s of magnitude at most 2^50)."""
    m = mpmath.ceil((exact_f(xl) - start) / period)
    return start + m * period <= exact_f(xh)


def near(xl, xh, start, period):
    """Some start + m * period lies within 2^-100 of [xl, xh]: an end's
    reduced argument (its enclosure, a few ulps of itself plus |k| 2^-161
    wide) could hold 0 there, and the operand may be judged to hold one. No
    F64 up to 2^50 comes that close to a multiple of pi/2, so this allows
    NaI only where the rule asks for it."""
    pad = mpf(2) ** -100
    m = mpmath.ceil((exact_f(xl) - pad - start) / period)
    return start + m * period <= exact_f(xh) + pad


class Expect:
    """What a result must be: kind "nai", "empty", "exact" (bits), or
    "range" (true range [tl, th], mpf or +-inf) with flags."""

    def __init__(self, kind, tl=None, th=None, may_nai=False, bits=None):
        self.kind, self.tl, self.th, self.may_nai, self.bits = kind, tl, th, may_nai, bits


def make_ok(xl, xh):
    """`interval(a, b)`'s rule: NaI unless a <= b, a < +inf and b > -inf."""
    return not (math.isnan(xl) or math.isnan(xh)) and xl <= xh and xl < INF and xh > -INF


def expect(op, xlb, xhb):
    if op == "pi":
        return Expect("exact", bits=(bits_of(down(mpmath.pi)), bits_of(up(mpmath.pi))))
    xl, xh = f_of(xlb), f_of(xhb)
    if xlb == POS_INF_BITS and xhb == NEG_INF_BITS:
        return Expect("empty")
    if not make_ok(xl, xh):
        return Expect("nai")
    mag = max(abs(xl), abs(xh))
    if op in ("sin", "cos", "tan"):
        if mag > TRIG_X_MAX:
            if op == "tan":
                return Expect("nai")
            return Expect("exact", bits=(bits_of(-1.0), bits_of(1.0)))
        pi = mpmath.pi
        if op == "tan":
            if holds(xl, xh, pi / 2, pi):
                return Expect("nai")
            tl, th = hi_prec(mpmath.tan, xl), hi_prec(mpmath.tan, xh)
            return Expect("range", tl, th, may_nai=near(xl, xh, pi / 2, pi))
        fn = mpmath.sin if op == "sin" else mpmath.cos
        peak, dip = (pi / 2, 3 * pi / 2) if op == "sin" else (mpf(0), pi)
        a, b = hi_prec(fn, xl), hi_prec(fn, xh)
        tl, th = min(a, b), max(a, b)
        if holds(xl, xh, peak, 2 * pi):
            th = mpf(1)
        if holds(xl, xh, dip, 2 * pi):
            tl = mpf(-1)
        return Expect("range", tl, th)
    if op == "log":
        if not xl > 0:
            return Expect("nai")
        th = mpmath.inf if xh == INF else mpmath.log(exact_f(xh))
        return Expect("range", mpmath.log(exact_f(xl)), th)
    if op == "exp":
        tl = mpf(0) if xl == -INF else mpmath.exp(exact_f(xl))
        th = mpmath.inf if xh == INF else mpmath.exp(exact_f(xh))
        return Expect("range", tl, th)
    raise ValueError(op)


def judge(op, e, lob, hib):
    """None if the result passes, else why not; and the excess (lo, hi) or
    None."""
    if e.kind == "nai":
        return (None if (lob, hib) == (NAI_BITS, NAI_BITS) else "should be NaI"), None
    if e.kind == "empty":
        return (None if (lob, hib) == (POS_INF_BITS, NEG_INF_BITS) else "should be the empty set"), None
    if e.kind == "exact":
        return (None if (lob, hib) == e.bits else f"should be {e.bits[0]:016x} {e.bits[1]:016x}"), (0, 0)
    lo, hi = f_of(lob), f_of(hib)
    if math.isnan(lo) or math.isnan(hi):
        if (lob, hib) == (NAI_BITS, NAI_BITS) and e.may_nai:
            return None, None
        return "NaI (or a NaN end) where the function has a value", None
    if lob == SIGN or hib == SIGN:
        return "an end is -0 (zero ends are +0)", None
    if not lo <= hi:
        return "low end above high end", None
    tl, th = down(e.tl), up(e.th)
    if ordinal(lob) > ordinal(bits_of(tl)):
        return f"low end above the true value (tightest {bits_of(tl):016x})", None
    if ordinal(hib) < ordinal(bits_of(th)):
        return f"high end below the true value (tightest {bits_of(th):016x})", None
    ex = (ordinal(bits_of(tl)) - ordinal(lob), ordinal(hib) - ordinal(bits_of(th)))
    if max(ex) > BUDGET[op]:
        return f"{max(ex)} F64s wider than the tightest on one side (budget {BUDGET[op]})", ex
    return None, ex


# The sums `tests/interval_functions.rs` writes with `series`: name ->
# (true value over [xl, xh] as (lo, hi) mpf, the ratio's bound q from term
# n on as a function of (xl, xh, n) or None when it has none (NaI always),
# the smallest n from which the result must be tight, or None).
def _exp_range(xl, xh):
    return mpmath.exp(mpf(xl)), mpmath.exp(mpf(xh))


def _geom_range(xl, xh):
    return 1 / (1 - mpf(xl)), 1 / (1 - mpf(xh))


def _sin_range(xl, xh):
    # The cases keep [xl, xh] inside [-pi/2, pi/2], where sin increases.
    assert -1.5 <= xl <= xh <= 1.5
    return mpmath.sin(mpf(xl)), mpmath.sin(mpf(xh))


def _ln2_range(xl, xh):
    v = mpmath.log(2)
    return v, v


SERIES = {
    # sum x^k / k!: first 1, ratio x / (k + 1).
    "exp": (_exp_range, lambda xl, xh, n: None if n < 0 else mpf(max(abs(xl), abs(xh))) / (n + 1), 30),
    # sum x^k: first 1, ratio x (no k).
    "geom": (_geom_range, lambda xl, xh, n: mpf(max(abs(xl), abs(xh))), None),
    # sum_{k>=1} 1/(k 2^k) = ln 2: first 1/2, ratio 1/2 - 1/(2 (k + 2)).
    "ln2": (_ln2_range, lambda xl, xh, n: None if n < -1 else mpf(1) / 2, 60),
    # sum (-1)^k x^(2k+1) / (2k+1)!: first x, ratio -x^2 / ((2k+2)(2k+3)).
    "sin": (_sin_range, lambda xl, xh, n: None if n < 0 else mpf(max(abs(xl), abs(xh))) ** 2 / ((2 * n + 2) * (2 * n + 3)), 12),
    # sum 1/(k+1)^2 and sum (-1)^k / (2k + 1): the ratio tends to 1, so its
    # bound over [n, +inf] is never below 1.
    "zeta2": (None, lambda xl, xh, n: None, None),
    "leibniz": (None, lambda xl, xh, n: None, None),
}


def series_check(cases_path, results_paths):
    cases = {}
    for ln in open(cases_path):
        p = ln.split()
        if p:
            cases[int(p[0])] = (f_of(int(p[1], 16)), f_of(int(p[2], 16)), int(p[3]))
    results = {}
    for path in results_paths:
        for ln in open(path):
            p = ln.split()
            if p:
                results.setdefault(p[0], {})[(p[1], int(p[2]))] = (int(p[3], 16), int(p[4], 16))
    failures = []
    for backend, rs in sorted(results.items()):
        for name, (truth, qf, tight_n) in SERIES.items():
            n_nai = n_val = 0
            for idx, (xl, xh, n) in sorted(cases.items()):
                got = rs.get((name, idx))
                if got is None:
                    failures.append(f"{backend} {name} {idx}: missing")
                    continue
                lob, hib = got
                q = qf(xl, xh, n)
                must_nai = q is None or q >= 1 + mpf(2) ** -30
                may_nai = must_nai or (q is not None and q >= 1 - mpf(2) ** -30)
                is_nai = (lob, hib) == (NAI_BITS, NAI_BITS)
                where = f"{backend} {name} {idx}: x = [{xl!r}, {xh!r}], n = {n}: [{f_of(lob)!r}, {f_of(hib)!r}]"
                if is_nai:
                    n_nai += 1
                    if not may_nai:
                        failures.append(f"{where}: NaI, but the ratio's bound is {mpmath.nstr(q, 8)} < 1")
                    continue
                n_val += 1
                if must_nai:
                    failures.append(f"{where}: should be NaI (the ratio's bound is not below 1)")
                    continue
                lo, hi = f_of(lob), f_of(hib)
                if math.isnan(lo) or math.isnan(hi) or not lo <= hi:
                    failures.append(f"{where}: not an interval")
                    continue
                tl, th = truth(xl, xh)
                if mpf(lo) > tl or mpf(hi) < th:
                    failures.append(f"{where}: does not hold the true range [{mpmath.nstr(tl, 20)}, {mpmath.nstr(th, 20)}]")
                    continue
                if tight_n is not None and n >= tight_n and xl == xh:
                    room = mpf(2) ** -40 * max(abs(tl), abs(th), mpf(2) ** -20)
                    if tl - mpf(lo) > room or mpf(hi) - th > room:
                        failures.append(f"{where}: wider than 2^-40 beyond the true range")
            print(f"{backend} {name}: {n_val} values, {n_nai} NaI")
    backends = sorted(results)
    disagree = 0
    for key in sorted(set().union(*[set(r) for r in results.values()])) if results else []:
        if len({results[b].get(key) for b in backends}) > 1:
            disagree += 1
            if disagree <= 20:
                failures.append(f"backends differ on {key}")
    print(f"{len(backends)} backends, {disagree} results where they differ")
    for f in failures[:200]:
        print("FAIL", f)
    return 1 if failures else 0


def read_cases(path):
    cases = {}
    for ln in open(path):
        p = ln.split()
        if p:
            cases[int(p[0])] = (int(p[1], 16), int(p[2], 16))
    return cases


def check(cases_path, results_paths):
    cases = read_cases(cases_path)
    results = {}
    for path in results_paths:
        for ln in open(path):
            p = ln.split()
            if not p:
                continue
            backend, op, idx = p[0], p[1], int(p[2])
            results.setdefault(backend, {})[(op, idx)] = (int(p[3], 16), int(p[4], 16))
    expected = {}
    failures = []
    for backend, rs in sorted(results.items()):
        for op in OPS:
            n = nai = 0
            worst = 0
            for idx, (xlb, xhb) in sorted(cases.items()):
                key = (op, idx)
                if key not in rs:
                    failures.append(f"{backend} {op} {idx}: missing")
                    continue
                if key not in expected:
                    expected[key] = expect(op, xlb, xhb)
                lob, hib = rs[key]
                n += 1
                nai += (lob, hib) == (NAI_BITS, NAI_BITS)
                why, ex = judge(op, expected[key], lob, hib)
                if ex is not None:
                    worst = max(worst, *ex)
                if why is not None:
                    failures.append(
                        f"{backend} {op} {idx}: x = [{f_of(xlb)!r}, {f_of(xhb)!r}] "
                        f"({xlb:016x} {xhb:016x}) gave [{f_of(lob)!r}, {f_of(hib)!r}] "
                        f"({lob:016x} {hib:016x}): {why}"
                    )
            print(f"{backend} {op}: {n} results, {nai} NaI, largest excess {worst} F64s")
    # Every backend the same bits.
    backends = sorted(results)
    disagree = 0
    for key in sorted(set().union(*[set(r) for r in results.values()])) if results else []:
        seen = {results[b].get(key) for b in backends}
        if len(seen) > 1:
            disagree += 1
            if disagree <= 20:
                failures.append(f"backends differ on {key}: " + ", ".join(
                    f"{b} {results[b].get(key)[0]:016x} {results[b].get(key)[1]:016x}"
                    if results[b].get(key) else f"{b} missing" for b in backends))
    print(f"{len(backends)} backends, {disagree} results where they differ")
    for f in failures[:200]:
        print("FAIL", f)
    if len(failures) > 200:
        print(f"... and {len(failures) - 200} more")
    return 1 if failures else 0


def constants(path):
    """Each `(0x..., 0x...)` pair in elementary.rs named below must be the
    F64s just below and just above its real; each single part must be the
    F64 it is said to be, with the significant bits it is said to have."""
    src = open(path).read()
    pairs = {
        "PI": mpmath.pi,
        "TWO_OVER_PI": 2 / mpmath.pi,
        "INV_LN2": 1 / mpmath.log(2),
    }
    bad = 0
    for name, v in pairs.items():
        m = re.search(rf"const {name}: \(u64, u64\) = \((0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+)\)", src)
        assert m, name
        lo, hi = int(m.group(1), 16), int(m.group(2), 16)
        ok = (lo, hi) == (bits_of(down(v)), bits_of(up(v)))
        bad += not ok
        print(f"{name}: {'ok' if ok else 'WRONG'}")

    def single(name):
        m = re.search(rf"const {name}: u64 = (0x[0-9A-Fa-f]+);", src)
        assert m, name
        return f_of(int(m.group(1), 16))

    def pair(name):
        m = re.search(rf"const {name}: \(u64, u64\) = \((0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+)\)", src)
        assert m, name
        return f_of(int(m.group(1), 16)), f_of(int(m.group(2), 16))

    def sig_bits(x):
        m, _ = math.frexp(x)
        n = 0
        m = abs(m)
        while m != int(m):
            m *= 2
            n += 1
        return n

    m = re.search(r"const PIO2_PARTS: \[u64; 4\] = \[([^\]]*)\];", src)
    assert m, "PIO2_PARTS"
    parts = [f_of(int(t.strip(), 16)) for t in m.group(1).split(",")]
    rest_pair = pair("PIO2_REST")
    rest = mpmath.pi / 2 - sum(mpf(c) for c in parts)
    ok = all(sig_bits(c) <= 27 for c in parts) and rest_pair == (down(rest), up(rest))
    bad += not ok
    print(f"PIO2 parts: {[sig_bits(c) for c in parts]} bits, the rest bracketed: {'ok' if ok else 'WRONG'}")
    hi = single("LN2_HI")
    lo = pair("LN2_LO")
    rest = mpmath.log(2) - mpf(hi)
    ok = sig_bits(hi) <= 32 and (lo[0], lo[1]) == (down(rest), up(rest))
    bad += not ok
    print(f"LN2 parts: HI {sig_bits(hi)} bits, LO brackets the rest: {'ok' if ok else 'WRONG'}")
    return 1 if bad else 0


def near_pio2(count, kmax):
    """The F64s nearest k*pi/2 (1 <= k <= kmax) that are closest to it,
    relative to their ulp: printed as `bits k distance_in_ulps`."""
    best = []
    with mp.workprec(200):
        h = mpmath.pi / 2
        for k in range(1, kmax + 1):
            v = k * h
            d = float(v)
            for x in (d, math.nextafter(d, -INF), math.nextafter(d, INF)):
                dist = abs(mpf(x) - v) / mpf(math.ulp(x))
                best.append((dist, k, x))
            if len(best) > 4 * count:
                best.sort()
                best = best[:count]
    best.sort()
    for dist, k, x in best[:count]:
        print(f"{bits_of(x):016x} {k} {mpmath.nstr(dist, 5)}")
    return 0


def main(argv):
    if len(argv) >= 3 and argv[1] == "check":
        return check(argv[2], argv[3:])
    if len(argv) >= 3 and argv[1] == "series":
        return series_check(argv[2], argv[3:])
    if len(argv) == 3 and argv[1] == "constants":
        return constants(argv[2])
    if len(argv) == 4 and argv[1] == "near_pio2":
        return near_pio2(int(argv[2]), int(argv[3]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))

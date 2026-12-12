#!/usr/bin/env python3
"""The exact oracle for Y's `Interval` (tests/interval.rs runs it).

Written from the rules in the manual (and the doc comment of
src/interval.rs), not from the emitters: every expected end is computed
here with exact rationals (`fractions.Fraction`) and rounded once, down for
a low end and up for a high one. Nothing is imported from or shared with the
compiler; the constants are spelled out below.

Usage:
    interval_oracle.py check CASES RESULTS...   compare backends' results
    interval_oracle.py literals LITERALS        check literal rounding

CASES lines:   idx al ah bl bh v n     (F64s as 16 hex digits, n decimal)
RESULTS lines: backend op idx r0 r1    (16 hex digits each; r1 is 0 for a
                                        scalar result)
LITERALS lines: decimal lo hi          (the ends Y gave `interval(d, d)`)

Prints one line per backend with its count, then every difference, and
exits 1 if there is any difference or a result is missing.
"""
import math
import struct
import sys
from fractions import Fraction

INF = float("inf")
MAX = 1.7976931348623157e308
F_MAX = Fraction(MAX)
NAN_BITS = 0x7FF8000000000000  # both ends of "not an interval" (NaI)
POS_INF_BITS = 0x7FF0000000000000
NEG_INF_BITS = 0xFFF0000000000000


def f_of(bits):
    return struct.unpack("<d", struct.pack("<Q", bits))[0]


def bits_of(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


# ── Extended reals: a Fraction, or the float +inf / -inf ──────────────

def ext(x):
    """A finite F64 as an exact rational; an infinity stays itself."""
    return x if math.isinf(x) else Fraction(x)


def e_add(a, b):
    if isinstance(a, float) or isinstance(b, float):
        s = [v for v in (a, b) if isinstance(v, float)]
        assert len(set(s)) == 1, "inf - inf cannot arise from valid intervals"
        return s[0]
    return a + b


def e_neg(a):
    return -a


def e_mul(a, b):
    # The rule: a product of 0 and an infinity is 0.
    if a == 0 or b == 0:
        return Fraction(0)
    if isinstance(a, float) or isinstance(b, float):
        neg = (a < 0) != (b < 0)
        return -INF if neg else INF
    return a * b


def e_div(a, b):
    """a / b for b != 0; None for inf / inf, a corner whose limit is not a
    single value and never the only place an extreme is reached."""
    assert b != 0
    if isinstance(b, float):
        if isinstance(a, float):
            return None
        return Fraction(0)
    if isinstance(a, float):
        return a if b > 0 else -a
    return a / b


def e_lt(a, b):
    return a < b


# ── Rounding an exact value to an F64 ─────────────────────────────────

def plus_zero(x):
    return 0.0 if x == 0 else x


def rd(q):
    """The greatest F64 <= q (an extended real); +0 for zero."""
    if isinstance(q, float):
        return q
    if q > F_MAX:
        return MAX
    if q < -F_MAX:
        return -INF
    f = float(q)  # correctly rounded to nearest (CPython's int / int)
    if Fraction(f) > q:
        f = math.nextafter(f, -INF)
    return plus_zero(f)


def ru(q):
    """The least F64 >= q; +0 for zero."""
    if isinstance(q, float):
        return q
    if q > F_MAX:
        return INF
    if q < -F_MAX:
        return -MAX
    f = float(q)
    if Fraction(f) < q:
        f = math.nextafter(f, INF)
    return plus_zero(f)


def sqrt_rd(x):
    """The greatest F64 whose square is <= x (x >= 0)."""
    if math.isinf(x):
        return x
    q = Fraction(x)
    f = math.sqrt(x)
    while Fraction(f) ** 2 > q:
        f = math.nextafter(f, -INF)
    while Fraction(math.nextafter(f, INF)) ** 2 <= q:
        f = math.nextafter(f, INF)
    return plus_zero(f)


def sqrt_ru(x):
    """The least F64 whose square is >= x (x >= 0)."""
    if math.isinf(x):
        return x
    q = Fraction(x)
    f = math.sqrt(x)
    while Fraction(f) ** 2 < q:
        f = math.nextafter(f, INF)
    while f > 0 and Fraction(math.nextafter(f, -INF)) ** 2 >= q:
        f = math.nextafter(f, -INF)
    return plus_zero(f)


# ── The values of the type ────────────────────────────────────────────

NAI = "nai"
EMPTY = "empty"


def make(a, b):
    """interval(a, b)."""
    if math.isnan(a) or math.isnan(b) or a > b or a == INF or b == -INF:
        return NAI
    return (plus_zero(a), plus_zero(b))


def mk(a_bits, b_bits):
    """The harness's constructor: [+inf, -inf] is the empty set."""
    if a_bits == POS_INF_BITS and b_bits == NEG_INF_BITS:
        return EMPTY
    return make(f_of(a_bits), f_of(b_bits))


def ends(x):
    """The two F64 ends a value is stored as."""
    if x == NAI:
        return (f_of(NAN_BITS), f_of(NAN_BITS))
    if x == EMPTY:
        return (INF, -INF)
    return x


def strict(*xs):
    """NaI if any is NaI, else the empty set if any is empty, else None."""
    if NAI in xs:
        return NAI
    if EMPTY in xs:
        return EMPTY
    return None


def iv(lo, hi):
    return (plus_zero(lo), plus_zero(hi))


def op_add(x, y):
    s = strict(x, y)
    if s:
        return s
    return iv(rd(e_add(ext(x[0]), ext(y[0]))), ru(e_add(ext(x[1]), ext(y[1]))))


def op_sub(x, y):
    s = strict(x, y)
    if s:
        return s
    return iv(rd(e_add(ext(x[0]), e_neg(ext(y[1])))), ru(e_add(ext(x[1]), e_neg(ext(y[0])))))


def op_neg(x):
    s = strict(x)
    if s:
        return s
    return iv(-x[1], -x[0])


def op_mul(x, y):
    s = strict(x, y)
    if s:
        return s
    prods = [e_mul(ext(a), ext(b)) for a in x for b in y]
    return iv(rd(min(prods)), ru(max(prods)))


def op_div(x, y):
    s = strict(x, y)
    if s:
        return s
    if y[0] <= 0 <= y[1]:
        return NAI
    # Every quotient of an end of x by an end of y: the extremes are among
    # them (y does not hold 0).
    quots = [q for q in (e_div(ext(a), ext(b)) for a in x for b in y) if q is not None]
    return iv(rd(min(quots)), ru(max(quots)))


def op_sqrt(x):
    s = strict(x)
    if s:
        return s
    if x[0] < 0:
        return NAI
    return iv(sqrt_rd(x[0]), sqrt_ru(x[1]))


def op_abs(x):
    s = strict(x)
    if s:
        return s
    lo, hi = x
    if lo >= 0:
        return iv(lo, hi)
    if hi <= 0:
        return iv(-hi, -lo)
    return iv(0.0, max(-lo, hi))


def op_square(x):
    s = strict(x)
    if s:
        return s
    lo, hi = ext(x[0]), ext(x[1])
    if lo >= 0:
        a, b = e_mul(lo, lo), e_mul(hi, hi)
    elif hi <= 0:
        a, b = e_mul(hi, hi), e_mul(lo, lo)
    else:
        a, b = Fraction(0), max(e_mul(lo, lo), e_mul(hi, hi))
    return iv(rd(a), ru(b))


def power_chain(m, n, rnd):
    """The rule's binary powering of the magnitude m, each product rounded
    by `rnd`."""
    r, b = 1.0, m
    while n > 0:
        if n & 1:
            r = rnd(e_mul(ext(r), ext(b)))
        n >>= 1
        if n > 0:
            b = rnd(e_mul(ext(b), ext(b)))
    return r


def op_pow(x, n):
    s = strict(x)
    if s:
        return s
    if n < 0:
        return NAI
    if n == 0:
        return (1.0, 1.0)
    lo, hi = x
    dl, ul = power_chain(abs(lo), n, rd), power_chain(abs(lo), n, ru)
    dh, uh = power_chain(abs(hi), n, rd), power_chain(abs(hi), n, ru)
    odd = n % 2 == 1
    if lo >= 0:
        return iv(dl, uh)
    if hi <= 0:
        return iv(-ul, -dh) if odd else iv(dh, ul)
    return iv(-ul, uh) if odd else iv(0.0, max(ul, uh))


def exact_pow_range(x, n):
    """The exact least and greatest x^n over x (n >= 1, finite ends or not)."""
    def p(v):
        if isinstance(v, float):
            return v if (n % 2 == 1 or v > 0) else -v
        return v ** n
    lo, hi = ext(x[0]), ext(x[1])
    a, b = p(lo), p(hi)
    vals = [a, b]
    if lo < 0 < hi and n % 2 == 0:
        vals.append(Fraction(0))
    return min(vals), max(vals)


def op_min(x, y):
    s = strict(x, y)
    if s:
        return s
    return iv(min(x[0], y[0]), min(x[1], y[1]))


def op_max(x, y):
    s = strict(x, y)
    if s:
        return s
    return iv(max(x[0], y[0]), max(x[1], y[1]))


def op_hull(x, y):
    if NAI in (x, y):
        return NAI
    if x == EMPTY:
        return y
    if y == EMPTY:
        return x
    return iv(min(x[0], y[0]), max(x[1], y[1]))


def op_intersect(x, y):
    if NAI in (x, y):
        return NAI
    if EMPTY in (x, y):
        return EMPTY
    lo, hi = max(x[0], y[0]), min(x[1], y[1])
    if lo > hi:
        return EMPTY
    return iv(lo, hi)


def op_width(x):
    if x in (NAI, EMPTY):
        return f_of(NAN_BITS)
    return ru(e_add(ext(x[1]), e_neg(ext(x[0]))))


def op_mid(x):
    if x in (NAI, EMPTY):
        return f_of(NAN_BITS)
    lo, hi = x
    if lo == -INF and hi == INF:
        return 0.0
    if lo == -INF:
        return -MAX
    if hi == INF:
        return MAX
    s = lo + hi  # Python floats round to nearest, as the rule says
    if math.isfinite(s):
        return s / 2
    return lo / 2 + hi / 2


FALSE, TRUE, UNKNOWN = 0, 1, 2


def tri(all_hold, none_hold):
    if all_hold:
        return TRUE
    if none_hold:
        return FALSE
    return UNKNOWN


def op_cmp(rel, x, y):
    """Between unknown reals a in x and b in y."""
    if NAI in (x, y) or EMPTY in (x, y):
        return UNKNOWN
    (xl, xh), (yl, yh) = x, y
    if rel == "lt":
        return tri(xh < yl, xl >= yh)
    if rel == "le":
        return tri(xh <= yl, xl > yh)
    if rel == "gt":
        return op_cmp("lt", y, x)
    if rel == "ge":
        return op_cmp("le", y, x)
    point = xl == xh == yl == yh
    apart = xh < yl or yh < xl
    if rel == "eq":
        return tri(point, apart)
    if rel == "ne":
        return tri(apart, point)
    raise ValueError(rel)


def op_contains(x, v):
    if x == NAI or math.isnan(v):
        return UNKNOWN
    if math.isinf(v) or x == EMPTY:
        return FALSE
    return TRUE if x[0] <= v <= x[1] else FALSE


def op_subset(x, y):
    if NAI in (x, y):
        return UNKNOWN
    if x == EMPTY:
        return TRUE
    if y == EMPTY:
        return FALSE
    return TRUE if (y[0] <= x[0] and x[1] <= y[1]) else FALSE


# ── What each op of the harness gives ─────────────────────────────────

def expected(op, case):
    """(r0, r1) as bits, as the harness encodes them: an interval's two
    ends; an F64; a Tribool or bool as 0.0, 1.0 or 2.0 with r1 = 0."""
    al, ah, bl, bh, v, n = case
    x, y = mk(al, ah), mk(bl, bh)
    vf = f_of(v)
    two = {
        "add": lambda: op_add(x, y), "sub": lambda: op_sub(x, y),
        "mul": lambda: op_mul(x, y), "div": lambda: op_div(x, y),
        "neg": lambda: op_neg(x), "sqrt": lambda: op_sqrt(x),
        "abs": lambda: op_abs(x), "square": lambda: op_square(x),
        "pow": lambda: op_pow(x, n), "min": lambda: op_min(x, y),
        "max": lambda: op_max(x, y), "hull": lambda: op_hull(x, y),
        "intersect": lambda: op_intersect(x, y),
        "make": lambda: make(f_of(al), f_of(ah)),
    }
    if op in two:
        lo, hi = ends(two[op]())
        return bits_of(lo), bits_of(hi)
    if op == "width":
        return bits_of(op_width(x)), 0
    if op == "mid":
        return bits_of(op_mid(x)), 0
    if op in ("lt", "le", "gt", "ge", "eq", "ne"):
        t = op_cmp(op, x, y)
    elif op == "contains":
        t = op_contains(x, vf)
    elif op == "subset":
        t = op_subset(x, y)
    elif op == "is_valid":
        t = TRUE if x != NAI else FALSE
    elif op == "is_empty":
        t = TRUE if x == EMPTY else FALSE
    else:
        raise ValueError("unknown op " + op)
    return bits_of(float(t)), 0


OPS = ["add", "sub", "mul", "div", "neg", "sqrt", "abs", "square", "pow",
       "min", "max", "hull", "intersect", "make", "width", "mid", "lt", "le",
       "gt", "ge", "eq", "ne", "contains", "subset", "is_valid", "is_empty"]


def read_cases(path):
    cases = {}
    for line in open(path):
        p = line.split()
        if len(p) != 7:
            continue
        cases[int(p[0])] = tuple(int(h, 16) for h in p[1:6]) + (int(p[6]),)
    return cases


def check(cases_path, result_paths):
    cases = read_cases(cases_path)
    want = {}
    seen = {}
    wrong = []
    enclosure_checked = 0
    for path in result_paths:
        for line in open(path):
            p = line.split()
            if len(p) != 5:
                continue
            backend, op, idx = p[0], p[1], int(p[2])
            got = (int(p[3], 16), int(p[4], 16))
            key = (op, idx)
            if key not in want:
                want[key] = expected(op, cases[idx])
            seen.setdefault(backend, set()).add(key)
            if got != want[key]:
                c = cases[idx]
                wrong.append(
                    "%s %s case %d (x=[%r, %r] y=[%r, %r] v=%r n=%d): got %016x %016x, "
                    "exact %016x %016x" % (backend, op, idx, f_of(c[0]), f_of(c[1]), f_of(c[2]),
                                           f_of(c[3]), f_of(c[4]), c[5], got[0], got[1],
                                           want[key][0], want[key][1]))
    # pow is not tightest; check separately that it holds the exact range.
    for (op, idx), (l, h) in want.items():
        if op != "pow":
            continue
        c = cases[idx]
        x, n = mk(c[0], c[1]), c[5]
        if x in (NAI, EMPTY) or n < 1 or n > 64:
            continue
        lo_x, hi_x = exact_pow_range(x, n)
        if not (ext(f_of(l)) <= lo_x and hi_x <= ext(f_of(h))):
            wrong.append("pow case %d: [%r, %r] does not hold the exact range" % (idx, f_of(l), f_of(h)))
        enclosure_checked += 1
    expected_keys = {(op, i) for op in OPS for i in cases}
    for backend, keys in sorted(seen.items()):
        missing = expected_keys - keys
        print("%s: %d results, %d missing" % (backend, len(keys), len(missing)))
        if missing:
            wrong.append("%s: %d results missing, e.g. %s" % (backend, len(missing), sorted(missing)[:5]))
    print("pow results checked to hold the exact range: %d" % enclosure_checked)
    print("differences: %d" % len(wrong))
    for w in wrong[:200]:
        print(w)
    return 1 if wrong or not seen else 0


def literals(path):
    wrong = 0
    count = 0
    for line in open(path):
        p = line.split()
        if len(p) != 3:
            continue
        q = Fraction(p[0])
        want = (bits_of(rd(q)), bits_of(ru(q)))
        got = (int(p[1], 16), int(p[2], 16))
        count += 1
        if got != want:
            wrong += 1
            print("literal %s: got %016x %016x, exact %016x %016x" % (p[0], got[0], got[1], want[0], want[1]))
    print("literals: %d checked, %d differences" % (count, wrong))
    return 1 if wrong or count == 0 else 0


if __name__ == "__main__":
    if sys.argv[1] == "check":
        sys.exit(check(sys.argv[2], sys.argv[3:]))
    if sys.argv[1] == "literals":
        sys.exit(literals(sys.argv[2]))
    sys.exit("usage: interval_oracle.py check CASES RESULTS... | literals FILE")

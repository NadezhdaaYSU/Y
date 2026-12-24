#!/usr/bin/env python3
"""The constants of src/stdlib/math.ysu, and the error bounds its fast paths use.

`src/stdlib/math.ysu` computes exp, log, sin, cos and pow with integers only.
Its tables and polynomials stand between lines `// BEGIN name` and
`// END name`; this script writes those blocks.

    python3 constants.py            # check the blocks in math.ysu, print the bounds
    python3 constants.py --write    # write the blocks into math.ysu

Two parts, kept apart on purpose:

* choosing the coefficients (`choose`, needs mpmath): a Chebyshev fit at 200
  digits, rounded to words. Nothing depends on this being right;
* bounding the error (`bounds`, plain integers and fractions): from the
  rounded words alone, how far the polynomial is from the function, and how
  much each truncated multiply and shift can add.

The distance of a polynomial P from its function is bounded without sampling:
the function's Taylor polynomial T has a remainder bounded by its next terms,
D = P - T is written in the Chebyshev basis on the interval with exact
fractions, and |D| is at most the sum of the absolute coefficients there,
since |T_k| <= 1.
"""
from fractions import Fraction as Fr
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "..", "..", "src", "stdlib", "math.ysu")

# ---------------------------------------------------------------- constants
# Each is a pair of fractions (low, high) around the true value, from series
# with integer arithmetic.
BITS = 1500


def _enclose(terms_sum, slack):
    return Fr(terms_sum - slack, 1 << BITS), Fr(terms_sum + slack, 1 << BITS)


def _atan_inv(n):
    """atan(1/n) * 2^BITS, floor of each term: within the number of terms."""
    one = 1 << BITS
    total, k, power = 0, 0, one // n
    while power:
        term = power // (2 * k + 1)
        total += -term if k & 1 else term
        power //= n * n
        k += 1
    return total, 2 * k + 2


def _atanh_inv(n):
    one = 1 << BITS
    total, k, power = 0, 0, one // n
    while power:
        total += power // (2 * k + 1)
        power //= n * n
        k += 1
    return total, 2 * k + 2


def _pi():
    a, sa = _atan_inv(5)
    b, sb = _atan_inv(239)
    return _enclose(16 * a - 4 * b, 16 * sa + 4 * sb)


def _ln2():
    # ln 2 = 18 atanh(1/26) - 2 atanh(1/4801) + 8 atanh(1/8749)
    a, sa = _atanh_inv(26)
    b, sb = _atanh_inv(4801)
    c, sc = _atanh_inv(8749)
    return _enclose(18 * a - 2 * b + 8 * c, 18 * sa + 2 * sb + 8 * sc)


PI = _pi()
LN2 = _ln2()
assert PI[1] - PI[0] < Fr(1, 1 << 1400) and LN2[1] - LN2[0] < Fr(1, 1 << 1400)


def inverse(pair):
    return 1 / pair[1], 1 / pair[0]


def floor_scaled(pair, bits):
    """floor(x * 2^bits), decided by both ends of the enclosure."""
    lo = pair[0].numerator * (1 << bits) // pair[0].denominator
    hi = pair[1].numerator * (1 << bits) // pair[1].denominator
    assert lo == hi, "the enclosure is too wide"
    return lo


def scale_pair(pair, k):
    return pair[0] * k, pair[1] * k


def ln_enclosure(x):
    """An enclosure of ln(x) for a fraction 1/2 <= x <= 2, by 2 atanh((x-1)/(x+1))."""
    s = (x - 1) / (x + 1)
    assert abs(s) <= Fr(1, 3)
    one = 1 << BITS
    total, k = 0, 0
    power = s
    n = 0
    s2 = s * s
    # work in integers: floor every term
    p = s.numerator * one // s.denominator
    while abs(p) > 1:
        total += p // (2 * k + 1)
        p = p * s2.numerator // s2.denominator
        k += 1
        n += 1
    slack = 4 * n + 8
    return Fr(2 * (total - slack), one), Fr(2 * (total + slack), one)


# -------------------------------------------------------------- polynomials
class Poly:
    """c_0 + u (c_1 + u (c_2 + ...)) in fixed point, as math.ysu evaluates it.

    `u` is in [0, 1). Level k holds the word (or pair of words) Q_k, which
    stands for Q_k / 2^scale[k]. The levels from `wide` - 1 down to 0 are 128
    bits wide with scale `top`, those above are 64 bits wide. The signs of the
    multiplies: '+' adds u * Q, '-' subtracts it, '?' does either, one choice
    for the whole polynomial (log, where u is |z| and z has a sign): there the
    word sg is 0 to add and all ones to subtract.
    """

    def __init__(self, name, coef, wide, top, sign, u_words, scale=None):
        self.name, self.sign, self.wide, self.top, self.u_words = name, sign, wide, top, u_words
        n = len(coef)
        # The largest value of each level: every coefficient is positive, and
        # u * Q_{k+1} < Q_{k+1}, so a sum of what may be added bounds it.
        reach = Fr(0)
        limit = [None] * n
        for k in range(n - 1, -1, -1):
            reach = Fr(coef[k]) + (reach if sign != "-" else 0)
            limit[k] = reach
        self.scale = []
        for k in range(n):
            if k < wide:
                self.scale.append(top)
                assert limit[k] * (1 << top) < (1 << 128)
            else:
                s = 56
                while limit[k] * (Fr(2) ** (s + 1)) < (1 << 64) - 64:
                    s += 1
                self.scale.append(s)
        if scale:
            assert all(a <= b for a, b in zip(scale, self.scale))
            self.scale = scale
        self.word = [round(Fr(coef[k]) * (1 << self.scale[k])) for k in range(n)]
        self.n = n

    def exact(self):
        """The coefficients the words stand for."""
        return [Fr(self.word[k], 1 << self.scale[k]) for k in range(self.n)]

    def evaluation_error(self):
        """A bound on |computed - exact| for the polynomial of the words, at
        any u, and a check that no level can overflow or go negative.

        Every multiply and shift rounds down:
          64 x 64, high word:           loses less than one unit
          the low word of a two-word u: less than Q * 2^-64
          a shift to the right:         less than one unit of its result
          128 x 128, top two words:     less than three units
          64 x 128, top two words:      less than one unit
          t ^ sg for -t (sign '?'):     one unit too low
        """
        c = self.exact()
        n = self.n
        err = Fr(0)
        hi = lo = c[n - 1]
        for k in range(n - 2, -1, -1):
            s, t = Fr(1, 1 << self.scale[k]), Fr(1, 1 << self.scale[k + 1])
            top_q = hi + err
            loss = Fr(0)
            if k + 1 >= self.wide:
                if self.u_words == 2:
                    loss += top_q / (1 << 64)
                if k >= self.wide:
                    loss += t
                    if self.scale[k + 1] != self.scale[k]:
                        loss += s
                else:
                    assert self.scale[k + 1] + 64 >= self.scale[k]
                    loss += s
            else:
                loss += (3 if self.u_words == 2 else 1) * s
            if self.sign == "?":
                loss += s
            err = err + loss
            new_hi = c[k] + (hi if self.sign != "-" else 0)
            new_lo = c[k] - (hi if self.sign != "+" else 0)
            width = 128 if k < self.wide else 64
            assert new_lo - err > 0, "a level can go negative"
            assert (new_hi + err) * (1 << self.scale[k]) < (1 << width), "a level can overflow"
            hi, lo = new_hi, new_lo
        self.lo, self.hi = lo, hi
        return err


def chebyshev_bound(coef, lo, hi):
    """max |sum coef[k] x^k| on [lo, hi], from above: the sum of the absolute
    Chebyshev coefficients on that interval."""
    n = len(coef)
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    # substitute x = mid + half t (Horner on coefficient lists)
    out = [Fr(0)] * n
    for k in range(n - 1, -1, -1):
        new = [Fr(0)] * n
        for i in range(n):
            if out[i]:
                new[i] += out[i] * mid
                if i + 1 < n:
                    new[i + 1] += out[i] * half
        new[0] += coef[k]
        out = new
    # t^k in Chebyshev polynomials
    cheb = [Fr(0)] * n
    power = [Fr(0)] * (n + 1)
    power[0] = Fr(1)
    for k in range(n):
        for i in range(n):
            cheb[i] += out[k] * power[i]
        new = [Fr(0)] * (n + 1)
        for i in range(n):
            if power[i]:
                if i == 0:
                    new[1] += power[0]
                else:
                    new[i + 1] += power[i] / 2
                    new[i - 1] += power[i] / 2
        power = new
    return sum(abs(v) for v in cheb)


def rounded(x, bits=420):
    """x rounded to a multiple of 2^-bits: keeps the fractions short."""
    return Fr(round(x * (1 << bits)), 1 << bits)


def fit_error(poly_coef, taylor, tail, lo, hi):
    """|P - f| on [lo, hi], where |f - taylor| <= tail there."""
    n = max(len(poly_coef), len(taylor))
    d = [rounded((poly_coef[k] if k < len(poly_coef) else 0) - (taylor[k] if k < len(taylor) else 0))
         for k in range(n)]
    span = max(abs(lo), abs(hi), 1)
    slack = sum(Fr(1, 1 << 420) * span ** k for k in range(n))
    return chebyshev_bound(d, lo, hi) + tail + slack


def log2_of(x):
    """log2 of a positive fraction, for printing."""
    from math import log2
    n, d = x.numerator, x.denominator
    s = max(n.bit_length(), d.bit_length()) - 60
    return log2(n) - log2(d) if s < 900 else (log2(n >> (n.bit_length() - 60)) + n.bit_length() - 60) - (
        log2(d >> (d.bit_length() - 60)) + d.bit_length() - 60)


# ------------------------------------------------------- the text in math.ysu
def word(x):
    assert 0 <= x < 1 << 64
    return f"__y_w({x >> 32}, {x & 0xFFFFFFFF})"


def horner_text(p, u, names):
    """The Horner steps for the polynomial `p` in the variable `u` (its word
    names, high first). `names`: a function from a level's word to its text,
    for coefficients chosen at run time; `word` otherwise."""
    lines = []
    n = p.n
    lines.append(f"let mut q: U64 = {names(n - 1, 0)};")
    for k in range(n - 2, p.wide - 1, -1):
        d = p.scale[k + 1] - p.scale[k]
        t = f"mul_hi_u64({u[0]}, q)" + (f" >> {d}" if d else "")
        if p.sign == "+":
            lines.append(f"q = {names(k, 0)} + ({t});")
        elif p.sign == "-":
            lines.append(f"q = {names(k, 0)} - ({t});")
        else:
            lines.append(f"q = {names(k, 0)} + (({t}) ^ sg);")
    if p.wide == 0:
        return lines
    # the last 64-bit level times u, as a pair of words at the scale `top`
    k = p.wide - 1
    d = 64 + p.scale[k + 1] - p.top
    assert 0 < d < 64
    lines.append(f"let mut t1: U64 = mul_hi_u64({u[0]}, q);")
    lines.append(f"let mut t0: U64 = (({u[0]} * q) >> {d}) | (t1 << {64 - d});")
    lines.append(f"t1 = t1 >> {d};")
    for k in range(p.wide - 1, -1, -1):
        c1, c0 = names(k, 1), names(k, 0)
        q1, q0 = ("let mut q1: U64", "let mut q0: U64") if k == p.wide - 1 else ("q1", "q0")
        if p.sign == "+":
            lines.append(f"{q1} = __y_addh({c1}, {c0}, t1, t0);")
            lines.append(f"{q0} = {c0} + t0;")
        elif p.sign == "-":
            lines.append(f"{q1} = __y_subh({c1}, {c0}, t1, t0);")
            lines.append(f"{q0} = {c0} - t0;")
        else:
            lines.append("t1 = t1 ^ sg;")
            lines.append("t0 = t0 ^ sg;")
            lines.append(f"{q1} = __y_addh({c1}, {c0}, t1, t0);")
            lines.append(f"{q0} = {c0} + t0;")
        if k:
            if p.u_words == 2:
                lines.append(f"t1 = __y_mulh({u[0]}, {u[1]}, q1, q0);")
                lines.append(f"t0 = __y_mull({u[0]}, {u[1]}, q1, q0);")
            else:
                lines.append(f"t1 = __y_mul1h({u[0]}, q1, q0);")
                lines.append(f"t0 = __y_mul1l({u[0]}, q1, q0);")
    return lines


# ------------------------------------------------------------- the functions
def choose(function, degree, lo, hi, digits=120):
    """Near-best polynomial coefficients, as fractions. Needs mpmath."""
    from mpmath import mp, chebyfit
    old = mp.dps
    mp.dps = digits
    try:
        c = chebyfit(function, [lo, hi], degree + 1)
        return [Fr(int(mp.nint(v * mp.mpf(2) ** 380)), 1 << 380) for v in reversed(c)]
    finally:
        mp.dps = old


def taylor_exp2(n):
    """(2^f - 1) / f = sum L^(k+1) f^k / (k+1)!, L = ln 2; the tail on [0, 1]."""
    out, term = [], Fr(1)
    L = rounded(LN2[0], 600)
    for k in range(1, n + 1):
        term = rounded(term * L / k, 600)
        out.append(term)
    return out, term  # the tail is less than its first term * 2 < the last term kept


def taylor_log(n, a, factor=Fr(1)):
    """log1p(a s u) / (a s u) for s = +-1: sum (-a s)^k u^k / (k+1), times `factor`."""
    out = [factor * (-a) ** k / (k + 1) for k in range(n)]
    return out, abs(factor) * a ** n


def taylor_trig(n, odd):
    """sin(h pi/4) / h (odd) or cos(h pi/4) in v = h^2, on [0, 1]."""
    q = rounded(PI[0] / 4, 600)
    out = []
    term = q if odd else Fr(1)
    for k in range(n):
        out.append(term if k % 2 == 0 else -term)
        a = 2 * k + (2 if odd else 1)
        term = rounded(term * q * q / (a * (a + 1)), 600)
    return out, abs(out[-1])


def signs(coef, sign):
    """Coefficients for the words: all positive, the signs being in the steps."""
    out = [abs(c) for c in coef]
    for k, c in enumerate(coef):
        assert c > 0 if sign == "+" or k % 2 == 0 else c < 0, "a coefficient has the wrong sign"
    return out


def fn(name, params, body):
    args = ", ".join(f"{p}: U64" for p in params)
    return ["@reproducible", "@unsafe", f"fn {name}({args}) -> U64 {{"] + ["    " + b for b in body] + ["}"]


def table_fn(name, comment, words):
    """A function from an index to a word: LLVM makes a table of the chain."""
    body = [f"if j == {i} {{ return {w}; }}" for i, w in enumerate(words[:-1])]
    body.append(f"return {words[-1]};")
    return [f"// {comment}"] + fn(name, ["j"], body)


def constant_fn(name, comment, value):
    return [f"// {comment}"] + fn(name, [], [f"return {word(value)};"])


# How much log's reduction uses: z = m c - 1 with c = CELL[j] / 1024.
CELL = [1024] + [round(Fr(1024) / (1 + Fr(j, 16))) for j in range(1, 16)] + [512]
FIX = 117  # fraction bits of the sums e ln 2 - ln c + ln(1 + z), below 2^10
FIX2 = 116  # and of the same in log2, below 1075


def cell_reach():
    """max |z| over the cells, and the least |log x| outside the two cells
    around 1, over it; both exact."""
    reach = Fr(0)
    for j, c in enumerate(CELL):
        lo = 1 + (Fr(2 * j - 1, 32) if j else 0)
        hi = 1 + (Fr(2 * j + 1, 32) if j < 16 else 1)
        reach = max(reach, abs(lo * Fr(c, 1024) - 1), abs(hi * Fr(c, 1024) - 1))
    return reach


def trig_scales(sin, cos, wide, top):
    a = Poly("sin", sin, wide, top, "-", 2)
    b = Poly("cos", cos, wide, top, "-", 2)
    return [min(p, q) for p, q in zip(a.scale, b.scale)]


def alternate(coef):
    return [c if k % 2 == 0 else -c for k, c in enumerate(coef)]


def parse_words(text, name):
    """The words of block `name` in math.ysu, in order: [(function, [ints])]."""
    m = re.search(rf"// BEGIN {name}\n(.*?)// END {name}\n", text, re.S)
    assert m, f"no block {name} in math.ysu"
    return [(int(h) << 32) | int(l) for h, l in re.findall(r"__y_w\((\d+), (\d+)\)", m.group(1))]


# -------------------------------------------------------------- all of them
def functions():
    """The functions the polynomials stand for (mpmath)."""
    from mpmath import mp

    def exp2(f):
        return mp.log(2) if f == 0 else mp.expm1(f * mp.log(2)) / f

    def log1p(u):
        return mp.mpf(1) if u == 0 else mp.log1p(u / 32) / (u / 32)

    def sin(v):
        return mp.pi / 4 if v == 0 else mp.sin(mp.sqrt(v) * mp.pi / 4) / mp.sqrt(v)

    def cos(v):
        return mp.cos(mp.sqrt(v) * mp.pi / 4)

    return {"exp2": exp2, "log": log1p, "log2": lambda u: log1p(u) / mp.log(2), "sin": sin, "cos": cos}


# block: (functions, degree, 128-bit levels, scale of those, sign, words of u)
KERNELS = {
    "exp2": (("exp2",), 13, 4, 127, "+", 2),
    "log": (("log",), 11, 2, 127, "?", 1),
    "log2": (("log2",), 13, 4, 127, "?", 1),
    "trig": (("sin", "cos"), 8, 3, 127, "-", 2),
    "exp2_32": (("exp2",), 11, 0, 63, "+", 1),
    "log_32": (("log",), 9, 0, 63, "?", 1),
    "trig_32": (("sin", "cos"), 7, 0, 63, "-", 1),
}
# the word(s) that hold u, high first
VARIABLE = {
    "exp2": ("f1", "f0"),
    "log": ("w",),
    "log2": ("w",),
    "trig": ("u1", "u0"),
    "exp2_32": ("f",),
    "log_32": ("w",),
    "trig_32": ("u",),
}


def taylor_of(name):
    """(coefficients, tail, low end, high end) of the function's own series."""
    if name == "exp2":
        return taylor_exp2(60) + (Fr(0), Fr(1))
    if name == "log":
        return taylor_log(80, Fr(1, 32)) + (Fr(-1), Fr(1))
    if name == "log2":
        lo, hi = inverse(LN2)
        c, tail = taylor_log(80, Fr(1, 32), rounded(lo, 600))
        return c, tail + (hi - lo) * 2 + Fr(1, 1 << 590), Fr(-1), Fr(1)
    return taylor_trig(40, name == "sin") + (Fr(0), Fr(1))


class Kernel:
    """The polynomials of one block, with the bounds of each."""

    def __init__(self, block):
        names, degree, wide, top, sign, u_words = KERNELS[block]
        self.block, self.names = block, names
        n = degree + 1
        fs = functions()
        coefs = {}
        for name in names:
            lo = -1 if name in ("log", "log2") else 0
            coefs[name] = signs(choose(fs[name], degree, lo, 1), sign)
        polys = [Poly(name, coefs[name], wide, top, sign, u_words) for name in names]
        scale = [min(p.scale[k] for p in polys) for k in range(n)]
        if names == ("exp2",):
            # Q must not be above (2^f - 1) / f: lower its constant term by
            # what the fit may be too high.
            T, tail, lo, hi = taylor_of("exp2")
            p = Poly("exp2", coefs["exp2"], wide, top, sign, u_words, scale)
            self.lowered = fit_error(p.exact(), T, tail, lo, hi) * Fr(9, 8)
            coefs["exp2"][0] -= self.lowered
        self.polys = [Poly(name, coefs[name], wide, top, sign, u_words, scale) for name in names]
        self.fit, self.eval = {}, {}
        for p in self.polys:
            T, tail, lo, hi = taylor_of(p.name)
            c = p.exact() if sign == "+" else alternate(p.exact())
            self.fit[p.name] = fit_error(c, T, tail, lo, hi)
            self.eval[p.name] = p.evaluation_error()
        if names == ("exp2",):
            # Never above: with L what the constant term was lowered by, P + L
            # is within L of the function.
            p = self.polys[0]
            T, tail, lo, hi = taylor_of("exp2")
            c = p.exact()
            c[0] += self.lowered
            assert fit_error(c, T, tail, lo, hi) <= self.lowered, "1 + f Q(f) could reach 2"

    def error(self, name):
        return self.fit[name] + self.eval[name]

    def text(self):
        p = self.polys[0]
        wide, top = p.wide, p.top
        if len(self.polys) == 1:
            def names(k, part):
                w = p.word[k]
                return word((w >> 64) if part else (w & M64)) if k < wide else word(w)
        else:
            q = self.polys[1]

            def names(k, part):
                a, b = p.word[k], q.word[k]
                if k < wide:
                    a, b = ((a >> 64, b >> 64) if part else (a & M64, b & M64))
                return f"__y_pick(sg, {word(a)}, {word(b)})"
        out = [f"// {', '.join(self.names)}: degree {p.n - 1}, words scaled by 2^{p.scale}; the polynomial"]
        for r in self.polys:
            out.append(f"// is within 2^{log2_of(self.fit[r.name]):.1f} of {r.name}, its evaluation within "
                       f"2^{log2_of(self.eval[r.name]):.1f} of the polynomial")
        return out + horner_text(p, VARIABLE[self.block], names)


M64 = (1 << 64) - 1
UNIT64, UNIT32 = Fr(1, 1 << 116), Fr(1, 1 << 87)  # what __y_round64's and __y_round32's eb counts


def least_logs():
    """For each (e, j) of log's sum outside the two cells around 1, with e the
    exponent after the last cell's step: (max |z|, min |ln x|), as fractions.
    e beyond -2 .. 2 only makes |ln x| larger."""
    out = []
    for j, c in enumerate(CELL):
        lo = 1 + (Fr(2 * j - 1, 32) if j else Fr(0))
        hi = 1 + (Fr(2 * j + 1, 32) if j < 16 else Fr(1))
        cc = Fr(c, 1024)
        z = max(abs(lo * cc - 1), abs(hi * cc - 1))
        if j == 16:
            lo, hi = lo / 2, hi / 2
        for e in range(-2, 3):
            if e == 0 and j in (0, 16):
                continue
            a = ln_enclosure(lo)
            b = ln_enclosure(hi)
            low = a[0] + e * (LN2[0] if e > 0 else LN2[1])
            high = b[1] + e * (LN2[1] if e > 0 else LN2[0])
            least = min(abs(low), abs(high))
            assert (low > 0) == (high > 0), (e, j)
            out.append((e, j, z, least))
    return out


def bounds(kernels):
    """The error bounds eb of math.ysu's roundings, as fractions of the value
    scaled to [1, 2), with the reasoning in the comments."""
    out = {}
    two = Fr(2)

    def p2(n):
        return Fr(2) ** n

    ln2 = LN2[1]
    # exp: T is less than 2 units of 2^-117 low (log2 e cut to 127 bits, the
    # product cut), the shift loses 1 more, the flipped bits of 1 - f 2^-128:
    # f is off by less than 3.01 * 2^-117, and 2^f by at most 2 ln 2 times that.
    f_err = Fr(301, 100) * p2(-117)
    out["exp"] = 2 * ln2 * f_err + kernels["exp2"].error("exp2") + 3 * p2(-127)
    # log around 1: the relative error of q (q >= 0.98) and one unit of a
    # product that is at least 2^126 * 0.98; the scaled value is below 2.
    q_err = kernels["log"].error("log")
    low = Fr(98, 100)
    near = 2 * (q_err / low + p2(-126) / low)
    # log elsewhere: |z| times q's error, units of 2^-117 for the shift, the
    # flips and the table, |e| of them for e ln 2; over |ln x|.
    far = Fr(0)
    for e, j, z, least in least_logs():
        far = max(far, 2 * (z * q_err + (6 + abs(e)) * p2(-117)) / least)
    # |e| <= 1075 beyond that: |ln x| >= |e| ln 2 - ln 2 >= |e| / 3
    far = max(far, 2 * (Fr(1, 32) * q_err + 6 * p2(-117)) / 1 + 6 * p2(-117))
    out["log"] = max(near, far)
    # pow: log2 the same way, then t = |y log2 x| < 1077 (beyond, the result
    # is 0 or infinite), then 2^t.
    q_err = kernels["log2"].error("log2")
    low = Fr(141, 100)
    rel = q_err / low + p2(-126) / low
    for e, j, z, least in least_logs():
        rel = max(rel, (z * q_err + 6 * p2(-FIX2)) * ln2 / least)
    rel += p2(-125)
    out["log2 (relative)"] = rel
    out["pow"] = 2 * ln2 * (1077 * rel + Fr(301, 100) * p2(-117)) + kernels["exp2"].error("exp2") + 3 * p2(-127)
    # cos: h is within 2^-125 + 2^-128, u = h^2 within 2.3 * 2^-125 + 3 * 2^-128,
    # and |dcos/du| <= 0.31, |d(sin/h)/du| <= 0.09; the value is above 0.707.
    u_err = Fr(23, 10) * p2(-125) + 3 * p2(-128)
    c_err = kernels["trig"].error("cos") + Fr(31, 100) * u_err
    s_err = kernels["trig"].error("sin") + Fr(9, 100) * u_err
    low = Fr(707, 1000)
    # sin: h's own relative error is added at run time (eb in __y_sincos).
    out["trig"] = max(2 * c_err, 2 * (s_err / low + 4 * p2(-127) / low))
    # F32: the same sums with 64-bit words.
    out["exp32"] = 2 * ln2 * (p2(-64) + f_err) + kernels["exp2_32"].error("exp2") + p2(-63)
    q_err = kernels["log_32"].error("log")
    low = Fr(98, 100)
    near = 2 * (q_err / low + p2(-62) / low)
    far = Fr(0)
    for e, j, z, least in least_logs():
        far = max(far, 2 * (z * q_err + p2(-68) + (6 + abs(e)) * p2(-117)) / least)
    out["log32"] = max(near, far)
    u_err = 2 * (p2(-64) + p2(-100)) + p2(-64)
    c_err = kernels["trig_32"].error("cos") + Fr(31, 100) * u_err
    s_err = kernels["trig_32"].error("sin") + Fr(9, 100) * u_err
    low = Fr(707, 1000)
    # h >= 2^-34 (the F32 search in the record): its error 2^-101 is 2^-67 of it
    out["trig32"] = max(2 * c_err, 2 * (s_err / low + p2(-62) / low + p2(-67) + p2(-63)))
    return out


def ceil(x):
    return -((-x.numerator) // x.denominator)


def blocks():
    """name -> the lines between BEGIN and END."""
    kernels = {b: Kernel(b) for b in KERNELS}
    eb = bounds(kernels)
    out = {}
    lines = []
    log2e = floor_scaled(inverse(LN2), 127)
    lines += constant_fn("__y_log2e1", "log2(e) * 2^127, rounded down: high word, low word", log2e >> 64)
    lines += constant_fn("__y_log2e0", "", log2e & M64)
    ln2 = floor_scaled(LN2, FIX)
    lines += constant_fn("__y_ln2_117h", f"ln(2) * 2^{FIX}, rounded down", ln2 >> 64)
    lines += constant_fn("__y_ln2_117l", "", ln2 & M64)
    lines += [f"// Bounds on the error of the fast paths, in units of 2^-116 (F64) and 2^-87",
              "// (F32) of a value scaled to [1, 2):"]
    for name, key, unit in (("exp", "exp", UNIT64), ("log", "log", UNIT64), ("trig", "trig", UNIT64),
                            ("pow", "pow", UNIT64), ("pow32", "pow", UNIT32), ("exp32", "exp32", UNIT32),
                            ("log32", "log32", UNIT32), ("trig32", "trig32", UNIT32)):
        value = ceil(eb[key] / unit) + 2
        lines += constant_fn(f"__y_eb_{name}", f"2^{log2_of(eb[key]):.2f}", value)
    out["scalars"] = [l for l in lines if l != "// "]

    t = [0] + [floor_scaled(scale_pair(ln_enclosure(Fr(1024, c)), 1), FIX) for c in CELL[1:16]] + [0]
    out["log_tables"] = (
        table_fn("__y_log_c", "1024 c for cell j, c near 1 / (1 + j/16); 1/2 in the last", [str(c) for c in CELL])
        + table_fn("__y_log_t1", f"-ln c * 2^{FIX}, rounded down (0 in the last cell): high word",
                   [word(v >> 64) for v in t])
        + table_fn("__y_log_t0", "the low word", [word(v & M64) for v in t]))
    inv = inverse(LN2)
    t2 = [0]
    for c in CELL[1:16]:
        a, b = ln_enclosure(Fr(1024, c))
        t2.append(floor_scaled((a * inv[0], b * inv[1]), FIX2))
    t2.append(0)
    out["log2_tables"] = (
        table_fn("__y_log2_t1", f"-log2 c * 2^{FIX2}, rounded down (0 in the last cell): high word",
                 [word(v >> 64) for v in t2])
        + table_fn("__y_log2_t0", "the low word", [word(v & M64) for v in t2]))
    two_pi = floor_scaled(scale_pair(inverse(PI), 2), 64 * 22)
    out["two_over_pi"] = table_fn("__y_two_over_pi", "bits 64 j + 1 to 64 j + 64 after the point of 2/pi, for j < 22",
                                  [word((two_pi >> (64 * (21 - i))) & M64) for i in range(22)])

    def limbs(name, comment, value):
        body = [f"r[{i}] = {(value >> (32 * i)) & 0xFFFFFFFF};" for i in range(12)]
        return [f"// {comment}", "@reproducible", "@unsafe",
                f"fn {name}(r: &mut [U32; 12]) -> U64 {{"] + ["    " + b for b in body] + ["    return 0;", "}"]

    out["mp_constants"] = (limbs("__y_mp_ln2", "r = ln 2, rounded down", floor_scaled(LN2, 320))
                           + limbs("__y_mp_half_pi", "r = pi/2, rounded down", floor_scaled(scale_pair(PI, Fr(1, 2)), 320)))
    for b, k in kernels.items():
        out[b] = k.text()
    return out, kernels, eb


def with_blocks(text, out):
    for name, lines in out.items():
        pattern = re.compile(rf"^( *)// BEGIN {name}\n.*?^ *// END {name}\n", re.S | re.M)
        m = pattern.search(text)
        assert m, f"no block {name} in math.ysu"
        pad = m.group(1)
        body = "".join(pad + l + "\n" for l in lines)
        text = text[:m.start()] + f"{pad}// BEGIN {name}\n{body}{pad}// END {name}\n" + text[m.end():]
    return text


def main():
    text = open(SOURCE).read()
    out, kernels, eb = blocks()
    new = with_blocks(text, out)
    for b, k in kernels.items():
        for name in k.names:
            print(f"{b:8} {name:5} fit 2^{log2_of(k.fit[name]):.2f} evaluation 2^{log2_of(k.eval[name]):.2f}")
    for name, v in eb.items():
        print(f"bound {name}: 2^{log2_of(v):.2f}")
    if "--write" in sys.argv[1:]:
        open(SOURCE, "w").write(new)
        print("wrote the blocks into", os.path.relpath(SOURCE))
        return 0
    if new != text:
        print("the blocks in math.ysu are not what this script writes")
        return 1
    print("the blocks in math.ysu are what this script writes")
    return 0


if __name__ == "__main__":
    sys.exit(main())

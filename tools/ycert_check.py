#!/usr/bin/env python3
"""ycert_check.py PROGRAM.ysu CERT...: check certificates of Y `prove` blocks.

This checker shares no code with the compiler. For each certificate it

1. reads the statement of the prove block the certificate names from the
   program itself, with its own parser, and requires the certificate's copy
   (variables, domains, lets, both sides, relation) to be the same, so a
   certificate of a different statement is rejected;
2. checks that the root box holds the domain (the decimals as written, taken
   as exact rationals);
3. rebuilds the split tree: every split point lies strictly inside its box,
   the left piece takes the part below the point and the right piece the part
   above, so the leaves cover the root box with no gap and no overlap beyond
   their shared faces (a leaf's box is the one the splits give it; the
   certificate does not repeat it);
4. at every leaf, evaluates `lhs - rhs` over the leaf's box in exact rational
   interval arithmetic and requires it to lie inside the leaf's stored bound,
   and the stored bound to decide the relation (`>`: its low end above 0, and
   so on). A square root has no exact rational value: its stored bound
   [l, h] is accepted when its argument [a, b], computed exactly, has a >= 0,
   (l <= 0 or l * l <= a), h >= 0 and b <= h * h, so [l, h] holds sqrt of
   every value in [a, b]; the evaluation goes on with [l, h].

A version 2 certificate (`ycert 2`, written when the statement uses `exp`,
`log`, `sin`, `cos`, `tan` or `pi()`) has a line `bounds N` where version 1
has `sqrts N`: each leaf stores a bound for every square root and every one
of these functions, in the order the evaluation meets them. None has an
exact rational value, so each stored bound [l, h] is checked like a square
root's: it must hold f(t) for every t of the argument [a, b] computed
exactly. The checker decides each comparison with its own enclosures (see
"the functions" below), raising the precision until the comparison is
decided, up to PREC_MAX bits; one still undecided there rejects the
certificate. exp: l <= exp(a) and exp(b) <= h. log: a > 0, l <= log(a) and
log(b) <= h. sin and cos: the least and greatest value over [a, b], from the
ends and from every peak (value 1) and dip (-1) that k pi/2 for an integer k
puts inside it. tan: no pole (pi/2 + k pi) in [a, b], l <= tan(a) and
tan(b) <= h. pi(): l <= pi <= h. A version 1 certificate whose statement
uses one of them is rejected.

Exact interval evaluation of the same expression lies inside the rounded one
the compiler computed, so a certificate of a true statement written by a
correct prover passes. It prints `OK` for each certificate that passes;
otherwise the first reason it fails. Exit status 0 only if all pass.
"""
import sys
from fractions import Fraction

OPS1 = {"neg", "sqrt", "abs", "square"}
OPS2 = {"+", "-", "*", "/", "min", "max"}
FUNCS = {"exp", "log", "sin", "cos", "tan"}
RELS = {">", ">=", "<", "<="}


class Bad(Exception):
    pass


# ── numbers ──

def dyadic(tok, infinite_ok=False):
    """`MpE` is M * 2**E. `inf` and `-inf` only where `infinite_ok`."""
    if tok in ("inf", "-inf"):
        if not infinite_ok:
            raise Bad(f"an infinite end where a finite one is needed: {tok}")
        return float(tok)
    m, sep, e = tok.partition("p")
    if not sep or not m.lstrip("-").isdigit() or not e.lstrip("-").isdigit():
        raise Bad(f"not a dyadic number: {tok!r}")
    m, e = int(m), int(e)
    return Fraction(m) * (Fraction(2) ** e)


def decimal(tok):
    """A decimal as written in the program (`-1`, `0.25`), exactly."""
    t = tok[1:] if tok.startswith("-") else tok
    whole, _, frac = t.partition(".")
    if not whole.isdigit() or (frac and not frac.isdigit()) or ("." in t and not frac):
        raise Bad(f"not a decimal number: {tok!r}")
    return Fraction(tok)


# ── the program's statement, read with this checker's own parser ──

PUNCT2 = {">=", "<=", "==", "!=", "->", "::", "..", "&&", "||", "<<", ">>",
          "+=", "-=", "*=", "/=", "%=", "=>"}


def tokens(src):
    """(kind, text, line): kind is `id`, `num`, `str` or `p` (punctuation)."""
    out, i, line, n = [], 0, 1, len(src)
    while i < n:
        c = src[i]
        if c == "\n":
            line += 1
            i += 1
        elif c.isspace():
            i += 1
        elif src.startswith("//", i):
            while i < n and src[i] != "\n":
                i += 1
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            line += src.count("\n", i, j)
            i = j
        elif c == '"' or c == "'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            line += src.count("\n", i, j)
            out.append(("str", src[i:j + 1], line))
            i = j + 1
        elif c.isalpha() or c == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            out.append(("id", src[i:j], line))
            i = j
        elif c.isdigit():
            j = i
            while j < n and src[j].isdigit():
                j += 1
            if j + 1 < n and src[j] == "." and src[j + 1].isdigit():
                j += 1
                while j < n and src[j].isdigit():
                    j += 1
            out.append(("num", src[i:j], line))
            i = j
        elif src[i:i + 2] in PUNCT2:
            out.append(("p", src[i:i + 2], line))
            i += 2
        else:
            out.append(("p", c, line))
            i += 1
    return out


class Statement:
    def __init__(self, vars_, domain, lets, lhs, rel, rhs):
        self.vars, self.domain, self.lets = vars_, domain, lets
        self.lhs, self.rel, self.rhs = lhs, rel, rhs


def find_statement(src, name):
    """The prove block `name` at the top level of the program."""
    toks = tokens(src)
    depth, hits = 0, []
    for k, (kind, text, _) in enumerate(toks):
        if kind == "p" and text == "{":
            depth += 1
        elif kind == "p" and text == "}":
            depth -= 1
        elif (depth == 0 and kind == "id" and text == "prove" and k + 2 < len(toks)
              and toks[k + 1] == ("id", name, toks[k + 1][2]) and toks[k + 2][1] == ":"):
            hits.append(k)
    if not hits:
        raise Bad(f"the program has no prove block named {name}")
    if len(hits) > 1:
        raise Bad(f"the program has {len(hits)} prove blocks named {name}")
    return StatementParser(toks, hits[0] + 3).parse()


class StatementParser:
    def __init__(self, toks, pos):
        self.t, self.p = toks, pos

    def peek(self):
        return self.t[self.p] if self.p < len(self.t) else ("eof", "", 0)

    def take(self, text=None, kind=None):
        k, x, _ = self.peek()
        if (text is not None and x != text) or (kind is not None and k != kind) or k == "eof":
            raise Bad(f"the prove block does not parse at {x!r}")
        self.p += 1
        return x

    def end(self):
        neg = self.peek()[1] == "-"
        if neg:
            self.p += 1
        return ("-" if neg else "") + self.take(kind="num")

    def parse(self):
        if self.take(kind="id") != "forall":
            raise Bad("the prove block has no `forall`")
        vars_, domain = [], {}
        while True:
            v = self.take(kind="id")
            self.take("in")
            self.take("[")
            lo = self.end()
            self.take(",")
            hi = self.end()
            self.take("]")
            vars_.append(v)
            domain[v] = (lo, hi)
            if self.peek()[1] != ",":
                break
            self.p += 1
        self.take("{")
        lets = []
        while self.peek()[:2] == ("id", "let"):
            self.p += 1
            n = self.take(kind="id")
            self.take("=")
            lets.append((n, self.expr()))
            self.take(";")
        lhs = self.expr()
        rel = self.take()
        if rel not in RELS:
            raise Bad(f"the prove block's relation {rel!r} is not one of > >= < <=")
        rhs = self.expr()
        if self.peek()[1] == ";":
            self.p += 1
        self.take("}")
        return Statement(vars_, domain, lets, lhs, rel, rhs)

    # The same precedence as Y: unary minus above * and /, above + and -,
    # each left to right.
    def expr(self):
        e = self.term()
        while self.peek()[1] in ("+", "-"):
            op = self.take()
            e = [op, e, self.term()]
        return e

    def term(self):
        e = self.unary()
        while self.peek()[1] in ("*", "/"):
            op = self.take()
            e = [op, e, self.unary()]
        return e

    def unary(self):
        if self.peek()[1] == "-":
            self.p += 1
            return ["neg", self.unary()]
        return self.primary()

    def primary(self):
        kind, text, _ = self.peek()
        if kind == "num":
            self.p += 1
            return text
        if kind == "id":
            self.p += 1
            if self.peek()[1] != "(":
                return text
            self.p += 1
            if self.peek()[1] == ")":  # `pi()`
                self.p += 1
                return [text]
            args = [self.expr()]
            while self.peek()[1] == ",":
                self.p += 1
                args.append(self.expr())
            self.take(")")
            return [text] + args
        if text == "(":
            self.p += 1
            e = self.expr()
            self.take(")")
            return e
        raise Bad(f"the prove block does not parse at {text!r}")


def parse_sexpr(text):
    toks = text.replace("(", " ( ").replace(")", " ) ").split()
    pos = 0

    def one():
        nonlocal pos
        if pos >= len(toks):
            raise Bad("an expression ends early")
        t = toks[pos]
        pos += 1
        if t == "(":
            items = []
            while True:
                if pos >= len(toks):
                    raise Bad("an unclosed (")
                if toks[pos] == ")":
                    pos += 1
                    return items
                items.append(one())
        if t == ")":
            raise Bad("an unexpected )")
        return t

    e = one()
    if pos != len(toks):
        raise Bad("text after an expression")
    return e


# ── exact interval arithmetic: an interval is (lo, hi) of Fractions ──

def iadd(x, y):
    return (x[0] + y[0], x[1] + y[1])


def isub(x, y):
    return (x[0] - y[1], x[1] - y[0])


def imul(x, y):
    ps = [x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1]]
    return (min(ps), max(ps))


def idiv(x, y):
    if y[0] <= 0 <= y[1]:
        raise Bad("a divisor holds 0")
    qs = [x[0] / y[0], x[0] / y[1], x[1] / y[0], x[1] / y[1]]
    return (min(qs), max(qs))


def iabs(x):
    if x[0] >= 0:
        return x
    if x[1] <= 0:
        return (-x[1], -x[0])
    return (Fraction(0), max(-x[0], x[1]))


def ipow(x, n):
    if n == 0:
        return (Fraction(1), Fraction(1))
    if n % 2 == 1:
        return (x[0] ** n, x[1] ** n)
    a = iabs(x)
    return (a[0] ** n, a[1] ** n)


# ── the functions ──
#
# Each enclosure below is a pair of Fractions [lo, hi] holding the true value.
# They are computed in fixed point: an integer n stands for n * 2**-P, and
# every rounding is downward for a low end and upward for a high end, so a
# low end never rises above, and a high end never falls below, what it bounds.
# A series is cut where its next term is at most one unit, and the rest is
# bounded and added. `decide` raises the precision until a comparison is
# settled. The true values compared are irrational except exp(0) = 1,
# log(1) = 0, sin(0) = tan(0) = 0 and cos(0) = 1 (Lindemann-Weierstrass),
# which are taken exactly, so every comparison is settled at some precision.

PREC0 = 64
PREC_MAX = 1 << 14


def cdiv(a, b):
    """ceil(a / b) for an integer a and b > 0."""
    return -((-a) // b)


def fixed(q, P):
    """floor and ceil of q * 2**P."""
    n, d = q.numerator << P, q.denominator
    return n // d, cdiv(n, d)


def log2_size(q):
    """An integer within 1 of log2 |q|, for q != 0."""
    return abs(q.numerator).bit_length() - q.denominator.bit_length()


def show(q):
    """q for a message: exactly, or approximately when it is long (an exact
    argument can have thousands of digits, more than Python prints)."""
    if not isinstance(q, Fraction):
        return str(q)
    bits = abs(q.numerator).bit_length() + q.denominator.bit_length()
    if bits <= 512:
        return str(q)
    e = log2_size(q)
    return f"about {float(q / Fraction(2) ** e)!r} * 2^{e} (a fraction of {bits} bits)"


def atanh_fixed(z, P):
    """[lo, hi] in units of 2**-P holding atanh(z) for a Fraction 0 <= z <= 1/3.

    atanh z = sum z^(2j+1) / (2j+1); after term j the rest is at most
    z^(2j+1) / (2j+1) / (1 - z^2) <= z^(2j+1) / (2j+1) * 9/8."""
    if not 0 <= z <= Fraction(1, 3):
        raise Bad(f"atanh of {z} outside [0, 1/3]")
    tl, th = fixed(z, P)  # z^(2j+1) * 2^P, rounded down and up
    z2l, z2h = (tl * tl) >> P, cdiv(th * th, 1 << P)
    sl = sh = 0
    j = 0
    while th > 1:
        sl += tl // (2 * j + 1)
        sh += cdiv(th, 2 * j + 1)
        tl, th = (tl * z2l) >> P, cdiv(th * z2h, 1 << P)
        j += 1
    sh += cdiv(th * 9, 8 * (2 * j + 1))
    return sl, sh


_LN2 = [0, 0, 0]  # P, lo, hi


def ln2_fixed(P):
    """ln 2 = 2 atanh(1/3), in units of 2**-P."""
    if _LN2[0] < P:
        Q = max(P, 2 * _LN2[0])
        lo, hi = atanh_fixed(Fraction(1, 3), Q)
        _LN2[:] = [Q, 2 * lo, 2 * hi]
    Q, lo, hi = _LN2
    return lo >> (Q - P), cdiv(hi, 1 << (Q - P))


def log_bounds(q, p):
    """An enclosure of log q for a Fraction q > 0, about p bits past the
    larger of 1 and |log q|'s leading bit."""
    if q <= 0:
        raise Bad(f"log of {q}")
    if q == 1:
        return Fraction(0), Fraction(0)
    e = log2_size(q)
    f = q / Fraction(2) ** e  # in (1/2, 2)
    if f * f > 2:
        f, e = f / 2, e + 1
    elif 2 * f * f < 1:
        f, e = f * 2, e - 1
    z = (f - 1) / (f + 1)  # |z| <= 3 - 2 sqrt 2 < 0.1716
    P = p + 16 + abs(e).bit_length() + (max(0, -log2_size(z)) if z else 0)
    lo, hi = atanh_fixed(abs(z), P)
    if z < 0:
        lo, hi = -hi, -lo
    l2lo, l2hi = ln2_fixed(P)
    elo, ehi = (e * l2lo, e * l2hi) if e >= 0 else (e * l2hi, e * l2lo)
    return Fraction(2 * lo + elo, 1 << P), Fraction(2 * hi + ehi, 1 << P)


def atan_inv_fixed(n, P):
    """[lo, hi] in units of 2**-P holding atan(1/n) for an integer n >= 2:
    sum (-1)^j / ((2j+1) n^(2j+1)), alternating with falling terms, so the
    rest after a term is at most the next term."""
    tl, th = (1 << P) // n, cdiv(1 << P, n)  # n^-(2j+1) * 2^P
    n2 = n * n
    sl = sh = 0
    j = 0
    while th > 1:
        if j % 2 == 0:
            sl += tl // (2 * j + 1)
            sh += cdiv(th, 2 * j + 1)
        else:
            sl -= cdiv(th, 2 * j + 1)
            sh -= tl // (2 * j + 1)
        tl, th = tl // n2, cdiv(th, n2)
        j += 1
    return sl - th, sh + th


_PI = [0, 0, 0]  # P, lo, hi


def pi_fixed(P):
    """pi = 16 atan(1/5) - 4 atan(1/239) (Machin), in units of 2**-P."""
    if _PI[0] < P:
        Q = max(P, 2 * _PI[0])
        a5 = atan_inv_fixed(5, Q)
        a239 = atan_inv_fixed(239, Q)
        _PI[:] = [Q, 16 * a5[0] - 4 * a239[1], 16 * a5[1] - 4 * a239[0]]
    Q, lo, hi = _PI
    return lo >> (Q - P), cdiv(hi, 1 << (Q - P))


def pi_bounds(p):
    lo, hi = pi_fixed(p + 8)
    return Fraction(lo, 1 << (p + 8)), Fraction(hi, 1 << (p + 8))


def sin_cos_fixed(R, P):
    """Enclosures of sin r and cos r in units of 2**-P for r = R * 2**-P with
    0 <= r <= 1: Taylor series with alternating, falling terms (r^2 / ((2j+2)
    (2j+3)) < 1), so the rest after a term is at most the next term."""
    R2, den = R * R, 1 << (2 * P)

    def series(first, k0):
        tl = th = first  # the term, times 2^P, rounded down and up
        sl = sh = 0
        j = 0
        while th > 1:
            if j % 2 == 0:
                sl, sh = sl + tl, sh + th
            else:
                sl, sh = sl - th, sh - tl
            d = (2 * j + k0 + 1) * (2 * j + k0 + 2) * den
            tl, th = (tl * R2) // d, cdiv(th * R2, d)
            j += 1
        return sl - th, sh + th

    return series(R, 1), series(1 << P, 0)


def sin_cos_bounds(x, p):
    """Enclosures (sin x, cos x), each a pair of Fractions, for a Fraction x,
    or None when the precision is too low to place x among the multiples of
    pi/2."""
    if x == 0:
        return (Fraction(0), Fraction(0)), (Fraction(1), Fraction(1))
    size = log2_size(x)
    if abs(size) > PREC_MAX:
        raise Bad(f"sin or cos of an argument near 2^{size}, beyond what this checker evaluates")
    P = p + 16 + max(0, size) + max(0, -size)
    pl, ph = pi_fixed(P)
    # k: the integer nearest x / (pi/2) by the middle of pi's enclosure; any
    # k is right, this one keeps r small.
    k = round(x * Fraction(1 << (P + 2), pl + ph))
    ends = [x - k * Fraction(ph, 1 << (P + 1)), x - k * Fraction(pl, 1 << (P + 1))]
    rlo, rhi = min(ends), max(ends)  # r = x - k pi/2 lies here
    R0 = ((rlo + rhi) / 2 * (1 << P)).__floor__()
    r0 = Fraction(R0, 1 << P)
    eps = max(r0 - rlo, rhi - r0)  # sin and cos change by at most |r - r0|
    if abs(R0) > (1 << P):
        return None
    (sl, sh), (cl, ch) = sin_cos_fixed(abs(R0), P)
    if R0 < 0:
        sl, sh = -sh, -sl
    one = Fraction(1)
    s = (max(-one, Fraction(sl, 1 << P) - eps), min(one, Fraction(sh, 1 << P) + eps))
    c = (max(-one, Fraction(cl, 1 << P) - eps), min(one, Fraction(ch, 1 << P) + eps))
    ns, nc = (-s[1], -s[0]), (-c[1], -c[0])
    return [(s, c), (c, ns), (ns, nc), (nc, s)][k % 4]


def decide(test, what):
    """test(p) is True, False, or None if precision p does not settle it.
    `what` names the comparison for the message (a string, or a function
    that makes one, so that nothing is printed unless it is needed)."""
    p = PREC0
    while p <= PREC_MAX:
        r = test(p)
        if r is not None:
            return r
        p *= 2
    raise Bad(f"{what() if callable(what) else what}: not settled at {PREC_MAX} bits")


def compare(v, rel, enclose, what):
    """Whether `v rel f`, where enclose(p) encloses the value f (or is None)."""
    def test(p):
        e = enclose(p)
        if e is None:
            return None
        lo, hi = e
        if rel == "<=":
            return True if v <= lo else False if v > hi else None
        return True if v >= hi else False if v < lo else None  # ">="
    return decide(test, what)


def quarter_turns(a, b):
    """The integers k with k pi/2 in [a, b], as (first, last); last < first
    when there is none. k pi/2 is irrational unless k = 0, so it is never an
    end other than 0, and each is settled at some precision."""
    def end(x, up):
        if x == 0:
            return 0
        def test(p):
            pl, ph = pi_bounds(p)
            qs = [2 * x / pl, 2 * x / ph]
            lo, hi = min(qs), max(qs)  # x / (pi/2) lies here
            f = (lambda t: -((-t.numerator) // t.denominator)) if up else (lambda t: t.numerator // t.denominator)
            return f(lo) if f(lo) == f(hi) else None
        return decide(test, lambda: f"where {show(x)} lies among the multiples of pi/2")
    return end(a, True), end(b, False)


def has_residue(first, last, r):
    """Some k in [first, last] with k = r mod 4."""
    return last - first >= 3 or any(k % 4 == r for k in range(first, last + 1))


def check_function(f, a, b, l, h):
    """Raises Bad unless l <= f(t) <= h for every t in [a, b]; f is `exp`,
    `log`, `sin`, `cos` or `tan` (`pi` takes no argument: a = b = None)."""
    def ok(cond, msg):
        # msg() is called only when the check fails: printing an exact
        # argument costs time, and one of thousands of digits cannot be
        # printed at all.
        if not cond:
            raise Bad(msg())
    if f == "pi":
        ok(compare(l, "<=", pi_bounds, "pi's low end"), lambda: f"pi's low end {show(l)} is above pi")
        ok(compare(h, ">=", pi_bounds, "pi's high end"), lambda: f"pi's high end {show(h)} is below pi")
        return
    if f == "exp":
        # exp increases: l <= exp(a) is log(l) <= a, and exp(b) <= h is
        # b <= log(h); a log at a dyadic end stays cheap however large the
        # argument.
        ok(l <= 0 or compare(a, ">=", lambda p: log_bounds(l, p), "exp's low end"),
           lambda: f"exp's low end {show(l)} is above exp({show(a)})")
        ok(h > 0 and compare(b, "<=", lambda p: log_bounds(h, p), "exp's high end"),
           lambda: f"exp's high end {show(h)} is below exp({show(b)})")
        return
    if f == "log":
        ok(a > 0, lambda: "a logarithm of values at or below 0")
        ok(compare(l, "<=", lambda p: log_bounds(a, p), "log's low end"), lambda: f"log's low end {show(l)} is above log({show(a)})")
        ok(compare(h, ">=", lambda p: log_bounds(b, p), "log's high end"), lambda: f"log's high end {show(h)} is below log({show(b)})")
        return
    which = {"sin": 0, "cos": 1, "tan": 2}[f]

    def at(x):
        def enclose(p):
            sc = sin_cos_bounds(x, p)
            if sc is None:
                return None
            if which < 2:
                return sc[which]
            (sl, sh), (cl, ch) = sc
            if cl <= 0 <= ch:
                return None  # at this precision cos x may be 0
            qs = [sl / cl, sl / ch, sh / cl, sh / ch]
            return min(qs), max(qs)
        return enclose
    if f == "tan":
        # Poles are pi apart, so a piece wider than 16/5 > pi holds one.
        ok(b - a <= Fraction(16, 5), lambda: f"a tangent over a pole: [{show(a)}, {show(b)}] is wider than pi")
        first, last = quarter_turns(a, b)
        ok(not (has_residue(first, last, 1) or has_residue(first, last, 3)),
           lambda: f"a tangent over a pole: an odd multiple of pi/2 lies in [{show(a)}, {show(b)}]")
        ok(compare(l, "<=", at(a), "tan's low end"), lambda: f"tan's low end {show(l)} is above tan({show(a)})")
        ok(compare(h, ">=", at(b), "tan's high end"), lambda: f"tan's high end {show(h)} is below tan({show(b)})")
        return
    if l <= -1 and h >= 1:
        return  # [-1, 1] holds every value
    if b - a >= 7:  # 7 > 2 pi: the piece holds a peak and a dip
        ok(h >= 1, lambda: f"{f}'s high end {show(h)} is below 1 on [{show(a)}, {show(b)}], wider than 2 pi")
        ok(l <= -1, lambda: f"{f}'s low end {show(l)} is above -1 on [{show(a)}, {show(b)}], wider than 2 pi")
    first, last = quarter_turns(a, b)
    peak, dip = (1, 3) if f == "sin" else (0, 2)
    if has_residue(first, last, peak):
        ok(h >= 1, lambda: f"{f}'s high end {show(h)} is below 1, the value at a peak inside [{show(a)}, {show(b)}]")
    else:
        ok(compare(h, ">=", at(a), f"{f}'s high end") and compare(h, ">=", at(b), f"{f}'s high end"),
           lambda: f"{f}'s high end {show(h)} is below {f} at an end of [{show(a)}, {show(b)}]")
    if has_residue(first, last, dip):
        ok(l <= -1, lambda: f"{f}'s low end {show(l)} is above -1, the value at a dip inside [{show(a)}, {show(b)}]")
    else:
        ok(compare(l, "<=", at(a), f"{f}'s low end") and compare(l, "<=", at(b), f"{f}'s low end"),
           lambda: f"{f}'s low end {show(l)} is above {f} at an end of [{show(a)}, {show(b)}]")


class Evaluator:
    """Evaluates an expression over a leaf's box. `sqrt_bounds` are the
    leaf's stored bounds, one per square root (version 1) or per square root
    and function (version 2), taken in the order the evaluation meets them."""

    def __init__(self, env, sqrt_bounds, version=1):
        self.env, self.sqrt_bounds, self.k = env, sqrt_bounds, 0
        self.version = version

    def stored(self):
        if self.k >= len(self.sqrt_bounds):
            raise Bad("more square roots than square root bounds" if self.version == 1
                      else "more square roots and functions than stored bounds")
        b = self.sqrt_bounds[self.k]
        self.k += 1
        return b

    def ev(self, e):
        if isinstance(e, str):
            if e in self.env:
                return self.env[e]
            v = decimal(e)
            return (v, v)
        op, args = e[0], e[1:]
        if op in OPS1 and len(args) == 1:
            x = self.ev(args[0])
            if op == "neg":
                return (-x[1], -x[0])
            if op == "abs":
                return iabs(x)
            if op == "square":
                a = iabs(x)
                return (a[0] * a[0], a[1] * a[1])
            l, h = self.stored()
            a, b = x
            if a < 0:
                raise Bad("a square root of values below 0")
            if not (l <= 0 or l * l <= a):
                raise Bad(f"a square root's low end {show(l)} is above the root of {show(a)}")
            if not (h >= 0 and b <= h * h):
                raise Bad(f"a square root's high end {show(h)} is below the root of {show(b)}")
            return (l, h)
        if (op in FUNCS and len(args) == 1) or (op == "pi" and not args):
            if self.version < 2:
                raise Bad(f"{op} in a version 1 certificate, which has no bounds for it")
            x = self.ev(args[0]) if args else (None, None)
            l, h = self.stored()
            check_function(op, x[0], x[1], l, h)
            return (l, h)
        if op == "pow" and len(args) == 2 and isinstance(args[1], str) and args[1].isdigit():
            return ipow(self.ev(args[0]), int(args[1]))
        if op in OPS2 and len(args) == 2:
            x, y = self.ev(args[0]), self.ev(args[1])
            if op == "+":
                return iadd(x, y)
            if op == "-":
                return isub(x, y)
            if op == "*":
                return imul(x, y)
            if op == "/":
                return idiv(x, y)
            if op == "min":
                return (min(x[0], y[0]), min(x[1], y[1]))
            return (max(x[0], y[0]), max(x[1], y[1]))
        raise Bad(f"an operation this checker does not know: {e!r}")


# ── the certificate ──

def check(program_text, path):
    lines = [l.rstrip("\n") for l in open(path)]
    lines = [l for l in lines if l.strip() and not l.startswith("#")]
    it = iter(enumerate(lines, 1))

    def take(word):
        n, l = next(it, (None, None))
        if l is None or not (l.startswith(word + " ") or l == word):
            raise Bad(f"expected `{word}` at line {n}: {l!r}")
        return l[len(word):].strip()

    version = take("ycert")
    if version not in ("1", "2"):
        raise Bad("not a version 1 or 2 certificate")
    version = int(version)
    name = take("name")
    vars_ = take("vars").split()
    if not vars_ or len(set(vars_)) != len(vars_):
        raise Bad("a bad variable list")
    domain = {}
    for v in vars_:
        w = take("domain").split()
        if len(w) != 3 or w[0] != v:
            raise Bad(f"the domain of {v} is missing or out of order")
        domain[v] = (w[1], w[2])
    lets = []
    while True:
        n, l = next(it, (None, None))
        if l is None:
            raise Bad("the certificate ends before `lhs`")
        if l.startswith("let "):
            w = l[4:].split(None, 1)
            if len(w) != 2:
                raise Bad(f"a bad let at line {n}")
            lets.append((w[0], parse_sexpr(w[1])))
            continue
        if l.startswith("lhs "):
            lhs = parse_sexpr(l[4:])
            break
        raise Bad(f"expected `let` or `lhs` at line {n}")
    rel = take("rel")
    rhs = parse_sexpr(take("rhs"))

    st = find_statement(program_text, name)
    if st.vars != vars_:
        raise Bad(f"the variables are {vars_}, the program's are {st.vars}")
    if st.domain != domain:
        raise Bad(f"the domains are {domain}, the program's are {st.domain}")
    if st.lets != lets:
        raise Bad("the lets are not the program's")
    if st.lhs != lhs or st.rhs != rhs or st.rel != rel:
        raise Bad("the statement is not the program's")
    exact_domain = {v: (decimal(a), decimal(b)) for v, (a, b) in domain.items()}
    for v, (a, b) in exact_domain.items():
        if a > b:
            raise Bad(f"the domain of {v} is empty")
    names = set(vars_)
    for n_, _ in lets:
        if n_ in names:
            raise Bad(f"`{n_}` is defined twice")
        names.add(n_)

    nsqrt = int(take("sqrts" if version == 1 else "bounds"))
    if nsqrt < 0:
        raise Bad("a negative number of square roots" if version == 1 else "a negative number of bounds")
    root = parse_box(take("root").split(), vars_)
    for v in vars_:
        if not (root[v][0] <= exact_domain[v][0] and exact_domain[v][1] <= root[v][1]):
            raise Bad(f"the root box does not hold the domain of {v}")
    count = int(take("nodes"))

    leaves = seen = 0
    stack = [root]
    while stack:
        box = stack.pop()
        n, l = next(it, (None, None))
        if l is None:
            raise Bad("the split tree ends early: a piece has no node")
        seen += 1
        w = l.split()
        if w[0] == "S":
            if len(w) != 3 or w[1] not in vars_:
                raise Bad(f"line {n}: a split names its variable and its point")
            v, m = w[1], dyadic(w[2])
            if not (box[v][0] < m < box[v][1]):
                raise Bad(f"line {n}: the split point is not strictly inside the piece")
            left, right = dict(box), dict(box)
            left[v] = (box[v][0], m)
            right[v] = (m, box[v][1])
            stack.append(right)
            stack.append(left)
        elif w[0] == "L":
            if len(w) != 1 + 2 + 2 * nsqrt:
                raise Bad(f"line {n}: a leaf has its bound and {nsqrt} square root bounds" if version == 1
                          else f"line {n}: a leaf has its bound and {nsqrt} stored bounds")
            rest = w[1:]
            blo, bhi = dyadic(rest[0], True), dyadic(rest[1], True)
            sq = [(dyadic(rest[2 + 2 * i]), dyadic(rest[3 + 2 * i])) for i in range(nsqrt)]
            env = dict(box)
            ev = Evaluator(env, sq, version)
            try:
                for lname, le in st.lets:
                    env[lname] = ev.ev(le)
                d = isub(ev.ev(st.lhs), ev.ev(st.rhs))
            except Bad as e:
                raise Bad(f"line {n}: {e}")
            if ev.k != nsqrt:
                raise Bad(f"line {n}: {nsqrt} square root bounds for {ev.k} square roots" if version == 1
                          else f"line {n}: {nsqrt} stored bounds for {ev.k} square roots and functions")
            if not (blo <= d[0] and d[1] <= bhi):
                raise Bad(f"line {n}: the leaf's bound does not hold: lhs - rhs reaches [{show(d[0])}, {show(d[1])}]")
            if not {">": blo > 0, ">=": blo >= 0, "<": bhi < 0, "<=": bhi <= 0}[rel]:
                raise Bad(f"line {n}: the leaf's bound does not decide `{rel} 0`")
            leaves += 1
        else:
            raise Bad(f"line {n}: unknown node kind {w[0]!r}")
    if seen != count:
        raise Bad(f"{seen} nodes in the tree, {count} announced")
    if next(it, (None, None))[1] != "end":
        raise Bad("text after the split tree, or no `end`")
    if next(it, (None, None))[1] is not None:
        raise Bad("text after `end`")
    return name, leaves, seen


def parse_box(w, vars_):
    if len(w) != 3 * len(vars_):
        raise Bad("a box has the wrong number of words")
    box = {}
    for i, v in enumerate(vars_):
        if w[3 * i] != v:
            raise Bad(f"box variable {w[3 * i]!r} where {v} belongs")
        lo, hi = dyadic(w[3 * i + 1]), dyadic(w[3 * i + 2])
        if not lo <= hi:
            raise Bad("an empty box")
        box[v] = (lo, hi)
    return box


def main():
    if len(sys.argv) < 3:
        print(__doc__.strip().splitlines()[0])
        sys.exit(2)
    program = open(sys.argv[1]).read()
    bad = 0
    for p in sys.argv[2:]:
        try:
            name, leaves, nodes = check(program, p)
            print(f"OK {p}: {name}, {leaves} leaves, {nodes} nodes")
        except (Bad, ValueError, StopIteration, OSError) as e:
            print(f"REJECTED {p}: {e}")
            bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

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

Exact interval evaluation of the same expression lies inside the rounded one
the compiler computed, so a certificate of a true statement written by a
correct prover passes. It prints `OK` for each certificate that passes;
otherwise the first reason it fails. Exit status 0 only if all pass.
"""
import sys
from fractions import Fraction

OPS1 = {"neg", "sqrt", "abs", "square"}
OPS2 = {"+", "-", "*", "/", "min", "max"}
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


class Evaluator:
    def __init__(self, env, sqrt_bounds):
        self.env, self.sqrt_bounds, self.k = env, sqrt_bounds, 0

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
            if self.k >= len(self.sqrt_bounds):
                raise Bad("more square roots than square root bounds")
            l, h = self.sqrt_bounds[self.k]
            self.k += 1
            a, b = x
            if a < 0:
                raise Bad("a square root of values below 0")
            if not (l <= 0 or l * l <= a):
                raise Bad(f"a square root's low end {l} is above the root of {a}")
            if not (h >= 0 and b <= h * h):
                raise Bad(f"a square root's high end {h} is below the root of {b}")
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

    if take("ycert") != "1":
        raise Bad("not a version 1 certificate")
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

    nsqrt = int(take("sqrts"))
    if nsqrt < 0:
        raise Bad("a negative number of square roots")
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
                raise Bad(f"line {n}: a leaf has its bound and {nsqrt} square root bounds")
            rest = w[1:]
            blo, bhi = dyadic(rest[0], True), dyadic(rest[1], True)
            sq = [(dyadic(rest[2 + 2 * i]), dyadic(rest[3 + 2 * i])) for i in range(nsqrt)]
            env = dict(box)
            ev = Evaluator(env, sq)
            try:
                for lname, le in st.lets:
                    env[lname] = ev.ev(le)
                d = isub(ev.ev(st.lhs), ev.ev(st.rhs))
            except Bad as e:
                raise Bad(f"line {n}: {e}")
            if ev.k != nsqrt:
                raise Bad(f"line {n}: {nsqrt} square root bounds for {ev.k} square roots")
            if not (blo <= d[0] and d[1] <= bhi):
                raise Bad(f"line {n}: the leaf's bound does not hold: lhs - rhs reaches [{d[0]}, {d[1]}]")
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

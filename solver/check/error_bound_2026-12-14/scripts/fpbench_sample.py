#!/usr/bin/env python3
"""fpbench_sample.py FPB_DIR RUN_DIR N [ID...]: the largest rounding error
found by sampling each binary64 benchmark, against Y's least bounds (LLVM
and PTX) and FPTaylor's bound.

Each binary64 benchmark FPB_DIR/ID.ysu is read with a parser written here
(lets and a return over + - * /, unary - and decimal literals) and evaluated
three ways on the same inputs:
- the LLVM computation, in Python floats (IEEE binary64, rounding to
  nearest): a literal is the F64 nearest its decimal, each operation rounds
  once, nothing is fused;
- the PTX computation: the same, except that a `+` or `-` whose left
  operand is a multiply becomes one fused multiply-add (`a * b - c` as
  fma(a, b, -c)), or else, if its right operand is a multiply, `c + a * b`
  as fma(a, b, c) and `c - a * b` as fma(-a, b, c) (Python's math.fma,
  rounded once), which is how the PTX backend fuses (`fma.rn.f64`; F64
  division is `div.rn.f64`, correctly rounded like Python's);
- exactly, in Fractions, with each literal its exact decimal.
The error of an input is the exact difference between a computed result
and the exact one. Nothing here comes from Y or FPTaylor except the bounds
in RUN_DIR/y_default.csv and RUN_DIR/fptaylor.csv. FPTaylor's bound is for
the unfused computation, so it is compared with the LLVM error only.

Inputs, all floats inside every parameter's @bounds: every corner of the box
(at most 512), then N random points: each coordinate is, with equal chance,
uniform in the range, log-uniform in magnitude (where the range spans more
than a factor of 4 away from 0), one of the two ends, a float next to an
end, or 0 if the range holds it. Seeded by the benchmark's name, so a run is
repeatable. Writes RUN_DIR/sample.csv: the largest error found, the input
giving it, and its ratio to each bound; a ratio above 1 is a bound that
does not hold.
"""
import csv
import itertools
import math
import os
import random
import re
import sys
import zlib
from decimal import Decimal
from fractions import Fraction


def tokens(s):
    return re.findall(r"\d+\.\d*(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?|[A-Za-z_]\w*|[-+*/()]", s)


def parse(toks):
    """A tiny precedence parser: returns a tree of ('num', text), ('var', name),
    ('neg', t) and (op, a, b)."""
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        t = toks[pos[0]]
        pos[0] += 1
        return t

    def atom():
        t = take()
        if t == "(":
            e = expr()
            assert take() == ")"
            return e
        if t == "-":
            return ("neg", atom())
        if re.match(r"\d", t):
            return ("num", t)
        return ("var", t)

    def term():
        e = atom()
        while peek() in ("*", "/"):
            op = take()
            e = (op, e, atom())
        return e

    def expr():
        e = term()
        while peek() in ("+", "-"):
            op = take()
            e = (op, e, term())
        return e

    e = expr()
    assert pos[0] == len(toks), toks[pos[0]:]
    return e


def read(path):
    text = open(path).read()
    head = re.search(r"fn (\w+)\((.*?)\) -> F64 \{", text, re.S)
    params = []
    for m in re.finditer(r"@bounds\(([^,]+), ([^)]+)\) (\w+): F64", head.group(2)):
        params.append((m.group(3), m.group(1).strip(), m.group(2).strip()))
    body = text[head.end():text.index("fn main")]
    lets = [(m.group(1), parse(tokens(m.group(2)))) for m in re.finditer(r"let (\w+): F64 = (.*?);", body)]
    ret = parse(tokens(re.search(r"return (.*?);", body).group(1)))
    return head.group(1), params, lets, ret


def evaluate(tree, env, mode):
    """mode: "exact", "llvm" or "ptx"."""
    exact = mode == "exact"
    k = tree[0]
    if k == "num":
        return Fraction(Decimal(tree[1])) if exact else float(tree[1])
    if k == "var":
        return env[tree[1]]
    if k == "neg":
        return -evaluate(tree[1], env, mode)
    if mode == "ptx" and k in ("+", "-"):
        left, right = tree[1], tree[2]
        if left[0] == "*":
            a, b, c = (evaluate(t, env, mode) for t in (left[1], left[2], right))
            return math.fma(a, b, -c if k == "-" else c)
        if right[0] == "*":
            a, b, c = (evaluate(t, env, mode) for t in (right[1], right[2], left))
            return math.fma(-a if k == "-" else a, b, c)
    a, b = evaluate(tree[1], env, mode), evaluate(tree[2], env, mode)
    if k == "+":
        return a + b
    if k == "-":
        return a - b
    if k == "*":
        return a * b
    return a / b


def run(params, lets, ret, xs, mode):
    env = {}
    for (name, _, _), x in zip(params, xs):
        env[name] = Fraction(x) if mode == "exact" else x
    for name, t in lets:
        env[name] = evaluate(t, env, mode)
    return evaluate(ret, env, mode)


def float_range(lo, hi):
    """The least and greatest floats inside the decimal range [lo, hi]."""
    a, b = float(lo), float(hi)
    if Fraction(a) < Fraction(Decimal(lo)):
        a = math.nextafter(a, math.inf)
    if Fraction(b) > Fraction(Decimal(hi)):
        b = math.nextafter(b, -math.inf)
    return a, b


def coordinate(rng, a, b):
    c = rng.randrange(5)
    if c == 0:
        return rng.uniform(a, b)
    if c == 1:
        if a > 0 and b / a > 4:
            return min(b, max(a, math.exp(rng.uniform(math.log(a), math.log(b)))))
        if b < 0 and a / b > 4:
            return max(a, min(b, -math.exp(rng.uniform(math.log(-b), math.log(-a)))))
        return rng.uniform(a, b)
    if c == 2:
        return rng.choice((a, b))
    if c == 3:
        return rng.choice((min(b, math.nextafter(a, math.inf)), max(a, math.nextafter(b, -math.inf))))
    return 0.0 if a <= 0 <= b else rng.uniform(a, b)


def main():
    fpb, run_dir, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    only = set(sys.argv[4:])
    bench = [r for r in csv.DictReader(open(os.path.join(fpb, "benchmarks.csv")))
             if not r["skipped"] and r["precision"] == "binary64" and (not only or r["id"] in only)]
    yb = {(r["id"], r["backend"]): r["least_proved"]
          for r in csv.DictReader(open(os.path.join(run_dir, "y_default.csv")))}
    fb = {r["id"]: r["bound"] for r in csv.DictReader(open(os.path.join(run_dir, "fptaylor.csv")))}
    rows = []
    for b in bench:
        ident = b["id"]
        name, params, lets, ret = read(os.path.join(fpb, ident + ".ysu"))
        assert name == ident
        box = [float_range(lo, hi) for _, lo, hi in params]
        rng = random.Random(zlib.crc32(ident.encode()))
        points = list(itertools.product(*box)) if len(box) <= 9 else []
        points += [tuple(coordinate(rng, a, c) for a, c in box) for _ in range(n)]
        worst = {"llvm": (Fraction(0), None), "ptx": (Fraction(0), None)}
        fused = False
        for xs in points:
            want = run(params, lets, ret, xs, "exact")
            got = {}
            for mode in ("llvm", "ptx"):
                g = run(params, lets, ret, xs, mode)
                if not math.isfinite(g):
                    raise SystemExit(f"{ident} {mode}: not finite at {xs}")
                got[mode] = g
                err = abs(Fraction(g) - want)
                if err > worst[mode][0]:
                    worst[mode] = (err, xs)
            fused = fused or got["llvm"] != got["ptx"]
        row = {"id": ident, "points": len(points), "ptx_differs_somewhere": "yes" if fused else "no"}
        for mode in ("llvm", "ptx"):
            err, at = worst[mode]
            row[f"max_error_{mode}"] = f"{float(err):.6e}"
            row[f"at_{mode}"] = " ".join(x.hex() for x in at) if at else ""
        for key, mode, bound in (("y_llvm", "llvm", yb.get((ident, "llvm"), "")),
                                 ("y_ptx", "ptx", yb.get((ident, "ptx"), "")),
                                 ("fptaylor", "llvm", fb.get(ident, ""))):
            row[f"{key}_bound"] = bound
            if bound:
                r = worst[mode][0] / Fraction(Decimal(bound))
                row[f"error_over_{key}"] = f"{float(r):.4f}"
                row[f"{key}_holds"] = "yes" if r <= 1 else "NO"
            else:
                row[f"error_over_{key}"] = row[f"{key}_holds"] = ""
        rows.append(row)
        print(",".join(str(v) for v in row.values()), flush=True)
    with open(os.path.join(run_dir, "sample.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

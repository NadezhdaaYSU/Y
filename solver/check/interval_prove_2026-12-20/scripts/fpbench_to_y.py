#!/usr/bin/env python3
"""fpbench_to_y.py OUT_DIR FILE.fpcore...: FPBench benchmarks as Y prove blocks.

The converter of solver/check/prove_2026-12-13/, with exp, log, sin, cos, tan
and the constant PI added (stage T2, 2026-12-20); it writes only the
benchmarks that use one of them, since the others are that record's.

For every benchmark whose precondition is a box (each variable between two
numbers, `<=` or `<`) and whose body uses only + - * /, unary -, sqrt, fabs,
pow with a whole-number exponent, exp, log, sin, cos, tan, PI, let and let*,
and at least one of exp, log, sin, cos, tan and PI, it writes OUT_DIR/<id>.ysu
with two prove blocks over the closed box: `upper`, f < U, and `lower`,
f > L. U and L are the largest and least values of f (in Python floats) at
200,000 seeded random points, the box's corners and its centre, moved outward
by 1% of their distance (and rounded outward to 6 significant digits), so each
statement is probably true but not certainly: a value of f beyond them that the
sample missed makes it false, which the prover then reports. An open interval
`(< a x b)` is proved over its closure, a stronger statement.

It also writes OUT_DIR/benchmarks.csv: id, FPBench name, file, variables,
sample min and max, L, U, and why a benchmark was skipped.
"""
import csv
import math
import os
import random
import re
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

KEYWORDS = {"let", "fn", "in", "for", "if", "else", "return", "while", "true", "false",
            "kernel", "struct", "enum", "match", "type", "const", "mut", "as", "loop",
            "break", "continue", "import", "module", "impl", "prove", "forall", "sqrt",
            "abs", "square", "pow", "min", "max", "lo", "hi", "interval",
            "exp", "log", "sin", "cos", "tan", "pi", "series"}

FUNCTIONS = {"exp", "log", "sin", "cos", "tan"}


class Skip(Exception):
    pass


def sexprs(text):
    text = re.sub(r";[^\n]*", "", text)
    toks = re.findall(r"\(|\)|\[|\]|\"[^\"]*\"|[^\s()\[\]]+", text)
    pos = 0

    def one():
        nonlocal pos
        t = toks[pos]
        pos += 1
        if t in ("(", "["):
            close = ")" if t == "(" else "]"
            items = []
            while toks[pos] != close:
                items.append(one())
            pos += 1
            return items
        return t

    out = []
    while pos < len(toks):
        out.append(one())
    return out


def number(tok):
    """An FPCore number as a decimal Y can read, or None."""
    m = re.fullmatch(r"(-?\d+)/(\d+)", tok)
    if m:
        # A rational with a finite decimal (denominator 2^a 5^b) is exact.
        num, den = int(m.group(1)), int(m.group(2))
        q = den
        for p in (2, 5):
            while q % p == 0:
                q //= p
        if q != 1:
            raise Skip(f"rational literal {tok} has no finite decimal")
        return Decimal(num) / Decimal(den)
    try:
        d = Decimal(tok)
    except Exception:
        return None
    if not d.is_finite():
        raise Skip(f"literal {tok}")
    return d


def dec_text(d):
    s = format(d.copy_abs(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".") if "." in s else s
    return s or "0"


class Conv:
    def __init__(self, names):
        self.names = names  # FPCore name -> Y name
        self.lets = []      # (y name, y expr)
        self.used = set(names.values())
        self.functions = False  # a function or PI was used

    def fresh(self, base):
        base = re.sub(r"[^A-Za-z0-9_]", "_", base)
        if not re.match(r"[A-Za-z_]", base) or base in KEYWORDS:
            base = "v_" + base
        n, k = base, 1
        while n in self.used:
            k += 1
            n = f"{base}_{k}"
        self.used.add(n)
        return n

    def y(self, e, env):
        """The Y text of e; env maps FPCore names in scope to Y names."""
        if isinstance(e, str):
            if e in env:
                return env[e]
            if e == "PI":
                self.functions = True
                return "pi()"
            d = number(e)
            if d is None:
                raise Skip(f"unknown name {e}")
            t = dec_text(d)
            return f"(-{t})" if d < 0 else t
        op, args = e[0], e[1:]
        if op in ("let", "let*"):
            binds, body = args[0], args[1]
            inner = dict(env)
            for b in binds:
                name, val = b[0], b[1]
                text = self.y(val, inner if op == "let*" else env)
                yn = self.fresh(name)
                self.lets.append((yn, text))
                inner[name] = yn
            return self.y(body, inner)
        if op == "-" and len(args) == 1:
            return f"(-{self.y(args[0], env)})"
        if op in ("+", "-", "*", "/") and len(args) == 2:
            return f"({self.y(args[0], env)} {op} {self.y(args[1], env)})"
        if op in ("+", "*") and len(args) > 2:
            return self.y([op, [op] + args[:-1], args[-1]], env)
        if op == "sqrt" and len(args) == 1:
            return f"sqrt({self.y(args[0], env)})"
        if op == "fabs" and len(args) == 1:
            return f"abs({self.y(args[0], env)})"
        if op in FUNCTIONS and len(args) == 1:
            self.functions = True
            return f"{op}({self.y(args[0], env)})"
        if op == "pow" and len(args) == 2 and isinstance(args[1], str) and re.fullmatch(r"\d+", args[1]):
            return f"pow({self.y(args[0], env)}, {args[1]})"
        raise Skip(f"operation {op}")


def pyeval(e, env):
    if isinstance(e, str):
        if e in env:
            return env[e]
        if e == "PI":
            return math.pi
        return float(number(e))
    op, args = e[0], e[1:]
    if op in ("let", "let*"):
        inner = dict(env)
        for b in args[0]:
            inner[b[0]] = pyeval(b[1], inner if op == "let*" else env)
        return pyeval(args[1], inner)
    v = [pyeval(a, env) for a in args]
    if op == "-" and len(v) == 1:
        return -v[0]
    if op == "+":
        return sum(v)
    if op == "-":
        return v[0] - v[1]
    if op == "*":
        r = 1.0
        for x in v:
            r *= x
        return r
    if op == "/":
        return v[0] / v[1]
    if op == "sqrt":
        return math.sqrt(v[0])
    if op == "fabs":
        return abs(v[0])
    if op in FUNCTIONS:
        return getattr(math, op)(v[0])
    if op == "pow":
        return v[0] ** int(args[1])
    raise Skip(op)


def box(pre, args):
    """{var: (lo, hi)} from a precondition of ranges, or Skip."""
    conds = pre[1:] if isinstance(pre, list) and pre and pre[0] == "and" else [pre]
    b = {}
    for c in conds:
        if not (isinstance(c, list) and len(c) == 4 and c[0] in ("<=", "<") and c[2] in args):
            raise Skip(f"precondition {c!r} is not a range")
        lo, hi = number(c[1]) if isinstance(c[1], str) else None, number(c[3]) if isinstance(c[3], str) else None
        if lo is None or hi is None:
            raise Skip(f"precondition {c!r} has a non-numeric end")
        if c[2] in b:
            raise Skip(f"two ranges for {c[2]}")
        b[c[2]] = (lo, hi)
    if set(b) != set(args):
        raise Skip("a variable has no range")
    return b


def outward(x, up):
    if x == 0:
        return Decimal(0)
    d = Decimal(repr(x))
    q = Decimal(1).scaleb(d.adjusted() - 5)
    return d.quantize(q, rounding=ROUND_CEILING if up else ROUND_FLOOR)


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for path in sys.argv[2:]:
        for k, form in enumerate(sexprs(open(path).read())):
            if not (isinstance(form, list) and form and form[0] == "FPCore"):
                continue
            rest = form[1:]
            if isinstance(rest[0], str):
                rest = rest[1:]  # a named FPCore
            args, rest = rest[0], rest[1:]
            props = {}
            i = 0
            while i < len(rest) - 1 and isinstance(rest[i], str) and rest[i].startswith(":"):
                props[rest[i]] = rest[i + 1]
                i += 2
            body = rest[i]
            name = props.get(":name", f"#{k}").strip('"')
            fid = re.sub(r"[^A-Za-z0-9]+", "_", f"{os.path.basename(path)[:-7]}_{name}").strip("_").lower()
            row = {"id": fid, "name": name, "file": os.path.basename(path), "vars": len(args)}
            try:
                if not all(isinstance(a, str) for a in args):
                    raise Skip("array or annotated argument")
                if ":pre" not in props:
                    raise Skip("no precondition")
                b = box(props[":pre"], args)
                conv = Conv({})
                names = {a: conv.fresh(a) for a in args}
                expr = conv.y(body, names)
                if not conv.functions:
                    raise Skip("no exp, log, sin, cos, tan or PI (in solver/check/prove_2026-12-13/)")
                rng = random.Random(fid)
                vals = []
                pts = [[float(b[a][0]) if (m >> j) & 1 == 0 else float(b[a][1]) for j, a in enumerate(args)]
                       for m in range(2 ** min(len(args), 10))]
                pts.append([(float(b[a][0]) + float(b[a][1])) / 2 for a in args])
                pts += [[rng.uniform(float(b[a][0]), float(b[a][1])) for a in args] for _ in range(200000)]
                for p in pts:
                    try:
                        v = pyeval(body, dict(zip(args, p)))
                    except (ZeroDivisionError, ValueError, OverflowError):
                        continue
                    if math.isfinite(v):
                        vals.append(v)
                if len(vals) < len(pts) // 2:
                    raise Skip("f is undefined at most sample points")
                lo, hi = min(vals), max(vals)
                m = (hi - lo) * 0.01 or abs(hi) * 1e-6 or 1e-9
                U, L = outward(hi + m, True), outward(lo - m, False)
                dom = ", ".join(f"{names[a]} in [{'-' if b[a][0] < 0 else ''}{dec_text(b[a][0])}, "
                                f"{'-' if b[a][1] < 0 else ''}{dec_text(b[a][1])}]" for a in args)
                lets = "".join(f"    let {n} = {t};\n" for n, t in conv.lets)
                def side(d):
                    return f"-{dec_text(d)}" if d < 0 else dec_text(d)
                src = (f"// FPBench {row['file']}: {name}\n"
                       f"// Sampled range [{lo!r}, {hi!r}]; bounds moved out by 1% of it.\n"
                       f"prove upper: forall {dom} {{\n{lets}    {expr} < {side(U)}\n}}\n"
                       f"prove lower: forall {dom} {{\n{lets}    {expr} > {side(L)}\n}}\n"
                       f"fn main() {{}}\n")
                open(os.path.join(out_dir, fid + ".ysu"), "w").write(src)
                row.update(sample_min=repr(lo), sample_max=repr(hi), L=str(L), U=str(U), skipped="")
            except Skip as s:
                row.update(sample_min="", sample_max="", L="", U="", skipped=str(s))
            rows.append(row)
    with open(os.path.join(out_dir, "benchmarks.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "name", "file", "vars", "sample_min", "sample_max", "L", "U", "skipped"])
        w.writeheader()
        w.writerows(rows)
    print(f"{sum(1 for r in rows if not r['skipped'])} converted, {sum(1 for r in rows if r['skipped'])} skipped")


if __name__ == "__main__":
    main()

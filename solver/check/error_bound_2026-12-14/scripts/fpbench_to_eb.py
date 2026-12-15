#!/usr/bin/env python3
"""fpbench_to_eb.py OUT_DIR FILE.fpcore...: FPBench benchmarks as Y functions
with @error_bound, and as FPTaylor tasks with the same rounding.

A benchmark is kept when its precondition is a box (each variable between
two numbers) and its body uses only + - * /, unary - and let / let*, the
operations whose rounding error both Y and FPTaylor model. Its precision is
binary64 unless it says `:precision binary32`.

For each kept benchmark it writes
  OUT_DIR/<id>.ysu    @error_bound(abs = __E__) fn <id>(@bounds(lo, hi) x: F64, ...) -> F64
                      (a typed `let` per FPCore let, integer literals as `2.0`); the
                      bound __E__ is filled in by the search;
  OUT_DIR/<id>_gpu.ysu the same function and a kernel calling it, for the PTX
                      backend, which proves the bound where a kernel calls it;
  OUT_DIR/<id>.txt    the FPTaylor task: `float64 x in [lo, hi];` (an input is a
                      float, so it has no rounding error, as in Y), each let a
                      definition `rnd64=`, the body `rnd64=`;
and OUT_DIR/benchmarks.csv: id, FPBench name, file, precision, variables, and
why a benchmark was skipped.

An open range `(< a x b)` is taken as its closure, in both tools.
"""
import csv
import os
import re
import sys
from decimal import Decimal

KEYWORDS = {"let", "fn", "in", "for", "if", "else", "return", "while", "true", "false",
            "kernel", "struct", "enum", "match", "type", "const", "mut", "as", "loop",
            "break", "continue", "import", "module", "impl", "prove", "forall", "sqrt",
            "abs", "square", "pow", "min", "max", "lo", "hi", "interval", "main"}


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
    m = re.fullmatch(r"(-?\d+)/(\d+)", tok)
    if m:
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
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def y_lit(d):
    """A Y float literal for the decimal d >= 0 (`2` is written `2.0`)."""
    t = dec_text(d)
    return t if "." in t else t + ".0"


class Conv:
    def __init__(self, names, ty):
        self.names = names
        self.ty = ty
        self.lets = []  # (name, y text, fptaylor text)
        self.used = set(names.values())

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

    def conv(self, e, env):
        """(Y text, FPTaylor text) of e."""
        if isinstance(e, str):
            if e in env:
                return env[e], env[e]
            d = number(e)
            if d is None:
                raise Skip(f"unknown name {e}")
            yt, ft = y_lit(d), dec_text(d)
            return (f"(-{yt})", f"(-{ft})") if d < 0 else (yt, ft)
        op, args = e[0], e[1:]
        if op in ("let", "let*"):
            inner = dict(env)
            for name, val in args[0]:
                yt, ft = self.conv(val, inner if op == "let*" else env)
                n = self.fresh(name)
                self.lets.append((n, yt, ft))
                inner[name] = n
            return self.conv(args[1], inner)
        if op == "-" and len(args) == 1:
            yt, ft = self.conv(args[0], env)
            return f"(-{yt})", f"(-{ft})"
        if op in ("+", "-", "*", "/") and len(args) == 2:
            (ya, fa), (yb, fb) = self.conv(args[0], env), self.conv(args[1], env)
            return f"({ya} {op} {yb})", f"({fa} {op} {fb})"
        if op in ("+", "*") and len(args) > 2:
            return self.conv([op, [op] + args[:-1], args[-1]], env)
        raise Skip(f"operation {op}")


def box(pre, args):
    conds = pre[1:] if isinstance(pre, list) and pre and pre[0] == "and" else [pre]
    b = {}
    for c in conds:
        if not (isinstance(c, list) and len(c) == 4 and c[0] in ("<=", "<") and c[2] in args):
            raise Skip(f"precondition {c!r} is not a range")
        lo = number(c[1]) if isinstance(c[1], str) else None
        hi = number(c[3]) if isinstance(c[3], str) else None
        if lo is None or hi is None:
            raise Skip(f"precondition {c!r} has a non-numeric end")
        if c[2] in b:
            raise Skip(f"two ranges for {c[2]}")
        b[c[2]] = (lo, hi)
    if set(b) != set(args):
        raise Skip("a variable has no range")
    return b


def signed(d):
    return ("-" + dec_text(d)) if d < 0 else dec_text(d)


def main():
    out_dir, files = sys.argv[1], sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for path in files:
        base = os.path.basename(path).replace(".fpcore", "").replace("-", "_")
        for k, item in enumerate(sexprs(open(path).read())):
            if not (isinstance(item, list) and item and item[0] == "FPCore"):
                continue
            rest = item[1:]
            ident = None
            if isinstance(rest[0], str):
                ident, rest = rest[0], rest[1:]
            args, rest = rest[0], rest[1:]
            props = {}
            while len(rest) > 1 and isinstance(rest[0], str) and rest[0].startswith(":"):
                props[rest[0]] = rest[1]
                rest = rest[2:]
            body = rest[0]
            name = props.get(":name", ident or f"item{k}").strip('"')
            idn = re.sub(r"[^A-Za-z0-9]+", "_", f"{base}_{ident or name}").strip("_").lower()
            prec = props.get(":precision", "binary64")
            row = {"id": idn, "name": name, "file": os.path.basename(path), "precision": prec,
                   "variables": "", "skipped": ""}
            try:
                if prec not in ("binary64", "binary32"):
                    raise Skip(f"precision {prec}")
                if any(not isinstance(a, str) for a in args):
                    raise Skip("an argument with a property")
                if ":pre" not in props:
                    raise Skip("no precondition")
                b = box(props[":pre"], args)
                ty, rnd, fty = ("F64", "rnd64", "float64") if prec == "binary64" else ("F32", "rnd32", "float32")
                names = {}
                conv = Conv(names, ty)
                for a in args:
                    names[a] = conv.fresh(a)
                env = dict(names)
                y_body, f_body = conv.conv(body, env)
                if not any(op in y_body for op in "+-*/"):
                    raise Skip("nothing is computed")
                params = ", ".join(f"@bounds({signed(b[a][0])}, {signed(b[a][1])}) {names[a]}: {ty}" for a in args)
                ys = f"@error_bound(abs = __E__)\nfn {idn}({params}) -> {ty} {{\n"
                for n, yt, _ in conv.lets:
                    ys += f"    let {n}: {ty} = {yt};\n"
                ys += f"    return {y_body};\n}}\nfn main() -> I32 {{\n    return 0;\n}}\n"
                fs = "Variables\n" + "".join(
                    f"  {fty} {names[a]} in [{signed(b[a][0])}, {signed(b[a][1])}];\n" for a in args)
                if conv.lets:
                    fs += "Definitions\n" + "".join(f"  {n} {rnd}= {ft};\n" for n, _, ft in conv.lets)
                fs += f"Expressions\n  {idn} {rnd}= {f_body};\n"
                with open(os.path.join(out_dir, idn + ".ysu"), "w") as f:
                    f.write(ys)
                # The PTX backend proves the bound where a kernel calls the
                # function, so the GPU file adds one.
                fn_only = ys[: ys.index("fn main()")]
                n = len(args)
                call = ", ".join(f"A[{n} * i + {k}]" for k in range(n))
                gs = (fn_only + f"kernel k_{idn}(A: GlobalMemory<{ty}>, O: GlobalMemory<{ty}>, N: I32) {{\n"
                      f"    let i: I32 = block_idx_x() * 256 + thread_idx_x();\n"
                      f"    if i < N {{\n        O[i] = {idn}({call});\n    }}\n}}\nfn main() {{}}\n")
                with open(os.path.join(out_dir, idn + "_gpu.ysu"), "w") as f:
                    f.write(gs)
                with open(os.path.join(out_dir, idn + ".txt"), "w") as f:
                    f.write(fs)
                row["variables"] = " ".join(f"{names[a]}:[{signed(b[a][0])},{signed(b[a][1])}]" for a in args)
            except Skip as s:
                row["skipped"] = str(s)
            except (IndexError, KeyError, ValueError) as s:
                row["skipped"] = f"unreadable: {s!r}"
            rows.append(row)
    with open(os.path.join(out_dir, "benchmarks.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "name", "file", "precision", "variables", "skipped"])
        w.writeheader()
        w.writerows(rows)
    kept = sum(1 for r in rows if not r["skipped"])
    print(f"{len(rows)} benchmarks, {kept} kept")


if __name__ == "__main__":
    main()

"""Deliberate breaks of the interval fast paths (2026-12-13), one at a time.

python3 breaks.py <repo root> <out.json> [ids...]

Each break replaces one piece of source text (its `nth` copy; the text must
occur `count` times), runs tests/interval.rs, and writes the source back (a
fresh mtime, so cargo rebuilds). A break is caught when a test fails or the
build does. Breaks marked `same` are expected to change no result; each is
explained in the record.
"""
import json, os, subprocess, sys, time

ROOT, OUT = sys.argv[1], sys.argv[2]
ONLY = sys.argv[3:]
OPS, LL, PT = "src/interval/ops.rs", "src/llvm_emitter/interval.rs", "src/ptx_emitter/interval.rs"

FIX2 = "(b.fix(&l), b.fix(&h))"   # neg_fast 0, mul_fast_signs 1, mul_fast_products 2, div_fast 3
FIXL = "(b.fix(&l), h)"           # add_fast 0, sub_fast 1

B = [
 # (id, what, file, old, new, nth, count, expect)
 # ── the shared fast operations (both backends) ──
 ("F1", "add fast path: a zero low end left -0", OPS, FIXL, "(l, h)", 0, 2, "caught"),
 ("F2", "sub fast path: a zero low end left -0", OPS, FIXL, "(l, h)", 1, 2, "caught"),
 ("F3", "sub fast path: the high end takes y's high end", OPS,
  "let h = b.round(Op::Sub, true, &x.1, &y.0);\n    (b.fix(&l), h)", "let h = b.round(Op::Sub, true, &x.1, &y.1);\n    (b.fix(&l), h)", 0, 1, "caught"),
 ("F4", "neg fast path: a zero high end left -0", OPS, FIX2, "(b.fix(&l), h)", 0, 4, "caught"),
 ("F5", "mul by signs (GPU): M times M low end from (a, c), not (b, c)", OPS,
  "let l3 = b.sel(&mm, xb, &l1);", "let l3 = b.sel(&mm, xa, &l1);", 0, 1, "caught"),
 ("F6", "mul by signs (GPU): M times P high end from (a, c)", OPS,
  "let v = b.and(&xm, &yp);\n        b.or(&xp, &v)", "let v = b.and(&xm, &yp);\n        let _ = v;\n        xp.clone()", 0, 1, "caught"),
 ("F7", "mul by signs (GPU): the high end the lesser of its two products", OPS,
  "let h = max(b, &q1, &q2);", "let h = min(b, &q1, &q2);", 0, 1, "caught"),
 ("F8", "mul by signs (GPU): a zero high end left -0", OPS, FIX2, "(b.fix(&l), h)", 1, 4, "caught"),
 ("F9", "mul by products (CPU): two of the four low products left out", OPS,
  "let l = min(b, &m1, &m2);", "let l = { let _ = &m2; m1.clone() };", 1, 2, "caught"),
 ("F10", "mul by products (CPU): a zero low end left -0", OPS, FIX2, "(l, b.fix(&h))", 2, 4, "caught"),
 ("F11", "div fast path: the low end's divisor chosen the wrong way", OPS,
  "let dl = b.sel(&cl, &bh, &bl);", "let dl = b.sel(&cl, &bl, &bh);", 1, 2, "caught"),
 ("F12", "div fast path: the divisor's sign read from its low end", OPS,
  "let pd = b.nonneg(&y.1);", "let pd = b.nonneg(&y.0);", 0, 1, "same"),
 ("F13", "div fast path: a zero high end left -0", OPS, FIX2, "(b.fix(&l), h)", 3, 4, "caught"),
 ("F14", "sqrt fast path: the high end rounded down", OPS,
  "(b.sqrt(false, &x.0), b.sqrt(true, &x.1))", "(b.sqrt(false, &x.0), b.sqrt(false, &x.1))", 0, 1, "caught"),
 ("F15", "square fast path: the larger magnitude of a mixed interval taken as the smaller", OPS,
  "let m = max(b, &nxh, &x.1);", "let m = min(b, &nxh, &x.1);", 1, 2, "caught"),
 ("F16", "square fast path: a negative interval squared as a positive one", OPS,
  "let ah = b.sel(&pos, &x.1, &c);", "let ah = b.sel(&negv, &x.1, &c);", 1, 2, "caught"),
 # ── the tests (CPU) ──
 ("T1", "finite_or_nan: s instead of s - s (an infinite end passes)", OPS,
  "    b.round(Op::Sub, true, &s, &s)\n}", "    s\n}", 0, 1, "caught"),
 ("T2", "finite_or_nan: the last end left out of the sum", OPS,
  "for e in &ends[1..] {", "for e in &ends[1..ends.len() - 1] {", 0, 1, "caught"),
 ("T3", "mul test (CPU): always passes", OPS,
  "    let t = finite_or_nan(b, &[&x.0, &x.1, &y.0, &y.1]);\n    b.ordered(&t, &t)",
  "    let _ = finite_or_nan(b, &[&x.0, &x.1, &y.0, &y.1]);\n    let z = zero(b);\n    b.ordered(&z, &z)", 0, 1, "caught"),
 ("T4", "div test (CPU): a product of 0 passes (> made >=)", OPS,
  "    b.cmp(Cmp::Gt, &u, &z)", "    b.cmp(Cmp::Ge, &u, &z)", 0, 1, "caught"),
 ("T5", "div test (CPU): the divisor's product rounded up", OPS,
  "let g = b.round(Op::Mul, false, &y.0, &y.1);", "let g = b.round(Op::Mul, true, &y.0, &y.1);", 0, 1, "same"),
 ("T6", "div test (CPU): finiteness dropped", OPS,
  "let u = b.round(Op::Add, true, &g, &t);", "let u = { let _ = &t; g.clone() };", 0, 1, "caught"),
 ("T7", "square test (CPU): a point interval sent to the full operation (<= made <)", OPS,
  "    b.cmp(Cmp::Le, &x.0, &x.1)\n}", "    b.cmp(Cmp::Lt, &x.0, &x.1)\n}", 0, 1, "same"),
 ("T8", "square test (CPU): always passes", LL,
  "        let p = ops::valid(f, x);", "        let _ = ops::valid(f, x);\n        let p = \"true\".to_string();", 0, 1, "caught"),
 ("T9", "add test (CPU): always passes", LL,
  "        let r = ops::add_fast(f, x, y);\n        no_nan(f, r)", "        let r = ops::add_fast(f, x, y);\n        (r, \"true\".to_string())", 0, 1, "caught"),
 ("T10", "sqrt test (CPU): always passes", LL,
  "        let r = ops::sqrt_fast(f, x);\n        no_nan(f, r)", "        let r = ops::sqrt_fast(f, x);\n        (r, \"true\".to_string())", 0, 1, "caught"),
 ("T11", "neg test (CPU): always passes", LL,
  "        let r = ops::neg_fast(f, x);\n        no_nan(f, r)", "        let r = ops::neg_fast(f, x);\n        (r, \"true\".to_string())", 0, 1, "caught"),
 ("T12", "no NaN test (CPU): only the low end looked at", LL,
  "    let p = f.ordered(&r.0, &r.1);", "    let p = f.ordered(&r.0, &r.0);", 0, 1, "caught"),
 # ── interval(a, b) ──
 ("M1", "interval(a, b): a point refused (>= made >)", OPS,
  "    let ok = b.cmp(Cmp::Ge, &d, &z);", "    let ok = b.cmp(Cmp::Gt, &d, &z);", 0, 1, "caught"),
 ("M2", "interval(a, b): h - a rounded down", OPS,
  "    let d = b.round(Op::Sub, true, h, a);", "    let d = b.round(Op::Sub, false, h, a);", 0, 1, "same"),
 ("M3", "interval(a, b): a - h, not h - a", OPS,
  "    let d = b.round(Op::Sub, true, h, a);", "    let d = b.round(Op::Sub, true, a, h);", 0, 1, "caught"),
 # ── the LLVM backend ──
 ("L1", "LLVM: +0 made by x + 0 rounded down (keeps -0)", LL,
  "        self.round(Op::Add, true, x, &z)", "        self.round(Op::Add, false, x, &z)", 0, 1, "caught"),
 ("L2", "LLVM: the fast path taken whatever the test", LL,
  "  br i1 {likely}, label %fast, label %slow", "  br i1 true, label %fast, label %slow", 0, 1, "caught"),
 ("L3", "LLVM: the full operation taken whatever the test", LL,
  "  br i1 {likely}, label %fast, label %slow", "  br i1 false, label %fast, label %slow", 0, 1, "same"),
 ("L4", "LLVM: the full operation calls itself in place of the old one", LL,
  "slow:\\n  %full = call {IV} @__y_iv_{name}_full({params})", "slow:\\n  %full = call {IV} @__y_iv_{name}({params})", 0, 1, "caught"),
 # ── the PTX backend ──
 ("P1", "PTX finite: +inf counted finite (lt made le)", PT,
  "setp.lt.u64 {p}, {a}, 0x7FF0000000000000", "setp.le.u64 {p}, {a}, 0x7FF0000000000000", 0, 1, "caught"),
 ("P2", "PTX finite: the sign bit kept (negative ends never finite)", PT,
  "and.b64 {a}, {r}, 0x7FFFFFFFFFFFFFFF;", "and.b64 {a}, {r}, 0xFFFFFFFFFFFFFFFF;", 0, 1, "caught"),
 ("P3", "PTX nonneg: +0 counted negative (ge made gt)", PT,
  "setp.ge.s64 {p}, {r}, 0", "setp.gt.s64 {p}, {r}, 0", 0, 1, "caught"),
 ("P4", "PTX nonpos: +0 counted positive (le made lt)", PT,
  "setp.le.s64 {p}, {r}, 0", "setp.lt.s64 {p}, {r}, 0", 0, 1, "caught"),
 ("P5", "PTX fix: +0 replaced, -0 kept", PT,
  "setp.eq.b64 {p}, {r}, 0x8000000000000000", "setp.eq.b64 {p}, {r}, 0x0000000000000000", 0, 1, "caught"),
 ("P6", "PTX: the fast path taken where its test fails", PT,
  "    @!{p} bra {slow};", "    @{p} bra {slow};", 0, 1, "caught"),
 ("P7", "PTX: the fast result's ends swapped", PT,
  "    mov.f64 {rl}, {};\\n    mov.f64 {rh}, {};\\n    bra {done};\\n{slow}:\", f.0, f.1)",
  "    mov.f64 {rl}, {};\\n    mov.f64 {rh}, {};\\n    bra {done};\\n{slow}:\", f.1, f.0)", 0, 1, "caught"),
 ("P8", "PTX: the full path falls through into nothing (no branch over it)", PT,
  "    bra {done};\\n{slow}:", "    \\n{slow}:", 0, 1, "caught"),
 ("P9", "PTX: + tests only x's ends", PT,
  "let finite = |p: &mut P| ops::fast_ok(p, &[&x.0, &x.1, &y.0, &y.1]);",
  "let finite = |p: &mut P| ops::fast_ok(p, &[&x.0, &x.1]);", 0, 1, "caught"),
 ("P10", "PTX: / takes the plain finite test (a divisor holding 0 goes fast)", PT,
  "                        |p| ops::div_fast_ok(p, &x, &y),", "                        |p| ops::fast_ok(p, &[&x.0, &x.1, &y.0, &y.1]),", 0, 1, "caught"),
 ("P11", "PTX: sqrt takes the plain finite test (a negative low end goes fast)", PT,
  "                                |p| ops::sqrt_fast_ok(p, &x),", "                                |p| ops::fast_ok(p, &[&x.0, &x.1]),", 0, 1, "caught"),
 ("P12", "PTX: * takes the CPU's four products", PT,
  "|p| ops::mul_fast_signs(p, &x, &y)", "|p| ops::mul_fast_products(p, &x, &y)", 0, 1, "caught"),
]


def apply(text, old, new, nth):
    i = -1
    for _ in range(nth + 1):
        i = text.index(old, i + 1)
    return text[:i] + new + text[i + len(old):]


results = []
for bid, what, path, old, new, nth, count, expect in B:
    if ONLY and bid not in ONLY:
        continue
    p = os.path.join(ROOT, path)
    orig = open(p).read()
    if orig.count(old) != count:
        results.append({"id": bid, "what": what, "file": path, "error": f"old text found {orig.count(old)} times, not {count}"})
        print(bid, "BAD ANCHOR", orig.count(old), flush=True)
        continue
    open(p, "w").write(apply(orig, old, new, nth))
    try:
        t = time.time()
        r = subprocess.run(["cargo", "test", "--test", "interval", "--no-fail-fast"], cwd=ROOT,
                           capture_output=True, text=True)
        out = r.stdout + r.stderr
        failed = sorted({l.split()[1] for l in out.splitlines() if l.startswith("test ") and l.endswith("FAILED")})
        build_failed = "error[E" in out or "could not compile" in out
        res = {"id": bid, "what": what, "file": path, "expect": expect, "exit": r.returncode,
               "failed_tests": failed, "build_failed": build_failed, "seconds": round(time.time() - t, 1)}
        results.append(res)
        print(bid, "caught" if r.returncode != 0 else "SURVIVED", "(expected same)" if expect == "same" else "",
              failed, "(build failed)" if build_failed else "", flush=True)
        if build_failed:
            log = os.path.join(os.path.dirname(OUT), f"build_{bid}.log")
            open(log, "w").write(out)
    finally:
        open(p, "w").write(orig)
json.dump(results, open(OUT, "w"), indent=1)

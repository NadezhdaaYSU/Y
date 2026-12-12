"""Deliberate breaks of the 2026-12-12 interval arithmetic, one at a time.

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
OPS, IV, LL, PT = "src/interval/ops.rs", "src/interval.rs", "src/llvm_emitter/interval.rs", "src/ptx_emitter/interval.rs"
TC, TCI, MAIN, DBG = "src/type_checker.rs", "src/type_checker/intervals.rs", "src/main.rs", "src/debug_info.rs"

EMP = ("    if let Some(e) = emp {\n        l = b.sel(&e, &infv, &l);\n        h = b.sel(&e, &ninfv, &h);\n    }\n")
NAI = ("    if let Some(n) = nai {\n        l = b.sel(&n, &nanv, &l);\n        h = b.sel(&n, &nanv, &h);\n    }\n")
LO_COPY = ("                let out = self.alloc_ty(ScalarTy::F64);\n"
           "                let end = if name == \"lo\" { x.0 } else { x.1 };\n"
           "                writeln!(self.ptx_buffer, \"    mov.f64 {out}, {end};\").unwrap();\n"
           "                out\n")
ASSIGN = ("                let (l, h) = self.iv_vars[name].clone();\n"
          "                writeln!(self.ptx_buffer, \"    mov.f64 {l}, {};\\n    mov.f64 {h}, {};\", x.0, x.1).unwrap();\n")
POW_RND = ("            let rnd = if i % 2 == 0 { \"rm\" } else { \"rp\" };\n"
           "            let t = self.alloc_ty(ScalarTy::F64);\n"
           "            writeln!(self.ptx_buffer, \"    mul.{rnd}.f64 {t}, {}, {};\", r[i], b[i]).unwrap();\n")

B = [
 # (id, what, file, old, new, nth, count, expect)
 ("O1", "add: the high end rounded down", OPS,
  "let h = b.round(Op::Add, true, &x.1, &y.1);", "let h = b.round(Op::Add, false, &x.1, &y.1);", 0, 1, "caught"),
 ("O2", "sub: the low end takes y's low end", OPS,
  "let l = b.round(Op::Sub, false, &x.0, &y.1);", "let l = b.round(Op::Sub, false, &x.0, &y.0);", 0, 1, "caught"),
 ("O3", "mul: a NaN product (0 times inf) kept, not made 0", OPS,
  "out.push(b.sel(&u, &z, &r));", "let _ = (&u, &z);\n            out.push(r);", 0, 1, "caught"),
 ("O4", "mul: one of the four end products left out", OPS,
  "[(&x.0, &y.0), (&x.0, &y.1), (&x.1, &y.0), (&x.1, &y.1)]", "[(&x.0, &y.0), (&x.0, &y.0), (&x.1, &y.0), (&x.1, &y.1)]", 0, 1, "caught"),
 ("O5", "div: a divisor whose low end is 0 not counted as holding 0", OPS,
  "let z1 = b.cmp(Cmp::Le, &y.0, &z);", "let z1 = b.cmp(Cmp::Lt, &y.0, &z);", 0, 1, "caught"),
 ("O6", "div: a divisor with high end 0 counted as negative", OPS,
  "let negd = b.cmp(Cmp::Lt, &y.1, &z);", "let negd = b.cmp(Cmp::Le, &y.1, &z);", 0, 1, "same"),
 ("O7", "div: the low end's divisor chosen as if 0 were positive or negative", OPS,
  "let cl = b.cmp(Cmp::Ge, &al, &z);", "let cl = b.cmp(Cmp::Gt, &al, &z);", 0, 1, "same"),
 ("O8", "div: the high end's divisor chosen the wrong way", OPS,
  "let dh = b.sel(&ch, &bl, &bh);", "let dh = b.sel(&ch, &bh, &bl);", 0, 1, "caught"),
 ("O9", "sqrt: [0, x] refused as if below 0", OPS,
  "let below = b.cmp(Cmp::Lt, &x.0, &z);", "let below = b.cmp(Cmp::Le, &x.0, &z);", 0, 1, "caught"),
 ("O10", "sqrt: a negative low end not refused", OPS,
  "finish(b, &[&x.0], &l, &h, Some(&below))", "{ let _ = &below; finish(b, &[&x.0], &l, &h, None) }", 0, 1, "caught"),
 ("O11", "-0 ends kept, not made +0", OPS,
  "let (mut l, mut h) = (fix(b, l), fix(b, h));", "let (mut l, mut h) = (l.to_string(), h.to_string());", 0, 1, "caught"),
 ("O12", "an empty operand not giving the empty set", OPS,
  "    if let Some(e) = emp {\n", "    if let Some(e) = emp.filter(|_| false) {\n", 0, 1, "caught"),
 ("O13", "empty decided after NaI (NaI with an empty operand gives empty)", OPS,
  EMP + NAI, NAI + EMP, 0, 1, "caught"),
 ("O14", "interval(+inf, +inf) accepted", OPS,
  "let ok1 = b.and(&le, &lf);", "let ok1 = { let _ = &lf; le.clone() };", 0, 1, "caught"),
 ("O15", "hull and intersect: a NaI second operand ignored", OPS,
  "    let n = b.or(&nx, &ny);\n    let (l, h) = (fix(b, l), fix(b, h));", "    let n = { let _ = &ny; nx.clone() };\n    let (l, h) = (fix(b, l), fix(b, h));", 0, 1, "caught"),
 ("O15b", "hull and intersect: a NaI first operand ignored", OPS,
  "    let n = b.or(&nx, &ny);\n    let (l, h) = (fix(b, l), fix(b, h));", "    let n = { let _ = &nx; ny.clone() };\n    let (l, h) = (fix(b, l), fix(b, h));", 0, 1, "caught"),
 ("O16", "intersect: touching intervals made empty", OPS,
  "let apart = b.cmp(Cmp::Gt, &l, &h);", "let apart = b.cmp(Cmp::Ge, &l, &h);", 0, 1, "caught"),
 ("O17", "width rounded down", OPS,
  "let w = b.round(Op::Sub, true, &x.1, &x.0);", "let w = b.round(Op::Sub, false, &x.1, &x.0);", 0, 1, "caught"),
 ("O18", "mid: an overflowing lo + hi not halved first", OPS,
  "let m = b.sel(&finite, &m1, &m2);", "let m = { let _ = (&finite, &m2); m1.clone() };", 0, 1, "caught"),
 ("O19", "mid: [-inf, +inf] not 0", OPS,
  "let d = b.sel(&both, &z, &c);", "let d = { let _ = (&both, &z); c.clone() };", 0, 1, "caught"),
 ("O20", "x < y surely true when x's high end equals y's low end", OPS,
  "            let t = b.cmp(Cmp::Lt, &x.1, &y.0);\n            let f = b.cmp(Cmp::Ge, &x.0, &y.1);",
  "            let t = b.cmp(Cmp::Le, &x.1, &y.0);\n            let f = b.cmp(Cmp::Ge, &x.0, &y.1);", 0, 1, "caught"),
 ("O21", "x == y surely true without y being a point", OPS,
  "let same = b.and(&ac, &d);", "let same = { let _ = &d; ac.clone() };", 0, 1, "caught"),
 ("O22", "contains: an infinite value counted as inside", OPS,
  "let inside = b.and(&i3, &finite);", "let inside = { let _ = &finite; i3.clone() };", 0, 1, "caught"),
 ("O23", "subset: a NaI second operand ignored", OPS,
  "    let bad = b.or(&nx, &ny);\n    let i1 = b.cmp(Cmp::Le, &y.0, &x.0);", "    let bad = { let _ = &ny; nx.clone() };\n    let i1 = b.cmp(Cmp::Le, &y.0, &x.0);", 0, 1, "caught"),
 ("O24", "pow: a negative exponent not refused", OPS,
  "finish(b, &[&x.0], &l3, &h3, Some(n_neg))", "{ let _ = n_neg; finish(b, &[&x.0], &l3, &h3, None) }", 0, 1, "caught"),
 ("O25", "pow: an even power straddling 0 not starting at 0", OPS,
  "let stl = b.sel(n_odd, &nul, &z);", "let stl = b.sel(n_odd, &nul, rdl);", 0, 1, "caught"),
 ("O26", "pow: x^0 not [1, 1]", OPS,
  "let l3 = b.sel(n_zero, &one, &l2);", "let l3 = { let _ = (n_zero, &one); l2.clone() };", 0, 1, "caught"),
 ("O27", "abs: a straddling interval's low end not 0", OPS,
  "let a = b.sel(&negv, &nxl, &z);", "let a = b.sel(&negv, &nxl, &x.0);", 0, 1, "caught"),
 ("O28", "max: the high end takes the least", OPS,
  "(max(b, &x.0, &y.0), max(b, &x.1, &y.1))", "(max(b, &x.0, &y.0), min(b, &x.1, &y.1))", 0, 1, "caught"),
 ("O29", "square: a straddling interval's high end from the low end only", OPS,
  "let c = b.sel(&negv, &x.0, &m);", "let c = b.sel(&negv, &x.0, &x.0);", 0, 1, "caught"),
 ("I1", "a decimal literal above its F64 not rounded up", IV,
  "let hi = if *order == Ordering::Greater { next_up(*v) } else { *v };", "let hi = *v;", 0, 1, "caught"),
 ("I2", "a decimal literal below its F64 not rounded down", IV,
  "let lo = if *order == Ordering::Less { next_down(*v) } else { *v };", "let lo = *v;", 0, 1, "caught"),
 ("I3", "every decimal taken as equal to its F64", IV,
  "pub fn decimal_cmp_f64(lexeme: &str, value: f64) -> Option<Ordering> {\n",
  "pub fn decimal_cmp_f64(lexeme: &str, value: f64) -> Option<Ordering> {\n    if value.is_finite() && value >= 0.0 {\n        return Some(Ordering::Equal);\n    }\n", 0, 1, "caught"),
 ("I4", "an integer literal whose F64 is above it not stepped down", IV,
  "Ordering::Greater => (next_down(v), v),", "Ordering::Greater => (v, v),", 0, 1, "caught"),
 ("I5", "an integer literal whose F64 is below it not stepped up", IV,
  "Ordering::Less => (v, next_up(v)),", "Ordering::Less => (v, v),", 0, 1, "caught"),
 ("L1", "CPU: rounding modes swapped (down rounds up)", LL,
  "for (dir, mode) in [(\"d\", 9), (\"u\", 10)] {", "for (dir, mode) in [(\"d\", 10), (\"u\", 9)] {", 0, 1, "caught"),
 ("L2", "CPU: round to nearest (mode 8) for both", LL,
  "for (dir, mode) in [(\"d\", 9), (\"u\", 10)] {", "for (dir, mode) in [(\"d\", 8), (\"u\", 8)] {", 0, 1, "caught"),
 ("L3", "CPU: the control-register check misses flush-to-zero", LL,
  "%b = and i32 %v, 57408", "%b = and i32 %v, 24640", 0, 1, "caught"),
 ("L4", "CPU: the control-register check misses denormals-are-zero", LL,
  "%b = and i32 %v, 57408", "%b = and i32 %v, 57344", 0, 1, "caught"),
 ("L5", "CPU: no control-register check at function entry", LL,
  "self.output.insert_str(entry_offset, &format!(\"  call void @__y_iv_check_fpenv(i32 {line})\\n\"));",
  "let _ = (entry_offset, line);", 0, 1, "caught"),
 ("L6", "CPU pow: the up product of |xl| rounded down", LL,
  "%pul = call double @__y_ru_mul(double %rul, double %bul)", "%pul = call double @__y_rd_mul(double %rul, double %bul)", 0, 1, "caught"),
 ("L7", "CPU pow: the exponent halved with an arithmetic shift", LL,
  "%e2 = lshr i32 %e, 1", "%e2 = ashr i32 %e, 1", 0, 1, "same"),
 ("P1", "GPU: rounding down made round to nearest", PT,
  "        let rnd = if up { \"rp\" } else { \"rm\" };\n        self.f64(|d| format!(\"{name}",
  "        let rnd = if up { \"rp\" } else { \"rn\" };\n        self.f64(|d| format!(\"{name}", 0, 1, "caught"),
 ("P2", "GPU: sqrt rounding up made round to nearest", PT,
  "        let rnd = if up { \"rp\" } else { \"rm\" };\n        self.f64(|d| format!(\"sqrt",
  "        let rnd = if up { \"rn\" } else { \"rm\" };\n        self.f64(|d| format!(\"sqrt", 0, 1, "caught"),
 ("P3", "GPU pow: running products' rounding swapped", PT,
  POW_RND, POW_RND.replace("{ \"rm\" } else { \"rp\" }", "{ \"rp\" } else { \"rm\" }"), 0, 1, "caught"),
 ("P4", "GPU pow: the exponent halved unsigned", PT,
  "shr.s32 {e}, {e}, 1;", "shr.u32 {e}, {e}, 1;", 0, 1, "same"),
 ("P5", "GPU: lo(x) returns the interval's register, not a copy", PT,
  LO_COPY, "                let end = if name == \"lo\" { x.0 } else { x.1 };\n                end\n", 0, 1, "caught"),
 ("P6", "GPU: assignment rebinds the name instead of writing its registers", PT,
  ASSIGN, "                self.iv_vars.insert(name.clone(), x);\n", 0, 2, "caught"),
 ("P9", "GPU: compound assignment rebinds the name instead of writing its registers", PT,
  ASSIGN, "                self.iv_vars.insert(name.clone(), x);\n", 1, 2, "caught"),
 ("P7", "GPU: a kernel never marked as using intervals", PT,
  "crate::interval::debug_text_uses_intervals(&format!(\"{:?}\", kernel.body), user_fns)",
  "{ let _ = (kernel, user_fns); false }", 0, 1, "caught"),
 ("P8", "GPU: mid halves with 0.25", PT,
  "mul.rn.f64 {d}, {a}, 0d3FE0000000000000", "mul.rn.f64 {d}, {a}, 0d3FD0000000000000", 0, 1, "caught"),
 ("C1", "checker: a Tribool `if` condition not refused by name", TC,
  "        if is_tribool(ty) {\n            self.errors.push(format!(\n                \"Line {}: `{}` condition is a Tribool",
  "        if false && is_tribool(ty) {\n            self.errors.push(format!(\n                \"Line {}: `{}` condition is a Tribool", 0, 1, "caught"),
 ("C2", "checker: an Interval beside an F64 accepted", TCI,
  "            if *other != SemanticType::Unknown {", "            if false && *other != SemanticType::Unknown {", 0, 1, "caught"),
 ("C3", "checker: exp and the others accepted on an Interval", TCI,
  "        if REFUSED_FUNCTIONS.contains(&name)\n", "        if false && REFUSED_FUNCTIONS.contains(&name)\n", 0, 1, "caught"),
 ("C4", "checker: interval(2.0, 1.0) accepted", TCI,
  "                    if lo > hi {", "                    if lo > hi && false {", 0, 1, "caught"),
 ("C5", "checker: an alias of Interval accepted", TC,
  "                if is_interval(&resolved) || is_tribool(&resolved) {", "                if false && (is_interval(&resolved) || is_tribool(&resolved)) {", 0, 1, "caught"),
 ("C6", "checker: an Interval stored into another type", TC,
  "} else if (is_interval(&t2) || is_tribool(&t2)) && t1 != t2 {", "} else if false && (is_interval(&t2) || is_tribool(&t2)) && t1 != t2 {", 0, 1, "caught"),
 ("C7", "checker: an Interval passed to a built-in that does not take one", TC,
  "            if let Some(t) = arg_types.iter().find(|t| is_interval(t) || is_tribool(t)) {",
  "            if let Some(t) = arg_types.iter().find(|t| false && (is_interval(t) || is_tribool(t))) {", 0, 1, "caught"),
 ("M1", "--emit-native not refusing intervals", MAIN,
  "        (emit_native, \"--emit-native\"),\n        (emit_cpu, \"--emit-cpu\"),", "        (emit_cpu, \"--emit-cpu\"),", 0, 1, "caught"),
 ("M2", "debug info: Tribool not described", DBG,
  "            \"Tribool\" => Some(DbgTy::Tribool),\n", "", 0, 1, "caught"),
 ("M3", "debug info: Interval not described", DBG,
  "            \"Interval\" => Some(DbgTy::Interval),\n", "", 0, 1, "caught"),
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

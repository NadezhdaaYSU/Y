#!/usr/bin/env python3
"""Deliberate breaks of the 2026-12-20 interval functions and series change, one at a time.

Usage: breaks.py TREE OUT_DIR [--check] [ID ...]

TREE is the Y source tree. Each break replaces pieces of text, runs the unit tests of
src/interval/ and `cargo test --release` of TESTS (the GPU visible, so the GPU parts run), with a
time limit, writes the original text back (a fresh write, so the next build sees it) and records
whether a test failed. A break that does not build counts as not built. Results go to
OUT_DIR/results.json and OUT_DIR/log.txt. --check only checks that every text to replace occurs
exactly once.
"""
import json
import os
import subprocess
import sys
import time

EL = "src/interval/elementary.rs"
SE = "src/interval/series.rs"
LI = "src/llvm_emitter/interval.rs"
PI = "src/ptx_emitter/interval.rs"
LE = "src/llvm_emitter.rs"
IV = "src/interval.rs"
PR = "src/prove.rs"
PA = "src/parser.rs"
TC = "src/type_checker/intervals.rs"

TESTS = ["interval_functions", "interval", "prove"]

BREAKS = [
    # --- constants
    ("K1", [(EL, "pub const PI: (u64, u64) = (0x400921FB54442D18, 0x400921FB54442D19);",
             "pub const PI: (u64, u64) = (0x400921FB54442D18, 0x400921FB54442D18);")],
     "const: pi's high end is the F64 below pi"),
    ("K2", [(EL, "0x3E110B4610000000", "0x3E110B4620000000")],
     "const: the second part of pi/2 is off by 2^-54 of itself"),
    ("K3", [(EL, "const PIO2_REST: (u64, u64) = (0x38CCD129024E088A, 0x38CCD129024E088B);",
             "const PIO2_REST: (u64, u64) = (0x38CCD129024E088B, 0x38CCD129024E088B);")],
     "const: the rest of pi/2 loses its low end (an error of 2^-167 per unit of k)"),
    ("K4", [(EL, "const LN2_HI: u64 = 0x3FE62E42FEE00000;", "const LN2_HI: u64 = 0x3FE62E42FEF00000;")],
     "const: ln 2's high part is off by 2^-33"),
    ("K5", [(EL, "            let hi = (q + u128::from(r != 0)) as f64 * scale;",
             "            let hi = q as f64 * scale;")],
     "const: a series coefficient's high end is rounded down"),
    # --- sin, cos, tan
    ("T1", [(EL, "const SIN_TERMS: u32 = 11;", "const SIN_TERMS: u32 = 6;")],
     "trig: sin's series has 6 terms (still sound, wide)"),
    ("T2", [(EL, "    let e = b.round(Op::Mul, true, &pw, &c);\n    widen(b, &y, &e)\n}\n\n/// cos r",
             "    let e = b.round(Op::Mul, true, &pw, &c);\n    let _ = e;\n    y\n}\n\n/// cos r")],
     "trig: sin's left-out part is not added (below 2^-60 of the result)"),
    ("T3", [(EL, "(0..SIN_TERMS).map(|j| coef(b, j % 2 == 1, factorial(2 * j + 1)))",
             "(0..SIN_TERMS).map(|j| coef(b, j % 2 == 1, factorial(2 * j)))")],
     "trig: sin's series has cos's coefficients"),
    ("T4", [(EL, "    for c in coefs[..coefs.len() - 1].iter().rev() {",
             "    for c in coefs[..coefs.len() - 1].iter() {")],
     "trig: Horner's rule takes the coefficients in the wrong order"),
    ("T5", [(EL, "    let kh = b.round(Op::Mul, false, &q, &b.f64c(2f64.powi(26)));",
             "    let kh = b.round(Op::Mul, false, &q, &b.f64c(2f64.powi(25)));")],
     "trig: k's split loses its high part's scale (kh + kl is not k)"),
    ("T6", [(EL, "    let sin = sel_iv(b, &q3, &nc, &a);", "    let sin = sel_iv(b, &q3, &cr, &a);")],
     "trig: sin in quadrant 3 has the wrong sign"),
    ("T7", [(EL, "    let cos = sel_iv(b, &q3, &sr, &c);", "    let cos = sel_iv(b, &q3, &ns, &c);")],
     "trig: cos in quadrant 3 has the wrong sign"),
    ("T8", [(EL, "    let nl = b.sel(&above, &k1, &pl.k);", "    let nl = b.sel(&above, &pl.k, &k1);")],
     "trig: the least integer reached is chosen on the wrong side"),
    ("T9", [(EL, "    b.cmp(Cmp::Le, &m, nh)\n}", "    b.cmp(Cmp::Lt, &m, nh)\n}")],
     "trig: a peak at the last integer reached is not seen"),
    ("T10", [(EL, "    b.sel(&above, &r1, &r)\n}", "    b.sel(&above, &r, &r1)\n}")],
     "trig: floor is the nearest integer, or one below it, the wrong way round"),
    ("T11", [(EL, "    let h = b.sel(&peak, &one, &h);\n", "")],
     "trig: a peak inside the operand does not raise the high end to 1"),
    ("T12", [(EL, "    let l = b.sel(&t.ok, &l, &mone);\n", "")],
     "trig: an operand beyond 2^50 or infinite does not give [-1, 1] (low end)"),
    ("T13", [(EL, "    let ok = b.and(&a, &c);\n    Trig {", "    let _ = c;\n    let ok = a;\n    Trig {")],
     "trig: the reduced argument's range is not checked (no input reaches the check)"),
    ("T14", [(EL, "    let pole = b.or(&p1, &p3);", "    let pole = b.and(&p1, &p3);")],
     "trig: tan is NaI only over two poles"),
    ("T15", [(EL, "    let a = ops::div_fast(b, &t.lo.0, &t.lo.1);", "    let a = ops::div_fast(b, &t.lo.1, &t.lo.0);")],
     "trig: tan's low end is cos/sin"),
    # --- log
    ("L1", [(EL, "const LOG_TERMS: u32 = 12;", "const LOG_TERMS: u32 = 6;")],
     "log: 6 terms (still sound, wide)"),
    ("L2", [(EL, "    let mut e = b.sel(&subn, &m54, &zero);", "    let mut e = b.sel(&subn, &zero, &zero);")],
     "log: a subnormal's scaling by 2^54 is not counted"),
    ("L3", [(EL, "    let above = b.cmp(Cmp::Gt, &m, &b.f64c(SQRT2));", "    let above = b.cmp(Cmp::Gt, &m, &b.f64c(1.9));")],
     "log: m is reduced to [1, 1.9) (z beyond its bound: NaI)"),
    ("L4", [(EL, "    let pos = b.cmp(Cmp::Gt, &x.0, &z);\n    let bad = b.not(&pos);",
             "    let pos = b.cmp(Cmp::Ge, &x.0, &z);\n    let bad = b.not(&pos);")],
     "log: an operand reaching 0 is not NaI"),
    ("L4b", [(EL, "    let pos = b.cmp(Cmp::Gt, &x.0, &z);\n    let bad = b.not(&pos);",
              "    let pos = b.cmp(Cmp::Ge, &x.0, &z);\n    let bad = b.not(&pos);"),
             (EL, "    let r = b.and(&rl, &rh);\n    let nr = b.not(&r);\n    let bad = b.or(&bad, &nr);",
              "    let r = b.and(&rl, &rh);\n    let _ = r;\n    let bad = bad;")],
     "log: L4, and the reduced argument's range check off as well"),
    ("L5", [(EL, "    let h = b.sel(&hinf, &inf, &lh.1);", "    let h = b.sel(&hinf, &lh.1, &lh.1);")],
     "log: an infinite high end gives log 1"),
    # --- exp
    ("X1", [(EL, "const EXP_TERMS: u32 = 17;", "const EXP_TERMS: u32 = 10;")],
     "exp: 10 terms (still sound, wide)"),
    ("X2", [(EL, "    for p in [512, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1] {",
             "    for p in [512, 256, 128, 64, 32, 16, 8, 4, 2, 1] {")],
     "exp: scaling stops at 2^1023 (and 2^-1023)"),
    ("X3", [(EL, "        let up = b.cmp(Cmp::Ge, &kk, &pv);", "        let up = b.cmp(Cmp::Gt, &kk, &pv);")],
     "exp: a power of two equal to what is left of k is not applied"),
    ("X4", [(EL, "    let h = b.sel(&under, &tiny, &h);", "    let h = b.sel(&under, &z, &h);")],
     "exp: underflow gives [0, 0]"),
    ("X5", [(EL, "    let l = b.sel(&over, &mx, &y.0);", "    let l = b.sel(&over, &inf, &y.0);")],
     "exp: overflow gives [+inf, +inf]"),
    # --- backends
    ("B1", [(LI, "        self.v(format!(\"call double @llvm.roundeven.f64(double {a})\"))",
             "        self.v(format!(\"call double @llvm.trunc.f64(double {a})\"))"),
            (LI, "                self.output.push_str(\"declare double @llvm.roundeven.f64(double)\\n\\n\");",
             "                self.output.push_str(\"declare double @llvm.roundeven.f64(double)\\ndeclare double @llvm.trunc.f64(double)\\n\\n\");")],
     "llvm: rint rounds toward zero"),
    ("B2", [(PI, "        self.f64(|d| format!(\"cvt.rni.f64.f64 {d}, {a}\"))",
             "        self.f64(|d| format!(\"cvt.rzi.f64.f64 {d}, {a}\"))")],
     "ptx: rint rounds toward zero"),
    ("B3", [(LI, "        \"cos\" => elementary::cos(&mut f, &x),", "        \"cos\" => elementary::sin(&mut f, &x),")],
     "llvm: cos is sin"),
    ("B4", [(PI, "                            \"tan\" => elementary::tan(&mut p, &x),",
             "                            \"tan\" => elementary::sin(&mut p, &x),")],
     "ptx: tan is sin"),
    ("B5", [(LI, "                        format!(\"{{ double 0x{l:016X}, double 0x{h:016X} }}\")",
             "                        format!(\"{{ double 0x{l:016X}, double 0x{l:016X} }}\")")],
     "llvm: pi() is one F64 below pi"),
    ("B6", [(LE, "const OWN_CALL: &str = \" nobuiltin\";", "const OWN_CALL: &str = \"\";")],
     "llvm: a program's own sin is the C library's again (the old bug)"),
    ("B7", [(LI, "                        self.iv_functions.insert(name);\n", "")],
     "llvm: a function's helper is not emitted"),
    # --- series
    ("S1", [(SE, "        condition: Box::new(bin(id(\"q\"), BinaryOp::Lt, real(1.0, \"1.0\"))),",
             "        condition: Box::new(bin(id(\"q\"), BinaryOp::Lt, real(2.0, \"2.0\"))),")],
     "series: a ratio up to 2 is bounded"),
    ("S2", [(SE, "call(\"interval\", vec![as_f64(id(\"n\")), call(\"hi\", vec![call(\"entire\", vec![])])])",
             "call(\"interval\", vec![as_f64(id(\"n\")), as_f64(id(\"n\"))])")],
     "series: the ratio is checked at k = n only, not on [n, +inf]"),
    ("S3", [(SE, "            assign(name(\"k\"), point(as_f64(id(\"j\")))),",
             "            assign(name(\"k\"), point(as_f64(bin(id(\"j\"), BinaryOp::Add, int(1))))),")],
     "series: each term's ratio is the next one's"),
    ("S4", [(SE, "            assign(name(\"s\"), bin(id(\"s\"), BinaryOp::Add, id(\"t\"))),\n            assign(name(\"k\"), point(as_f64(id(\"j\")))),\n            assign(name(\"t\"), bin(id(\"t\"), BinaryOp::Mul, ratio.clone())),",
             "            assign(name(\"k\"), point(as_f64(id(\"j\")))),\n            assign(name(\"t\"), bin(id(\"t\"), BinaryOp::Mul, ratio.clone())),\n            assign(name(\"s\"), bin(id(\"s\"), BinaryOp::Add, id(\"t\"))),")],
     "series: the sum adds a_1 .. a_n, not a_0 .. a_n-1"),
    ("S5", [(SE, "    let bound = call(\"hi\", vec![bin(call(\"abs\", vec![id(\"t\")]), BinaryOp::Div, one_minus_q)]);",
             "    let _ = one_minus_q;\n    let bound = call(\"hi\", vec![call(\"abs\", vec![id(\"t\")])]);")],
     "series: the rest is bounded by its first term only"),
    ("S6", [(SE, "        Item::Func(f) => f.name == \"series\",", "        Item::Func(f) => f.name == \"series\" && false,")],
     "series: a program's own series function is rewritten"),
    ("S7", [(SE, "        Expr::Call { args, .. } | Expr::GenericCall { args, .. } => {\n            args.iter_mut().try_for_each(|a| rename(a, from, to, line))\n        }",
             "        Expr::Call { .. } | Expr::GenericCall { .. } => Ok(()),")],
     "series: the index inside a call's arguments is not renamed"),
    ("S8", [(SE, "        Stmt::For { body, .. } | Stmt::While { body, .. } => block(body, next),",
             "        Stmt::For { .. } | Stmt::While { .. } => Ok(()),")],
     "series: a series inside a loop is not rewritten"),
    ("S9", [(SE, "        Item::Kernel(k) => block(&mut k.body, next),", "        Item::Kernel(_) => Ok(()),")],
     "series: a series inside a kernel is not rewritten"),
    ("S10", [(SE, "    if args[1..].iter().any(|a| call_line(&format!(\"{a:?}\")).is_some()) {",
              "    if false && args[1..].iter().any(|a| call_line(&format!(\"{a:?}\")).is_some()) {")],
     "series: series inside series is not named"),
    ("S11", [(SE, "        Stmt::Assign { target: Expr::Ident(name, _), value, .. } => (Target::Assign(name.clone()), value),\n", "")],
     "series: an assignment is not a place for series"),
    ("S12", [(PA, "        if self.tokens.iter().any(|t| matches!(&t.kind, TokenKind::Ident(n) if n == \"series\")) {",
              "        if !self.tokens.iter().any(|t| matches!(&t.kind, TokenKind::Ident(n) if n == \"series\")) {")],
     "series: the token check is the wrong way round"),
    # --- front end
    ("F1", [(PR, "            (\"exp\" | \"log\" | \"sin\" | \"cos\" | \"tan\" | \"pi\", _) => {",
             "            (\"exp\" | \"log\" | \"sin\" | \"cos\" | \"tan\" | \"pi\", _) if false => {")],
     "prove: the new functions get the general refusal"),
    ("F2", [(PA, "                if self.match_token(TokenKind::RParen) {\n                    return Ok(ProveExpr::Call(n.clone(), Vec::new(), span));\n                }\n", "")],
     "parser: f() does not parse in a prove block"),
    ("F3", [(TC, "                        _ if matches!(name, \"sin\" | \"cos\" | \"tan\" | \"log\" | \"exp\") => {",
             "                        _ if false => {")],
     "checker: sin of an F64 gets no hint"),
    ("F4", [(IV, "        \"pi\" => (&[], INTERVAL),\n", "")],
     "checker: pi() has no signature"),
]


def run(cmd, cwd, log, limit, env):
    t = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=limit,
                           text=True, env=env)
        out, code = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        code = "timeout"
    log.write(f"$ {' '.join(cmd)}  [{code}, {time.time() - t:.1f} s]\n")
    return code, out


def failed_tests(out):
    return sorted({l.split()[1] for l in out.splitlines() if l.startswith("test ") and l.rstrip().endswith("FAILED")})


def main():
    args = sys.argv[1:]
    check_only = "--check" in args
    args = [a for a in args if a != "--check"]
    tree, out_dir = args[0], args[1]
    only = set(args[2:])
    bad = 0
    for bid, edits, _ in BREAKS:
        for rel, old, new in edits:
            n = open(os.path.join(tree, rel)).read().count(old)
            if n != 1:
                print(f"{bid}: the text to break occurs {n} times in {rel}")
                bad += 1
            if old == new:
                print(f"{bid}: changes nothing")
                bad += 1
    if bad or check_only:
        print(f"{len(BREAKS)} breaks, {bad} with a problem")
        sys.exit(1 if bad else 0)
    os.makedirs(out_dir, exist_ok=True)
    rpath = os.path.join(out_dir, "results.json")
    results = json.load(open(rpath)) if os.path.exists(rpath) else []
    done = {r["id"] for r in results}
    log = open(os.path.join(out_dir, "log.txt"), "a")
    env = dict(os.environ)
    cap = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0"]
    tests = []
    for t in TESTS:
        tests += ["--test", t]
    for bid, edits, what in BREAKS:
        if (only and bid not in only) or (not only and bid in done):
            continue
        originals = {rel: open(os.path.join(tree, rel)).read() for rel, _, _ in edits}
        changed = dict(originals)
        for rel, old, new in edits:
            changed[rel] = changed[rel].replace(old, new)
        log.write(f"\n=== {bid}: {what}\n")
        log.flush()
        t0 = time.time()
        for rel, text in changed.items():
            with open(os.path.join(tree, rel), "w") as f:
                f.write(text)
        try:
            out = ""
            code1, o = run(cap + ["cargo", "test", "--release", "--lib", "interval::"], tree, log, 1800, env)
            out += o
            code2, o = run(cap + ["cargo", "test", "--release", "--no-fail-fast"] + tests, tree, log, 1800, env)
            out += o
            code = [code1, code2]
            built = "error: could not compile" not in out
            fails = failed_tests(out)
            log.write("\n".join(l for l in out.splitlines()
                                if "FAILED" in l or "test result" in l or l.startswith("error")
                                or "Running " in l or "panicked at" in l) + "\n")
            caught = bool(fails)
        finally:
            for rel, text in originals.items():
                with open(os.path.join(tree, rel), "w") as f:
                    f.write(text)
        results = [r for r in results if r["id"] != bid]
        results.append({"id": bid, "files": sorted(originals), "what": what, "built": built,
                        "exit": code, "failed": fails, "caught": caught, "seconds": round(time.time() - t0, 1)})
        log.write(f"--> {bid}: {'CAUGHT' if caught else 'MISSED'} built={built} {fails}\n")
        log.flush()
        with open(rpath, "w") as f:
            json.dump(results, f, indent=1)
    print(sum(r["caught"] for r in results), "of", len(results), "caught")


if __name__ == "__main__":
    main()

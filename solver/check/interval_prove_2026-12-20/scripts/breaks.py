#!/usr/bin/env python3
"""Deliberate breaks of the 2026-12-20 change (functions in prove blocks), one at a time.

Usage: breaks.py TREE OUT_DIR [--check] [ID ...]

TREE is the Y source tree. Each break replaces pieces of text, runs `cargo test --release` of
its tests (the GPU visible, so the GPU parts run), with a time limit, writes the original text
back (a fresh write, so the next build sees it) and records whether a test failed. A break that
does not build counts as not built. The checker's breaks (C) change tools/ycert_check.py, which
the tests run as a separate program; the compiler's (P) change src/prove.rs or src/prove/lean.rs.
Results go to OUT_DIR/results.json and OUT_DIR/log.txt. --check only checks that every text to
replace occurs exactly once.
"""
import json
import os
import subprocess
import sys
import time

CK = "tools/ycert_check.py"
PR = "src/prove.rs"
LN = "src/prove/lean.rs"

BASE = ["prove_functions", "prove"]
LEAN = BASE + ["lean_bridge"]

BREAKS = [
    # --- the checker's enclosures
    ("C1", [(CK, "    while th > 1:\n        sl += tl // (2 * j + 1)\n        sh += cdiv(th, 2 * j + 1)\n        tl, th = (tl * z2l) >> P",
             "    while th > (1 << (P // 2)):\n        sl += tl // (2 * j + 1)\n        sh += cdiv(th, 2 * j + 1)\n        tl, th = (tl * z2l) >> P"),
            (CK, "    sh += cdiv(th * 9, 8 * (2 * j + 1))", "    sh += 0")],
     "log: atanh stops at a term of 2^(P/2) units and its rest is left out", BASE),
    ("C2", [(CK, "lo, hi = atanh_fixed(Fraction(1, 3), Q)", "lo, hi = atanh_fixed(Fraction(1, 4), Q)")],
     "log: ln 2 is 2 atanh(1/4)", BASE),
    ("C3", [(CK, "    elo, ehi = (e * l2lo, e * l2hi) if e >= 0 else (e * l2hi, e * l2lo)",
             "    elo, ehi = (e * l2lo, e * l2hi)")],
     "log: e ln 2 is not swapped for a negative e (a few units of 2^-P)", BASE),
    ("C4", [(CK, "    P = p + 16 + abs(e).bit_length() + (max(0, -log2_size(z)) if z else 0)",
             "    P = p + 16 + abs(e).bit_length()")],
     "log: no extra bits near 1 (still holds the value, but too wide relative to log x)", BASE),
    ("C5", [(CK, "16 * a5[0] - 4 * a239[1]", "16 * a5[0] - 4 * a239[0]")],
     "pi: Machin's low end takes atan(1/239)'s low end (a few units of 2^-Q)", BASE),
    ("C6", [(CK, "a239 = atan_inv_fixed(239, Q)", "a239 = atan_inv_fixed(238, Q)")],
     "pi: Machin with 1/238", BASE),
    ("C7", [(CK, "            sl -= cdiv(th, 2 * j + 1)\n            sh -= tl // (2 * j + 1)",
             "            sl -= tl // (2 * j + 1)\n            sh -= cdiv(th, 2 * j + 1)")],
     "pi: atan's negative terms rounded the wrong way (a unit per term)", BASE),
    ("C8", [(CK, "        return sl - th, sh + th\n\n    return series(R, 1)", "        return sl, sh\n\n    return series(R, 1)")],
     "sin/cos: the series' rest is left out", BASE),
    ("C9", [(CK, "    s = (max(-one, Fraction(sl, 1 << P) - eps), min(one, Fraction(sh, 1 << P) + eps))",
             "    s = (max(-one, Fraction(sl, 1 << P)), min(one, Fraction(sh, 1 << P)))"),
            (CK, "    c = (max(-one, Fraction(cl, 1 << P) - eps), min(one, Fraction(ch, 1 << P) + eps))",
             "    c = (max(-one, Fraction(cl, 1 << P)), min(one, Fraction(ch, 1 << P)))")],
     "sin/cos: the reduction's error eps is left out", BASE),
    ("C10", [(CK, "    return [(s, c), (c, ns), (ns, nc), (nc, s)][k % 4]", "    return [(s, c), (c, s), (ns, nc), (nc, s)][k % 4]")],
     "sin/cos: cos in quadrant 1 has the wrong sign", BASE),
    # --- the checker's decisions
    ("C11", [(CK, "    peak, dip = (1, 3) if f == \"sin\" else (0, 2)", "    peak, dip = (3, 1) if f == \"sin\" else (0, 2)")],
     "sin: peaks and dips swapped", BASE),
    ("C12", [(CK, "any(k % 4 == r for k in range(first, last + 1))", "any(k % 4 == r for k in range(first, last))")],
     "sin/cos/tan: a quarter turn at the last integer reached is not seen", BASE),
    ("C13", [(CK, "        ok(not (has_residue(first, last, 1) or has_residue(first, last, 3)),",
              "        ok(not has_residue(first, last, 1),")],
     "tan: a pole at 3 pi/2 + 2 pi k is not seen", BASE),
    ("C14", [(CK, "            return f(lo) if f(lo) == f(hi) else None", "            return f(lo)")],
     "sin/cos/tan: where an end lies among the multiples of pi/2 is taken at 64 bits, settled or not", BASE),
    ("C15", [(CK, "        ok(a > 0, lambda: \"a logarithm of values at or below 0\")\n", "")],
     "log: the domain check is removed (log_bounds still refuses 0 and below)", BASE),
    ("C16", [(CK, "ok(l <= 0 or compare(a, \">=\", lambda p: log_bounds(l, p), \"exp's low end\"),",
              "ok(l <= 0 or compare(a, \"<=\", lambda p: log_bounds(l, p), \"exp's low end\"),")],
     "exp: the low end compared the wrong way", BASE),
    ("C17", [(CK, "ok(h > 0 and compare(b, \"<=\", lambda p: log_bounds(h, p), \"exp's high end\"),",
              "ok(h > 0 or compare(b, \"<=\", lambda p: log_bounds(h, p), \"exp's high end\"),")],
     "exp: any positive high end is accepted", BASE),
    ("C18", [(CK, "    if l <= -1 and h >= 1:", "    if l <= -1 or h >= 1:")],
     "sin/cos: a high end of 1 accepts any low end", BASE),
    ("C19", [(CK, "            if self.version < 2:\n                raise Bad(f\"{op} in a version 1 certificate, which has no bounds for it\")\n", "")],
     "a function in a version 1 certificate is not refused", BASE),
    ("C20", [(CK, "    raise Bad(f\"{what() if callable(what) else what}: not settled at {PREC_MAX} bits\")", "    return True")],
     "a comparison not settled at 16,384 bits passes", BASE),
    ("C21", [(CK, "            return True if v <= lo else False if v > hi else None",
              "            return True if v <= hi else False if v > lo else None")],
     "a low end inside the enclosure counts as below the value", BASE),
    ("C22", [(CK, "            x = self.ev(args[0]) if args else (None, None)\n            l, h = self.stored()",
              "            l, h = self.stored()\n            x = self.ev(args[0]) if args else (None, None)")],
     "a function's bound is taken before its argument's", BASE),
    ("C23", [(CK, "            check_function(op, x[0], x[1], l, h)\n", "")],
     "a function's bound is not checked", BASE),
    ("C24", [(CK, "    if b - a >= 7:  # 7 > 2 pi: the piece holds a peak and a dip\n        ok(h >= 1,",
              "    if b - a >= 7:  # 7 > 2 pi: the piece holds a peak and a dip\n        ok(h >= 1 or True,"),
             (CK, "    if has_residue(first, last, peak):\n        ok(h >= 1,", "    if has_residue(first, last, peak):\n        ok(True,")],
     "sin/cos: a peak inside does not need a high end of 1", BASE),
    ("C25", [(CK, "    if abs(size) > PREC_MAX:\n        raise Bad(", "    if abs(size) > 10 * PREC_MAX:\n        raise Bad(")],
     "sin/cos: arguments beyond 2^16384 are evaluated (slow, not wrong)", BASE),
    ("C27", [(CK, "        if not cond:\n            raise Bad(msg())", "        m = msg()\n        if not cond:\n            raise Bad(m)")],
     "each message is built before its check (half of the first version; long fractions still printed short)", BASE),
    ("C28", [(CK, "        if not cond:\n            raise Bad(msg())", "        m = msg()\n        if not cond:\n            raise Bad(m)"),
             (CK, "    if bits <= 512:\n        return str(q)", "    if True:\n        return str(q)")],
     "the first version: each message built before its check, with every fraction printed exactly", BASE),
    ("C26", [(CK, "    if version not in (\"1\", \"2\"):", "    if version not in (\"1\", \"2\", \"3\"):")],
     "version 3 is read as version 2", BASE),
    # --- the compiler
    ("P1", [(PR, "            (\"exp\" | \"log\" | \"sin\" | \"cos\" | \"tan\", [a]) => {\n                let a = lower(a, env, steps, sqrts, functions)?;\n                sqrts.push(steps.len());",
             "            (\"exp\" | \"log\" | \"sin\" | \"cos\" | \"tan\", [a]) => {\n                sqrts.push(steps.len());\n                let a = lower(a, env, steps, sqrts, functions)?;")],
     "a function's stored bound is its argument's first step", BASE),
    ("P2", [(PR, "    writeln!(out, \"ycert {}\", if p.functions { 2 } else { 1 })?;", "    writeln!(out, \"ycert 1\")?;")],
     "every certificate is version 1", BASE),
    ("P3", [(PR, "    writeln!(out, \"ycert {}\", if p.functions { 2 } else { 1 })?;", "    writeln!(out, \"ycert 2\")?;"),
            (PR, "    writeln!(out, \"{} {}\", if p.functions { \"bounds\" } else { \"sqrts\" }, p.sqrts.len())?;",
             "    writeln!(out, \"bounds {}\", p.sqrts.len())?;")],
     "every certificate is version 2", BASE),
    ("P4", [(PR, "                sqrts.push(steps.len());\n                *functions = true;\n                format!(\"{f}(yp_t{a})\")",
             "                sqrts.push(steps.len());\n                format!(\"{f}(yp_t{a})\")")],
     "exp, log, sin, cos and tan do not make the certificate version 2", BASE),
    ("P5", [(PR, "            (\"pi\", []) => {\n                sqrts.push(steps.len());\n",
             "            (\"pi\", []) => {\n")],
     "pi()'s bound is not stored", BASE),
    ("P6", [(PR, "            (\"pi\", []) => {", "            (\"pi\", _) => {")],
     "pi takes any number of arguments", BASE),
    ("P7", [(PR, "    if lo.is_nan() && p.functions {", "    if lo.is_nan() && false {")],
     "the NaI message does not name log and tan", BASE),
    ("P8", [(PR, "    if decided(relation, lo, hi) && p.functions {", "    if decided(relation, lo, hi) && false {")],
     "the not-finite message names only a square root", BASE),
    ("P9", [(LN, "    if let Some(f) = exprs.into_iter().find_map(first_function) {",
             "    if let Some(f) = exprs.into_iter().find_map(first_function).filter(|_| false) {")],
     "--prove-lean does not refuse the functions", LEAN),
    ("P10", [(LN, "            args.iter().find_map(first_function)\n", "            None\n")],
     "--prove-lean misses a function inside another call", LEAN),
    ("P11", [(LN, "        ProveExpr::Bin(_, a, b) => first_function(a).or_else(|| first_function(b)),",
              "        ProveExpr::Bin(_, a, _) => first_function(a),")],
     "--prove-lean misses a function in a right operand", LEAN),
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
    for bid, edits, _, _ in BREAKS:
        texts = {}
        for rel, old, new in edits:
            t = texts.setdefault(rel, open(os.path.join(tree, rel)).read())
            n = t.count(old)
            if n != 1:
                print(f"{bid}: the text to break occurs {n} times in {rel}")
                bad += 1
            if old == new:
                print(f"{bid}: changes nothing")
                bad += 1
            texts[rel] = t.replace(old, new)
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
    for bid, edits, what, tests in BREAKS:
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
            targs = []
            for t in tests:
                targs += ["--test", t]
            code, out = run(cap + ["cargo", "test", "--release", "--no-fail-fast"] + targs, tree, log, 2400, env)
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
        results.append({"id": bid, "files": sorted(originals), "what": what, "tests": tests, "built": built,
                        "exit": code, "failed": fails, "caught": caught, "seconds": round(time.time() - t0, 1)})
        log.write(f"--> {bid}: {'CAUGHT' if caught else 'MISSED'} built={built} {fails}\n")
        log.flush()
        with open(rpath, "w") as f:
            json.dump(results, f, indent=1)
    print(sum(r["caught"] for r in results), "of", len(results), "caught")


if __name__ == "__main__":
    main()

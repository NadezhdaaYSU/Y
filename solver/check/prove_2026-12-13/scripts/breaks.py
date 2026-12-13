#!/usr/bin/env python3
"""Deliberate breaks of the prove-block code, one at a time.

Usage: breaks.py TREE OUT_DIR [ID ...]

TREE is a copy of the Y source tree (with its own target folder); each break
replaces one piece of text in one file, rebuilds, runs tests/prove.rs (and, for
src/prove.rs, its unit tests), writes the original text back, and records
whether a test failed. Each run has a time limit; a run past it counts as
caught only if a test had already failed. Results go to OUT_DIR/results.json
and OUT_DIR/log.txt.
"""
import json
import os
import subprocess
import sys
import time

BREAKS = [
    # id, file, old text, new text, what the break does
    ("P1", "src/prove.rs", "ProveRel::Gt => lo > 0.0,", "ProveRel::Gt => lo >= 0.0,",
     "`>` decided by a low end of 0"),
    ("P2", "src/prove.rs", "ProveRel::Le => hi <= 0.0,", "ProveRel::Le => hi < 0.0,",
     "`<=` not decided by a high end of 0"),
    ("P3", "src/prove.rs", "ProveRel::Ge => hi < 0.0,", "ProveRel::Ge => hi <= 0.0,",
     "`>=` refuted by a high end of 0"),
    ("P4", "src/prove.rs", "ProveRel::Lt => lo >= 0.0,", "ProveRel::Lt => lo > 0.0,",
     "`<` not refuted by a low end of 0"),
    ("P5", "src/prove.rs", "    if l < m && m < h {\n        return Some(m);",
     "    if l <= m && m <= h {\n        return Some(m);",
     "a split point may be an end of the piece"),
    ("P6", "src/prove.rs",
     "    let m = crate::interval::plus_zero(crate::interval::next_up(l));\n    (m < h).then_some(m)",
     "    None",
     "no fallback when the rounded middle is not strictly inside"),
    ("P7", "src/prove.rs", "    if how == Split::Widest && out.len() > from {", "    if out.len() > from {",
     "the look-ahead tries only the widest side"),
    ("P8", "src/prove.rs", "        if part(j) > part(cands[best].0) {", "        if part(j) < part(cands[best].0) {",
     "`widest` picks the narrowest side"),
    ("P9", "src/prove.rs", "const GAIN: f64 = 0.1;", "const GAIN: f64 = 1e9;",
     "the look-ahead never gains, so always the widest side"),
    ("P10", "src/prove.rs", "    side(rel, a).min(side(rel, b))", "    side(rel, a).max(side(rel, b))",
     "a split scored by its better half"),
    ("P11", "src/prove.rs", "                    sqrts.push(steps.len());", "                    sqrts.push(a);",
     "a square root's bounds taken from its argument"),
    ("P12", "src/prove.rs",
     "Expr::FloatLit(v, span.clone(), crate::interval::decimal_cmp_f64(digits, v))",
     "Expr::FloatLit(v, span.clone(), Some(std::cmp::Ordering::Equal))",
     "a decimal domain end taken as its nearest F64"),
    ("P13", "src/prove.rs", "    m >>= z;\n    e += z;", "    m >>= z;",
     "dyadic drops the exponent shift"),
    ("P14", "src/prove.rs",
     "                stack.push(right as usize);\n                stack.push(left as usize);",
     "                stack.push(left as usize);\n                stack.push(right as usize);",
     "the certificate writes the right piece first"),
    ("P15", "src/prove.rs", "            if decided(p.rel, lo, hi) && !infinite_root {", "            if decided(p.rel, lo, hi) {",
     "a leaf with an infinite square root bound is certified"),
    ("P16", "src/prove.rs", "block_idx_x() * 256 + thread_idx_x()", "block_idx_x() * 255 + thread_idx_x()",
     "the GPU kernel's piece index"),
    ("P17", "src/prove.rs", "out.chunks_mut(GPU_BATCH * w)", "out.chunks_mut(GPU_BATCH * d2)",
     "the GPU's output chunks sized like its input"),
    ("P18", "src/prove.rs", "out.chunks_mut(CPU_CHUNK * w)", "out.chunks_mut(CPU_CHUNK * d2)",
     "the CPU's output chunks sized like its input"),
    ("P19", "src/prove.rs", "let share = self.rates.map_or(0.5, |(c, g)| g / (c + g));",
     "let share = self.rates.map_or(1.0, |_| 1.0);",
     "the GPU takes every piece of a shared round"),
    ("P20", "src/prove.rs", "    program.items.retain(|i| !matches!(i, Item::Prove(_)));\n", "",
     "the prove blocks stay in the program"),
    ("P21", "src/prove.rs", "        if let Some(first) = seen.insert(d.name.clone(), d.span.line) {",
     "        if let Some(first) = { seen.insert(d.name.clone(), d.span.line); None::<usize> } {",
     "two blocks of one name accepted"),
    ("P22", "src/prove.rs", "            if depth < o.limits.depth {\n                push_candidates", "            if depth <= o.limits.depth {\n                push_candidates",
     "the depth limit one deeper"),
    ("P23", "src/prove.rs", "        if evaluated + halves > o.limits.boxes {", "        if evaluated > o.limits.boxes {",
     "the box limit checked after the round"),
    ("P24", "src/prove.rs", "        if start.elapsed().as_secs_f64() > o.limits.seconds {", "        if false {",
     "no time limit"),
    ("P25", "src/prove.rs", "            if refuted(p.rel, lo, hi) {", "            if false {",
     "no piece is shown false"),
    ("P27", "src/prove.rs", "                for &v in r {\n                    line.push(' ');", "                for &v in &r[..2] {\n                    line.push(' ');",
     "the certificate leaves out the square root bounds"),
    ("P28", "src/prove.rs", "        if decided(p.rel, lo, hi) && !infinite_root {\n                nodes", "        if (decided(p.rel, lo, hi) || depth >= 3) && !infinite_root {\n                nodes",
     "a piece left open at depth 3 is taken as a leaf"),
    ("M3", "src/main.rs", "        for r in &reports {", "        for r in reports.iter().filter(|_| errors.is_empty()) {",
     "proved statements not reported when another fails"),
    ("P26", "src/prove.rs", "        o[{w} * i + 0] = lo(yp_t{d});", "        o[{w} * i + 0] = lo(yp_t{d}) + 0.0;",
     "control: adding +0.0 to the low end (the same value for any non-NaN end but -0)"),
    ("R1", "src/parser.rs",
     "            self.advance();\n            let r = self.parse_prove_term(at)?;\n            e = ProveExpr::Bin(op, Box::new(e), Box::new(r));",
     "            self.advance();\n            let r = self.parse_prove_expr(at)?;\n            e = ProveExpr::Bin(op, Box::new(e), Box::new(r));",
     "`a - b + c` read as `a - (b + c)`"),
    ("R2", "src/parser.rs", "            TokenKind::GtEq => ProveRel::Ge,", "            TokenKind::GtEq => ProveRel::Gt,",
     "`>=` read as `>`"),
    ("R3", "src/parser.rs",
     "            if self.at_prove_start() {\n                return Err(format!(\n                    \"Line {}: an attribute cannot precede a prove block\",\n                    self.peek().line\n                ));\n            }\n            self.expect(TokenKind::Fn,",
     "            self.expect(TokenKind::Fn,",
     "a function attribute before a prove block not named"),
    ("T1", "src/type_checker.rs", "            Item::Prove(d) => self.errors.push(format!(",
     "            Item::Prove(d) => drop(format!(", "the type checker accepts a prove block"),
    ("M1", "src/main.rs",
     "    } else if let Some(flag) = prove_flags.first() {\n        log_error!(\"{} applies to prove blocks, and this program has none\", flag);\n        exit(1);\n    }",
     "    }", "a prove option on a program with no prove block accepted"),
    ("M2", "src/main.rs", "guarantees.facts.extend(prove_facts);", "",
     "proved statements left out of --emit-guarantees"),
    ("C1", "tools/ycert_check.py", "            if a < 0:\n", "            if False:\n",
     "checker: a square root of values below 0 accepted"),
    ("C2", "tools/ycert_check.py", "            if not (l <= 0 or l * l <= a):", "            if False:",
     "checker: a square root's low end not checked"),
    ("C3", "tools/ycert_check.py", "            if not (h >= 0 and b <= h * h):", "            if False:",
     "checker: a square root's high end not checked"),
    ("C4", "tools/ycert_check.py", '{">": blo > 0,', '{">": blo >= 0,',
     "checker: `>` decided by a low end of 0"),
    ("C5", "tools/ycert_check.py", "            if not (blo <= d[0] and d[1] <= bhi):", "            if False:",
     "checker: the leaf's bound not checked"),
    ("C6", "tools/ycert_check.py", "            if len(w) != 1 + 2 + 2 * nsqrt:", "            if len(w) < 1 + 2 + 2 * nsqrt:",
     "checker: a leaf line with extra words accepted"),
    ("C7", "tools/ycert_check.py", "        if not (root[v][0] <= exact_domain[v][0] and exact_domain[v][1] <= root[v][1]):",
     "        if False:", "checker: the root box not checked"),
    ("C8", "tools/ycert_check.py", "    if st.lhs != lhs or st.rhs != rhs or st.rel != rel:", "    if False:",
     "checker: the statement not compared with the program's"),
    ("C9", "tools/ycert_check.py", "    if seen != count:", "    if False:",
     "checker: the node count not checked"),
    ("C10", "tools/ycert_check.py", "            if not (box[v][0] < m < box[v][1]):", "            if False:",
     "checker: a split point outside its piece accepted"),
    ("C11", "tools/ycert_check.py", "    ps = [x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1]]",
     "    ps = [x[0] * y[0], x[1] * y[1]]", "checker: a product without its cross terms"),
    ("C12", "tools/ycert_check.py", "    qs = [x[0] / y[0], x[0] / y[1], x[1] / y[0], x[1] / y[1]]",
     "    qs = [x[0] / y[1], x[1] / y[0]]", "checker: a quotient from two of its four end quotients"),
    ("C13", "tools/ycert_check.py", "    if n % 2 == 1:\n        return (x[0] ** n, x[1] ** n)",
     "    if n % 2 == 0:\n        return (x[0] ** n, x[1] ** n)", "checker: odd and even powers swapped"),
    ("C14", "tools/ycert_check.py", "    return (Fraction(0), max(-x[0], x[1]))", "    return (Fraction(0), x[1])",
     "checker: abs of an interval holding 0 keeps the high end"),
    ("C15", "tools/ycert_check.py", "    if y[0] <= 0 <= y[1]:\n        raise Bad(\"a divisor holds 0\")",
     "    if y[0] < 0 < y[1]:\n        raise Bad(\"a divisor holds 0\")", "checker: a divisor with an end at 0 accepted"),
]


def run(cmd, cwd, log, limit):
    t = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=limit, text=True)
        out, code = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        code = "timeout"
    log.write(f"$ {' '.join(cmd)}  [{code}, {time.time() - t:.1f} s]\n")
    return code, out


def failed_tests(out):
    return sorted({l.split()[1] for l in out.splitlines() if l.startswith("test ") and l.endswith("FAILED")})


def main():
    tree, out_dir = sys.argv[1], sys.argv[2]
    only = set(sys.argv[3:])
    os.makedirs(out_dir, exist_ok=True)
    results = []
    log = open(os.path.join(out_dir, "log.txt"), "a")
    for bid, rel, old, new, what in BREAKS:
        if only and bid not in only:
            continue
        path = os.path.join(tree, rel)
        original = open(path).read()
        assert original.count(old) == 1, f"{bid}: the text to break occurs {original.count(old)} times"
        log.write(f"\n=== {bid} {rel}: {what}\n")
        log.flush()
        t0 = time.time()
        with open(path, "w") as f:
            f.write(original.replace(old, new))
        try:
            code, out = run(["cargo", "test", "--release", "--test", "prove"], tree, log, 900)
            fails = failed_tests(out)
            built = "error: could not compile" not in out
            log.write("\n".join(l for l in out.splitlines()
                                if l.startswith("test ") or "test result" in l or "error" in l.lower()) + "\n")
            unit = None
            if rel == "src/prove.rs" and built:
                ucode, uout = run(["cargo", "test", "--release", "--lib", "prove::tests"], tree, log, 1800)
                unit = {"exit": ucode, "failed": failed_tests(uout)}
                log.write("\n".join(l for l in uout.splitlines()
                                    if l.startswith("test ") or "test result" in l) + "\n")
        finally:
            with open(path, "w") as f:
                f.write(original)
        caught = (not built) or bool(fails) or (unit is not None and bool(unit["failed"]))
        results.append({
            "id": bid, "file": rel, "what": what, "built": built, "exit": code,
            "failed": fails, "unit": unit, "caught": caught,
            "seconds": round(time.time() - t0, 1),
        })
        log.write(f"--> {bid}: {'CAUGHT' if caught else 'MISSED'} {fails} unit={unit}\n")
        log.flush()
        with open(os.path.join(out_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=1)
    print(sum(r["caught"] for r in results), "of", len(results), "caught")


if __name__ == "__main__":
    main()

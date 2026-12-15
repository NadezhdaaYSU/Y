#!/usr/bin/env python3
"""Deliberate breaks of the @error_bound code, one at a time.

Usage: breaks.py TREE OUT_DIR [--check] [ID ...]

TREE is a copy of the Y source tree (with its own target folder). Each break
replaces one or more pieces of text, rebuilds, runs tests/error_bound.rs (and
tests/prove.rs for a break of src/main.rs), writes the original text back,
and records whether a test failed. A break of src/error_bound.rs that no
integration test catches also runs the module's unit tests. Each run has a
time limit; a run past it counts as caught only if a test had already failed.
Results go to OUT_DIR/results.json and OUT_DIR/log.txt. --check only checks
that every text to replace occurs exactly once.

Gappa must be on the PATH (the run sets Y_REQUIRE_GAPPA=1).
"""
import json
import os
import subprocess
import sys
import time

EB = "src/error_bound.rs"

BREAKS = [
    # id, [(file, old text, new text), ...], what the break does

    # ── the error model ──
    ("M1", [(EB, "            Prec::F64 => 53,", "            Prec::F64 => 54,")],
     "F64's unit roundoff halved (2^-54)"),
    ("M2", [(EB, "            Prec::F32 => 24,", "            Prec::F32 => 25,")],
     "F32's unit roundoff halved (2^-25)"),
    ("M3", [(EB, "            Prec::F32 => 150,", "            Prec::F32 => 151,")],
     "F32's subnormal term halved (2^-151)"),
    ("M4", [(EB, "            Prec::F64 => 1075,", "            Prec::F64 => 1076,")],
     "F64's subnormal term halved (2^-1076)"),
    ("M5", [(EB, "            Prec::F32 => f32::MAX as f64,", "            Prec::F32 => f64::MAX,")],
     "F32 overflows at F64's largest value"),
    ("M6", [(EB, "let p = add_opt(\n                            add_opt(mul_opt(abs(vv(*a)), ev(*b)), mul_opt(abs(vv(*b)), ev(*a))),",
             "let p = add_opt(\n                            add_opt(mul_opt(abs(vv(*a)), ev(*b)), None),")],
     "`*` drops |b| e_a"),
    ("M7", [(EB, "                            ev(*a).and_then(|x| mul_opt(x, ev(*b))),\n                        );\n                        (bin('*', vv(*a), vv(*b)), p, \"the `*`\")",
             "                            None,\n                        );\n                        (bin('*', vv(*a), vv(*b)), p, \"the `*`\")")],
     "`*` drops the second-order e_a e_b"),
    ("M8", [(EB, "                            ev(*c),\n                        );", "                            None,\n                        );")],
     "fma drops the addend's error"),
    ("M9", [(EB, "                                add_opt(mul_opt(abs(vv(*a)), ev(*b)), mul_opt(abs(vv(*b)), ev(*a))),\n                                ev(*a).and_then",
             "                                None,\n                                ev(*a).and_then")],
     "fma drops the product's first-order error"),
    ("M10", [(EB, "Node::Add(_, _, b) => (bin('+', vv(*a), vv(*b)), add_opt(ev(*a), ev(*b)), \"the `+`\"),",
              "Node::Add(_, _, b) => (bin('+', vv(*a), vv(*b)), add_opt(ev(*a), None), \"the `+`\"),")],
     "`+` drops the right operand's error"),
    ("M11", [(EB, "Node::Sub(_, _, b) => (bin('-', vv(*a), vv(*b)), add_opt(ev(*a), ev(*b)), \"the `-`\"),",
              "Node::Sub(_, _, b) => (bin('-', vv(*a), vv(*b)), add_opt(ev(*a), None), \"the `-`\"),")],
     "`-` drops the right operand's error"),
    ("M12", [(EB, "let top = add_opt(mul_opt(abs(vv(*b)), ev(*a)), mul_opt(abs(vv(*a)), ev(*b)));",
              "let top = add_opt(mul_opt(abs(vv(*b)), ev(*a)), None);")],
     "`/` drops |a| e_b"),
    ("M13", [(EB, "            Some(eb) => bin('-', abs(vv(*b)), eb),", "            Some(eb) => bin('+', abs(vv(*b)), eb),")],
     "`/`'s divisor room |b| + e_b, not |b| - e_b"),
    ("M14", [(EB, "let least = if approx { two_to_minus(126) }", "let least = if approx { two_to_minus(127) }")],
     "div.approx's least divisor 2^-127"),
    ("M15", [(EB, "expr: bin('-', most, call(\"pow\", vec![num(\"2\"), num(\"126\")])),",
              "expr: bin('-', most, call(\"pow\", vec![num(\"2\"), num(\"127\")])),")],
     "div.approx's largest divisor 2^127"),
    ("M16", [(EB, "bin('*', num(\"3\"), two_to_minus(23)),", "bin('*', num(\"2\"), two_to_minus(23)),")],
     "div.approx within 2 * 2^-23, not 3 * 2^-23"),
    ("M17", [(EB, "bin('*', num(\"3\"), two_to_minus(149)),", "two_to_minus(149),")],
     "div.approx's subnormal term 2^-149, not 3 * 2^-149"),
    ("M18", [(EB, "call(\"pow\", vec![num(\"2\"), num(\"127\")]),", "call(\"pow\", vec![num(\"2\"), num(\"128\")]),")],
     "div.approx's quotient may reach 2^128"),
    ("M19", [(EB, "let err = bin('+', bin('*', rel, mag), floor);", "let err = bin('*', rel, mag);")],
     "no subnormal term in a rounding"),
    ("M20", [(EB, "let err = bin('+', bin('*', rel, mag), floor);", "let err = bin('+', bin('*', rel, abs(nm(&vname))), floor);")],
     "a rounding's relative term from |v|, not |v| + p (second order)"),
    ("M21", [(EB, "expr: bin('-', mag.clone(), limit),", "expr: bin('-', num(\"0\"), limit),")],
     "no overflow condition"),
    ("M22", [(EB, "terms.insert(0, Term { what: format!(\"the bound abs = {a}\"), expr: bin('-', er.clone(), num(a)) });",
              "terms.insert(0, Term { what: format!(\"the bound abs = {a}\"), expr: bin('-', num(\"0\"), num(a)) });")],
     "the abs bound not compared with the error"),
    ("M23", [(EB, "expr: bin('-', er, bin('*', num(rb), abs(nm(&v[r])))) },",
              "expr: bin('-', er, bin('*', num(rb), num(\"1\"))) },")],
     "the rel bound read as an abs bound"),
    ("M24", [(EB, "        lhs = call(\"max\", vec![lhs, t.expr.clone()]);", "        lhs = call(\"min\", vec![lhs, t.expr.clone()]);")],
     "the terms joined by min, not max"),
    ("M25", [(EB, "                    let t = num(&abs_decimal_diff(&c, &d));", "                    let t = num(\"0\");")],
     "a literal's rounding error dropped"),
    ("M26", [(EB, "    let low_first = if na != nb && !(x.is_empty() || y.is_empty()) {", "    let low_first = if false {")],
     "abs_decimal_diff subtracts across signs"),
    ("M27", [(EB, "            Node::Ext(a) => (vv(*a), ev(*a)),\n            Node::Trunc(a) | Node::Add(_, a, _)",
              "            Node::Ext(a) | Node::Trunc(a) => (vv(*a), ev(*a)),\n            Node::Add(_, a, _)")],
     "rounding to F32 taken as exact"),
    ("M28", [(EB, "                    dec: dec.as_ref().map(|d| negate_decimal(d)),", "                    dec: dec.clone(),")],
     "a negated literal keeps its positive decimal"),

    # ── the model of each backend's lowering ──
    ("L1", [(EB, "                        vec![(r as f64).to_bits()]\n", "                        vec![v.to_bits()]\n")],
     "PTX: an F32 literal modelled as its F64"),
    ("L2", [(EB, "(_, Backend::Ptx, Prec::F32) => Node::DivApprox(a, b),", "(_, Backend::Ptx, Prec::F32) => Node::Div(t, a, b),"),
            (EB, "([\"div\", \"approx\", \"f32\"], [_, a, b]) => Node::DivApprox(\n                get(&regs, &g, a, Prec::F32).map_err(|e| bad(line, &e))?,",
             "([\"div\", \"approx\", \"f32\"], [_, a, b]) => Node::Div(\n                Prec::F32,\n                get(&regs, &g, a, Prec::F32).map_err(|e| bad(line, &e))?,")],
     "PTX: div.approx.f32 modelled and read as a correctly rounded `/`"),
    ("L3", [(EB, "                if self.backend == Backend::Ptx && matches!(sym, '+' | '-') {", "                if false && matches!(sym, '+' | '-') {")],
     "PTX: no fused multiply-add in the model"),
    ("L4", [(EB, "            if mul_first {\n                c = self.g.push(Node::Neg(c), line);\n            } else {\n                a = self.g.push(Node::Neg(a), line);\n            }",
              "            if mul_first {\n                a = self.g.push(Node::Neg(a), line);\n            } else {\n                c = self.g.push(Node::Neg(c), line);\n            }")],
     "PTX: a fused subtraction negates the wrong operand"),
    ("L5", [(EB, "                    (Prec::F64, _) | (_, Prec::F64) => Prec::F64,\n                    _ => Prec::F32,\n                };\n                // On LLVM",
              "                    (Prec::F64, Prec::F64) => Prec::F64,\n                    _ => Prec::F32,\n                };\n                // On LLVM")],
     "mixed F32/F64 operations modelled in F32"),

    # ── reading the emitted code back ──
    ("R1", [(EB, "                    if !ok {\n                        return Err(bad(", "                    if false {\n                        return Err(bad(")],
     "LLVM: a check's constant not compared with the bound"),
    ("R2", [(EB, "                    if !(to_next(a) && to_stop(b)) {", "                    if !((to_next(a) && to_stop(b)) || (to_stop(a) && to_next(b))) {")],
     "LLVM: a check's branch may go on when it fails"),
    ("R3", [(EB, "                    if !fpenv {", "                    if false {")],
     "LLVM: the MXCSR check not required"),
    ("R4", [(EB, "                    if let Some(i) = held.iter().position(|h| !(h.0 && h.1)) {\n                        return Err(bad(line, &format!(\"returns before",
             "                    if let Some(i) = None::<usize> {\n                        return Err(bad(line, &format!(\"returns before")],
     "LLVM: the @bounds checks not required"),
    ("R5", [(EB, "            && b.1[1] == \"unreachable\"", "            && true")],
     "LLVM: a stop block need not end in `unreachable`"),
    ("R6", [(EB, "                p == q && v == w\n", "                p == q\n")],
     "same: constants not compared"),
    ("R7", [(EB, "            (Node::Input(i), Node::Input(j)) => i == j,", "            (Node::Input(i), Node::Input(j)) => true || i == j,")],
     "same: parameters not told apart"),
    ("R8", [(EB, "                if p != q {\n                    return Err(differ());\n                }\n                go(m, e, *x1, *y1, memo)?;\n                go(m, e, *x2, *y2, memo)?;\n                true\n            }\n            (Node::DivApprox",
             "                if false {\n                    return Err(differ());\n                }\n                go(m, e, *x1, *y1, memo)?;\n                go(m, e, *x2, *y2, memo)?;\n                true\n            }\n            (Node::DivApprox")],
     "same: an operation's precision not compared"),
    ("R9", [(EB, "                    if bits != Some(want.to_bits()) {", "                    if false {")],
     "PTX: a check's constant not compared with the bound"),
    ("R10", [(EB, "([\"setp\", cmp @ (\"ltu\" | \"gtu\"), t], [pr, x, c]) if ty(t).is_some() => {",
              "([\"setp\", cmp @ (\"ltu\" | \"gtu\" | \"lt\" | \"gt\"), t], [pr, x, c]) if ty(t).is_some() => {"),
             (EB, "                    let low = *cmp == \"ltu\";", "                    let low = cmp.starts_with(\"lt\");")],
     "PTX: ordered compares (a NaN passes) accepted as checks"),
    ("R11", [(EB, "                return Err(bad(line, &format!(\"comes before `{}` is checked against both ends of its @bounds\", params[i].0)));\n            }\n            checking = false;",
              "                let _ = i;\n            }\n            checking = false;")],
     "PTX: the checks not required before the body (the end marker still requires them)"),
    ("R12", [(EB, "        if let Some(rest) = line.strip_prefix(PTX_END) {\n            if let Some(i) = held.iter().position(|h| !(h.0 && h.1)) {",
              "        if let Some(rest) = line.strip_prefix(PTX_END) {\n            if let Some(i) = None::<usize> {")],
     "PTX: the checks not required at the end marker (the body still requires them)"),
    ("R13", [(EB, "                    return Err(bad(line, \"has a decimal constant, whose rounding the PTX ISA does not state\"));",
              "                    vec![src.parse::<f64>().map(f64::to_bits).unwrap_or(0)]")],
     "PTX: a decimal constant read as its F64"),
    ("R14", [(EB, "            ([\"mul\", \"rn\", t], [_, a, b]) if ty(t).is_some() => {",
              "            ([\"mul\", \"rn\", t] | [\"mul\", \"rn\", \"ftz\", t], [_, a, b]) if ty(t).is_some() => {")],
     "PTX: a flush-to-zero multiply accepted"),
    ("R15", [(EB, "                    let Some((i, low)) = preds.remove(pr) else {", "                    let Some((i, low)) = preds.get(pr).copied() else {")],
     "PTX: one check's predicate may guard two traps"),

    # ── the backends ──
    ("B1", [("src/llvm_emitter.rs", "  %b = and i32 %v, 57408", "  %b = and i32 %v, 24576")],
     "LLVM: MXCSR's flush-to-zero and denormals-are-zero bits not checked"),
    ("B2", [("src/llvm_emitter.rs", "\"  {} = fcmp ole {} %{}.arg, 0x{:016X}\"", "\"  {} = fcmp ule {} %{}.arg, 0x{:016X}\"")],
     "LLVM: an unordered high-end check (a NaN passes)"),
    ("B3", [("src/llvm_emitter.rs", "        self.emit_error_bound_entry(source);\n", "")],
     "LLVM: no entry checks"),
    ("B4", [("src/llvm_emitter.rs", "        if source.error_bound.is_some() && self.current_impl_target.is_none() {",
             "        if false && source.error_bound.is_some() && self.current_impl_target.is_none() {")],
     "LLVM: the bound not checked or proved"),
    ("B5", [("src/ptx_emitter.rs", "for (cmp, x) in [(\"ltu\", flo), (\"gtu\", fhi)] {", "for (cmp, x) in [(\"lt\", flo), (\"gt\", fhi)] {")],
     "PTX: ordered checks emitted (a NaN passes)"),
    ("B6", [("src/ptx_emitter.rs", "        self.check_error_bounds();\n", "")],
     "PTX: the bounds not checked or proved"),
    ("B7", [("src/ptx_emitter.rs", "let prev = std::mem::replace(&mut self.exact_float_lits, true);", "let prev = std::mem::replace(&mut self.exact_float_lits, false);")],
     "PTX: decimal F32 constants in an inlined body"),
    ("B8", [("src/ptx_emitter.rs", "            } else if !seen.contains(&name) {", "            } else if seen.is_empty() {")],
     "PTX: only the first function's bound proved"),
    ("B9", [("src/ptx_emitter.rs", "                seen.push(name.clone());\n", "")],
     "PTX: a bound proved once per call, not once per function"),
    ("B10", [("src/ptx_emitter.rs", "imm(x)).unwrap();\n                writeln!(&mut self.ptx_buffer, \"    @{pred} trap;\").unwrap();\n", "imm(x)).unwrap();\n")],
     "PTX: no traps after the checks"),
    ("B11", [("src/cpu_emitter.rs", "            self.emit_errors.push(crate::error_bound::backend_refusal(\"--emit-cpu\", &site));", "            let _ = site;")],
     "--emit-cpu does not refuse"),
    ("B12", [("src/native_emitter.rs", "            self.emit_errors.push(crate::error_bound::backend_refusal(\"--emit-native\", &site));", "            let _ = site;")],
     "--emit-native does not refuse"),
    ("B13", [("src/main.rs", "            if let Some(site) = y::error_bound::first_use(&ast) {\n                log_error!(\"{}\", y::error_bound::backend_refusal(flag, &site));\n                exit(1);\n            }\n", "")],
     "r1cs, --emit-zk-ptx and --emit-coprocessor (and the CPU/native flags' early stop) do not refuse"),

    # ── the front end and options ──
    ("F1", [("src/parser.rs", "            if text.starts_with('-') {", "            if false {")],
     "parser: a negative bound not named as such"),
    ("F2", [("src/parser.rs", "let slot = if which == \"abs\" { &mut abs } else { &mut rel };", "let slot = if which == \"abs\" { &mut rel } else { &mut abs };")],
     "parser: abs and rel swapped"),
    ("F3", [("src/parser.rs", "                    r.push((tok.line, tok.col, tok.lexeme.clone()));\n", "")],
     "parser: literals not recorded"),
    ("F4", [("src/parser.rs", "        if self.module_depth > 0 {", "        if false {")],
     "parser: an @error_bound in a module accepted"),
    ("F5", [("src/parser.rs", "                    if error_bound.is_some() {\n                        return Err(format!(\"Line {line}: `@error_bound` is given twice\"));",
             "                    if false {\n                        return Err(format!(\"Line {line}: `@error_bound` is given twice\"));")],
     "parser: two @error_bound accepted"),
    ("F6", [("src/parser.rs", "            if crate::prove::decimal_cmp(&value, \"0\") != std::cmp::Ordering::Greater {", "            if false {")],
     "parser: a bound of 0 accepted"),
    ("F7", [("src/parser.rs", "                        a.bounds.push((p_name.clone(), b));", "                        let _ = b;")],
     "parser: the parameters' @bounds dropped"),
    ("F8", [("src/type_checker.rs", "            for b in [crate::error_bound::Backend::Llvm, crate::error_bound::Backend::Ptx] {",
             "            for b in [crate::error_bound::Backend::Llvm; 0] {")],
     "type checker: the subset not checked (the backends still check it)"),
    ("F9", [("src/main.rs", "    y::error_bound::set_options(&prove_options);\n", "")],
     "the --prove- options not passed on"),
    ("F10", [("src/main.rs", "if let Some(flag) = prove_flags.iter().find(|f| f.starts_with(\"--prove-on=\") || *f == \"--prove-lean\") {",
              "if let Some(flag) = prove_flags.iter().find(|_| false) {")],
     "--prove-on= and --prove-lean accepted for an @error_bound"),
    ("F11", [(EB, "    o.devices = Some(crate::prove::Devices::Cpu);\n", "")],
     "the prover may use the GPU (its default)"),

    # ── the Gappa script ──
    ("G1", [(EB, "    let r = |p: Prec| if p == Prec::F32 { \"r32\" } else { \"r64\" };", "    let r = |p: Prec| if p == Prec::F32 { \"r32\" } else { \"r32\" };")],
     "Gappa: F64 operations written as F32 roundings"),
    ("G2", [(EB, "                let m = if crate::prove::decimal_cmp(&exact_decimal(v), &d) == std::cmp::Ordering::Equal { n.clone() } else { d };",
             "                let m = {\n                    let _ = d;\n                    n.clone()\n                };")],
     "Gappa: a literal's exact value is its float"),
    ("G3", [(EB, "hyps.push(format!(\"d{k} in [-3b-23, 3b-23]\"));", "hyps.push(format!(\"d{k} in [-1b-23, 1b-23]\"));")],
     "Gappa: div.approx's relative error 2^-23"),
    ("G4", [(EB, "        goals.push(format!(\"|{nr} - {mr}| <= {a}\"));", "        goals.push(format!(\"|{nr} - {mr}| <= 1\"));")],
     "Gappa: the goal states a bound of 1"),
    ("G5", [(EB, "    m >>= z;\n    e += z as i64;", "    m >>= z;")],
     "Gappa: a constant's exponent not adjusted"),
    ("G6", [(EB, "            \"{} - {} -> ({q} - {}) + {q} * d{k} + f{k} {{ {} <> 0, {} <> 0 }};\",",
             "            \"{} - {} -> ({q} - {}) + {q} * d{k} {{ {} <> 0, {} <> 0 }};\",")],
     "Gappa: the rewriting hint drops div.approx's subnormal term"),
]


def run(cmd, cwd, log, limit, env):
    t = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=limit, text=True, env=env)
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
    env = dict(os.environ, Y_REQUIRE_GAPPA="1")
    bad = 0
    for bid, edits, what in BREAKS:
        for rel, old, new in edits:
            n = open(os.path.join(tree, rel)).read().count(old)
            if n != 1:
                print(f"{bid}: the text to break occurs {n} times in {rel}")
                bad += 1
    if bad or check_only:
        print(f"{len(BREAKS)} breaks, {bad} with a text that does not occur exactly once")
        sys.exit(1 if bad else 0)
    os.makedirs(out_dir, exist_ok=True)
    rpath = os.path.join(out_dir, "results.json")
    results = json.load(open(rpath)) if os.path.exists(rpath) else []
    done = {r["id"] for r in results}
    log = open(os.path.join(out_dir, "log.txt"), "a")
    for bid, edits, what in BREAKS:
        if (only and bid not in only) or (not only and bid in done):
            continue
        originals = {rel: open(os.path.join(tree, rel)).read() for rel, _, _ in edits}
        changed = dict(originals)
        for rel, old, new in edits:
            assert changed[rel].count(old) == 1, f"{bid}: the text to break is not there once"
            changed[rel] = changed[rel].replace(old, new)
        log.write(f"\n=== {bid}: {what}\n")
        log.flush()
        t0 = time.time()
        for rel, text in changed.items():
            with open(os.path.join(tree, rel), "w") as f:
                f.write(text)
        unit = None
        try:
            tests = ["error_bound"] + (["prove"] if "src/main.rs" in originals else [])
            fails, codes, built = [], [], True
            for t in tests:
                code, out = run(["cargo", "test", "--release", "--test", t], tree, log, 1200, env)
                codes.append(code)
                if "error: could not compile" in out:
                    built = False
                fails += [f"{t}::{n}" for n in failed_tests(out)]
                log.write("\n".join(l for l in out.splitlines()
                                    if l.startswith("test ") or "test result" in l or l.startswith("error")) + "\n")
                if not built:
                    break
            if EB in originals and built and not fails:
                ucode, uout = run(["cargo", "test", "--release", "--lib", "error_bound::tests"], tree, log, 1800, env)
                unit = {"exit": ucode, "failed": failed_tests(uout)}
                log.write("\n".join(l for l in uout.splitlines()
                                    if l.startswith("test ") or "test result" in l) + "\n")
        finally:
            for rel, text in originals.items():
                with open(os.path.join(tree, rel), "w") as f:
                    f.write(text)
        caught = (not built) or bool(fails) or (unit is not None and bool(unit["failed"]))
        results = [r for r in results if r["id"] != bid]
        results.append({
            "id": bid, "files": sorted(originals), "what": what, "built": built, "exit": codes,
            "failed": fails, "unit": unit, "caught": caught,
            "seconds": round(time.time() - t0, 1),
        })
        log.write(f"--> {bid}: {'CAUGHT' if caught else 'MISSED'} {fails} unit={unit}\n")
        log.flush()
        with open(rpath, "w") as f:
            json.dump(results, f, indent=1)
    print(sum(r["caught"] for r in results), "of", len(results), "caught")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Deliberate breaks of the Stage 5 code, one at a time.

Usage: breaks.py TREE OUT_DIR [--check] [ID ...]

TREE is a copy of the Y source tree (with its own target folder). Each break
replaces one or more pieces of text, rebuilds, runs the test files in TESTS
(and the library's int_rules unit test for a break of src/int_rules.rs),
writes the original text back, and records whether a test failed. A break
that does not build counts as caught only if it is listed as such. Each run
has a time limit; a run past it counts as caught only if a test had already
failed. Results go to OUT_DIR/results.json and OUT_DIR/log.txt. --check only
checks that every text to replace occurs exactly once.
"""
import json
import os
import subprocess
import sys
import time

IR = "src/int_rules.rs"
PX = "src/ptx_emitter.rs"
CX = "src/cpu_emitter.rs"
NX = "src/native_emitter.rs"
TX = "src/type_checker.rs"

TESTS = [
    "integer_stops_every_backend", "proof_fuzz", "native_emitter_codegen", "cpu_emitter_lowering",
    "cpu_emitter_output_compiles", "cpu_emitter_types", "ptx_integer_datapath", "committed_ptx_artifacts",
    "type_checker_scalar_rules", "numeric_casts", "bit_reinterpretation", "integer_dot",
    "for_header_semantics", "bounds_runtime_check",
]

BREAKS = [
    # id, [(file, old text, new text), ...], what the break does

    # ── the rule (src/int_rules.rs) ──
    ("IR1", [(IR, "(Operand::Typed(t), Operand::Literal(v)) if !t.signed && t.bits <= 32",
              "(Operand::Typed(t), Operand::Literal(v)) if false && !t.signed && t.bits <= 32")],
     "rule 2 gone: an unsigned type beside a literal no longer keeps its type"),
    ("IR2", [(IR, "if !t.signed && t.bits <= 32 && v >= 0 && (v as i128) <= t.max()",
              "if !t.signed && t.bits <= 32 && (v as i128) <= t.max()")],
     "rule 2 also for a negative literal"),
    ("IR3", [(IR, "if !t.signed && t.bits <= 32 && v >= 0 && (v as i128) <= t.max()",
              "if !t.signed && t.bits <= 32 && v >= 0 && (v as i128) <= t.max() + 1")],
     "rule 2 also for a literal one above the type's maximum"),
    ("IR4", [(IR, "    if v >= i32::MIN as i64 && v <= i32::MAX as i64 { IntTy::I32 } else { IntTy::I64 }",
              "    let _ = v;\n    IntTy::I32")],
     "every literal is an I32"),
    ("IR5", [(IR, "            (true, false) => lt.bits < rt.bits,", "            (true, false) => lt.bits <= rt.bits,")],
     "unsigned left, signed right of the same width: signed"),
    ("IR6", [(IR, "            (false, true) => rt.bits < lt.bits,", "            (false, true) => rt.bits <= lt.bits,")],
     "signed left, unsigned right of the same width: signed"),
    ("IR7", [(IR, "    let signed = if is_shift {\n        lt.signed", "    let signed = if is_shift {\n        rt.signed")],
     "a shift takes the amount's signedness"),
    ("IR8", [(IR, "    let bits = lt.bits.max(rt.bits);", "    let bits = if is_shift { lt.bits } else { lt.bits.max(rt.bits) };")],
     "a shift computes in the left operand's width"),
    ("IR9", [(IR, "-1 does not fit in {} bits\\n\", ty.min(), ty.bits)", "-1 does not fit in {} bits\\n\", ty.max(), ty.bits)")],
     "MIN / -1 message names the maximum"),
    ("IR10", [(IR, "        if self.signed { -(1i128 << (self.bits - 1)) } else { 0 }",
               "        if self.signed { -(1i128 << self.bits) } else { 0 }")],
     "a signed type's least value doubled"),

    # ── PTX (src/ptx_emitter.rs) ──
    ("PX1", [(PX, "        self.emit_runtime_call(\"__y_stop_div_zero\", &[(32, line.to_string())]);\n", "")],
     "PTX: no stop on a divisor of 0"),
    ("PX2", [(PX, "        if !t.is_signed() {\n            return;\n        }\n        let (all_ones",
              "        if !t.is_signed() || true {\n            return;\n        }\n        let (all_ones")],
     "PTX: no stop on MIN / -1"),
    ("PX3", [(PX, r'"    setp.eq.b{w} {m1}, {r}, {all_ones};', r'"    setp.eq.b{w} {m1}, {r}, 1;')],
     "PTX: MIN / 1 stops instead of MIN / -1"),
    ("PX4", [(PX, '("0xFFFFFFFFFFFFFFFF", "0x8000000000000000")', '("0xFFFFFFFFFFFFFFFF", "0x80000000")')],
     "PTX: I64's least value written as I32's"),
    ("PX5", [(PX, "        if !t.is_signed() {\n            return;\n        }\n        let (all_ones",
              "        if t.is_signed() {\n            return;\n        }\n        let (all_ones")],
     "PTX: the MIN / -1 stop on unsigned types instead of signed"),
    ("PX6", [(PX, r'"    setp.ge.u{w} {wide}, {ra}, {w};', r'"    setp.ge.s{w} {wide}, {ra}, {w};')],
     "PTX: shift amount compared signed (a negative amount passes)"),
    ("PX7", [(PX, r'"    setp.ge.u{w} {wide}, {ra}, {w};', r'"    setp.gt.u{w} {wide}, {ra}, {w};')],
     "PTX: a shift by exactly the width passes"),
    ("PX8", [(PX, '            let s = if r_signed { "s" } else { "u" };', '            let s = if r_signed { "u" } else { "u" };')],
     "PTX: a negative 32-bit amount printed as unsigned"),
    ("PX9", [(PX, "                if !matches!(right, Expr::IntLit(k, _) if *k >= 0 && *k < t.bits as i64) {",
              "                if !matches!(right, Expr::IntLit(..)) {")],
     "PTX: no check for any literal amount"),
    ("PX10", [(PX, "                if !matches!(right, Expr::IntLit(k, _) if *k > 0) {\n                    self.emit_div_stops",
               "                if !matches!(right, Expr::IntLit(..)) {\n                    self.emit_div_stops")],
     "PTX: no check for any literal divisor"),
    ("PX11", [(PX, "                if matches!(op, BinaryOp::And | BinaryOp::Or) && Self::may_stop_or_read(right) {",
               "                if false && matches!(op, BinaryOp::And | BinaryOp::Or) && Self::may_stop_or_read(right) {")],
     "PTX: && and || evaluate both sides"),
    ("PX12", [(PX, '        let cmp = if *op == BinaryOp::And { "eq" } else { "ne" };',
               '        let cmp = if *op == BinaryOp::And { "ne" } else { "eq" };')],
     "PTX: && and || skip the right side on the wrong left value"),
    ("PX13", [(PX, "                    BinaryOp::Div | BinaryOp::Mod => !matches!(**right, Expr::IntLit(k, _) if k > 0),",
               "                    BinaryOp::Div | BinaryOp::Mod => false,")],
     "PTX: a division not seen as able to stop (both sides run)"),
    ("PX14", [(PX, "                    BinaryOp::Shl | BinaryOp::Shr => !matches!(**right, Expr::IntLit(k, _) if (0..32).contains(&k)),",
               "                    BinaryOp::Shl | BinaryOp::Shr => false,")],
     "PTX: a shift not seen as able to stop (both sides run)"),
    ("PX15", [(PX, "        self.emit_runtime_call(\"__y_stop_div_zero\", &[(32, line.to_string())]);",
               "        self.emit_runtime_call(\"__y_stop_div_zero\", &[(32, (line + 1).to_string())]);")],
     "PTX: division-by-zero stop names the next line"),
    ("PX16", [(PX, '&[("__y_l", 32, 0), ("__y_m", 64, 8), ("__y_o", 32, 16), ("__y_b", 32, 20)],',
               '&[("__y_l", 32, 0), ("__y_m", 64, 16), ("__y_o", 32, 8), ("__y_b", 32, 20)],')],
     "PTX: MIN / -1 message arguments in the wrong places"),
    ("PX17", [(PX, r"\tcall __assertfail, (__y_a0, __y_a1, __y_a2, __y_a3, __y_a4);\n", "")],
     "PTX: a stop prints and traps without __assertfail"),
    ("PX18", [(PX, "\\tcall __assertfail, (__y_a0, __y_a1, __y_a2, __y_a3, __y_a4);\\n\\t}}\\n\\\n                     \\ttrap;\\n}}",
               "\\tcall __assertfail, (__y_a0, __y_a1, __y_a2, __y_a3, __y_a4);\\n\\t}}\\n\\\n                     \\tret;\\n}}")],
     "PTX: __y_stop returns after __assertfail instead of trapping"),
    ("PX19", [(PX, '&["__y_stop", "__y_fmt_shift", "__y_msg_shift"],', '&["__y_stop", "__y_msg_shift"],')],
     "PTX: the shift stop's format not written into the module"),
    ("PX20", [(PX, "        if self.runtime_helpers.iter().any(|n| n == name) {\n            return;\n        }",
               "        if false && self.runtime_helpers.iter().any(|n| n == name) {\n            return;\n        }")],
     "PTX: a helper written once per use"),
    ("PX21", [(PX, '            writeln!(&mut f, ".func {}({}) .noreturn\\n{{", name, decl.join(", ")).unwrap();',
               '            writeln!(&mut f, ".func {}({})\\n{{", name, decl.join(", ")).unwrap();')],
     "PTX: the stops not marked .noreturn"),
    ("PX22", [(PX, "            let fmt = format!(\"{}\\n\", text.replace('%', \"%%\"));",
               "            let fmt = format!(\"{}\", text.replace('%', \"%%\"));")],
     "PTX: println without its newline"),
    ("PX23", [(PX, "            let fmt = format!(\"{}\\n\", text.replace('%', \"%%\"));",
               "            let fmt = format!(\"{}\\n\", text);")],
     "PTX: a % in println's text read as a format"),
    ("PX24", [(PX, '        if matches!(p, "U8" | "I8" | "U16" | "I16") {', '        if false && matches!(p, "U8" | "I8" | "U16" | "I16") {')],
     "PTX: 8- and 16-bit kernel parameters accepted"),
    ("PX25", [(PX, "                    if *v > i32::MAX as i64 {\n                        let reg = self.alloc_ty(ScalarTy::I64);",
               "                    if false && *v > i32::MAX as i64 {\n                        let reg = self.alloc_ty(ScalarTy::I64);")],
     "PTX: -3000000000 negated in 32 bits"),
    ("PX26", [(PX, "            _ => {\n                let rc = self.emit_convert(r, st);\n                self.emit_binary(op.clone(), &lc, &rc, span)\n            }",
               "            _ => {\n                let _ = lc;\n                self.emit_binary(op.clone(), l, r, span)\n            }")],
     "PTX: + - * & | ^ and comparisons without the rule's conversions"),
    ("PX27", [(PX, "        let ra = if w == 64 && !self.ty_of(r).is_64() { self.emit_convert(r, t) } else { r.to_string() };",
               "        let ra = r.to_string();")],
     "PTX: a 32-bit amount compared as a 64-bit one"),
    ("PX28", [(PX, '"__y_fmt_shift" => string("Y: line %d: shift amount %lld is outside 0 to %d\\n"),',
               '"__y_fmt_shift" => string("Y: line %d: shift amount %d is outside 0 to %d\\n"),')],
     "PTX: the shift amount printed as a 32-bit int"),
    ("PX29", [(PX, "        let w = self.emit_convert(&v, if t.is_signed() { ScalarTy::I64 } else { ScalarTy::U64 });",
               "        let w = self.emit_convert(&v, if t.is_signed() { ScalarTy::U32 } else { ScalarTy::U64 });")],
     "PTX: print_int cuts a signed value to 32 bits"),

    # ── --emit-cpu (src/cpu_emitter.rs) ──
    ("CX1", [(CX, "\"{{ let (a, b): ({tr}, {tr}) = ({l}, {r}); if b == 0 {{ y_stop({:?}) }} \",\n                        div_zero_message(line)\n                    );",
              "\"{{ let (a, b): ({tr}, {tr}) = ({l}, {r}); \",\n                    );")],
     "--emit-cpu: no stop on a divisor of 0"),
    ("CX2", [(CX, "                    if t.signed {\n                        write!(b, \"if b == -1",
              "                    if false && t.signed {\n                        write!(b, \"if b == -1")],
     "--emit-cpu: no stop on MIN / -1"),
    ("CX3", [(CX, "if (b as {u}) >= {bits} {{", "if (b as {u}) > {bits} {{")],
     "--emit-cpu: a shift by exactly the width passes"),
    ("CX4", [(CX, "                        } else if matches!(ro, Operand::Typed(x) if !x.signed) {",
              "                        } else if true {")],
     "--emit-cpu: a negative amount printed as unsigned"),
    ("CX5", [(CX, "    let _ = std::io::Write::flush(&mut std::io::stdout());\n    std::process::exit(1)\n}\n\";",
              "    let _ = std::io::Write::flush(&mut std::io::stdout());\n    std::process::exit(2)\n}\n\";")],
     "--emit-cpu: a stop exits with status 2"),
    ("CX6", [(CX, "    print!(\\\"{}\\\", m);\n    let _ = std::io::Write::flush(&mut std::io::stdout());\n    std::process::exit(1)",
              "    print!(\\\"{}\\\", m);\n    std::process::exit(1)")],
     "--emit-cpu: a stop does not flush standard output"),
    ("CX7", [(CX, '            BinaryOp::Add => format!("{tr}::wrapping_add({l}, {r})"),', '            BinaryOp::Add => format!("({l} + {r})"),')],
     "--emit-cpu: + does not wrap (Rust's +)"),
    ("CX8", [(CX, "            Expr::IntLit(v, _) => Some(Operand::Literal(*v)),\n            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } if matches!(**operand, Expr::IntLit(..)) => {\n                let Expr::IntLit(v, _) = **operand else { unreachable!() };\n                Some(Operand::Typed(literal_type(v)))",
              "            Expr::IntLit(..) => None,\n            Expr::UnaryOp { op: UnaryOp::Neg, operand, .. } if matches!(**operand, Expr::IntLit(..)) => {\n                let Expr::IntLit(v, _) = **operand else { unreachable!() };\n                Some(Operand::Typed(literal_type(v)))")],
     "--emit-cpu: an operation with a literal operand not under the rule"),
    ("CX9", [(CX, "                    UnaryOp::Neg if !is_literal(operand) && matches!(",
              "                    UnaryOp::Neg if false && !is_literal(operand) && matches!(")],
     "--emit-cpu: -x is Rust's - (does not wrap)"),
    ("CX10", [(CX, '                format!("std::process::exit(({call}) as i32)")', '                format!("{{ let _ = {call}; }}")')],
     "--emit-cpu: main's result is not the exit status"),
    ("CX11", [(CX, "            if value != v as i128 {\n                return if to == \"usize\"",
               "            if false && value != v as i128 {\n                return if to == \"usize\"")],
     "--emit-cpu: a literal stored into a narrower type is written as itself"),

    # ── --emit-native (src/native_emitter.rs) ──
    ("NX1", [(NX, "        self.emit_bytes(&[0x85, 0xC9]);\n        self.emit_jcc_stop(0x84, &zero);\n", "")],
     "--emit-native: no stop on a divisor of 0"),
    ("NX2", [(NX, "        self.emit_bytes(&[0x83, 0xF9, 0xFF, 0x75, 0x0B, 0x3D, 0x00, 0x00, 0x00, 0x80]);\n        self.emit_jcc_stop(0x84, &fits);\n", "")],
     "--emit-native: no stop on MIN / -1"),
    ("NX3", [(NX, "0x83, 0xF9, 0xFF, 0x75, 0x0B, 0x3D", "0x83, 0xF9, 0xFF, 0x75, 0x0A, 0x3D")],
     "--emit-native: the MIN / -1 test jumps one byte short"),
    ("NX4", [(NX, "        self.emit_bytes(&[0x83, 0xF9, 0x20]);\n        self.emit_jcc_stop(0x83, &sym);",
              "        self.emit_bytes(&[0x83, 0xF9, 0x20]);\n        self.emit_jcc_stop(0x8D, &sym);")],
     "--emit-native: shift amount compared signed (jge, not jae)"),
    ("NX5", [(NX, "        self.emit_bytes(&[0x83, 0xF9, 0x20]);", "        self.emit_bytes(&[0x83, 0xF9, 0x21]);")],
     "--emit-native: a shift by 32 passes"),
    ("NX6", [(NX, "0x0F, 0x05, //\n    0xBF, 0x01, 0x00, 0x00, 0x00, 0xB8, 0x3C, 0x00, 0x00, 0x00, 0x0F, 0x05,\n];\n\n/// `rsi`",
              "0x0F, 0x05, //\n    0xBF, 0x00, 0x00, 0x00, 0x00, 0xB8, 0x3C, 0x00, 0x00, 0x00, 0x0F, 0x05,\n];\n\n/// `rsi`")],
     "--emit-native: a stop exits with status 0"),
    ("NX7", [(NX, "0x48, 0x85, 0xC0, 0x79, 0x03, 0x48, 0xF7, 0xD8,", "0x48, 0x85, 0xC0, 0x79, 0x03, 0x90, 0x90, 0x90,")],
     "--emit-native: a negative amount's digits from its unsigned value"),
    ("NX8", [(NX, "            self.code.emit32(text.len() as u32);", "            self.code.emit32(text.len() as u32 - 1);")],
     "--emit-native: each message one byte short"),
    ("NX9", [(NX, "        if matches!(right, Expr::IntLit(k, _) if (0..32).contains(k)) {", "        if matches!(right, Expr::IntLit(..)) {")],
     "--emit-native: no check for any literal amount"),
    ("NX10", [(NX, "        if matches!(right, Expr::IntLit(k, _) if *k > 0) {\n            return;\n        }\n        let n = self.stops.len();",
               "        if matches!(right, Expr::IntLit(..)) {\n            return;\n        }\n        let n = self.stops.len();")],
     "--emit-native: no check for any literal divisor"),

    # ── the type checker (src/type_checker.rs) ──
    ("TX1", [(TX, "                let actual = match self.rule_int_type(arg) {", "                let actual = match None::<crate::int_rules::IntTy> {")],
     "print_int checks the type from the context again"),
    ("TX2", [(TX, "                Some(operation_type(matches!(op, BinaryOp::Shl | BinaryOp::Shr), operand(left)?, operand(right)?))",
              "                Some(operation_type(false, operand(left)?, operand(right)?))")],
     "the checker types a shift like + (the wider operand)"),
    ("TX3", [(TX, "            Expr::UnaryOp { op: UnaryOp::Neg, operand: x, .. } => self.rule_int_type(x),",
              "            Expr::UnaryOp { op: UnaryOp::Neg, .. } => None,")],
     "the checker gives -x no rule type"),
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
    env = dict(os.environ, XB_JOBS="8")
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
    tests = []
    for t in TESTS:
        tests += ["--test", t]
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
            code, out = run(["cargo", "test", "--release", "--no-fail-fast"] + tests, tree, log, 2400, env)
            built = "error: could not compile" not in out
            fails = failed_tests(out)
            log.write("\n".join(l for l in out.splitlines()
                                if "FAILED" in l or "test result" in l or l.startswith("error")
                                or "Running tests/" in l) + "\n")
            if IR in originals and built:
                ucode, uout = run(["cargo", "test", "--release", "--lib", "int_rules"], tree, log, 1200, env)
                unit = {"exit": ucode, "failed": failed_tests(uout)}
                log.write("\n".join(l for l in uout.splitlines()
                                    if l.startswith("test ") or "test result" in l) + "\n")
        finally:
            for rel, text in originals.items():
                with open(os.path.join(tree, rel), "w") as f:
                    f.write(text)
        caught = bool(fails) or (unit is not None and bool(unit["failed"]))
        results = [r for r in results if r["id"] != bid]
        results.append({
            "id": bid, "files": sorted(originals), "what": what, "built": built, "exit": code,
            "failed": fails, "unit": unit, "caught": caught,
            "seconds": round(time.time() - t0, 1),
        })
        log.write(f"--> {bid}: {'CAUGHT' if caught else 'MISSED'} built={built} {fails} unit={unit}\n")
        log.flush()
        with open(rpath, "w") as f:
            json.dump(results, f, indent=1)
    print(sum(r["caught"] for r in results), "of", len(results), "caught")


if __name__ == "__main__":
    main()

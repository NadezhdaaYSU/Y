"""Deliberate breaks of the 2026-12-12 division and shift checks, one at a time.

python3 breaks.py <repo root> <out.json> [ids...]

Each break replaces one piece of source text (its `nth` copy; the text must
occur `count` times), runs the tests that cover the change, and writes the
source back (a fresh mtime, so cargo rebuilds). A break is caught when a
test fails or the build does. The fuzzer runs its default 120 programs.
"""
import json, os, subprocess, sys, time

ROOT, OUT = sys.argv[1], sys.argv[2]
ONLY = sys.argv[3:]
LE, PF = "src/llvm_emitter.rs", "tests/proof_fuzz.rs"
GUARD_E = "                self.emit_int_op_guard(op, &ty, &l, &r, right, unsigned, expr.span().line);\n"
OP_E = ("                let instr = self.binop_to_llvm(op, &ty, unsigned);\n"
        "                writeln!(\n                    &mut self.output,\n                    \"  {} = {} {} {}, {}\",\n"
        "                    tmp, instr, ty, l, r\n                )\n                .unwrap();\n")
OVF = ("                self.emit_stop_if(\n                    &both,\n"
       "                    &format!(\"call void @__y_div_overflow(i32 {}, i64 {}, i32 {}, i32 {})\", line, min, opc, bits),\n"
       "                );\n")
B = [
 # (id, what, file, old, new, nth, count)
 ("D1", "no check for a divisor of 0", LE,
  "self.emit_stop_if(&zero, &format!(\"call void @__y_div_zero(i32 {})\", line));", "let _ = &zero;", 0, 1),
 ("D2", "no check for MIN / -1", LE, OVF, "                let _ = (&both, opc, min, line);\n", 0, 1),
 ("D3", "the MIN / -1 check made for unsigned operators too", LE,
  "                if unsigned {\n                    return;\n                }\n                // The left operand", "                // The left operand", 0, 1),
 ("D4", "MIN / -1 checked as MIN / anything", LE,
  "\"  {} = and i1 {}, {}\", both, minus_one, least)", "\"  {} = and i1 {}, {}\", both, least, least)", 0, 1),
 ("D5", "MIN / -1 checked as anything / -1", LE,
  "\"  {} = and i1 {}, {}\", both, minus_one, least)", "\"  {} = and i1 {}, {}\", both, minus_one, minus_one)", 0, 1),
 ("D6", "a literal divisor of 0 left unchecked", LE,
  "if matches!(right, Expr::IntLit(k, _) if *k > 0) {", "if matches!(right, Expr::IntLit(k, _) if *k >= 0) {", 0, 1),
 ("D7", "a literal divisor checked too", LE,
  "if matches!(right, Expr::IntLit(k, _) if *k > 0) {", "if matches!(right, Expr::IntLit(k, _) if *k > 0 && false) {", 0, 1),
 ("D8", "`%` not checked", LE,
  "            BinaryOp::Div | BinaryOp::Mod => {\n                if matches!(right, Expr::IntLit(k, _) if *k > 0)",
  "            BinaryOp::Div => {\n                if matches!(right, Expr::IntLit(k, _) if *k > 0)", 0, 1),
 ("D9", "`/=` not checked", LE,
  "                self.emit_int_op_guard(op, &op_ty, &loaded, &rhs, value, unsigned, span.line);\n", "", 0, 1),
 ("D10", "an operator in an expression not checked", LE, GUARD_E, "", 0, 1),
 ("D11", "the check placed after the operation", LE, GUARD_E + OP_E, OP_E + GUARD_E, 0, 1),
 ("D12", "8- and 16-bit operators not checked", LE,
  "if !matches!(ty, \"i8\" | \"i16\" | \"i32\" | \"i64\") {", "if !matches!(ty, \"i32\" | \"i64\") {", 0, 1),
 ("D13", "the least value always that of 32 bits", LE,
  "let min = -(1i128 << (bits - 1));", "let min = -(1i128 << 31);", 0, 1),
 ("D14", "the overflow message names `/` for `%`", LE,
  "let opc = if *op == BinaryOp::Div { b'/' } else { b'%' };", "let opc = b'/';", 0, 1),
 ("D15", "the division message one line off", LE,
  "\"call void @__y_div_zero(i32 {})\", line)", "\"call void @__y_div_zero(i32 {})\", line + 1)", 0, 1),
 ("D16", "the overflow message gives 32 bits always", LE,
  "line, min, opc, bits),", "line, min, opc, 32),", 0, 1),
 ("S1", "no shift check", LE,
  "            BinaryOp::Shl | BinaryOp::Shr => {\n                if matches!(right, Expr::IntLit(k, _) if *k >= 0 && *k < bits)",
  "            BinaryOp::Shl | BinaryOp::Shr if false => {\n                if matches!(right, Expr::IntLit(k, _) if *k >= 0 && *k < bits)", 0, 1),
 ("S2", "an amount equal to the width let through", LE,
  "\"  {} = icmp uge {} {}, {}\", wide,", "\"  {} = icmp ugt {} {}, {}\", wide,", 0, 1),
 ("S3", "the amount compared signed (a negative one let through)", LE,
  "\"  {} = icmp uge {} {}, {}\", wide,", "\"  {} = icmp sge {} {}, {}\", wide,", 0, 1),
 ("S4", "the width taken as 32 always", LE,
  "\"  {} = icmp uge {} {}, {}\", wide, ty, r, bits)", "\"  {} = icmp uge {} {}, {}\", wide, ty, r, 32)", 0, 1),
 ("S5", "`>>` not checked", LE,
  "            BinaryOp::Shl | BinaryOp::Shr => {\n                if matches!(right, Expr::IntLit(k, _) if *k >= 0 && *k < bits)",
  "            BinaryOp::Shl => {\n                if matches!(right, Expr::IntLit(k, _) if *k >= 0 && *k < bits)", 0, 1),
 ("S6", "a literal amount past the width left unchecked", LE,
  "if matches!(right, Expr::IntLit(k, _) if *k >= 0 && *k < bits) {", "if matches!(right, Expr::IntLit(k, _) if *k >= 0) {", 0, 1),
 ("S7", "a literal amount inside the width checked too", LE,
  "if matches!(right, Expr::IntLit(k, _) if *k >= 0 && *k < bits) {", "if matches!(right, Expr::IntLit(k, _) if *k >= 0 && *k < bits && false) {", 0, 1),
 ("S8", "the amount named unsigned always", LE,
  "let ext = if self.expr_is_unsigned(right) { \"zext\" } else { \"sext\" };", "let ext = \"zext\";", 0, 1),
 ("S9", "the amount named signed always", LE,
  "let ext = if self.expr_is_unsigned(right) { \"zext\" } else { \"sext\" };", "let ext = \"sext\";", 0, 1),
 ("S10", "the message's top of the range wrong", LE,
  "  %m = sub i32 %bits, 1\n", "  %m = add i32 %bits, 0\n", 0, 1),
 ("H1", "the helpers not defined after a division check", LE,
  "                self.needs_arith = true;\n                let zero", "                let zero", 0, 1),
 ("H2", "the helpers not defined after a shift check", LE,
  "                self.needs_arith = true;\n                let wide", "                let wide", 0, 1),
 ("H3", "the block after a stop not marked open", LE,
  "        writeln!(&mut self.output, \"{}:\\n  {}\\n  unreachable\\n{}:\", fail, call, ok).unwrap();\n        self.block_terminated = false;\n",
  "        writeln!(&mut self.output, \"{}:\\n  {}\\n  unreachable\\n{}:\", fail, call, ok).unwrap();\n", 0, 1),
 ("F1", "the fuzzer makes no divisor that can be 0", PF,
  "} else if self.rng.pct(67) {", "} else if true || self.rng.pct(67) {", 0, 2),
 ("F2", "the fuzzer makes no amount outside the width", PF,
  "} else if self.rng.pct(67) {", "} else if true || self.rng.pct(67) {", 1, 2),
 ("F3", "the fuzzer's tally not naming the new stops", PF,
  "    } else if l.ends_with(\"division by zero\") {\n        \"division by zero\".into()\n", "", 0, 1),
 ("F4", "the twin cuts an 8- or 16-bit index computed in 32 bits (before seed 309139)", PF,
  "    if m && e.ty().narrow() && matches!(e, E::Bin(..)) && e.has_name() {", "    if false && m && e.ty().narrow() && matches!(e, E::Bin(..)) && e.has_name() {", 0, 1),
 ("F5", "the twin casts an index of literals alone", PF,
  "    if m && e.ty().narrow() && matches!(e, E::Bin(..)) && e.has_name() {", "    if m && e.ty().narrow() && matches!(e, E::Bin(..)) {", 0, 1),
]

def apply(text, old, new, nth):
    i = -1
    for _ in range(nth + 1):
        i = text.index(old, i + 1)
    return text[:i] + new + text[i + len(old):]

results = []
for bid, what, path, old, new, nth, count in B:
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
        cmd = ["cargo", "test", "--release", "--test", "llvm_arith_checks", "--test", "proof_fuzz",
               "--test", "llvm_operand_widths", "--test", "llvm_rotates", "--no-fail-fast"]
        t = time.time()
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        out = r.stdout + r.stderr
        failed = sorted({l.split()[1] for l in out.splitlines() if l.startswith("test ") and l.endswith("FAILED")})
        build_failed = "error[E" in out or "could not compile" in out
        res = {"id": bid, "what": what, "file": path, "exit": r.returncode, "failed_tests": failed,
               "build_failed": build_failed, "seconds": round(time.time() - t, 1)}
        results.append(res)
        print(bid, "caught" if r.returncode != 0 else "SURVIVED", failed, "(build failed)" if build_failed else "", flush=True)
    finally:
        open(p, "w").write(orig)
json.dump(results, open(OUT, "w"), indent=1)

"""Deliberate breaks of the 2026-12-11 fuzzer change, one at a time.

python3 breaks.py <repo root> <out.json> [ids...]

Each break replaces one piece of source text (the `nth` copy of it when it
occurs more than once; it must occur exactly once otherwise), runs the tests
that cover the change, and writes the source back (a fresh mtime, so cargo
rebuilds). A break is caught when a test fails or the build does. The
fuzzer runs its default 120 programs (PF_N unset).
"""
import json, os, subprocess, sys, time

ROOT, OUT = sys.argv[1], sys.argv[2]
ONLY = sys.argv[3:]
LE, PF = "src/llvm_emitter.rs", "tests/proof_fuzz.rs"
B = [
 # an unsigned operand beside a literal that fits it
 ("W1", "the rule off (the old typing)", LE,
  "        if fits(right, l_ty) && self.expr_is_unsigned(left) {\n            return Some(l_ty.to_string());\n        }\n        if fits(left, r_ty) && self.expr_is_unsigned(right) {\n            return Some(r_ty.to_string());\n        }\n        None", "        let _ = &fits;\n        None", 0),
 ("W2", "the rule taken for signed operands too", LE,
  "if fits(right, l_ty) && self.expr_is_unsigned(left) {\n            return Some(l_ty.to_string());\n        }\n        if fits(left, r_ty) && self.expr_is_unsigned(right) {", "if fits(right, l_ty) {\n            return Some(l_ty.to_string());\n        }\n        if fits(left, r_ty) {", 0),
 ("W3", "the pair's operator not read as unsigned", LE,
  "        if self.unsigned_beside_literal(op, left, right, &l_ty, &r_ty).is_some() {\n            return true;\n        }\n", "", 0),
 ("W4", "the result's type not following the rule", LE,
  "_ => self.binary_common_type(op, left, right, &self.infer_type(left), &self.infer_type(right)),", "_ => Self::common_operand_type(&self.infer_type(left), &self.infer_type(right)),", 0),
 ("W5", "the operands not brought to the rule's type", LE,
  "            self.binary_common_type(op, left, right, &l_ty, &r_ty)\n        };", "            Self::common_operand_type(&l_ty, &r_ty)\n        };", 0),
 ("W6", "no upper limit on the literal", LE,
  "matches!(e, Expr::IntLit(v, _) if *v >= 0 && *v <= max)", "matches!(e, Expr::IntLit(v, _) if *v >= 0)", 0),
 ("W7", "a negative literal allowed", LE,
  "matches!(e, Expr::IntLit(v, _) if *v >= 0 && *v <= max)", "matches!(e, Expr::IntLit(v, _) if *v <= max)", 0),
 ("W8", "shifts taken by the rule", LE,
  "        if matches!(op, BinaryOp::Shl | BinaryOp::Shr) {\n            return None;\n        }\n        let fits", "        let fits", 0),
 ("W9", "the rule for 32 bits only (the first fix)", LE,
  "                \"i8\" => u8::MAX as i64,\n                \"i16\" => u16::MAX as i64,\n", "", 0),
 ("W10", "U16's limit taken as U8's", LE,
  "\"i16\" => u16::MAX as i64,", "\"i16\" => u8::MAX as i64,", 0),
 ("W11", "the literal on the left not seen", LE,
  "        if fits(left, r_ty) && self.expr_is_unsigned(right) {\n            return Some(r_ty.to_string());\n        }\n", "", 0),
 # an 8- or 16-bit array index
 ("N1", "a narrow index not widened (the old lowering)", LE,
  "if matches!(idx_ty.as_str(), \"i1\" | \"i8\" | \"i16\") {", "if false {", 0),
 ("N2", "a narrow index always sign-extended", LE,
  "(self.emit_coerce_from(&idx_val, &idx_ty, \"i64\", unsigned), \"i64\".to_string())", "(self.emit_coerce_from(&idx_val, &idx_ty, \"i64\", false && unsigned), \"i64\".to_string())", 0),
 ("N3", "a narrow index always zero-extended", LE,
  "(self.emit_coerce_from(&idx_val, &idx_ty, \"i64\", unsigned), \"i64\".to_string())", "(self.emit_coerce_from(&idx_val, &idx_ty, \"i64\", true || unsigned), \"i64\".to_string())", 0),
 ("N4", "only 8-bit indexes widened", LE,
  "if matches!(idx_ty.as_str(), \"i1\" | \"i8\" | \"i16\") {", "if matches!(idx_ty.as_str(), \"i1\" | \"i8\") {", 0),
 # the name of a 32-bit index that stops the program
 ("S1", "a 32-bit index named signed (the old message)", LE,
  "let ext = if self.expr_is_unsigned(index) { \"zext\" } else { \"sext\" };", "let ext = \"sext\";", 0),
 ("S2", "a 32-bit index named unsigned", LE,
  "let ext = if self.expr_is_unsigned(index) { \"zext\" } else { \"sext\" };", "let ext = \"zext\";", 0),
 # a loop variable's Y type
 ("C1", "the loop variable's Y type not recorded", LE,
  "                    self.locals_ast_type.insert(loop_var.clone(), \"I32\".into());\n", "", 0),
 ("C2", "the loop variable recorded as U32", LE,
  "self.locals_ast_type.insert(loop_var.clone(), \"I32\".into());", "self.locals_ast_type.insert(loop_var.clone(), \"U32\".into());", 0),
 # the fuzzer's own oracle
 ("F1", "M stopping where P does not read as the same", PF,
  "(None, Some(l)) => Err(format!(\"UNSOUND: M stopped at a check P does not have ({l}); P exited {:?}\", p.code)),", "(None, Some(_l)) => Ok(None),", 0),
 ("F2", "the twin hides nothing", PF,
  "fn hide(e: &E, m: bool) -> String {\n    if m {", "fn hide(e: &E, m: bool) -> String {\n    if false && m {", 0),
 ("F3", "an array check's stop not seen as a stop", PF,
  " || l.starts_with(\"Index out of bounds panic\")", "", 0),
 ("F4", "any two fact messages taken as the same", PF,
  "a.ends_with(\"the range its @elems or @bounds states\") && rest(a).is_some() && rest(a) == rest(b)", "true", 0),
 ("F5", "P's line for the strict mark dropped (P and M lines apart)", PF,
  "writeln!(out, \"{}\", if f.unsafe_ || m { \"@unsafe\" } else { \"// strict\" }).unwrap();", "if f.unsafe_ || m { writeln!(out, \"@unsafe\").unwrap(); }", 0),
 ("F6", "the twin leaves a @bounds let's initializer visible", PF,
  "let v = if bounds.is_some() { hide(init, m) } else { r(init, m) };", "let v = r(init, m);", 0),
]

def apply(text, old, new, nth):
    count = text.count(old)
    if count <= nth:
        return None, count
    i = -1
    for _ in range(nth + 1):
        i = text.index(old, i + 1)
    return text[:i] + new + text[i + len(old):], count

results = []
for bid, what, path, old, new, nth in B:
    if ONLY and bid not in ONLY:
        continue
    p = os.path.join(ROOT, path)
    orig = open(p).read()
    broken, count = apply(orig, old, new, nth)
    want = 1
    if broken is None or count != want:
        results.append({"id": bid, "what": what, "file": path, "error": f"old text found {count} times"})
        print(bid, "BAD ANCHOR", count, flush=True)
        continue
    open(p, "w").write(broken)
    try:
        cmd = ["cargo", "test", "--release", "--test", "llvm_operand_widths", "--test", "proof_fuzz", "--no-fail-fast"]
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

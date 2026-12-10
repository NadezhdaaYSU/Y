import json, subprocess, sys, os, time
ROOT = sys.argv[1]
OUT = sys.argv[2]
only = sys.argv[3:]  # optional subset of ids
B = [
 ("B1", "an empty proof is read as an ordinary one", "src/type_checker.rs",
  "                ProofUse::Empty(f) => Some((*phase, f)),", "                ProofUse::Empty(f) if false => Some((*phase, f)),", False),
 ("B2", "the two answers of a question swapped", "src/type_checker.rs",
  '(words[2 * j] == "unsat", words[2 * j + 1].as_str())', '(words[2 * j + 1] == "unsat", words[2 * j].as_str())', False),
 ("B3", "no fact marked as a type's (the by-itself question gets none)", "src/type_checker.rs",
  'let (label, typed) = match label.strip_prefix("type: ") {', 'let (label, typed) = match label.strip_prefix("type:: ") {', False),
 ("B4", "every fact given to the by-itself question", "src/type_checker.rs",
  "            for (t, _, typed) in facts {\n                if *typed {", "            for (t, _, typed) in facts {\n                if *typed || true {", False),
 ("B5", "no warning printed for an empty proof", "src/type_checker.rs",
  "        if status == Status::Empty {\n            println!", "        if false {\n            println!", False),
 ("B6", "--explain-proofs asks for the core without the goal", "src/type_checker.rs",
  "Self::proof_core(&pending[k], true).unwrap_or_default()", "Self::proof_core(&pending[k], false).unwrap_or_default()", False),
 ("B7", "unsat cores not minimized", "src/type_checker.rs",
  "(set-option :smt.core.minimize true)", "(set-option :smt.core.minimize false)", False),
 ("B8", "labels after ';' read as terms when declaring symbols", "src/type_checker.rs",
  "        let line = line.split(';').next().unwrap_or(\"\");\n        let bytes = line.as_bytes();", "        let bytes = line.as_bytes();", False),
 ("B9", "questions not in scopes of their own", "src/type_checker.rs",
  'batch.push_str(&format!("(push 1)\\n{}(pop 1)\\n", declare_free_symbols(&q)));', 'batch.push_str(&declare_free_symbols(&q));', False),
 ("B10", "an empty `let` @bounds accepted", "src/type_checker.rs",
  "                        if mn > mx {\n                            self.errors.push(format!(\n                                \"Line {}: `@bounds({}, {})` on `{}` is empty",
  "                        if mn > mx && false {\n                            self.errors.push(format!(\n                                \"Line {}: `@bounds({}, {})` on `{}` is empty", False),
 ("B11", "an empty @elems accepted", "src/type_checker/vec_facts.rs",
  "                if l.lo.sub(&h.hi).and_then(|d| self.vf_box_lo(&d)).is_some_and(|v| v >= 1) {",
  "                if l.lo.sub(&h.hi).and_then(|d| self.vf_box_lo(&d)).is_some_and(|v| v >= 1 && false) {", False),
 ("B12", "an empty parameter @bounds over parameters accepted", "src/type_checker/vec_facts.rs",
  "(Some(lo), Some(hi)) if lo.lo.sub(&hi.hi).and_then(|d| self.vf_box_lo(&d)).is_some_and(|v| v >= 1) => {",
  "(Some(lo), Some(hi)) if lo.lo.sub(&hi.hi).and_then(|d| self.vf_box_lo(&d)).is_some_and(|v| v >= 1 && false) => {", False),
 ("B13", "a range check does not ask for its helper", "src/llvm_emitter.rs",
  "        self.needs_vec = true;\n        let a = self.fresh_tmp();", "        let a = self.fresh_tmp();", False),
 ("B14", "--emit-cpu does not refuse a parameter fact", "src/cpu_emitter.rs",
  '            self.emit_errors.push(crate::ast::param_fact_refusal("CPU host backend", &site));', "            let _ = site;", False),
 ("B15", "--emit-native does not refuse a parameter fact", "src/native_emitter.rs",
  '            self.emit_errors.push(crate::ast::param_fact_refusal("Native x86-64 Backend", &site));', "            let _ = site;", False),
 ("B16", "the circuit target does not refuse a parameter fact", "src/zk_emitter.rs",
  '            return Err(crate::ast::param_fact_refusal("Circuit target", site));', "            let _ = site;", True),
 ("B17", "the co-processor backend does not refuse a parameter fact", "src/main.rs",
  '            log_error!("{}", ast::param_fact_refusal("Co-processor backend", site));\n            exit(1);', '            let _ = site;', False),
 ("B18", "methods' parameters not searched", "src/ast.rs",
  "                    for m in &b.methods {\n                        params(&m.name, &m.params, sites);", "                    for m in b.methods.iter().take(0) {\n                        params(&m.name, &m.params, sites);", False),
 ("B19", "a question not decided is not said", "src/type_checker.rs",
  "        detail.push_str(&undecided);", "        let _ = &undecided;", False),
 ("B20", "an empty proof's status named `proved` in the table", "src/guarantees.rs",
  '            Status::Empty => "empty",', '            Status::Empty => "proved",', False),
 ("B21", "ydb verify has no label for an empty proof", "tools/ydb/yverify.py",
  '"proved": "PROVED", "empty": "EMPTY PROOF", ', '"proved": "PROVED", ', False),
 ("B22", "--explain-proofs ignored", "src/main.rs",
  'type_checker.explain_proofs = args.iter().any(|a| a == "--explain-proofs");', 'type_checker.explain_proofs = false;', False),
 ("B23", "by-itself read from the iteration proof, not the entry one", "src/type_checker.rs",
  '*p == "on entry" && *u == ProofUse::ByItself', '*p == "each iteration" && *u == ProofUse::ByItself', False),
 ("B24", "an empty proof's warning keeps its status `proved`", "src/type_checker.rs",
  "            (\n                Status::Empty,\n", "            (\n                Status::Proved,\n", False),
 ("B25", "fresh vector symbols not added to a question", "src/type_checker.rs",
  "            if sym.is_empty() || !names.contains(sym) {\n                continue;", "            if true || sym.is_empty() || !names.contains(sym) {\n                continue;", False),
 ("B26", "facts not sorted before they go to z3", "src/type_checker.rs",
  "        parsed.sort_by(|a, b| fact_label_key(&a.1).cmp(&fact_label_key(&b.1)).then_with(|| a.0.cmp(&b.0)));\n", "", False),
 ("B27", "the facts z3 names not sorted", "src/type_checker.rs",
  "        labels.sort_by_key(|l| fact_label_key(l));\n        Some(labels)", "        Some(labels)", False),
 ("B28", "neither sorted", "src/type_checker.rs",
  [("        parsed.sort_by(|a, b| fact_label_key(&a.1).cmp(&fact_label_key(&b.1)).then_with(|| a.0.cmp(&b.0)));\n", ""),
   ("        labels.sort_by_key(|l| fact_label_key(l));\n        Some(labels)", "        Some(labels)")], None, False),
]
results = []
for bid, what, path, old, new, zk in B:
    if only and bid not in only:
        continue
    p = os.path.join(ROOT, path)
    orig = open(p).read()
    pairs = old if isinstance(old, list) else [(old, new)]
    n = min(orig.count(o) for o, _ in pairs) if all(orig.count(o) == 1 for o, _ in pairs) else 0
    if n != 1:
        results.append({"id": bid, "what": what, "file": path, "error": f"old text found {n} times"})
        print(bid, "BAD ANCHOR", n, flush=True)
        continue
    broken = orig
    for o, nw in pairs:
        broken = broken.replace(o, nw, 1)
    open(p, "w").write(broken)
    try:
        cmd = ["cargo", "test", "--release"] + (["--features", "zk"] if zk else []) + ["--test", "empty_proofs", "--test", "param_facts_every_backend", "--no-fail-fast"]
        t = time.time()
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        out = r.stdout + r.stderr
        failed = sorted({l.split()[1] for l in out.splitlines() if l.startswith("test ") and l.endswith("FAILED")})
        build_failed = "error[E" in out or "could not compile" in out
        res = {"id": bid, "what": what, "file": path, "exit": r.returncode, "failed_tests": failed, "build_failed": build_failed, "seconds": round(time.time() - t, 1)}
        results.append(res)
        print(bid, "caught" if (r.returncode != 0) else "SURVIVED", failed, "(build failed)" if build_failed else "", flush=True)
    finally:
        open(p, "w").write(orig)   # a fresh mtime, so cargo rebuilds
json.dump(results, open(OUT, "w"), indent=1)

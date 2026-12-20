#!/usr/bin/env python3
"""Deliberate breaks of the 2026-12-20 change (the CPU emitter's kernel refusal, the checker's
rule typing of operations and the barrier check's shared_alloc_u32 tracking), one at a time.

Usage: breaks.py TREE OUT_DIR [--check] [ID ...]

TREE is the Y source tree. Each break replaces pieces of text, runs `cargo test` of TESTS with
the GPU hidden and a time limit, writes the original text back (a fresh write, so the next build
sees it) and records whether a test failed. A break that does not build counts as not built.
Results go to OUT_DIR/results.json and OUT_DIR/log.txt. --check only checks that every text to
replace occurs exactly once.
"""
import json
import os
import subprocess
import sys
import time

CE = "src/cpu_emitter.rs"
TC = "src/type_checker.rs"

TESTS = [
    "shared_memory_coherence",
    "checker_types_operations_by_the_rule",
    "cpu_emitter_kernel_refusal",
    "shared_memory_surface",
    "cpu_emitter_output_compiles",
    "emit_cpu_claims_no_simd",
    "backends_refuse_empty_artifacts",
    "compile_time_assertions",
]

BREAKS = [
    ("C1", [(CE, "            Item::Kernel(kernel) => Some(kernel),\n            _ => None,\n        }) {",
             "            Item::Kernel(kernel) if false => Some(kernel),\n            _ => None,\n        }) {")],
     "cpu: a kernel is not refused (the old path emits it)"),
    ("C2", [(CE, "                kernel.span.line, kernel.name\n            ));\n            return String::new();\n",
             "                kernel.span.line, kernel.name\n            ));\n")],
     "cpu: the refusal is recorded but the program is still emitted"),
    ("R1", [(TC, "            Expr::Call { .. } => match self.known_expr_type(e)? {",
             "            Expr::Call { .. } if false => match self.known_expr_type(e)? {")],
     "rule: a call operand has no rule type"),
    ("R2", [(TC, "            Expr::Index { .. } | Expr::MemberAccess { .. } => match self.known_expr_type(e)? {",
             "            Expr::MemberAccess { .. } => match self.known_expr_type(e)? {")],
     "rule: an element operand has no rule type"),
    ("R3", [(TC, "            Expr::Index { .. } | Expr::MemberAccess { .. } => match self.known_expr_type(e)? {",
             "            Expr::Index { .. } => match self.known_expr_type(e)? {")],
     "rule: a field operand has no rule type"),
    ("R4", [(TC, "                    SemanticType::Array { element, .. }\n                    | SemanticType::BlockTile { element, .. }\n                    | SemanticType::Vector(element, _) => Some((**element).clone()),",
             "                    SemanticType::BlockTile { element, .. }\n                    | SemanticType::Vector(element, _) => Some((**element).clone()),")],
     "known type: an array element has none"),
    ("R5", [(TC, "                        .and_then(|fields| fields.get(member))",
             "                        .and_then(|fields| fields.get(member).filter(|_| false))")],
     "known type: a struct field has none"),
    ("R6", [(TC, "                                \"shfl_sync_bfly\" | \"shfl_sync_bfly_b32\" | \"shfl_sync_idx\",",
             "                                \"shfl_sync_bfly\" | \"shfl_sync_bfly_b32\",")],
     "known type: shfl_sync_idx has none"),
    ("R7", [(TC, "                (Some(left), Some(right)) => SemanticType::Primitive(\n                    operation_type(",
             "                (Some(left), Some(right)) if false => SemanticType::Primitive(\n                    operation_type(")],
     "rule: an operation's result is its left operand's type again"),
    ("R8", [(TC, "            Expr::IntLit(v, _) => Some(Operand::Literal(*v)),\n            _ => self.rule_int_type(e).map(Operand::Typed),",
             "            _ => self.rule_int_type(e).map(Operand::Typed),")],
     "rule: a literal operand is typed on its own (rule 2 lost)"),
    ("R9", [(TC, "        if !both_integer {\n            self.check_type_match(lhs, rhs, span, \"binary operands\");\n        }",
             "        let _ = both_integer;\n        self.check_type_match(lhs, rhs, span, \"binary operands\");")],
     "rule: integer operands are matched by the old helper again"),
    ("R10", [(TC, "                            (self.enums.contains_key(name) && member == \"tag\")",
              "                            (false && self.enums.contains_key(name) && member == \"tag\")")],
     "known type: an enum's tag has none"),
    ("R11", [(TC, "            Expr::StructLit { name, .. } => Some(SemanticType::Primitive(name.clone())),\n",
              "")],
     "known type: a struct literal has none"),
    ("H1", [(TC, "                        let key = self.shared_access_key(&args[0]);\n                        self.current_segment.writes.insert(key, span.clone());",
             "                        let key = self.shared_access_key(&args[0]);\n                        let _ = (key, span);")],
     "barrier: shared_store_v4 is not a write"),
    ("H2", [(TC, "                        let key = self.shared_access_key(&args[0]);\n                        self.current_segment.reads.insert(key, span.clone());",
             "                        let key = self.shared_access_key(&args[0]);\n                        let _ = (key, span);")],
     "barrier: shared_load_v4 is not a read"),
    ("H3", [(TC, "                let handle = init.as_ref().and_then(|expr| self.shared_handle(expr));\n                self.bind_handle(name, handle, true);",
             "                let handle = init.as_ref().and_then(|expr| self.shared_handle(expr)).filter(|_| false);\n                self.bind_handle(name, handle, true);")],
     "barrier: a let does not bind a handle"),
    ("H4", [(TC, "            Expr::Ident(name, _) => self.shared_handles.get(name).cloned(),",
             "            Expr::Ident(_, _) => None,")],
     "barrier: a name is never a known handle"),
    ("H5", [(TC, "            Expr::BinaryOp { left, right, .. } => {\n                self.shared_handle(left).or_else(|| self.shared_handle(right))\n            }\n",
             "")],
     "barrier: a handle plus an offset is untracked"),
    ("H6", [(TC, "                Some(format!(\"shared_alloc_u32@{}:{}\", span.line, span.col))",
             "                Some(format!(\"shared_alloc_u32@{}:{}\", 0, span.col * 0))")],
     "barrier: every allocation is one buffer"),
    ("H7", [(TC, "                self.shared_handles = Self::join_shared_handles(&then_handles, &self.shared_handles);",
             "                let _ = then_handles;")],
     "barrier: an if keeps the else side's handles"),
    ("H8", [(TC, "                    self.collect_reads_writes(step, false);\n                }\n                let before = self.shared_handles.clone();\n                self.analyze_block(body);\n                self.shared_handles = Self::join_shared_handles(&before, &self.shared_handles);",
             "                    self.collect_reads_writes(step, false);\n                }\n                let before = self.shared_handles.clone();\n                self.analyze_block(body);\n                let _ = before;")],
     "barrier: a for loop keeps its body's handles"),
    ("H9", [(TC, "                self.collect_reads_writes(condition, false);\n                let before = self.shared_handles.clone();\n                self.analyze_block(body);\n                self.shared_handles = Self::join_shared_handles(&before, &self.shared_handles);",
             "                self.collect_reads_writes(condition, false);\n                let before = self.shared_handles.clone();\n                self.analyze_block(body);\n                let _ = before;")],
     "barrier: a while loop keeps its body's handles"),
    ("H10", [(TC, "                    joined.insert(name.clone(), \"*shared-memory-may-alias*\".into());",
              "                    joined.insert(name.clone(), left.get(name).or(right.get(name)).unwrap().clone());")],
     "barrier: a disagreeing join keeps one side"),
    ("H11", [(TC, "                    if raw(resource) || raw(written) {",
              "                    if false && (raw(resource) || raw(written)) {")],
     "barrier: a raw-buffer hazard is refused (the first version)"),
    ("H12", [(TC, "                        println!(\"    [Warning] {}\", warning);\n                        self.warnings.push(warning);",
              "                        let _ = warning;")],
     "barrier: a raw-buffer hazard is dropped"),
    ("H13", [(TC, "                        println!(\"    [Warning] {}\", warning);\n                        self.warnings.push(warning);",
              "                        println!(\"    [Warning] {}\", warning);")],
     "barrier: a raw-buffer hazard is printed but not listed"),
    ("H14", [(TC, ".min_by_key(|(written, span)| (*written != resource, span.line, span.col, written.to_string()));",
              ".min_by_key(|(written, span)| (span.line, span.col, written.to_string()));")],
     "barrier: the same buffer's write is not preferred"),
    ("H15", [(TC, "                            && (*written == resource || may_alias(written) || may_alias(resource))",
              "                            && *written == resource")],
     "barrier: an untracked handle meets nothing"),
    ("H16", [(TC, "                        span.line != read_span.line\n                            && (",
              "                        (span.line != read_span.line || true)\n                            && (")],
     "barrier: a write on the read's own line can be chosen (and then hides the hazard)"),
    ("H18", [(TC, "                        for arg in args.iter().skip(1) {\n                            self.collect_expr_accesses(arg, false);\n                        }\n                    } else if (fname == \"load\"",
              "                        self.collect_expr_accesses(&args[1], false);\n                    } else if (fname == \"load\"")],
     "barrier: a three-argument store's value is not read (as before)"),
    ("H17", [(TC, "        if let Some(shadowed) = self.handle_scopes.pop() {\n            for (name, previous) in shadowed {\n                if let Some(handle) = previous {\n                    self.shared_handles.insert(name, handle);\n                } else {\n                    self.shared_handles.remove(&name);\n                }\n            }\n        }",
              "        let _ = self.handle_scopes.pop();")],
     "barrier: a block's lets leak out of it"),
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
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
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
            code, out = run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=16G", "-p",
                             "MemorySwapMax=0", "cargo", "test", "--no-fail-fast"] + tests, tree, log, 1800, env)
            built = "error: could not compile" not in out
            fails = failed_tests(out)
            log.write("\n".join(l for l in out.splitlines()
                                if "FAILED" in l or "test result" in l or l.startswith("error")
                                or "Running tests/" in l or "panicked at" in l) + "\n")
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

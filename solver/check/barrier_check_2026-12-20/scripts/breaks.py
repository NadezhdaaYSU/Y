#!/usr/bin/env python3
"""Deliberate breaks of the 2026-12-20 barrier-check and LLVM-field change, one at a time.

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

CO = "src/type_checker/coherence.rs"
LE = "src/llvm_emitter.rs"

TESTS = [
    "barrier_check_follows_buffers",
    "shared_memory_coherence",
    "shared_memory_surface",
    "llvm_fields_of_values",
    "checker_types_operations_by_the_rule",
]

BREAKS = [
    # --- what the barrier check follows
    ("F1", [(CO, '                    "GlobalMemory" => {\n                        bindings.insert(',
             '                    "GlobalMemory" if false => {\n                        bindings.insert(')],
     "follow: a GlobalMemory parameter is not followed"),
    ("F2", [(CO, '                    "SharedMemory" => {\n                        bindings.insert(',
             '                    "SharedMemory" if false => {\n                        bindings.insert(')],
     "follow: a SharedMemory parameter is not followed"),
    ("F3", [(CO, "            Expr::GenericCall { func, span, .. } if is_shared_alloc(func) => {",
             "            Expr::GenericCall { func, span, .. } if is_shared_alloc(func) && false => {")],
     "follow: a SharedMemory::alloc result is not followed"),
    ("F4", [(CO, "                    .or_else(|| declared_buffer(ty.as_ref(), name, span))\n",
             "")],
     "follow: a buffer declared with no value is not followed"),
    ("F5", [(CO, "            Expr::Cast { expr, .. } => self.binding_of(expr),\n            Expr::BinaryOp { left, right, .. } => self.binding_of(left).or_else(|| self.binding_of(right)),",
             "            Expr::Cast { expr, .. } => self.binding_of(expr),")],
     "follow: an offset from a buffer is not the buffer"),
    ("F6", [(CO, "        (Binding::Buffer(x), Binding::Buffer(y)) => Binding::Buffer(x.union(y).cloned().collect()),",
             "        (Binding::Buffer(x), Binding::Buffer(_)) => Binding::Buffer(x.clone()),")],
     "follow: a buffer chosen by a branch is only the first path's"),
    ("F8", [(CO, "        || (a == MAY_ALIAS && class(b) != Class::Global)\n        || (b == MAY_ALIAS && class(a) != Class::Global)",
             "        || (a == MAY_ALIAS && false)\n        || (b == MAY_ALIAS && false)")],
     "follow: an address the check cannot name meets no buffer"),
    ("F9", [(CO, "                None if self.typed_param(name) => Some(one(name.clone())),",
             "                None if self.typed_param(name) && false => Some(one(name.clone())),")],
     "follow: a typed parameter is not a buffer (its races are not refused)"),
    # --- accesses
    ("A1", [(CO, "            if other.line != access.line && other.write != access.write && keys_meet(&other.key, &access.key) {",
             "            if other.write != access.write && keys_meet(&other.key, &access.key) {")],
     "access: a read and a write on one line are a pair"),
    ("A2", [(CO, "            if other.line != access.line && other.write != access.write && keys_meet(&other.key, &access.key) {",
             "            if other.line != access.line && (other.write || access.write) && keys_meet(&other.key, &access.key) {")],
     "access: two writes are a pair"),
    ("A3", [(CO, '    "atomic_add",\n', "")],
     "access: atomic_add is not a write"),
    ("A4", [(CO, '            Expr::Path { namespace, member, .. } => format!("{namespace}::{member}"),\n', "")],
     "access: GlobalMemory::store_v4 and BlockTile::store are not writes"),
    ("A5", [(CO, "                self.access(&args[0], false);\n                self.access(&args[1], true);",
             "                self.access(&args[0], false);\n                self.access(&args[1], false);")],
     "access: cp_async's destination is not a write"),
    ("A6", [(CO, "                self.collect(target, false);\n                self.collect(value, false);\n                self.collect(target, true);",
             "                self.collect(target, false);\n                self.collect(value, false);")],
     "access: a compound assignment is a read only"),
    ("A7", [(CO, "            n if FIRST_ARG_WRITERS.contains(&n) && !args.is_empty() => {\n                self.access(&args[0], true);\n                for arg in &args[1..] {\n                    self.access(arg, false);\n                }",
             "            n if FIRST_ARG_WRITERS.contains(&n) && !args.is_empty() => {\n                self.access(&args[0], true);")],
     "access: a stored value is not read"),
    ("A8", [(CO, "                    self.collect(&arm.body, false);\n", "")],
     "access: a match arm is not walked"),
    # --- control flow
    ("C1", [(CO, "            self.state.open = Some(BTreeSet::new());\n        }\n    }",
             "        }\n    }")],
     "flow: a barrier orders nothing"),
    ("C2", [(CO, "            let next = join(entry.clone(), self.state.clone());\n            if next == head {",
             "            let next = head.clone();\n            if next == head {")],
     "flow: a loop body is walked once (the old walk)"),
    ("C3", [(CO, "            state.bindings.retain(|name, _| self.state.bindings.contains_key(name));\n            self.state = join(self.state.clone(), state);",
             "            state.bindings.retain(|name, _| self.state.bindings.contains_key(name));\n            let _ = state;")],
     "flow: a break's state does not reach the loop's end"),
    ("C4", [(CO, "                    self.collect(value, false);\n                }\n                self.state.open = None;",
             "                    self.collect(value, false);\n                }")],
     "flow: a return does not end its path"),
    ("C5", [(CO, "                self.state = join(after_then, self.state.clone());",
             "                let _ = after_then;")],
     "flow: an if's `then` side is dropped at the join"),
    ("C6", [(CO, "                self.state = join(after_then, self.state.clone());",
             "                self.state = after_then;")],
     "flow: an if's `else` side (or the path with no else) is dropped at the join"),
    ("C7", [(CO, "        if self.state.open.is_none() {\n            return; // no path reaches it\n        }",
             "        if self.state.open.is_none() {\n            self.state.open = Some(BTreeSet::new());\n        }")],
     "flow: a statement no path reaches is walked from an empty state"),
    ("C8", [(CO, "                self.bind(loop_var, Binding::Local, true);\n", "")],
     "flow: a for loop's variable does not hide a buffer of its name"),
    # --- redundant barriers
    ("R1", [(CO, "                if without.converged && !without.crossing {",
             "                if without.converged {")],
     "redundant: a barrier after reads is redundant even when a write follows (the old rule)"),
    ("R2", [(CO, "            if !wrote {\n                let without = Analyzer::run(self, kernel, Some(at));",
             "            if !wrote || true {\n                let without = Analyzer::run(self, kernel, Some(at));")],
     "redundant: a barrier after a write can be redundant"),
    ("R3", [(CO, "                self.crossing |= self.crossed.contains(other);\n", "")],
     "redundant: nothing ever crosses the ignored barrier"),
    ("R4", [(CO, "            let wrote = open.iter().any(|access| access.write);",
             "            let wrote = open.iter().any(|access| access.write) && false;")],
     "redundant: no barrier has a write open at it"),
    # --- messages
    ("M1", [(CO, "        parent[a.max(b)] = a.min(b);", "        let _ = (a, b);")],
     "message: one message per pair, not per group"),
    ("M2", [(CO, "                    (!refused(pair), r.line, r.col, w.key != r.key, w.line, w.col, w.key.clone())",
             "                    (!refused(pair), w.line, w.col, r.line, r.col, w.key != r.key, w.key.clone())")],
     "message: the representative pair is the earliest write's"),
    ("M3", [(CO, "            let warning = if !untracked && class(&read.key) == Class::Global {",
             "            let warning = if !untracked && class(&read.key) == Class::Global && false {")],
     "message: a global buffer's warning says shared memory"),
    ("M4", [(CO, "            println!(\"    [Warning] {}\", warning);\n            self.warnings.push(warning);\n        }\n\n        for line in redundant {",
             "            println!(\"    [Warning] {}\", warning);\n        }\n\n        for line in redundant {")],
     "message: a hazard warning is printed but not kept in the checker's warnings"),
    # --- LLVM fields of values
    ("L1", [(LE, "                    } else if member == \"tag\" {\n                        // An enum with no payload is stored as its tag, an",
             "                    } else if member == \"tag\" && false {\n                        // An enum with no payload is stored as its tag, an")],
     "llvm: e.tag of a payload-less enum variable is a getelementptr into %E again"),
    ("L2", [(LE, "            if member == \"tag\" && !has_data {\n                return value.to_string(); // an enum with no payload is its tag",
             "            if member == \"tag\" && !has_data && false {\n                return value.to_string(); // an enum with no payload is its tag")],
     "llvm: the tag of a payload-less enum value is an extractvalue of an i32"),
    ("L3", [(LE, "            if self.enums.get(ast.as_str()) == Some(&false) {",
             "            if self.enums.get(ast.as_str()) == Some(&false) && false {")],
     "llvm: a call returning a payload-less enum is not a value with a tag"),
    ("L4", [(LE, "            Expr::MemberAccess { base, member, .. } if self.aggregate_value_type(base).is_some() => {",
             "            Expr::MemberAccess { base, member, .. } if self.aggregate_value_type(base).is_some() && false => {")],
     "llvm: a field of a value is addressed again"),
    ("L5", [(LE, "        writeln!(&mut self.output, \"  {} = extractvalue {} {}, {}\", tmp, agg_ty, value, index).unwrap();",
             "        writeln!(&mut self.output, \"  {} = extractvalue {} {}, {}\", tmp, agg_ty, value, index.saturating_sub(1)).unwrap();")],
     "llvm: a struct value's field is read at the index before"),
    ("L6", [(LE, "                writeln!(&mut self.output, \"  {} = extractvalue {} {}, 0\", tmp, agg_ty, value).unwrap();",
             "                writeln!(&mut self.output, \"  {} = extractvalue {} {}, 1, 0\", tmp, agg_ty, value).unwrap();")],
     "llvm: a payload enum value's tag is read from its payload"),
    ("L7", [(LE, "        (self.structs.contains_key(named) || self.enums.contains_key(named)).then(|| format!(\"%{}\", named))",
             "        (false && (self.structs.contains_key(named) || self.enums.contains_key(named))).then(|| format!(\"%{}\", named))")],
     "llvm: a call returning a reference is loaded once more again"),
    ("L9", [(LE, "                if !self.infer_ast_type(root).starts_with('&') {\n                    self.emit_errors.push(format!(",
             "                if !self.infer_ast_type(root).starts_with('&') && false {\n                    self.emit_errors.push(format!(")],
     "llvm: a payload read from a value is not refused (clang refuses its IR)"),
    ("L10", [(LE, "            Expr::StructLit { name, .. } if self.structs.contains_key(name) => format!(\"%{}\", name),\n", "")],
     "llvm: a struct literal has no struct type"),
    ("L11", [(LE, "        let owner_ty = self.reference_call_type(owner).unwrap_or_else(|| self.infer_struct_type(owner));",
              "        let owner_ty = self.infer_struct_type(owner);")],
     "llvm: a payload read through a call returning a reference is not seen as one"),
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

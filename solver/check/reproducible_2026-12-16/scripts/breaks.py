#!/usr/bin/env python3
"""Deliberate breaks of the Stage 6 code (@reproducible and the run record), one at a time.

Usage: breaks.py TREE OUT_DIR [--check] [ID ...]

TREE is a copy of the Y source tree with its own target folder. Each break
replaces one or more pieces of text, rebuilds, runs the test files in TESTS
(and the library's mini_json unit tests for a break of src/mini_json.rs),
writes the original text back (a fresh write, so the next build sees it), and
records whether a test failed. A break that does not build is listed as such.
Each run has a time limit; a run past it counts as caught only if a test had
already failed. Results go to OUT_DIR/results.json and OUT_DIR/log.txt.
--check only checks that every text to replace occurs exactly once.
"""
import json
import os
import subprocess
import sys
import time

RP = "src/reproducible.rs"
RR = "src/run_record.rs"
LX = "src/llvm_emitter.rs"
PX = "src/ptx_emitter.rs"
MJ = "src/mini_json.rs"
BR = "build.rs"
MN = "src/main.rs"
CX = "src/cpu_emitter.rs"
NX = "src/native_emitter.rs"
PA = "src/parser.rs"

TESTS = ["reproducible", "zero_drift_grid_sum", "ptx_let_bound_rounding", "ptx_target_features"]

BREAKS = [
    # ── what @reproducible code may contain (src/reproducible.rs) ──
    ("RP1", [(RP, '        "thread_idx" | "thread_id" | "thread_idx_x"', '        "thread_idx" | "thread_id" | "thread_idx_x_" ')],
     "rules: thread_idx_x is no longer named as launch-shape dependent (still refused as unknown)"),
    ("RP2", [(RP, "        let ok = matches!(index, Expr::Ident(n, _) if self.lookup(n).is_some_and(|l| l.tid));",
              "        let ok = true || matches!(index, Expr::Ident(n, _) if self.lookup(n).is_some_and(|l| l.tid));")],
     "rules: a buffer the kernel writes may be indexed by anything"),
    ("RP3", [(RP, "                if l.fixed {\n                    self.err(line, format!(\"`{n}` is assigned;",
              "                if false && l.fixed {\n                    self.err(line, format!(\"`{n}` is assigned;")],
     "rules: a thread index, loop variable or @min_len parameter may be assigned"),
    ("RP4", [(RP, "            if &c == *n {\n                errors.push(format!(", "            if &c == *n && false {\n                errors.push(format!(")],
     "rules: recursion is not refused"),
    ("RP5", [(RP, "                if self.facts.as_ref().is_some_and(|f| f.drift.contains(b)) {\n                    self.err(line, format!(\"`{b}` is drift_add_to's; nothing else stores to it\"));",
              "                if false {\n                    self.err(line, format!(\"`{b}` is drift_add_to's; nothing else stores to it\"));")],
     "rules: a drift_add_to buffer may also be stored to"),
    ("RP6", [(RP, "                if written {\n                    self.check_own_index(b, index, line, \"read\");",
              "                if false && written {\n                    self.check_own_index(b, index, line, \"read\");")],
     "rules: a buffer the kernel writes may be read at another thread's index"),
    ("RP7", [(RP, "            V::FloatLit(_) => {\n                self.err(line, format!(\"{what} is a float literal on its own; give it a type, F32 or F64\"));\n                None",
              "            V::FloatLit(_) => {\n                Some(Ty::Float(Fw::F64))")],
     "rules: a float literal on its own is taken as an F64"),
    ("RP8", [(RP, "                if self.kernel || !self.may_print {", "                if self.kernel {")],
     "rules: a function a kernel calls may print"),
    ("RP9", [(RP, "                (V::Float(_) , V::Float(_)) => {}", "                (V::Float(_) , V::Float(_)) => {}")],
     "placeholder (removed below)"),
    ("RP10", [(RP, "                    if a != b {\n                        self.err(line, format!(\"`{ops}` of an F32 and an F64; convert one with `as`\"));\n                        return V::Bad;\n                    }",
               "                    let _ = b;")],
     "rules: an F32 and an F64 in one operation are accepted"),
    ("RP11", [(RP, "            if int(l) || int(r) {\n                self.err(line, format!(\"`{ops}` of an integer and a float;",
               "            if false && (int(l) || int(r)) {\n                self.err(line, format!(\"`{ops}` of an integer and a float;")],
     "rules: an integer and a float in one operation are accepted"),
    ("RP12", [(RP, "pub const MAX_MIN_LEN: i64 = 1 << 48;", "pub const MAX_MIN_LEN: i64 = 1 << 62;")],
     "rules: @min_len up to 2^62 (a length times 8 overflows)"),
    ("RP13", [(RP, "        if is_tid && !matches!(t, Ty::Int(IntTy { bits: 32 | 64, signed: true })) {",
               "        if false && is_tid && !matches!(t, Ty::Int(IntTy { bits: 32 | 64, signed: true })) {")],
     "rules: a thread index may be held in any integer type"),
    ("RP14", [(RP, "    in_modules(&prog.items, &mut errors);\n", "")],
     "rules: @reproducible inside a module is not refused"),
    ("RP15", [(RP, "                    Some(Expr::IntLit(v, _)) if (0..=MAX_MIN_LEN).contains(v) => {}",
               "                    Some(Expr::IntLit(_, _)) => {}")],
     "rules: any literal @min_len is accepted"),
    ("RP16", [(RP, "        if !matches!(t, IntTy { bits: 32 | 64, signed: true }) {\n                    self.err(line, format!(\"the loop counts in {}",
               "        if false {\n                    self.err(line, format!(\"the loop counts in {}")],
     "rules: a loop may count in any integer type"),

    # ── the LLVM reader (check_llvm) ──
    ("RL1", [(RP, '    const FLAGS: &[&str] = &["fast", "contract", "reassoc", "afn", "nnan", "ninf", "nsz", "arcp"];',
              '    const FLAGS: &[&str] = &["nnan", "ninf", "nsz", "arcp"];')],
     "LLVM reader: fast, contract, reassoc and afn pass"),
    ("RL2", [(RP, '            let ok = callee.starts_with("__y_")\n', '            let ok = true || callee.starts_with("__y_")\n')],
     "LLVM reader: any callee passes"),
    ("RL3", [(RP, '        "ret", "call", "unreachable", "phi", "switch", "freeze", "ptrtoint", "inttoptr",\n    ];',
              '        "ret", "call", "unreachable", "phi", "switch", "freeze", "ptrtoint", "inttoptr", "frem", "atomicrmw",\n    ];')],
     "LLVM reader: frem and atomicrmw pass"),
    ("RL4", [(RP, '            if rhs.contains(" asm ") {\n                return bad(line, "inline assembly");\n            }', "")],
     "LLVM reader: inline assembly passes"),

    # ── the PTX reader (check_ptx) ──
    ("RQ1", [(RP, '        if let Some(q) = parts.iter().find(|p| matches!(**p, "approx" | "ftz" | "sat" | "full" | "relu")) {',
              '        if let Some(q) = parts.iter().find(|p| matches!(**p, "sat" | "relu")) {')],
     "PTX reader: .approx, .ftz and .full pass"),
    ("RQ2", [(RP, '            "add" | "sub" | "mul" | "div" if float => parts.len() == 3 && parts[1] == "rn",',
              '            "add" | "sub" | "mul" | "div" if float => true,')],
     "PTX reader: float add/sub/mul/div without .rn pass"),
    ("RQ3", [(RP, '            | "bfi" | "brev" => !float,', '            | "bfi" | "brev" => true,')],
     "PTX reader: float mad, min, max and abs pass"),
    ("RQ4", [(RP, '        "%clock", "%globaltimer", "%smid", "%nsmid",', '        "%globaltimer_", "%smid", "%nsmid",')],
     "PTX reader: %clock and %globaltimer pass"),
    ("RQ5", [(RP, '            "ld" => matches!(parts.get(1), Some(&"param") | Some(&"global"))',
              '            "ld" => true || matches!(parts.get(1), Some(&"param") | Some(&"global"))')],
     "PTX reader: ld.shared and ld.local pass"),
    ("RQ6", [(RP, '            "atom" | "red" => !float && parts.get(1) == Some(&"global") && parts.get(2) == Some(&"add"),',
              '            "atom" | "red" => true,')],
     "PTX reader: every atomic passes"),
    ("RQ7", [(RP, "                !callee.starts_with('(') && callee.split(',').next().is_some_and(|c| c.trim().starts_with(\"__y_stop\"))",
              "                true")],
     "PTX reader: any call passes"),
    ("RQ8", [(RP, '            "fma"', '            "fma"')], "placeholder (removed below)"),

    # ── the LLVM backend (src/llvm_emitter.rs) ──
    ("LX1", [(LX, "            if (lit(left) && r_ty == \"float\") || (lit(right) && l_ty == \"float\") {\n                return \"float\".into();",
              "            if false && ((lit(left) && r_ty == \"float\") || (lit(right) && l_ty == \"float\")) {\n                return \"float\".into();")],
     "LLVM: an F32 operation beside a literal runs in F64"),
    ("LX2", [(LX, "                    if self.in_reproducible && (ret_type == \"float\" || ret_type == \"double\") {\n                        coerced = self.emit_canonical_nan(&coerced, ret_type);",
              "                    if false && self.in_reproducible && (ret_type == \"float\" || ret_type == \"double\") {\n                        coerced = self.emit_canonical_nan(&coerced, ret_type);")],
     "LLVM: a returned NaN keeps its bits"),
    ("LX3", [(LX, "        let v = if self.in_reproducible && fk == 'f' { self.emit_canonical_nan(&v, fty) } else { v };",
              "        let v = if false && self.in_reproducible && fk == 'f' { self.emit_canonical_nan(&v, fty) } else { v };")],
     "LLVM: f32_to_bits/f64_to_bits of a NaN keeps its bits"),
    ("LX4", [(LX, '            ("i32", "2147483647", "2139095040", "2143289344")', '            ("i32", "2147483647", "2139095040", "2143289345")')],
     "LLVM: the F32 NaN is 0x7FC00001"),
    ("LX5", [(LX, '            ("i64", "9223372036854775807", "9218868437227405312", "9221120237041090560")',
              '            ("i64", "9223372036854775807", "9218868437227405311", "9221120237041090560")')],
     "LLVM: F64 infinity counts as a NaN"),
    ("LX6", [(LX, "            writeln!(&mut self.output, \"  call void @__y_rp_check_fpenv(i32 {})\", f.span.line).unwrap();",
              "            let _ = f.span.line;")],
     "LLVM: MXCSR is not checked"),
    ("LX7", [(LX, "  %b = and i32 %v, 57408\n  %bad = icmp ne i32 %b, 0\n  br i1 %bad, label %stop, label %ok\nstop:\n  call void @__y_rp_fpenv_stop",
              "  %b = and i32 %v, 32768\n  %bad = icmp ne i32 %b, 0\n  br i1 %bad, label %stop, label %ok\nstop:\n  call void @__y_rp_fpenv_stop")],
     "LLVM: MXCSR check sees FTZ only (not DAZ or the rounding mode)"),
    ("LX8", [(LX, "            if let Err(e) = crate::reproducible::check_llvm(&f.name, &text, &self.reproducible_fns) {\n                self.emit_errors.push(e);\n            }",
              "            let _ = (&text, crate::reproducible::check_llvm as fn(&str, &str, &std::collections::HashSet<String>) -> Result<(), String>);")],
     "LLVM: the emitted code is not read back"),
    ("LX9", [(LX, "                if k.reproducible.is_some() {\n                    self.emit_errors.push(format!(\n                        \"Line {}: kernel `{}` is @reproducible; it runs on the GPU",
              "                if false {\n                    self.emit_errors.push(format!(\n                        \"Line {}: kernel `{}` is @reproducible; it runs on the GPU")],
     "LLVM: a @reproducible kernel is not refused"),
    ("LX10", [(LX, "        self.emit_errors.extend(crate::reproducible::check(prog));\n", "")],
      "LLVM: the rules are not checked"),
    ("LX11", [(LX, "        self.in_reproducible = source.reproducible.is_some() && self.current_impl_target.is_none();",
               "        self.in_reproducible = false && source.reproducible.is_some();")],
      "LLVM: no function is emitted as @reproducible"),

    # ── the PTX backend (src/ptx_emitter.rs) ──
    ("PX1", [(PX, '            BinaryOp::Add if self.rp_float && ty.is_float() => format!("add.rn.{}", ty.arith()),\n', "")],
     "PTX: F32/F64 add without .rn under @reproducible"),
    ("PX2", [(PX, '            BinaryOp::Div if self.rp_float && ty.is_float() => format!("div.rn.{}", ty.arith()),\n', "")],
     "PTX: float division by the backend's default (div.approx/div.full for F32) under @reproducible"),
    ("PX3", [(PX, "        if !matches!(op, BinaryOp::Add | BinaryOp::Sub) || self.rp_float {\n            return None;",
              "        if !matches!(op, BinaryOp::Add | BinaryOp::Sub) {\n            return None;")],
     "PTX: a * b + c fused into one fma under @reproducible"),
    ("PX4", [(PX, "                        if self.rp_kernel && elem.is_float() && v.starts_with('%') {\n                            v = self.emit_canonical_nan(&v, elem);",
              "                        if false && self.rp_kernel && elem.is_float() && v.starts_with('%') {\n                            v = self.emit_canonical_nan(&v, elem);")],
     "PTX: a stored NaN keeps its bits"),
    ("PX5", [(PX, "                    let v = if t.is_float() { self.emit_canonical_nan(&v, t) } else { v };\n                    writeln!(&mut self.ptx_buffer, \"    mov.{} {}, {};\", t.reg_mem(), r, v).unwrap();\n                }\n                writeln!(&mut self.ptx_buffer, \"    bra {end};\").unwrap();",
              "                    let v = if false && t.is_float() { self.emit_canonical_nan(&v, t) } else { v };\n                    writeln!(&mut self.ptx_buffer, \"    mov.{} {}, {};\", t.reg_mem(), r, v).unwrap();\n                }\n                writeln!(&mut self.ptx_buffer, \"    bra {end};\").unwrap();")],
     "PTX: an inlined function's returned NaN keeps its bits"),
    ("PX6", [(PX, "        let v = if self.rp_float && from_ty.is_float() { self.emit_canonical_nan(&v, from_ty) } else { v };",
              "        let v = if false && self.rp_float && from_ty.is_float() { self.emit_canonical_nan(&v, from_ty) } else { v };")],
     "PTX: f32_to_bits of a NaN keeps its bits"),
    ("PX7", [(PX, '            ScalarTy::F32 => ("f32", "0f7FC00000"),', '            ScalarTy::F32 => ("f32", "0fFFC00000"),')],
     "PTX: the F32 NaN has its sign bit set"),
    ("PX8", [(PX, '"    setp.nan.{sfx} {p}, {v}, {v};\\n    selp.{sfx} {out}, {nan}, {v}, {p};"',
              '"    setp.num.{sfx} {p}, {v}, {v};\\n    selp.{sfx} {out}, {nan}, {v}, {p};"')],
     "PTX: every number, not every NaN, becomes the NaN"),
    ("PX9", [(PX, '            BinaryOp::NotEq if ty.is_float() => Some("neu"),\n', "")],
     "PTX: float != is the ordered setp.ne (false for a NaN)"),
    ("PX10", [(PX, '        b(self, format!("setp.ne.u32 {flat}, {sum}, 4;"));', '        b(self, format!("setp.gt.u32 {flat}, {sum}, 6;"));')],
      "PTX: a launch with y or z of 2 passes the launch check"),
    ("PX11", [(PX, '        b(self, format!("setp.gt.u64 {many}, {threads}, 2147483648;"));', '        b(self, format!("setp.gt.u64 {many}, {threads}, 4294967296;"));')],
      "PTX: up to 2^32 threads pass the launch check (global_thread_id wraps)"),
    ("PX12", [(PX, '        writeln!(&mut self.ptx_buffer, "    setp.ge.u64 {out}, {i64}, {len};\\n    @!{out} bra {ok};").unwrap();',
               '        writeln!(&mut self.ptx_buffer, "    setp.gt.u64 {out}, {i64}, {len};\\n    @!{out} bra {ok};").unwrap();')],
      "PTX: the index equal to @min_len passes"),
    ("PX13", [(PX, '        writeln!(&mut self.ptx_buffer, "    setp.ge.u64 {out}, {i64}, {len};\\n    @!{out} bra {ok};").unwrap();',
               '        writeln!(&mut self.ptx_buffer, "    setp.ge.s64 {out}, {i64}, {len};\\n    @!{out} bra {ok};").unwrap();')],
      "PTX: the index compared signed (a negative index passes)"),
    ("PX14", [(PX, '                    b(self, format!("setp.gt.u64 {big}, {r64}, 281474976710656;"));',
               '                    b(self, format!("setp.gt.s64 {big}, {r64}, 281474976710656;"));')],
      "PTX: a negative @min_len parameter passes the length check"),
    ("PX15", [(PX, "                if !written.contains(&a.0) && !written.contains(&b_.0) {\n                    continue;\n                }",
               "                if true {\n                    continue;\n                }")],
      "PTX: buffers that share memory are not checked"),
    ("PX16", [(PX, "                if !written.contains(&a.0) && !written.contains(&b_.0) {\n                    continue;\n                }",
               "                if !written.contains(&a.0) || !written.contains(&b_.0) {\n                    continue;\n                }")],
      "PTX: an input sharing memory with an output passes (only two outputs are checked)"),
    ("PX17", [(PX, "                let costs = if self.rp_kernel { &no_costs } else { &self.drift_costs };",
               "                let costs = if false { &no_costs } else { &self.drift_costs };")],
      "PTX: the exact sum's representation chosen by this machine's measured costs"),
    ("PX18", [(PX, "        self.exact_float_lits = kernel.reproducible.is_some();\n        self.rp_buffers.clear();",
               "        self.exact_float_lits = false;\n        self.rp_buffers.clear();")],
      "PTX: a @reproducible kernel's F32 literals written in decimal for ptxas to round"),
    ("PX19", [(PX, "        let prev_float = std::mem::replace(&mut self.rp_float, true);\n        let prev_lits = std::mem::replace(&mut self.exact_float_lits, true);\n        let prev_ret = self.inline_ret.replace((ret.clone(), end.clone()));",
               "        let prev_float = std::mem::replace(&mut self.rp_float, self.rp_float);\n        let prev_lits = std::mem::replace(&mut self.exact_float_lits, true);\n        let prev_ret = self.inline_ret.replace((ret.clone(), end.clone()));")],
      "PTX: an inlined @reproducible function keeps the calling kernel's float rules"),
    ("PX20", [(PX, "        self.check_reproducible_code(prog);\n", "")],
      "PTX: the emitted code is not read back"),
    ("PX21", [(PX, "            mov.u32 {r}, {sreg};", "            mov.u32 {r}, {sreg};")], "placeholder (removed below)"),
    ("PX22", [(PX, '            "__y_fmt_index" => string("Y: line %d: index %lld of `%s` is outside 0 to %lld\\n"),',
               '            "__y_fmt_index" => string("Y: line %d: index %lld of `%s` is outside 1 to %lld\\n"),')],
      "PTX: the index stop's message says 1 to N"),
    ("PX23", [(PX, '        let rp_refused = !rp_errors.is_empty();\n        self.emit_errors.extend(rp_errors);',
               '        let rp_refused = !rp_errors.is_empty();\n        let _ = rp_errors;')],
      "PTX: the rules' refusals are dropped (refused kernels are skipped without a word)"),
    ("PX24", [(PX, "            if *lit == 0 {\n                continue;\n            }\n            ends.push", "            ends.push")],
      "PTX: a buffer of literal length 0 is checked for sharing memory too"),
    ("PX25", [(PX, "            let (value, lit) = match ml {", "            let (value, lit): (String, Option<u64>) = match ml {")],
      "control: a type annotation only (changes nothing)"),

    # ── the run record (src/run_record.rs) ──
    ("RR1", [(RR, "        if have != want {\n            return Err(format!(\"cannot rerun: {rel} is not the file recorded",
              "        if have != want && false {\n            return Err(format!(\"cannot rerun: {rel} is not the file recorded")],
     "record: a changed source reruns"),
    ("RR2", [(RR, "                if have != want {\n                    return Err(format!(\"cannot rerun: {f}, the input of `{param}`",
              "                if have != want && false {\n                    return Err(format!(\"cannot rerun: {f}, the input of `{param}`")],
     "record: a changed input reruns"),
    ("RR3", [(RR, "        if g(\"stdout_sha256\") != now.stdout_sha256 || g(\"stdout_bytes\") != now.stdout_bytes.to_string() {",
              "        if g(\"stdout_bytes\") != now.stdout_bytes.to_string() {")],
     "record: a host run's output compared by length only"),
    ("RR4", [(RR, "        if g(\"exit\") != now.exit {", "        if false {")],
     "record: a host run's exit status not compared"),
    ("RR5", [(RR, "                Some(r) if &r.1 == h && r.2 == n.to_string() => {}", "                Some(r) if r.2 == n.to_string() => {}")],
     "record: a kernel's output buffers compared by length only"),
    ("RR6", [(RR, "        if was != now.stopped {", "        if was.is_empty() && !now.stopped.is_empty() {")],
     "record: a recorded stop that does not happen now is the same"),
    ("RR7", [(RR, "        let new_block = o.block.unwrap_or(block);", "        let new_block = block;")],
     "record: --block on a rerun is ignored"),
    ("RR8", [(RR, "        let new_backend = o.backend.unwrap_or(backend);", "        let new_backend = backend;")],
     "record: --jit/--native on a rerun is ignored"),
    ("RR9", [(RR, "        Ok(2)\n    }\n}", "        Ok(0)\n    }\n}")],
     "record: a rerun that differs exits 0"),
    ("RR10", [(RR, "        if (count as i128) < need {", "        if (count as i128) < need && false {")],
      "record: a buffer shorter than its @min_len is accepted"),
    ("RR11", [(RR, "            Some(Arg::Zeros { .. }) => {}\n            _ => return Err(format!(\"`{acc}` is drift_add_to's accumulator",
               "            Some(_) => {}\n            _ => return Err(format!(\"`{acc}` is drift_add_to's accumulator")],
      "record: drift_add_to's accumulator may start from a file"),
    ("RR12", [(RR, "    let common = bc.iter().zip(&pc).take_while(|(x, y)| x == y).count();",
               "    let common = 0;")],
      "record: paths written from the root (absolute)"),
    ("RR13", [(RR, "    m.push((\"glibc\".into(), glibc));\n", "    m.push((\"glibc\".into(), glibc));\n    m.push((\"host\".into(), std::fs::read_to_string(\"/proc/sys/kernel/hostname\").unwrap_or_default().trim().to_string()));\n")],
      "record: the machine's name is recorded"),
    ("RR14", [(RR, "        if e.ends_with(\"(CUresult 710)\") {", "        if !e.is_empty() {")],
      "record: every launch failure is recorded as a stop"),
    ("RR15", [(RR, "        let mut q = match y::run_record::QuietStdout::begin()", "        let mut q = match y::run_record::QuietStdout::begin()")],
      "placeholder (removed below)"),
    ("RR16", [(RR, "                .env(CHILD_ENV, \"jit\")\n", "")],
      "record: the --jit child's compiler output is not held back"),
    ("RR17", [(RR, "                    return Err(format!(\"the @min_len of `{name}` is `{n}`, which is not given a number\"));",
               "                    return Err(format!(\"the @min_len of `{name}` is `{n}`, which is not given a number\"));")],
      "placeholder (removed below)"),
    ("RR18", [(RR, "    let in_dir = |name: &str| dir.join(name);", "    let in_dir = |name: &str| PathBuf::from(name);")],
      "record: the launch child reads its files from the current folder"),

    # ── the CLI and the other backends ──
    ("MN1", [(MN, "            if let Some(site) = y::reproducible::first_use(&ast) {\n                log_error!(\"{}\", y::reproducible::backend_refusal(flag, &site));\n                exit(1);\n            }\n", "")],
     "CLI: --emit-coprocessor, --emit-zk-ptx and --target=r1cs accept @reproducible"),
    ("CX1", [(CX, "        if let Some(site) = crate::reproducible::first_use(prog) {\n            self.emit_errors.push(crate::reproducible::backend_refusal(\"--emit-cpu\", &site));\n        }\n", "")],
     "--emit-cpu accepts @reproducible"),
    ("NX1", [(NX, "        if let Some(site) = crate::reproducible::first_use(prog) {\n            self.emit_errors.push(crate::reproducible::backend_refusal(\"--emit-native\", &site));\n        }\n", "")],
     "--emit-native accepts @reproducible"),
    ("PA1", [(PA, "            if self.check(TokenKind::AtReproducible) {\n                return Err(format!(\"Line {}: `@reproducible` is given twice\", at.line));\n            }\n", "")],
     "parser: @reproducible given twice is accepted"),
    ("PA2", [(PA, "            let mut f = f?;\n            f.reproducible = reproducible;", "            let f = f?;\n            let _ = reproducible;")],
     "parser: @reproducible on a function with other attributes (@safe, @unsafe, ...) is dropped"),
    ("PA3", [(PA, "            let mut f = self.parse_func_decl(true, false, false, false, false, false, None)?;\n            f.reproducible = reproducible;",
              "            let f = self.parse_func_decl(true, false, false, false, false, false, None)?;\n            let _ = reproducible;")],
     "parser: @reproducible on a plain fn is dropped"),

    # ── the JSON reader and the build script ──
    ("MJ1", [(MJ, "                _ => out.push(c),\n", "                _ => out.extend_from_slice((c as char).encode_utf8(&mut [0u8; 4]).as_bytes()),\n")],
     "JSON: each byte of a non-ASCII character read as a character of its own"),
    ("MJ2", [(MJ, "                        b'u' => {\n                            let hi = self.hex4()?;", "                        b'w' => {\n                            let hi = self.hex4()?;")],
     "JSON: \\u escapes read as the letter u"),
    ("BR1", [(BR, '        Some(s) => if s.is_empty() { "no" } else { "yes" },', '        Some(_) => "no",')],
     "build.rs: the sources always said not to differ from the commit"),

    # ── added on 2026-12-19, after the first run ──
    # PX19 as first written did not build (a borrow); this is the same break.
    ("PX19b", [(PX, "        let prev_float = std::mem::replace(&mut self.rp_float, true);",
                "        let prev_float = self.rp_float;")],
     "PTX: an inlined @reproducible function keeps the calling kernel's float rules"),
    # One thread reports a launch-wide failure (emit_rp_others_leave).
    ("FT1", [(PX, '        writeln!(&mut self.ptx_buffer, "    @{other} exit;").unwrap();', "        let _ = &other;")],
     "PTX: every thread prints and stops on a launch-wide failure"),
    ("FT2", [(PX, '        writeln!(&mut self.ptx_buffer, "    setp.ne.u32 {other}, {}, 0;", ids[0]).unwrap();',
              '        writeln!(&mut self.ptx_buffer, "    setp.eq.u32 {other}, {}, 0;", ids[0]).unwrap();')],
     "PTX: the first thread leaves and every other thread reports"),
    ("FT3", [(PX, "        for r in &ids[1..] {", "        for r in &ids[1..1] {")],
     "PTX: only %tid.x picks the reporting thread (several report in a 2-D launch)"),
    ("FT4", [(PX, '        self.emit_rp_others_leave();\n        self.emit_runtime_call("__y_stop_launch"', '        self.emit_runtime_call("__y_stop_launch"')],
     "PTX: every thread reports a launch that is not one-dimensional"),
    # The @ZeroDrift checks of a @reproducible kernel are Y stops.
    ("DS1", [(PX, '    fn emit_drift_trap(&mut self, pred: &str, stop: &str) {\n        if !self.rp_kernel {',
              '    fn emit_drift_trap(&mut self, pred: &str, stop: &str) {\n        if true {')],
     "PTX: the @ZeroDrift checks of a @reproducible kernel are a bare trap again"),
    ("DS2", [(PX, "        let prev_line = std::mem::replace(&mut self.rp_line, stmt.span().line);",
              "        let prev_line = std::mem::replace(&mut self.rp_line, 0);")],
     "PTX: a @ZeroDrift stop names line 0"),
    ("DS3", [(PX, '        self.emit_drift_trap(&stale, "__y_stop_drift_acc");', '        self.emit_drift_trap(&stale, "__y_stop_drift");')],
     "PTX: an accumulator that was not zero gives the out-of-range message"),
    ("DS4", [(PX, '        self.emit_drift_trap(&wide_total, "__y_stop_drift");', "        let _ = &wide_total;")],
     "PTX: a total wider than 64 bits is not checked"),
    ("RQ8", [(RP, '            | "ret" | "exit" => true,', '            | "ret" | "exit" | "trap" => true,')],
     "PTX reader: trap passes"),
    ("DS1T", [(PX, '    fn emit_drift_trap(&mut self, pred: &str, stop: &str) {\n        if !self.rp_kernel {',
               '    fn emit_drift_trap(&mut self, pred: &str, stop: &str) {\n        if true {'),
              (RP, '            | "ret" | "exit" => true,', '            | "ret" | "exit" | "trap" => true,')],
     "PTX: the @ZeroDrift checks are a bare trap and the reader lets trap pass (DS1 and RQ8 together)"),
    # A module that can stop declares PTX ISA 6.4 at least (`.noreturn`).
    ("VR1", [(PX, '            self.require_ptx_version("6.4");\n', "            let _ = 0;\n")],
     "PTX: a module that can stop keeps its card's floor (6.3 on sm_75: ptxas refuses `.noreturn`)"),
    ("VR2", [(PX, '            self.require_ptx_version("6.4");\n', '            self.require_ptx_version("6.3");\n')],
     "PTX: a module that can stop declares 6.3 at least"),
    ("VR3", [(PX, '            "sm_75" => ".version 6.3",', '            "sm_75" => ".version 6.4",')],
     "PTX: every sm_75 module declares 6.4, one that cannot stop too"),
    # A float literal is its F64, then that F64's nearest F32.
    ("LT1", [(PX, '                if self.exact_float_lits {\n                    val_str = format!("0f{:08X}", (*val as f32).to_bits());\n                }',
              '                if self.exact_float_lits {\n                    let mut f = *val as f32;\n                    let up = f32::from_bits(f.to_bits() + 1);\n'
              '                    if *val - f as f64 == up as f64 - *val {\n                        f = up;\n                    }\n'
              '                    val_str = format!("0f{:08X}", f.to_bits());\n                }')],
     "PTX: a @reproducible kernel's literal halfway between two F32s rounds up, not to the even one"),
    # A @reproducible float function: an entry that checks MXCSR and a body.
    ("SP1", [(LX, "        let callee = if self.in_reproducible && self.rp_split.contains(&func_name) {",
              "        let callee = if false && self.in_reproducible && self.rp_split.contains(&func_name) {")],
     "LLVM: @reproducible callers call the checking entry (one check per call again)"),
    ("SP2", [(LX, "        let callee = if self.in_reproducible && self.rp_split.contains(&func_name) {",
              "        let callee = if self.rp_split.contains(&func_name) {")],
     "LLVM: plain callers call the unchecked body too"),
    ("SP3", [(LX, '            writeln!(&mut self.output, "  call void @__y_rp_check_fpenv(i32 {})", f.span.line).unwrap();\n            if ret_type == "void" {',
              '            if ret_type == "void" {')],
     "LLVM: the entry does not check MXCSR"),
    ("SP4", [(RP, "\n                || callee.strip_suffix(\".rp\").is_some_and(|f| module_fns.contains(f));", ";")],
     "LLVM reader: a call of a body `NAME.rp` is refused"),
    ("SP5", [(RP, "                || callee.strip_suffix(\".rp\").is_some_and(|f| module_fns.contains(f));",
              "                || callee.ends_with(\".rp\");")],
     "LLVM reader: a call of any `NAME.rp` passes"),
    ("SP6", [(LX, "            if crate::reproducible::uses_floats(&f) && self.debug.is_none() {",
              "            if crate::reproducible::uses_floats(&f) {")],
     "LLVM: under -g the functions are split too"),
    ("SP7", [(LX, '        let body_linkage = if split { "internal " } else { linkage };', "        let body_linkage = linkage;")],
     "LLVM: the body `NAME.rp` is an external symbol"),
    # Run 5, after the H100 rerun: a fact recorded then and not now.
    ("NR1", [(RR, '            changed.push(format!("{k}: {v} -> (not recorded)"));', "")],
     "rerun: a fact recorded then and not now is left out of \"what differs\""),
]

# Placeholders kept the ids stable while the list was written; they are not breaks.
BREAKS = [b for b in BREAKS if not b[2].startswith("placeholder")]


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
    env = dict(os.environ)
    bad = 0
    for bid, edits, what in BREAKS:
        # Only the breaks asked for are checked (RP13's code was removed
        # after the first run: the check it broke could never fire alone).
        if only and bid not in only:
            continue
        for rel, old, new in edits:
            n = open(os.path.join(tree, rel)).read().count(old)
            if n != 1:
                print(f"{bid}: the text to break occurs {n} times in {rel}")
                bad += 1
            if old == new:
                print(f"{bid}: changes nothing")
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
            code, out = run(["cargo", "test", "--no-fail-fast"] + tests, tree, log, 1800, env)
            built = "error: could not compile" not in out
            fails = failed_tests(out)
            log.write("\n".join(l for l in out.splitlines()
                                if "FAILED" in l or "test result" in l or l.startswith("error")
                                or "Running tests/" in l or "panicked at" in l) + "\n")
            if MJ in originals and built:
                ucode, uout = run(["cargo", "test", "--lib", "mini_json"], tree, log, 1200, env)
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

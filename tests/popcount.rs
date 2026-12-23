//! `popcount_u32` and `popcount_u64`: the number of one bits, through every
//! backend that lowers them (PTX's `popc.b32` / `popc.b64` on the GPU, LLVM's
//! `llvm.ctpop` at -O0 and -O2 and through `--jit`, Rust's `count_ones` in
//! `--emit-cpu`), against Rust's `u32::count_ones` / `u64::count_ones`. The
//! result has the argument's type, so a 64-bit count is used at 64 bits: one
//! function shifts it left by 40, which a count left in 32 bits would lose.
//! Inputs are bit patterns at the edges (no bits, one bit at each end of
//! each half, all bits, alternating bits) and seeded pseudo-random words.
//! Backends that do not lower the calls refuse them by name.
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

/// (Y function, argument type, result type, body, model).
type Op = (&'static str, &'static str, &'static str, &'static str, fn(u64) -> u64);

const OPS: [Op; 4] = [
    ("c32", "U32", "U32", "popcount_u32(x)", |x| (x as u32).count_ones() as u64),
    ("c64", "U64", "U64", "popcount_u64(x)", |x| x.count_ones() as u64),
    // The count used at 64 bits: 2^40 times it does not fit 32.
    ("c64_wide", "U64", "U64", "popcount_u64(x) << 40", |x| (x.count_ones() as u64) << 40),
    // An expression as the operand, and the count in 32-bit arithmetic.
    ("c32_expr", "U32", "U32", "popcount_u32(x ^ (x >> 1)) * 3 + 1",
     |x| { let y = x as u32; (y ^ (y >> 1)).count_ones() as u64 * 3 + 1 }),
];

/// 1,024 words: the edge patterns, then xorshift64 from a fixed seed.
fn inputs() -> Vec<u64> {
    let mut v: Vec<u64> = vec![
        0, 1, 2, 3, u64::MAX, u64::MAX - 1, 1 << 63, (1 << 63) | 1, 1 << 31, 1 << 32,
        (1 << 32) - 1, (1 << 33) - 1, u32::MAX as u64 + 1, 0x8000_0000_8000_0000, 0x7FFF_FFFF_7FFF_FFFF,
        0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA, 0x0F0F_0F0F_0F0F_0F0F, 0xF0F0_F0F0_F0F0_F0F0,
        0x00FF_00FF_00FF_00FF, 0xFFFF_0000_FFFF_0000, 0x0000_FFFF_FFFF_0000, i64::MAX as u64,
        0xFFFF_FFFF_0000_0000, 0x0000_0000_FFFF_FFFE, 0x8000_0000_0000_0001, 0x0123_4567_89AB_CDEF,
    ];
    for i in 0..64 {
        v.push(1 << i);
        v.push(!(1u64 << i));
    }
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    while v.len() < 1024 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.push(s);
    }
    v
}

fn width(t: &str) -> usize {
    if t == "U32" { 4 } else { 8 }
}

fn mask(t: &str, x: u64) -> u64 {
    if t == "U32" { x as u32 as u64 } else { x }
}

fn y_source() -> String {
    let mut s = String::new();
    for (name, from, to, body, _) in OPS {
        writeln!(s, "fn {name}(x: {from}) -> {to} {{\n    return {body};\n}}").unwrap();
    }
    s.push_str("fn main() -> I32 {\n    return 0;\n}\n");
    s
}

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("popcount_{tag}"), pinned::SM_PINNED)
}

fn y(dir: &Path, file: &str, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(dir.join(file)).args(args)
        .current_dir(dir).output().expect("run Y");
    (out.status.success(),
     format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// Lines `<op> <input> <result>` (hex), checked against the model; every op
/// must appear once for every input.
fn check_results(what: &str, printed: &str) -> usize {
    let mut seen = 0;
    let mut wrong = Vec::new();
    for line in printed.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() != 3 {
            continue;
        }
        let Some((_, from, _, _, model)) = OPS.iter().find(|o| o.0 == p[0]) else { continue };
        let x = u64::from_str_radix(p[1], 16).unwrap();
        let got = u64::from_str_radix(p[2], 16).unwrap();
        let want = model(mask(from, x));
        if got != want {
            wrong.push(format!("{}({x:#x}) = {got:#x}, Rust gives {want:#x}", p[0]));
        }
        seen += 1;
    }
    let total = OPS.len() * inputs().len();
    assert_eq!(seen, total, "{what}: the harness printed {seen} of {total} results");
    assert!(wrong.is_empty(), "{what}: {} of {seen} differ:\n{}", wrong.len(),
            wrong.iter().take(20).cloned().collect::<Vec<_>>().join("\n"));
    seen
}

/// The text of one `.entry` of a PTX module.
fn body_of<'a>(ptx: &'a str, name: &str) -> &'a str {
    let start = ptx.find(&format!(".entry {name}(")).unwrap_or_else(|| panic!("no .entry {name} in:\n{ptx}"));
    let rest = &ptx[start..];
    let end = rest[1..].find(".entry ").map_or(rest.len(), |e| e + 1);
    &rest[..end]
}

#[test]
fn every_count_on_the_gpu_matches_rust() {
    let Some(ctx) = y::cuda_runtime::CudaContext::new() else {
        eprintln!("SKIP: no CUDA device, so the PTX population counts were not run");
        return;
    };
    let dir = scratch("ptx");
    let mut src = String::new();
    for (name, from, to, body, _) in OPS {
        writeln!(src, "kernel {name}(X: GlobalMemory<{from}>, Out: GlobalMemory<{to}>) {{\n    \
                       let i: I32 = thread_idx_x();\n    let x: {from} = X[i];\n    \
                       let r: {to} = {body};\n    Out[i] = r;\n}}").unwrap();
    }
    src.push_str("fn main() {}\n");
    std::fs::write(dir.join("pop.ysu"), &src).unwrap();
    let (ok, log) = y(&dir, "pop.ysu", &["--emit-ptx", "-o", "pop.ptx"]);
    assert!(ok, "--emit-ptx failed:\n{log}");
    let ptx = std::fs::read_to_string(dir.join("pop.ptx")).unwrap();
    // One instruction each, not the bit-twiddling sequence (whose multiply
    // by 0x0101... is what the built-in replaces).
    for (name, from, ..) in OPS {
        let body = body_of(&ptx, name);
        let want = if from == "U32" { "popc.b32" } else { "popc.b64" };
        assert_eq!(body.matches("popc.").count(), 1, "{name}: not one popc:\n{body}");
        assert!(body.contains(want), "{name}: no {want}:\n{body}");
        assert!(!body.contains("mul.lo.s64") && !body.contains("mul.lo.u64"), "{name}: a 64-bit multiply:\n{body}");
    }

    let xs = inputs();
    let mut printed = String::new();
    for (name, from, to, ..) in OPS {
        let mut bytes = Vec::new();
        for x in &xs {
            bytes.extend_from_slice(&x.to_le_bytes()[..width(from)]);
        }
        let module = ctx.load_ptx(&ptx, name).expect("load");
        let x = ctx.alloc(bytes.len()).unwrap();
        let out = ctx.alloc(xs.len() * width(to)).unwrap();
        ctx.memcpy_htod_at(&x, 0, &bytes).unwrap();
        ctx.memset_u8(&out, 0xA5).unwrap();
        ctx.launch(&module, (1, 1, 1), (xs.len() as u32, 1, 1), 0,
                   &[x.device_ptr(), out.device_ptr()]).expect("launch");
        ctx.synchronize().unwrap();
        let mut got = vec![0u8; xs.len() * width(to)];
        ctx.memcpy_dtoh_at(&mut got, &out, 0).unwrap();
        for (k, v) in xs.iter().enumerate() {
            let w = width(to);
            let mut b = [0u8; 8];
            b[..w].copy_from_slice(&got[k * w..(k + 1) * w]);
            writeln!(printed, "{name} {:x} {:x}", mask(from, *v), u64::from_le_bytes(b)).unwrap();
        }
    }
    let n = check_results("PTX on the GPU", &printed);
    eprintln!("PTX on {}: {n} counts equal Rust's", ctx.device_name());
}

#[test]
fn every_count_through_llvm_matches_rust() {
    let have_clang = Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success());
    if !have_clang {
        eprintln!("SKIP: no clang, so the emitted LLVM was not linked and run");
        return;
    }
    let dir = scratch("llvm");
    std::fs::write(dir.join("pop.ysu"), y_source()).unwrap();
    let (ok, log) = y(&dir, "pop.ysu", &["--emit-llvm", "-o", "pop.ll"]);
    assert!(ok, "--emit-llvm failed:\n{log}");
    let ll = std::fs::read_to_string(dir.join("pop.ll")).unwrap();
    for want in ["declare i32 @llvm.ctpop.i32(i32)", "declare i64 @llvm.ctpop.i64(i64)"] {
        assert_eq!(ll.matches(want).count(), 1, "not one {want:?} in:\n{ll}");
    }
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n");
    for (name, from, ..) in OPS {
        let t = if from == "U32" { "uint32_t" } else { "uint64_t" };
        writeln!(c, "{t} {name}({t});").unwrap();
    }
    c.push_str("int main(void) {\n");
    for (name, from, ..) in OPS {
        let t = if from == "U32" { "uint32_t" } else { "uint64_t" };
        for x in inputs() {
            let x = mask(from, x);
            writeln!(c, "  printf(\"{name} %llx %llx\\n\", 0x{x:x}ull, (unsigned long long){name}(({t})0x{x:x}ull));")
                .unwrap();
        }
    }
    c.push_str("  return 0;\n}\n");
    std::fs::write(dir.join("harness.c"), c).unwrap();
    for opt in ["-O0", "-O2"] {
        let bin = dir.join(format!("pop{opt}"));
        let built = Command::new("clang").args([opt, "-Wno-override-module", "-o"]).arg(&bin)
            .arg(dir.join("harness.c")).arg(dir.join("pop.ll")).output().unwrap();
        assert!(built.status.success(), "clang {opt}: {}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new(&bin).output().unwrap();
        assert!(run.status.success());
        let n = check_results(&format!("LLVM {opt}"), &String::from_utf8_lossy(&run.stdout));
        eprintln!("LLVM {opt}: {n} counts equal Rust's");
    }
}

/// `--jit` runs `main` in the compiler's process. The inputs are built from
/// literals (Y has none above I64::MAX, so the top bit is or-ed in).
#[test]
fn every_count_through_the_jit_matches_rust() {
    let dir = scratch("jit");
    let mut s = y_source().replace("fn main() -> I32 {\n    return 0;\n}\n", "");
    s.push_str("fn main() -> I32 {\n    let one: U64 = 1;\n    let top: U64 = one << 63;\n");
    for (k, x) in inputs().iter().enumerate() {
        let (low, high) = (x & !(1u64 << 63), x >> 63 == 1);
        writeln!(s, "    let x{k}: U64 = {low}{};", if high { " | top" } else { "" }).unwrap();
        for (name, from, ..) in OPS {
            let arg = if from == "U32" { format!("(x{k} & 4294967295) as U32") } else { format!("x{k}") };
            // The marker line keeps the op and input beside the printed count.
            writeln!(s, "    println(\"{name} {:x}\");\n    print_int({name}({arg}) as I64);\n    println(\"\");",
                     mask(from, *x)).unwrap();
        }
    }
    s.push_str("    return 0;\n}\n");
    std::fs::write(dir.join("pop.ysu"), &s).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(dir.join("pop.ysu")).arg("--jit")
        .current_dir(&dir).output().expect("run Y");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "--jit failed:\n{}{}", text, String::from_utf8_lossy(&out.stderr));
    // `println("c32 ff")` then `print_int(8)` then `println("")`: join each
    // marker with the decimal count after it.
    let mut printed = String::new();
    let lines: Vec<&str> = text.lines().collect();
    for (i, l) in lines.iter().enumerate() {
        let p: Vec<&str> = l.split_whitespace().collect();
        if p.len() == 2 && OPS.iter().any(|o| o.0 == p[0]) {
            let count: u64 = lines.get(i + 1).and_then(|n| n.trim().parse().ok())
                .unwrap_or_else(|| panic!("no count after {l:?}"));
            writeln!(printed, "{} {} {:x}", p[0], p[1], count).unwrap();
        }
    }
    let n = check_results("--jit", &printed);
    eprintln!("--jit: {n} counts equal Rust's");
}

#[test]
fn every_count_through_emitted_rust_matches_rust() {
    let dir = scratch("rust");
    std::fs::write(dir.join("pop.ysu"), y_source()).unwrap();
    let (ok, log) = y(&dir, "pop.ysu", &["--emit-cpu", "-o", "pop_emitted.rs"]);
    assert!(ok, "--emit-cpu failed:\n{log}");
    let emitted = std::fs::read_to_string(dir.join("pop_emitted.rs")).unwrap();
    assert!(emitted.contains("pub fn __y_main() -> i32"), "{emitted}");
    let mut rs = emitted.replace("fn main() {\n    std::process::exit((__y_main()) as i32);\n}", "")
        .replace("pub fn __y_main() -> i32", "pub fn y_main() -> i32");
    rs.push_str("\nfn main() {\n    let _ = y_main();\n");
    for (name, from, ..) in OPS {
        let t = if from == "U32" { "u32" } else { "u64" };
        for x in inputs() {
            let x = mask(from, x);
            writeln!(rs, "    println!(\"{name} {x:x} {{:x}}\", {name}({x}{t}));").unwrap();
        }
    }
    rs.push_str("}\n");
    std::fs::write(dir.join("pop_harness.rs"), rs).unwrap();
    let bin = dir.join("pop_rs");
    let Ok(built) = Command::new("rustc").args(["--edition", "2021", "-O", "-A", "warnings", "-o"])
        .arg(&bin).arg(dir.join("pop_harness.rs")).output() else {
        eprintln!("SKIP: no rustc, so the emitted Rust was not run");
        return;
    };
    assert!(built.status.success(), "rustc: {}", String::from_utf8_lossy(&built.stderr));
    let run = Command::new(&bin).output().unwrap();
    assert!(run.status.success());
    let n = check_results("emitted Rust", &String::from_utf8_lossy(&run.stdout));
    eprintln!("emitted Rust: {n} counts equal Rust's");
}

/// `@reproducible` code may count bits (the Golay searches do), on both
/// backends that compile it; its checker types the result.
#[test]
fn reproducible_code_may_count_bits() {
    let dir = scratch("reproducible");
    let src = "@reproducible\nfn c(x: U64, y: U32) -> U64 {\n    let a: U64 = popcount_u64(x);\n    \
               let b: U32 = popcount_u32(y);\n    return a + (b as U64);\n}\n\
               kernel k(X: GlobalMemory<U64>, Out: GlobalMemory<U64>) {\n    let i: I32 = thread_idx_x();\n    \
               let x: U64 = X[i];\n    Out[i] = c(x, 7);\n}\nfn main() {}\n";
    std::fs::write(dir.join("ok.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "ok.ysu", &["--emit-ptx", "-o", "ok.ptx"]);
    assert!(ok, "{log}");
    let ptx = std::fs::read_to_string(dir.join("ok.ptx")).unwrap();
    assert!(ptx.contains("popc.b64") && ptx.contains("popc.b32"), "{ptx}");
    let host = src.replace("kernel k(X: GlobalMemory<U64>, Out: GlobalMemory<U64>) {\n    let i: I32 = thread_idx_x();\n    \
                            let x: U64 = X[i];\n    Out[i] = c(x, 7);\n}\n", "")
        .replace("fn main() {}", "fn main() -> I32 {\n    return 0;\n}");
    std::fs::write(dir.join("host.ysu"), &host).unwrap();
    let (ok, log) = y(&dir, "host.ysu", &["--emit-llvm", "-o", "host.ll"]);
    assert!(ok, "{log}");
    // Its checker's own type rule: a count is not a U32 where a U64 is wanted.
    let bad = host.replace("let b: U32 = popcount_u32(y);", "let b: U64 = popcount_u32(y);");
    std::fs::write(dir.join("bad.ysu"), &bad).unwrap();
    let (ok, log) = y(&dir, "bad.ysu", &["--emit-llvm", "-o", "bad.ll"]);
    assert!(!ok, "a U32 count went into a U64 under @reproducible:\n{log}");
    assert!(log.contains("the value of `b` is U32 where a U64 is expected"), "{log}");
}

#[test]
fn wrong_operands_are_refused_by_name() {
    let dir = scratch("refuse");
    let cases: &[(&str, &str, &str)] = &[
        ("literal", "let c: U32 = popcount_u32(7);", "`popcount_u32` of a literal"),
        ("literal64", "let c: U64 = popcount_u64(7);", "`popcount_u64` of a literal"),
        ("signed", "let x: I32 = -1;\n    let c: U32 = popcount_u32(x);", "`popcount_u32` takes a U32, got I32"),
        ("signed64", "let x: I64 = -1;\n    let c: U64 = popcount_u64(x);", "`popcount_u64` takes a U64, got I64"),
        ("narrow", "let x: U32 = 5;\n    let c: U64 = popcount_u64(x);", "`popcount_u64` takes a U64, got U32"),
        ("wide", "let x: U64 = 5;\n    let c: U32 = popcount_u32(x);", "`popcount_u32` takes a U32, got U64"),
        ("byte", "let x: U8 = 5;\n    let c: U32 = popcount_u32(x);", "`popcount_u32` takes a U32, got U8"),
        ("float", "let x: F64 = 1.5;\n    let c: U64 = popcount_u64(x);", "`popcount_u64` takes a U64, got F64"),
        ("arity", "let x: U64 = 5;\n    let c: U64 = popcount_u64(x, x);", "`popcount_u64` takes one U64 argument, got 2"),
    ];
    for (tag, body, needle) in cases {
        let src = format!("fn main() -> I32 {{\n    {}\n    return 0;\n}}\n", body);
        std::fs::write(dir.join(format!("{tag}.ysu")), &src).unwrap();
        for backend in [["--emit-llvm", "-o", "x.ll"], ["--emit-ptx", "-o", "x.ptx"]] {
            let (ok, log) = y(&dir, &format!("{tag}.ysu"), &backend);
            assert!(!ok, "{tag} compiled with {}:\n{src}\n{log}", backend[0]);
            assert!(log.contains(needle), "{tag} ({}): expected {needle:?} in:\n{log}", backend[0]);
        }
    }
    // Control: the same shapes with operands of the right type compile.
    let src = "fn main() -> I32 {\n    let x: U64 = 5;\n    let c: U64 = popcount_u64(x);\n    \
               let y: U32 = 6;\n    let d: U32 = popcount_u32(y);\n    let e: U32 = popcount_u32(x as U32);\n    \
               return 0;\n}\n";
    std::fs::write(dir.join("ok.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "ok.ysu", &["--emit-llvm", "-o", "ok.ll"]);
    assert!(ok, "{log}");
}

/// The x86-64 backend lowers no built-in: it says so, by name, and writes
/// nothing. (The R1CS backend is `tests/zk_*`'s, under `--features zk`.)
#[test]
fn the_native_backend_refuses_by_name() {
    let dir = scratch("native");
    std::fs::write(dir.join("n.ysu"), "fn c(x: U32) -> U32 {\n    return popcount_u32(x);\n}\n\
                                       fn main() -> I32 {\n    return 0;\n}\n").unwrap();
    let (ok, log) = y(&dir, "n.ysu", &["--emit-native", "-o", "n.s"]);
    assert!(!ok, "{log}");
    assert!(log.contains("a call to `popcount_u32`"), "{log}");
    assert!(!dir.join("n.s").exists(), "an output was written:\n{log}");
    // Control: a function without the call, in the 32-bit signed subset
    // this backend encodes, is encoded.
    std::fs::write(dir.join("m.ysu"), "fn c(x: I32) -> I32 {\n    return x;\n}\n\
                                       fn main() -> I32 {\n    return 0;\n}\n").unwrap();
    let (ok, log) = y(&dir, "m.ysu", &["--emit-native", "-o", "m.s"]);
    assert!(ok, "{log}");
}

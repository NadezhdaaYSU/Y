//! `print_f64` and `print_f32` (manual 8.6) print the text Rust's `{}`
//! prints: the shortest digits that read back as the same number. Rust's
//! own text is the reference here, compared character by character.
//!
//! One Y program prints 3,000 F64 and 3,000 F32 values it makes itself (any
//! bit pattern, numbers with few digits, powers of two and their neighbours,
//! whole and half numbers, subnormal numbers) after a fixed list of edges. It
//! runs natively, in the JIT, as `--emit-cpu`'s Rust and, with 1,200 of each,
//! as a kernel with one thread on the GPU. `print_int` and `println` between
//! the values show that the order is kept.
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/one_thread_launch.rs"]
mod one_thread_launch;
#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

const EDGES: [u64; 26] = [
    0,
    1 << 63,
    0x7FF0_0000_0000_0000, // inf
    0xFFF0_0000_0000_0000,
    0x7FF8_0000_0000_0000, // NaN, which Rust prints without a sign
    0xFFF8_0000_0000_0001,
    0x7FF0_0000_0000_0001,
    1, // 5e-324
    0x8000_0000_0000_0003,
    0x000F_FFFF_FFFF_FFFF,
    0x0010_0000_0000_0000,
    0x0010_0000_0000_0001,
    0x7FEF_FFFF_FFFF_FFFF,
    0x3FF0_0000_0000_0000, // 1
    0xBFF0_0000_0000_0000,
    0x3FEF_FFFF_FFFF_FFFF,
    0x3FF0_0000_0000_0001,
    0x3FB9_9999_9999_999A, // 0.1
    0x3FD5_5555_5555_5555, // 1/3, 16 digits
    0x4340_0000_0000_0000, // 2^53
    0x4350_0000_0000_0001,
    0x44B5_2D02_C7E1_4AF7, // 1e23 and its neighbour
    0x44B5_2D02_C7E1_4AF6,
    0x4023_FFFF_FFFF_FFFF, // 9.999999999999998
    0x3F1A_36E2_EB1C_432D, // 0.0001
    0x43E0_0000_0000_0000, // 2^63
];

const EDGES32: [u32; 18] = [
    0, 0x8000_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000, 0xFFC0_0001, 1, 0x007F_FFFF, 0x0080_0000, 0x7F7F_FFFF,
    0x3F80_0000, 0x3F80_0001, 0x3DCC_CCCD, 0x3EAA_AAAB, 0x4B80_0000, 0x4B80_0001, 0x5015_02F9, 0x411F_FFFF,
];

/// Lines of made-up values: natively, and on the GPU, whose print buffer
/// holds 1 MiB (what does not fit overwrites what came first).
const COUNT: usize = 3000;
const COUNT_GPU: usize = 1200;

/// The bits of the made-up values.
fn values(count: usize) -> Vec<(u64, u32)> {
    let mut s: u64 = 88_172_645_463_325_252;
    (0..count as u64)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            match i % 6 {
                0 | 1 => (s, s as u32),
                // few digits
                2 => (((s % 1_000_000) as f64 / 1000.0).to_bits(), (((s % 100_000) as f64 / 100.0) as f32).to_bits()),
                // a power of two or a neighbour
                3 => ((((s >> 12) % 2046 + 1) << 52) + s % 3 - 1, ((((s >> 12) % 254 + 1) << 23) + s % 3 - 1) as u32),
                // whole numbers and halves
                4 => (((s >> (i % 64)) as f64 * 0.5).to_bits(), ((s >> (i % 64)) as f32 * 0.5).to_bits()),
                // subnormal
                _ => ((s >> 12) >> (i % 52), ((s >> 41) >> (i % 23)) as u32),
            }
        })
        .collect()
}

/// Y statements that print literals, the edges, then the made-up values.
fn statements(count: usize) -> String {
    let mut s = String::from("    print_f64(0.1); println(\"\"); print_f32(0.1); println(\"\"); print_f64(-2.5); println(\"\");\n");
    // Its F64 is 1 + 2^-24, the middle of two F32 values, whose even one is 1.
    // (`--emit-cpu`'s Rust used to round the text itself, to 1.0000001.)
    s.push_str("    let half: F32 = 1.0000000596046448; print_f32(half); println(\"\"); print_f32(-3.0000001192092896); println(\"\");\n");
    for (i, w) in EDGES.iter().enumerate() {
        writeln!(
            s,
            "    let h{i}: U64 = {}; let l{i}: U64 = {};\n    print_f64(f64_from_bits((h{i} << 32) | l{i})); println(\"\");",
            w >> 32,
            w & 0xFFFF_FFFF
        )
        .unwrap();
    }
    for (i, w) in EDGES32.iter().enumerate() {
        writeln!(s, "    let w{i}: U32 = {w};\n    print_f32(f32_from_bits(w{i})); println(\"\");").unwrap();
    }
    s + &r#"    let mut s: U64 = 88172645463325252;
    @invariant(i >= 0)
    for i in 0..COUNT {
        s = s ^ (s << 13);
        s = s ^ (s >> 7);
        s = s ^ (s << 17);
        let k: I32 = i % 6;
        let mut x: U64 = s;
        let mut y: U32 = s as U32;
        if k == 2 {
            let p: F64 = ((s % 1000000) as F64) / 1000.0;
            x = f64_to_bits(p);
            let q: F32 = (((s % 100000) as F64) / 100.0) as F32;
            y = f32_to_bits(q);
        }
        if k == 3 {
            x = (((s >> 12) % 2046 + 1) << 52) + s % 3 - 1;
            y = ((((s >> 12) % 254 + 1) << 23) + s % 3 - 1) as U32;
        }
        if k == 4 {
            let p: F64 = ((s >> (i % 64)) as F64) * 0.5;
            let q: F32 = ((s >> (i % 64)) as F32) * 0.5;
            x = f64_to_bits(p);
            y = f32_to_bits(q);
        }
        if k == 5 {
            x = (s >> 12) >> (i % 52);
            y = ((s >> 41) >> (i % 23)) as U32;
        }
        print_int(i);
        println(":");
        print_f64(f64_from_bits(x));
        println("|");
        print_f32(f32_from_bits(y));
        println("");
    }
"#
    .replace("COUNT", &count.to_string())
}

/// What Rust prints for the same.
fn wanted(count: usize) -> String {
    let mut s = String::from("0.1\n0.1\n-2.5\n1\n-3\n");
    for w in EDGES {
        writeln!(s, "{}", f64::from_bits(w)).unwrap();
    }
    for w in EDGES32 {
        writeln!(s, "{}", f32::from_bits(w)).unwrap();
    }
    for (i, (x, y)) in values(count).iter().enumerate() {
        writeln!(s, "{i}:\n{}|\n{}", f64::from_bits(*x), f32::from_bits(*y)).unwrap();
    }
    s
}

/// The first line that differs, with its number.
fn same(what: &str, got: &str, want: &str) {
    if got == want {
        return;
    }
    let (mut g, mut w, mut n) = (got.lines(), want.lines(), 0);
    loop {
        let (a, b) = (g.next(), w.next());
        n += 1;
        assert!(a.is_some() || b.is_some(), "{what}: the same lines, and not the same text");
        assert_eq!(a, b, "{what}, line {n} (left: Y's, right: Rust's)");
    }
}

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("print_floats_{tag}"), pinned::SM_PINNED)
}

fn y(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).args(args).current_dir(dir).output().expect("run Y");
    (out.status.code(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

fn run(dir: &Path, bin: &str) -> String {
    let out = Command::new(dir.join(bin)).current_dir(dir).output().unwrap();
    assert!(out.status.success(), "{bin}: {:?}", out.status);
    String::from_utf8(out.stdout).unwrap()
}

fn rustc(dir: &Path, file: &str, bin: &str) -> bool {
    let have = Command::new("rustc").arg("--version").output().is_ok_and(|o| o.status.success());
    if !verification::prerequisite_available(have, "rustc, which builds --emit-cpu's Rust") {
        return false;
    }
    let built = Command::new("rustc")
        .args(["--edition", "2021", "-O", "-A", "warnings", "-o", bin, file])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(built.status.success(), "rustc: {}", String::from_utf8_lossy(&built.stderr));
    true
}

#[test]
fn the_text_is_rust_s_on_every_host_backend() {
    let dir = scratch("host");
    let want = wanted(COUNT);
    std::fs::write(dir.join("p.ysu"), format!("fn main() -> I32 {{\n{}    return 0;\n}}\n", statements(COUNT))).unwrap();
    let (code, log) = y(&dir, &["p.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    let marker = "Running main...\n";
    let from = log.find(marker).expect("--jit ran main") + marker.len();
    let to = log.rfind("\n[CPU JIT]").map_or(log.len(), |i| i + 1);
    same("--jit", &log[from..to.max(from)], &want);
    if verification::clang_host() {
        for flag in [&[][..], &["--portable"]] {
            let (code, log) = y(&dir, &[&["p.ysu", "-o", "p"], flag].concat());
            assert_eq!(code, Some(0), "{log}");
            same(&format!("natively {flag:?}"), &run(&dir, "p"), &want);
        }
    }
    let (code, log) = y(&dir, &["p.ysu", "--emit-cpu", "-o", "p.rs"]);
    assert_eq!(code, Some(0), "{log}");
    if rustc(&dir, "p.rs", "prs") {
        same("--emit-cpu", &run(&dir, "prs"), &want);
    }
}

fn launcher() -> Option<PathBuf> {
    let gpu = one_thread_launch::launcher();
    verification::prerequisite_available(gpu.is_some(), "an NVIDIA GPU and clang, which run the printing kernels");
    gpu
}

#[test]
fn the_text_is_rust_s_on_the_gpu() {
    let Some(launcher) = launcher() else { return };
    let dir = scratch("gpu");
    std::fs::write(dir.join("k.ysu"), format!("kernel k() {{\n{}}}\n", statements(COUNT_GPU))).unwrap();
    let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
    assert_eq!(code, Some(0), "{log}");
    let out = Command::new(&launcher).args(["k.ptx", "k"]).current_dir(&dir).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    same("on the GPU", &String::from_utf8(out.stdout).unwrap(), &wanted(COUNT_GPU));
}

/// Each call is one `vprintf`, so texts of threads that print at the same
/// time come out whole, in any order. Every value here ends in `.5`.
#[test]
fn texts_of_many_threads_come_out_whole() {
    let Some(launcher) = launcher() else { return };
    let dir = scratch("threads");
    for (t, threads) in [("F64", 1000), ("F32", 1000)] {
        let call = format!("print_{}", t.to_lowercase());
        let src = format!("kernel k() {{\n    let i: I32 = thread_idx_x();\n    let x: {t} = i as {t};\n    {call}(x + 0.5);\n}}\n");
        std::fs::write(dir.join("k.ysu"), src).unwrap();
        let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
        assert_eq!(code, Some(0), "{log}");
        let out = Command::new(&launcher).args(["k.ptx", "k", &threads.to_string()]).current_dir(&dir).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let text = String::from_utf8(out.stdout).unwrap();
        let mut seen: Vec<u32> = text
            .strip_suffix(".5")
            .unwrap_or_else(|| panic!("{call}: the text ends in {:?}", &text[text.len().saturating_sub(20)..]))
            .split(".5")
            .map(|n| n.parse().unwrap_or_else(|_| panic!("{call}: {n:?} is not a thread's number")))
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..threads).collect::<Vec<u32>>(), "{call}");
    }
}

/// (statement, message), with `x: F64`, `f: F32`, `n: I32` in scope.
const REFUSED: &[(&str, &str)] = &[
    ("print_f64(f);", "`print_f64` takes an F64, got an F32; use `print_f32`"),
    ("print_f32(x);", "`print_f32` takes an F32, got an F64; use `print_f64`"),
    ("print_f64(n);", "`print_f64` takes an F64, got `I32` (convert a number with `as F64`)"),
    ("print_f64(3);", "the argument of `print_f64` is an integer literal; write `3.0`"),
    ("print_f32(-3);", "the argument of `print_f32` is an integer literal; write `-3.0`"),
    ("print_f64(1.0 / 3.0);", "the argument of `print_f64` is arithmetic on literals, which have no type of their own"),
    ("print_f64(x, x);", "`print_f64` takes one F64, got 2 arguments"),
    ("print_f32();", "`print_f32` takes one F32, got 0 arguments"),
    ("print_f64(\"hi\");", "`print_f64` takes an F64, got `String`"),
    ("print_f64(interval(1.0, 2.0));", "`print_f64` takes an F64, got an `Interval`; print its ends, `lo(x)` and `hi(x)`"),
    ("let y: F64 = print_f64(x);", "`y` is declared `F64` and its value is `Void`"),
    ("print_float(x);", "Unknown function `print_float` (`print_f32` and `print_f64` print a float)"),
];

#[test]
fn wrong_arguments_are_refused_by_name() {
    let dir = scratch("refused");
    let program =
        |s: &str| format!("fn main() -> I32 {{\n    let x: F64 = 2.0;\n    let f: F32 = 2.0;\n    let n: I32 = 3;\n    {s}\n    return 0;\n}}\n");
    for (body, message) in REFUSED {
        std::fs::write(dir.join("r.ysu"), program(body)).unwrap();
        let (code, log) = y(&dir, &["r.ysu", "--emit-llvm", "-o", "r.ll"]);
        assert_ne!(code, Some(0), "{body} compiled");
        assert!(log.contains(message) && log.contains("Line 5"), "{body}: {log}");
    }
    for body in [
        "print_f64(x);", "print_f64(f as F64);", "print_f32(x as F32);", "print_f64(n as F64);", "print_f64(-3.0);",
        "print_f64(x * 2.0 + 1.0);", "print_f32(f * 2.0);", "print_f64(lo(interval(1.0, 2.0)));", "print_f64(exp(x));",
    ] {
        std::fs::write(dir.join("r.ysu"), program(body)).unwrap();
        let (code, log) = y(&dir, &["r.ysu", "--emit-llvm", "-o", "r.ll"]);
        assert_eq!(code, Some(0), "{body}: {log}");
    }
    // A buffer's element has a type only the PTX backend knows.
    for (t, call, message) in [
        ("F16", "print_f64(X[i]);", "`print_f64` takes an F64, got `F16`"),
        ("BF16", "print_f32(X[i]);", "`print_f32` takes an F32, got `BF16`"),
        ("I32", "print_f32(X[i]);", "`print_f32` takes an F32, got `I32`"),
        ("F32", "print_f64(X[i]);", "`print_f64` takes an F64, got an F32; use `print_f32`"),
        ("F32", "print_f32(X[i]);", ""),
        ("F16", "print_f32(X[i] as F32);", ""),
    ] {
        let src = format!("kernel k(X: GlobalMemory<{t}>) {{\n    let i: I32 = thread_idx_x();\n    {call}\n}}\n");
        std::fs::write(dir.join("r.ysu"), src).unwrap();
        let (code, log) = y(&dir, &["r.ysu", "--emit-ptx", "-o", "r.ptx"]);
        assert_eq!(code == Some(0), message.is_empty(), "{t} {call}: {log}");
        assert!(log.contains(message), "{t} {call}: {log}");
    }
    std::fs::write(dir.join("r.ysu"), "fn f(x: F64) -> I32 { print_f64(x); return 0; }\nfn main() -> I32 { return 0; }\n").unwrap();
    let (code, log) = y(&dir, &["r.ysu", "--emit-native"]);
    assert_ne!(code, Some(0), "--emit-native prints floats");
    assert!(log.contains("[Native x86-64 Backend]"), "{log}");
}

/// `@reproducible` code may print on the host, where one thread prints in
/// order; code a kernel runs may not.
#[test]
fn reproducible_code_prints_on_the_host_only() {
    let dir = scratch("reproducible");
    let f = "@reproducible\nfn f(x: F64, y: F32) -> F64 {\n    print_f64(x);\n    println(\"\");\n    print_f32(y);\n    println(\"\");\n    return x;\n}\n";
    std::fs::write(
        dir.join("h.ysu"),
        format!("{f}fn main() -> I32 {{\n    let a: F64 = 0.1;\n    let b: F32 = 0.1;\n    let c: F64 = f(a + a + a, b);\n    return 0;\n}}\n"),
    )
    .unwrap();
    let (code, log) = y(&dir, &["h.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(log.contains("Running main...\n0.30000000000000004\n0.1\n"), "{log}");
    let why = "in code a kernel runs: GPU threads print in an order that changes from run to run";
    let kernel = "kernel k(X: GlobalMemory<F64>) {\n    let i: I32 = thread_idx_x();\n    let x: F64 = X[i];\n    let c: F64 = f(x, 1.5);\n    X[i] = c;\n}\n";
    std::fs::write(dir.join("k.ysu"), format!("{f}{kernel}")).unwrap();
    let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
    assert_ne!(code, Some(0));
    assert!(log.contains(&format!("in @reproducible function `f`: `print_f64` {why}")), "{log}");
    let own = "@reproducible\nkernel k(@min_len(n) X: GlobalMemory<F32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        let x: F32 = X[i];\n        print_f32(x);\n    }\n}\n";
    std::fs::write(dir.join("k.ysu"), own).unwrap();
    let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
    assert_ne!(code, Some(0));
    assert!(log.contains(&format!("in @reproducible kernel `k`: `print_f32` {why}")), "{log}");
    // Without the attribute the same kernel prints.
    std::fs::write(dir.join("k.ysu"), own.replace("@reproducible\n", "").replace("@min_len(n) ", "")).unwrap();
    let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
    assert_eq!(code, Some(0), "{log}");
}

#[test]
fn a_program_s_own_print_f64_is_called() {
    let dir = scratch("own");
    let src = "fn print_f64(x: F64) { print_int(7); }\nfn main() -> I32 {\n    let x: F64 = 0.5;\n    print_f64(x);\n    \
               let y: F32 = 0.5;\n    print_f32(y);\n    println(\"\");\n    return 0;\n}\n";
    std::fs::write(dir.join("o.ysu"), src).unwrap();
    let (code, log) = y(&dir, &["o.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(log.contains("Running main...\n70.5\n"), "{log}");
    if verification::clang_host() {
        let (code, log) = y(&dir, &["o.ysu", "-o", "o"]);
        assert_eq!(code, Some(0), "{log}");
        assert_eq!(run(&dir, "o"), "70.5\n");
    }
    let (code, log) = y(&dir, &["o.ysu", "--emit-cpu", "-o", "o.rs"]);
    assert_eq!(code, Some(0), "{log}");
    if rustc(&dir, "o.rs", "ors") {
        assert_eq!(run(&dir, "ors"), "70.5\n");
    }
}

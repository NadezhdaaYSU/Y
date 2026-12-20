//! `Interval` and `Tribool` (`src/interval.rs`, `src/interval/ops.rs`, the
//! LLVM and PTX lowerings): every operation, on every backend that has them,
//! against an exact oracle written separately (`tests/interval_oracle.py`,
//! Python `fractions`, sharing nothing with the compiler).
//!
//! Each operation's two ends must equal, bit for bit, the exact result
//! rounded down and rounded up (`pow` follows its rule and must hold the
//! exact range). The cases: a grid of special intervals (zeros, subnormals,
//! near 1, near overflow, infinite ends, the empty set, NaI), random ones
//! and adversarial ones, run through the LLVM backend natively (`--emit-llvm`
//! linked with a C harness at -O0 and -O2), the JIT, and a kernel on the GPU.
//! `IV_N` sets the number of random cases (default 3000), `IV_SEED` the
//! seed, and `IV_KEEP=<dir>` keeps the cases and every backend's results.
//!
//! The other tests: the refusals (front end and backends), the literal
//! rounding, the floating-point state check, the instructions that survive
//! the optimizers (x86 assembly at -O2, SASS), the oracle's own controls,
//! and the debugger's view.
#[path = "common/pinned.rs"]
mod pinned;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// An interval: two results, its ends.
    Iv,
    /// An F64.
    F,
    /// A Tribool, returned as 0.0, 1.0 or 2.0.
    T,
    /// A bool, returned as 0.0 or 1.0.
    B,
}

/// Every operation the harness runs: name (the oracle's), kind, and the Y
/// expression over `x`, `y` (intervals), `al`, `ah` (x's ends as given),
/// `v` (an F64) and `n` (an I32).
const OPS: &[(&str, Kind, &str)] = &[
    ("add", Kind::Iv, "x + y"),
    ("sub", Kind::Iv, "x - y"),
    ("mul", Kind::Iv, "x * y"),
    ("div", Kind::Iv, "x / y"),
    ("neg", Kind::Iv, "-x"),
    ("sqrt", Kind::Iv, "sqrt(x)"),
    ("abs", Kind::Iv, "abs(x)"),
    ("square", Kind::Iv, "square(x)"),
    ("pow", Kind::Iv, "pow(x, n)"),
    ("min", Kind::Iv, "min(x, y)"),
    ("max", Kind::Iv, "max(x, y)"),
    ("hull", Kind::Iv, "hull(x, y)"),
    ("intersect", Kind::Iv, "intersect(x, y)"),
    ("make", Kind::Iv, "interval(al, ah)"),
    ("width", Kind::F, "width(x)"),
    ("mid", Kind::F, "mid(x)"),
    ("lt", Kind::T, "x < y"),
    ("le", Kind::T, "x <= y"),
    ("gt", Kind::T, "x > y"),
    ("ge", Kind::T, "x >= y"),
    ("eq", Kind::T, "x == y"),
    ("ne", Kind::T, "x != y"),
    ("contains", Kind::T, "contains(x, v)"),
    ("subset", Kind::T, "subset(x, y)"),
    ("is_valid", Kind::B, "is_valid(x)"),
    ("is_empty", Kind::B, "is_empty(x)"),
];

const POS_INF: u64 = 0x7FF0_0000_0000_0000;
const NEG_INF: u64 = 0xFFF0_0000_0000_0000;
const QNAN: u64 = 0x7FF8_0000_0000_0000;
const SIGN: u64 = 1 << 63;

// ───────────────────────────── the cases ─────────────────────────────

/// One case: x's ends, y's ends, v, n. `[+inf, -inf]` means the empty set.
#[derive(Clone, Copy, Debug)]
struct Case {
    x: (u64, u64),
    y: (u64, u64),
    v: u64,
    n: i32,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn f(x: u64) -> f64 {
    f64::from_bits(x)
}

/// Values where rounding, signs and special cases change.
fn specials() -> Vec<u64> {
    let positive = [
        0u64,                  // +0
        1,                     // least subnormal
        2,
        0x000F_FFFF_FFFF_FFFF, // greatest subnormal
        0x0010_0000_0000_0000, // least normal
        0x1FF0_0000_0000_0000, // 2^-512: its square is near the subnormals
        0x3FB9_9999_9999_999A, // 0.1
        0x3FD5_5555_5555_5555, // 1/3
        0x3FE0_0000_0000_0000, // 0.5
        0x3FEF_FFFF_FFFF_FFFF, // 1 - ulp/2
        0x3FF0_0000_0000_0000, // 1
        0x3FF0_0000_0000_0001, // 1 + ulp
        0x4000_0000_0000_0000, // 2
        0x4008_0000_0000_0000, // 3
        0x4024_0000_0000_0000, // 10
        0x4340_0000_0000_0001, // 2^53 + 2
        0x5FEF_FFFF_FFFF_FFFF, // just below sqrt(MAX)
        0x5FF0_0000_0000_0000, // 2^512: its square overflows
        0x7FDF_FFFF_FFFF_FFFF, // MAX / 2
        0x7FEF_FFFF_FFFF_FFFE, // MAX - ulp
        0x7FEF_FFFF_FFFF_FFFF, // MAX
        POS_INF,
    ];
    let mut out: Vec<u64> = positive.to_vec();
    out.extend(positive.iter().map(|b| b | SIGN));
    out.extend([QNAN, QNAN | SIGN, 0x7FF0_0000_0000_0001, 0x7FF8_0000_0000_0123]);
    out
}

/// A random F64: special, any bits, or a modest value.
fn random_value(r: &mut Rng, sp: &[u64]) -> u64 {
    match r.below(10) {
        0..=3 => sp[r.below(sp.len())],
        4..=6 => {
            // Any finite F64, uniform over the bits (every exponent alike).
            loop {
                let b = r.next();
                if f(b).is_finite() {
                    return b;
                }
            }
        }
        7 => r.next(), // anything, NaNs and infinities included
        _ => {
            // Near 1, where most rounding happens in practice.
            let m = r.next() & 0x000F_FFFF_FFFF_FFFF;
            let e = 0x3FE + r.below(3) as u64;
            (e << 52) | m | if r.below(2) == 0 { SIGN } else { 0 }
        }
    }
}

/// An interval's ends: mostly ordered, sometimes a point, the empty set or
/// out of order (NaI).
fn random_interval(r: &mut Rng, sp: &[u64]) -> (u64, u64) {
    match r.below(20) {
        0 => (POS_INF, NEG_INF),
        1 => {
            let a = random_value(r, sp);
            (a, a)
        }
        2 => (random_value(r, sp), random_value(r, sp)),
        _ => {
            let (a, b) = (random_value(r, sp), random_value(r, sp));
            if f(a) <= f(b) { (a, b) } else { (b, a) }
        }
    }
}

const POWERS: &[i32] = &[-1, 0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 64, 1000, 1024, i32::MAX, i32::MIN];

fn cases() -> Vec<Case> {
    let sp = specials();
    let num = |v: f64| v.to_bits();
    let grid: Vec<(u64, u64)> = vec![
        (0, 0),
        (SIGN, SIGN),
        (SIGN, 0),
        (num(1.0), num(1.0)),
        (num(-1.0), num(-1.0)),
        (num(1.0), num(2.0)),
        (num(-2.0), num(3.0)),
        (num(-3.0), num(-2.0)),
        (0, num(1.0)),
        (num(-1.0), SIGN),
        (num(2.0), num(4.0)),
        (num(0.5), num(0.5)),
        (num(3.0), num(3.0)),
        (1, 1),
        (1 | SIGN, 1),
        (1, num(1.0)),
        (0x0010_0000_0000_0000, 0x0010_0000_0000_0000),
        (0x3FEF_FFFF_FFFF_FFFF, 0x3FF0_0000_0000_0001),
        (0x5FEF_FFFF_FFFF_FFFF, 0x5FF0_0000_0000_0000),
        (num(f64::MAX), num(f64::MAX)),
        (num(-f64::MAX), num(f64::MAX)),
        (0x7FDF_FFFF_FFFF_FFFF, num(f64::MAX)),
        (num(1.0), POS_INF),
        (NEG_INF, num(-1.0)),
        (NEG_INF, POS_INF),
        (0, POS_INF),
        (NEG_INF, 0),
        (POS_INF, NEG_INF),     // the empty set
        (QNAN, QNAN),           // NaI
        (num(2.0), num(1.0)),   // NaI: out of order
        (POS_INF, POS_INF),     // NaI: low end +inf
        (NEG_INF, NEG_INF),     // NaI: high end -inf
        (num(1.0), QNAN),       // NaI
    ];
    let mut out = Vec::new();
    let mut k = 0usize;
    for &x in &grid {
        for &y in &grid {
            out.push(Case { x, y, v: sp[k % sp.len()], n: POWERS[k % POWERS.len()] });
            k += 1;
        }
    }
    let seed = std::env::var("IV_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(20261212u64);
    let n_random = std::env::var("IV_N").ok().and_then(|s| s.parse().ok()).unwrap_or(3000usize);
    let mut r = Rng(seed);
    for _ in 0..n_random {
        let x = random_interval(&mut r, &sp);
        let y = random_interval(&mut r, &sp);
        // v: often an end of x or its neighbour, where `contains` changes.
        let v = match r.below(4) {
            0 => x.0,
            1 => x.1,
            2 => x.1.wrapping_add(if r.below(2) == 0 { 1 } else { u64::MAX }),
            _ => random_value(&mut r, &sp),
        };
        let n = if r.below(2) == 0 { POWERS[r.below(POWERS.len())] } else { r.below(40) as i32 };
        out.push(Case { x, y, v, n });
    }
    // Adversarial: sums and products at the edge of overflow and underflow,
    // results that are exact (both ends equal), and perfect squares.
    for i in 0..200u64 {
        let big = 0x7FEF_FFFF_FFFF_FFFF - (i % 7);
        let tiny = 0x1FF0_0000_0000_0000 + i;
        out.push(Case { x: (big, big), y: (big - 1, big), v: big, n: (i % 5) as i32 });
        out.push(Case { x: (tiny, tiny + 3), y: (tiny | SIGN, tiny), v: tiny, n: 2 + (i % 3) as i32 });
        let a = (i + 1) as f64;
        out.push(Case { x: (num(a * a), num(a * a)), y: (num(a), num(a + 1.0)), v: num(a), n: 2 });
    }
    out
}

fn write_cases(dir: &Path, cs: &[Case]) {
    let mut s = String::new();
    for (i, c) in cs.iter().enumerate() {
        writeln!(s, "{i} {:016x} {:016x} {:016x} {:016x} {:016x} {}", c.x.0, c.x.1, c.y.0, c.y.1, c.v, c.n).unwrap();
    }
    std::fs::write(dir.join("cases.txt"), s).unwrap();
}

// ───────────────────────────── the programs ─────────────────────────────

/// `mk(a, b)`: `[+inf, -inf]` is the empty set, anything else `interval(a, b)`.
const MK: &str = "fn mk(a: F64, b: F64) -> Interval {
    if f64_to_bits(a) == 9218868437227405312 {
        if f64_to_bits(-b) == 9218868437227405312 {
            return empty();
        }
    }
    return interval(a, b);
}
";

/// One host function per operation: `r_<op>(al, ah, bl, bh, v, n, which)`
/// gives the low end (`which` 0) or high end of an interval result, or the
/// scalar result.
fn host_source() -> String {
    let mut s = String::from(MK);
    for (name, kind, expr) in OPS {
        writeln!(
            s,
            "fn r_{name}(al: F64, ah: F64, bl: F64, bh: F64, v: F64, n: I32, which: I32) -> F64 {{\n    \
             let x: Interval = mk(al, ah);\n    let y: Interval = mk(bl, bh);"
        )
        .unwrap();
        match kind {
            Kind::Iv => writeln!(s, "    let r: Interval = {expr};\n    if which == 0 {{ return lo(r); }}\n    return hi(r);").unwrap(),
            Kind::F => writeln!(s, "    return {expr};").unwrap(),
            Kind::T => writeln!(
                s,
                "    let c: Tribool = {expr};\n    if certainly(c) {{ return 1.0; }}\n    \
                 if possibly(c) {{ return 2.0; }}\n    return 0.0;"
            )
            .unwrap(),
            Kind::B => writeln!(s, "    if {expr} {{ return 1.0; }}\n    return 0.0;").unwrap(),
        }
        s.push_str("}\n");
    }
    s.push_str("fn main() -> I32 {\n    return 0;\n}\n");
    s
}

/// The number of `Out` slots per case, and each operation's first slot.
fn slots() -> (usize, Vec<usize>) {
    let mut at = Vec::new();
    let mut n = 0;
    for (_, kind, _) in OPS {
        at.push(n);
        n += if *kind == Kind::Iv { 2 } else { 1 };
    }
    (n, at)
}

/// One kernel computing every operation of case `i` into `Out`.
fn kernel_source() -> String {
    let (per, at) = slots();
    let mut s = String::from(
        "kernel k(C: GlobalMemory<F64>, NS: GlobalMemory<I32>, Out: GlobalMemory<F64>, N: I32) {\n    \
         let i: I32 = block_idx_x() * 256 + thread_idx_x();\n    if i < N {\n",
    );
    for (k, name) in ["al", "ah", "bl", "bh", "v"].iter().enumerate() {
        writeln!(s, "        let {name}: F64 = C[5 * i + {k}];").unwrap();
    }
    s.push_str("        let n: I32 = NS[i];\n");
    for (var, a, b) in [("x", "al", "ah"), ("y", "bl", "bh")] {
        writeln!(
            s,
            "        let {var}: Interval = interval({a}, {b});\n        \
             if f64_to_bits({a}) == 9218868437227405312 {{\n            \
             if f64_to_bits(-{b}) == 9218868437227405312 {{ {var} = empty(); }}\n        }}"
        )
        .unwrap();
    }
    for (j, (_, kind, expr)) in OPS.iter().enumerate() {
        let o = at[j];
        match kind {
            Kind::Iv => writeln!(
                s,
                "        let r{j}: Interval = {expr};\n        Out[{per} * i + {o}] = lo(r{j});\n        \
                 Out[{per} * i + {}] = hi(r{j});",
                o + 1
            )
            .unwrap(),
            Kind::F => writeln!(s, "        Out[{per} * i + {o}] = {expr};").unwrap(),
            Kind::T => writeln!(
                s,
                "        let t{j}: Tribool = {expr};\n        \
                 if certainly(t{j}) {{ Out[{per} * i + {o}] = 1.0; }} else {{\n            \
                 if possibly(t{j}) {{ Out[{per} * i + {o}] = 2.0; }} else {{ Out[{per} * i + {o}] = 0.0; }}\n        }}"
            )
            .unwrap(),
            Kind::B => writeln!(
                s,
                "        if {expr} {{ Out[{per} * i + {o}] = 1.0; }} else {{ Out[{per} * i + {o}] = 0.0; }}"
            )
            .unwrap(),
        }
    }
    s.push_str("    }\n}\nfn main() {}\n");
    s
}

// ───────────────────────────── running ─────────────────────────────

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("interval_{tag}"), pinned::SM_PINNED)
}

fn y(dir: &Path, file: &str, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .arg(dir.join(file))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run Y");
    (
        out.status.success(),
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)),
    )
}

/// The error lines of a compiler log.
fn brief(log: &str) -> String {
    log.lines()
        .filter(|l| l.contains("[!]") || l.contains("Error") || l.contains("Line ") || l.contains("line "))
        .collect::<Vec<_>>()
        .join("\n")
}

fn have(tool: &str) -> bool {
    Command::new(tool).arg("--version").output().is_ok_and(|o| o.status.success())
}

fn host_avx512() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
}

fn oracle() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/interval_oracle.py")
}

/// Runs the oracle on `results`; panics with its report on any difference.
fn check_with_oracle(dir: &Path, results: &[&str]) -> String {
    let out = Command::new("python3")
        .arg(oracle())
        .arg("check")
        .arg(dir.join("cases.txt"))
        .args(results.iter().map(|r| dir.join(r)))
        .output()
        .expect("python3 is needed for the exact oracle");
    let report = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    keep(dir, results);
    assert!(out.status.success(), "the oracle found differences:\n{report}");
    report
}

/// `IV_KEEP=<dir>`: copy the cases and results to a folder per test there.
fn keep(dir: &Path, results: &[&str]) {
    let Ok(to) = std::env::var("IV_KEEP") else { return };
    // One folder per test, named by its scratch folder's tag
    // (`y_pinned_interval_native_<pid>_<n>` keeps `interval_native`).
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    let tag = name.trim_start_matches("y_pinned_").rsplitn(3, '_').last().unwrap().to_string();
    let to = PathBuf::from(to).join(tag);
    std::fs::create_dir_all(&to).unwrap();
    for name in std::iter::once(&"cases.txt").chain(results.iter()) {
        let _ = std::fs::copy(dir.join(name), to.join(name));
    }
}

/// The results file line for one result.
fn line(backend: &str, op: &str, idx: usize, r0: u64, r1: u64) -> String {
    format!("{backend} {op} {idx} {r0:016x} {r1:016x}\n")
}

#[test]
fn every_operation_matches_the_exact_oracle_natively() {
    if !have("clang") {
        eprintln!("SKIP: no clang, so the emitted LLVM was not linked and run");
        return;
    }
    if !host_avx512() {
        eprintln!("SKIP: this CPU has no AVX-512, which interval arithmetic on the CPU needs");
        return;
    }
    let dir = scratch("native");
    let cs = cases();
    write_cases(&dir, &cs);
    std::fs::write(dir.join("iv.ysu"), host_source()).unwrap();
    let (ok, log) = y(&dir, "iv.ysu", &["--emit-llvm", "-o", "iv.ll"]);
    assert!(ok, "--emit-llvm failed:\n{log}");

    // The C harness: reads cases.txt, calls every r_<op>, prints results.
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n");
    c.push_str("static double d(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }\n");
    c.push_str("static uint64_t u(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }\n");
    for (name, ..) in OPS {
        writeln!(c, "double r_{name}(double, double, double, double, double, int32_t, int32_t);").unwrap();
    }
    c.push_str(
        "int main(int argc, char **argv) {\n  FILE *f = fopen(argv[1], \"r\");\n  \
         unsigned long long i, al, ah, bl, bh, v; int n;\n  \
         while (fscanf(f, \"%llu %llx %llx %llx %llx %llx %d\", &i, &al, &ah, &bl, &bh, &v, &n) == 7) {\n",
    );
    for (name, kind, _) in OPS {
        let args = "d(al), d(ah), d(bl), d(bh), d(v), n";
        let hi = if *kind == Kind::Iv { format!("u(r_{name}({args}, 1))") } else { "0".into() };
        writeln!(
            c,
            "    printf(\"%s {name} %llu %016llx %016llx\\n\", argv[2], i, (unsigned long long)u(r_{name}({args}, 0)), (unsigned long long){hi});"
        )
        .unwrap();
    }
    c.push_str("  }\n  return 0;\n}\n");
    std::fs::write(dir.join("harness.c"), c).unwrap();
    let mut files = Vec::new();
    for opt in ["-O0", "-O2"] {
        let bin = dir.join(format!("iv{opt}"));
        let built = Command::new("clang")
            .args([opt, "-Wno-override-module", "-o"])
            .arg(&bin)
            .arg(dir.join("harness.c"))
            .arg(dir.join("iv.ll"))
            .output()
            .unwrap();
        assert!(built.status.success(), "clang {opt}: {}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new(&bin).arg(dir.join("cases.txt")).arg(format!("native{opt}")).output().unwrap();
        assert!(run.status.success(), "the harness failed: {}", String::from_utf8_lossy(&run.stderr));
        let name = format!("results_native{opt}.txt");
        std::fs::write(dir.join(&name), &run.stdout).unwrap();
        files.push(name);
    }
    let names: Vec<&str> = files.iter().map(String::as_str).collect();
    let report = check_with_oracle(&dir, &names);
    eprintln!("{report}");
}

#[test]
fn every_operation_matches_the_exact_oracle_under_the_jit() {
    use y::cpu_jit::{CpuJit, JitValue};
    if !host_avx512() {
        eprintln!("SKIP: this CPU has no AVX-512, which interval arithmetic on the CPU needs");
        return;
    }
    let dir = scratch("jit");
    let cs = cases();
    write_cases(&dir, &cs);
    let jit = CpuJit::compile(&host_source()).expect("the JIT compiles the harness");
    let mut out = String::new();
    for (i, c) in cs.iter().enumerate() {
        for (name, kind, _) in OPS {
            let call = |which: i32| -> u64 {
                let args = [
                    JitValue::F64(f(c.x.0)),
                    JitValue::F64(f(c.x.1)),
                    JitValue::F64(f(c.y.0)),
                    JitValue::F64(f(c.y.1)),
                    JitValue::F64(f(c.v)),
                    JitValue::I32(c.n),
                    JitValue::I32(which),
                ];
                match unsafe { jit.call(&format!("r_{name}"), &args) }.expect("JIT call") {
                    JitValue::F64(r) => r.to_bits(),
                    other => panic!("r_{name} returned {other:?}"),
                }
            };
            let hi = if *kind == Kind::Iv { call(1) } else { 0 };
            out.push_str(&line("jit", name, i, call(0), hi));
        }
    }
    std::fs::write(dir.join("results_jit.txt"), out).unwrap();
    let report = check_with_oracle(&dir, &["results_jit.txt"]);
    eprintln!("{report}");
}

#[test]
fn every_operation_matches_the_exact_oracle_on_the_gpu() {
    use y::cuda_runtime::CudaContext;
    let dir = scratch("gpu");
    let cs = cases();
    write_cases(&dir, &cs);
    std::fs::write(dir.join("k.ysu"), kernel_source()).unwrap();
    let (ok, log) = y(&dir, "k.ysu", &["--emit-ptx", "-o", "k.ptx"]);
    assert!(ok, "--emit-ptx failed:\n{log}");
    let ptx = std::fs::read_to_string(dir.join("k.ptx")).unwrap();
    let Some(ctx) = CudaContext::new() else {
        eprintln!("SKIP: no CUDA driver, so the interval kernel was not run on a GPU");
        return;
    };
    let module = ctx.load_ptx(&ptx, "k").expect("the PTX loads");
    let (per, at) = slots();
    let mut input = Vec::with_capacity(cs.len() * 40);
    let mut ns = Vec::with_capacity(cs.len() * 4);
    for c in &cs {
        for b in [c.x.0, c.x.1, c.y.0, c.y.1, c.v] {
            input.extend_from_slice(&b.to_le_bytes());
        }
        ns.extend_from_slice(&c.n.to_le_bytes());
    }
    let out_len = cs.len() * per * 8;
    let bufs = [input, ns, vec![0xABu8; out_len]];
    let mut dev = Vec::new();
    for b in &bufs {
        let d = ctx.alloc(b.len()).unwrap();
        ctx.memcpy_htod_at(&d, 0, b).unwrap();
        dev.push(d);
    }
    let mut args: Vec<u64> = dev.iter().map(|b| b.device_ptr()).collect();
    args.push(cs.len() as u64);
    let blocks = cs.len().div_ceil(256) as u32;
    ctx.launch(&module, (blocks, 1, 1), (256, 1, 1), 0, &args).expect("launch");
    ctx.synchronize().expect("the kernel completes");
    let mut got = vec![0u8; out_len];
    ctx.memcpy_dtoh_at(&mut got, &dev[2], 0).unwrap();
    let word = |k: usize| u64::from_le_bytes(got[k * 8..k * 8 + 8].try_into().unwrap());
    let mut out = String::new();
    for i in 0..cs.len() {
        for (j, (name, kind, _)) in OPS.iter().enumerate() {
            let base = per * i + at[j];
            let hi = if *kind == Kind::Iv { word(base + 1) } else { 0 };
            out.push_str(&line("gpu", name, i, word(base), hi));
        }
    }
    std::fs::write(dir.join("results_gpu.txt"), out).unwrap();
    let report = check_with_oracle(&dir, &["results_gpu.txt"]);
    eprintln!("{report}");
}

// ───────────────────────────── the oracle's controls ─────────────────────────────

/// The oracle must fail a result one ulp too narrow, one ulp too wide, a
/// round-to-nearest end, a wrong Tribool and a missing result, and pass the
/// exact ones it is given.
#[test]
fn the_oracle_fails_wrong_results_and_passes_exact_ones() {
    let dir = scratch("oracle");
    let one = 1.0f64.to_bits();
    let three = 3.0f64.to_bits();
    let cs = [Case { x: (one, one), y: (three, three), v: one, n: 2 }];
    write_cases(&dir, &cs);
    // 1/3: rd 0x3FD5555555555555, ru 0x3FD5555555555556 (nearest is rd).
    let mut exact = String::new();
    for (name, kind, _) in OPS {
        let (r0, r1) = match *name {
            "add" => (4.0f64.to_bits(), 4.0f64.to_bits()),
            "sub" => ((-2.0f64).to_bits(), (-2.0f64).to_bits()),
            "mul" => (three, three),
            "div" => (0x3FD5_5555_5555_5555, 0x3FD5_5555_5555_5556),
            "neg" => ((-1.0f64).to_bits(), (-1.0f64).to_bits()),
            "sqrt" | "abs" | "square" | "pow" | "make" => (one, one),
            "min" | "hull" => (one, if *name == "hull" { three } else { one }),
            "max" => (three, three),
            "intersect" => (POS_INF, NEG_INF),
            "width" => (0, 0),
            "mid" => (one, 0),
            "lt" | "le" | "ne" | "is_valid" | "contains" => (1.0f64.to_bits(), 0),
            _ => (0, 0), // gt, ge, eq, subset, is_empty: false
        };
        let _ = kind;
        exact.push_str(&line("exact", name, 0, r0, r1));
    }
    std::fs::write(dir.join("exact.txt"), &exact).unwrap();
    check_with_oracle(&dir, &["exact.txt"]);

    let wrong_variants = [
        ("div_hi_rounded_to_nearest", "div", 0x3FD5_5555_5555_5555u64, 0x3FD5_5555_5555_5555u64),
        ("div_lo_one_ulp_low", "div", 0x3FD5_5555_5555_5554, 0x3FD5_5555_5555_5556),
        ("add_hi_one_ulp_high", "add", 4.0f64.to_bits(), 0x4010_0000_0000_0001),
        ("tribool", "lt", 2.0f64.to_bits(), 0),
        ("minus_zero", "width", SIGN, 0),
    ];
    for (tag, op, r0, r1) in wrong_variants {
        let text: String = exact
            .lines()
            .map(|l| if l.split_whitespace().nth(1) == Some(op) { line("exact", op, 0, r0, r1) } else { format!("{l}\n") })
            .collect();
        std::fs::write(dir.join(format!("{tag}.txt")), text).unwrap();
        let out = Command::new("python3")
            .arg(oracle())
            .args(["check"])
            .arg(dir.join("cases.txt"))
            .arg(dir.join(format!("{tag}.txt")))
            .output()
            .unwrap();
        assert!(!out.status.success(), "the oracle passed the {tag} result of {op}");
    }
    let missing: String = exact.lines().filter(|l| !l.contains(" mul ")).map(|l| format!("{l}\n")).collect();
    std::fs::write(dir.join("missing.txt"), missing).unwrap();
    let out = Command::new("python3").arg(oracle()).arg("check").arg(dir.join("cases.txt")).arg(dir.join("missing.txt")).output().unwrap();
    assert!(!out.status.success(), "the oracle passed a run with a missing result");
}

// ───────────────────────────── literals ─────────────────────────────

/// Decimal literals as written in Y, and the same decimal for the oracle.
fn literal_list() -> Vec<(String, String)> {
    let max = "179769313486231570814527423731704356798070567525844996598917476803157260780028538760589558632766878171540458953514382464234321326889464182768467546703537516986049910576551282076245490090389328944075868508455133942304583236903222948165808559332123348274797826204144723168738177180919299881250404026184124858368";
    let mut v: Vec<(String, String)> = [
        "0.1", "0.2", "0.3", "0.5", "1.0", "0.0", "2.5", "3.0", "123456789.123456789",
        "0.3333333333333333", "9007199254740993", "9007199254740993.0", "4503599627370497.5",
        // An integer whose nearest F64 is above it (2^53 + 4), next to one
        // whose nearest F64 is below it (2^53 + 1 gives 2^53).
        "9007199254740995",
    ]
    .iter()
    .map(|d| (d.to_string(), d.to_string()))
    .collect();
    v.push((format!("{max}.0"), max.to_string()));
    v.push((format!("{max}.5"), format!("{max}.5")));
    // Below the least subnormal (4.9e-324), and the least subnormal's decimal.
    let tiny = format!("0.{}1", "0".repeat(323));
    v.push((tiny.clone(), tiny));
    let least = format!("0.{}49406564584124654", "0".repeat(323));
    v.push((least.clone(), least));
    let negated: Vec<(String, String)> = v
        .iter()
        .filter(|(d, _)| d != "0.0")
        .take(6)
        .map(|(d, o)| (format!("-{d}"), format!("-{o}")))
        .collect();
    v.extend(negated);
    v
}

/// Each literal, as `interval(d, d)` and as `zero + d`, must hold the real
/// it spells, rounded outward exactly (the oracle's `literals` mode), on
/// the JIT and the GPU.
#[test]
fn literals_are_rounded_outward_from_their_decimal() {
    let lits = literal_list();
    let dir = scratch("literals");
    let mut host = String::new();
    for (k, (d, _)) in lits.iter().enumerate() {
        writeln!(
            host,
            "fn lit_{k}(form: I32, which: I32) -> F64 {{\n    let z: Interval = interval(0.0, 0.0);\n    \
             let x: Interval = interval({d}, {d});\n    if form == 1 {{ x = z + {d}; }}\n    \
             if which == 0 {{ return lo(x); }}\n    return hi(x);\n}}"
        )
        .unwrap();
    }
    host.push_str("fn main() -> I32 {\n    return 0;\n}\n");
    let mut text = String::new();
    if host_avx512() {
        use y::cpu_jit::{CpuJit, JitValue};
        let jit = CpuJit::compile(&host).expect("the JIT compiles the literals");
        for (k, (_, oracle_d)) in lits.iter().enumerate() {
            for form in 0..2 {
                let mut ends = [0u64; 2];
                for (which, end) in ends.iter_mut().enumerate() {
                    let r = unsafe { jit.call(&format!("lit_{k}"), &[JitValue::I32(form), JitValue::I32(which as i32)]) };
                    *end = match r.expect("call") {
                        JitValue::F64(v) => v.to_bits(),
                        other => panic!("{other:?}"),
                    };
                }
                writeln!(text, "{oracle_d} {:016x} {:016x}", ends[0], ends[1]).unwrap();
            }
        }
    } else {
        eprintln!("SKIP: no AVX-512, so the literals were not checked on the CPU");
    }
    // The GPU: one kernel writing both forms' ends of every literal.
    let mut k = String::from("kernel k(Out: GlobalMemory<F64>) {\n    let z: Interval = interval(0.0, 0.0);\n");
    for (i, (d, _)) in lits.iter().enumerate() {
        writeln!(
            k,
            "    let a{i}: Interval = interval({d}, {d});\n    let b{i}: Interval = z + {d};\n    \
             Out[{}] = lo(a{i});\n    Out[{}] = hi(a{i});\n    Out[{}] = lo(b{i});\n    Out[{}] = hi(b{i});",
            4 * i,
            4 * i + 1,
            4 * i + 2,
            4 * i + 3
        )
        .unwrap();
    }
    k.push_str("}\nfn main() {}\n");
    std::fs::write(dir.join("lits.ysu"), &k).unwrap();
    let (ok, log) = y(&dir, "lits.ysu", &["--emit-ptx", "-o", "lits.ptx"]);
    assert!(ok, "--emit-ptx failed:\n{log}");
    match y::cuda_runtime::CudaContext::new() {
        Some(ctx) => {
            let ptx = std::fs::read_to_string(dir.join("lits.ptx")).unwrap();
            let module = ctx.load_ptx(&ptx, "k").expect("load");
            let n = lits.len() * 4 * 8;
            let buf = ctx.alloc(n).unwrap();
            ctx.memcpy_htod_at(&buf, 0, &vec![0xABu8; n]).unwrap();
            ctx.launch(&module, (1, 1, 1), (1, 1, 1), 0, &[buf.device_ptr()]).expect("launch");
            ctx.synchronize().unwrap();
            let mut got = vec![0u8; n];
            ctx.memcpy_dtoh_at(&mut got, &buf, 0).unwrap();
            let w = |i: usize| u64::from_le_bytes(got[i * 8..i * 8 + 8].try_into().unwrap());
            for (i, (_, oracle_d)) in lits.iter().enumerate() {
                writeln!(text, "{oracle_d} {:016x} {:016x}", w(4 * i), w(4 * i + 1)).unwrap();
                writeln!(text, "{oracle_d} {:016x} {:016x}", w(4 * i + 2), w(4 * i + 3)).unwrap();
            }
        }
        None => eprintln!("SKIP: no CUDA driver, so the literals were not checked on a GPU"),
    }
    if text.is_empty() {
        return;
    }
    std::fs::write(dir.join("literals.txt"), &text).unwrap();
    let out = Command::new("python3").arg(oracle()).arg("literals").arg(dir.join("literals.txt")).output().unwrap();
    let report = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "literal rounding differs from the exact decimal:\n{report}");
    eprintln!("{report}");
    // A literal beyond the largest F64 is refused by the lexer, not rounded.
    // The largest F64's digits with a 2 in front: about 2 * 10^308.
    let max = literal_list().into_iter().map(|(_, o)| o).find(|o| o.len() > 300 && !o.contains('.')).unwrap();
    std::fs::write(dir.join("huge.ysu"), format!("fn main() -> I32 {{\n    let x: Interval = interval(1.0, 2{max}.0);\n    return 0;\n}}\n")).unwrap();
    let (ok, log) = y(&dir, "huge.ysu", &["--emit-llvm", "-o", "huge.ll"]);
    assert!(!ok && log.contains("Invalid floating-point literal"), "a literal above the largest F64 must be refused:\n{log}");
}

// ───────────────────────────── refusals ─────────────────────────────

/// Compiles `src` with `args` in a fresh directory: (success, log).
fn compile(tag: &str, src: &str, args: &[&str]) -> (bool, String) {
    let dir = scratch(tag);
    std::fs::write(dir.join("p.ysu"), src).unwrap();
    y(&dir, "p.ysu", args)
}

fn host_prog(body: &str) -> String {
    format!("@unsafe\nfn main() -> I32 {{\n    let x: Interval = interval(1.0, 2.0);\n    let y: Interval = interval(3.0, 4.0);\n    let v: F64 = 0.5;\n    let c: Tribool = x < y;\n{body}\n    return 0;\n}}\n")
}

/// Every misuse the front end refuses, each beside the same program written
/// the way it is accepted.
#[test]
fn misuses_are_refused_by_name_next_to_the_accepted_form() {
    let cases: &[(&str, &str, &str, &str)] = &[
        ("tribool_if", "    if c { print_int(1); }", "    if certainly(c) { print_int(1); }", "Tribool, which may be unknown"),
        ("tribool_not", "    let b: bool = !c;", "    let b: bool = !certainly(c);", "a Tribool may be unknown"),
        ("tribool_and", "    let b: Tribool = c && c;", "    let b: bool = certainly(c) && possibly(c);", "on a Tribool"),
        ("f64_operand", "    let z: Interval = x + v;", "    let z: Interval = x + interval(v, v);", "both operands must be intervals"),
        ("exp2", "    let z: Interval = exp2(x);", "    let z: Interval = exp(x);", "`exp2` is not defined on an Interval"),
        ("atan", "    let z: Interval = atan(x);", "    let z: Interval = sin(x);", "`atan` is not defined on an Interval"),
        ("modulo", "    let z: Interval = x % y;", "    let z: Interval = x / y;", "is not defined on intervals"),
        ("reversed", "    let z: Interval = interval(2.0, 1.0);", "    let z: Interval = interval(1.0, 2.0);", "low end above its high end"),
        ("literal_sum", "    let z: Interval = interval(0.1 + 0.2, 1.0);", "    let z: Interval = interval(0.1, 1.0);", "arithmetic on literals"),
        ("to_f64", "    let a: F64 = x;", "    let a: F64 = lo(x);", "Type mismatch"),
        ("alias", "    type Box = Interval;", "    let b: Interval = x;", "an alias of `Interval` is not supported"),
        ("bits", "    let u: U64 = f64_to_bits(x);", "    let u: U64 = f64_to_bits(lo(x));", "takes a F64"),
        ("print", "    print_int(x);", "    print_int(lo(x));", "not `Interval`"),
        ("arity", "    let z: Interval = pow(x);", "    let z: Interval = pow(x, 2);", "`pow` takes (Interval, I32)"),
        ("match", "    match x { _ => print_int(1), }", "    match 1 { _ => print_int(1), }", "Interval"),
    ];
    let mut failures = Vec::new();
    for (tag, bad, good, want) in cases {
        let (ok, log) = compile(&format!("bad_{tag}"), &host_prog(bad), &["--emit-llvm", "-o", "p.ll"]);
        if ok || !log.contains(want) {
            failures.push(format!("{tag}: `{bad}` was not refused with \"{want}\":\n{}", brief(&log)));
        }
        let (ok, log) = compile(&format!("good_{tag}"), &host_prog(good), &["--emit-llvm", "-o", "p.ll"]);
        if !ok {
            failures.push(format!("{tag}: the accepted form `{good}` failed:\n{}", brief(&log)));
        }
    }
    // Places an interval cannot be held, beside the places it can.
    let slots: &[(&str, &str, &str)] = &[
        ("struct S {\n    a: Interval,\n}\nfn main() -> I32 { return 0; }\n", "struct S {\n    a: F64,\n}\nfn main() -> I32 { return 0; }\n", "field"),
        ("struct Interval {\n    a: F64,\n}\nfn main() -> I32 { return 0; }\n", "struct Iv {\n    a: F64,\n}\nfn main() -> I32 { return 0; }\n", "built-in type of Y"),
        ("fn f(a: [Interval; 2]) -> I32 { return 0; }\nfn main() -> I32 { return 0; }\n", "fn f(a: Interval) -> I32 { return 0; }\nfn main() -> I32 { return 0; }\n", "inside an array"),
        ("kernel k(x: Interval, Out: GlobalMemory<F64>) {\n    Out[0] = lo(x);\n}\nfn main() {}\n", "kernel k(X: GlobalMemory<F64>, Out: GlobalMemory<F64>) {\n    let x: Interval = interval(X[0], X[1]);\n    Out[0] = lo(x);\n}\nfn main() {}\n", "kernel parameter"),
        ("kernel k(X: GlobalMemory<Interval>, Out: GlobalMemory<F64>) {\n    Out[0] = 1.0;\n}\nfn main() {}\n", "kernel k(X: GlobalMemory<F64>, Out: GlobalMemory<F64>) {\n    Out[0] = 1.0;\n}\nfn main() {}\n", "inside an array"),
        ("kernel k(X: GlobalMemory<F64>, Out: GlobalMemory<F64>) {\n    let x: Interval = interval(X[0], X[1]);\n    Out[0] = x;\n}\nfn main() {}\n", "kernel k(X: GlobalMemory<F64>, Out: GlobalMemory<F64>) {\n    let x: Interval = interval(X[0], X[1]);\n    Out[0] = hi(x);\n}\nfn main() {}\n", "can only be assigned to a variable of that type"),
        ("kernel k(X: GlobalMemory<F64>, Out: GlobalMemory<F64>) {\n    let x: Interval = interval(X[0], X[1]);\n    store(Out[0], x);\n}\nfn main() {}\n", "kernel k(X: GlobalMemory<F64>, Out: GlobalMemory<F64>) {\n    let x: Interval = interval(X[0], X[1]);\n    store(Out[0], lo(x));\n}\nfn main() {}\n", "`store` does not take an `Interval`"),
    ];
    for (i, (bad, good, want)) in slots.iter().enumerate() {
        let args: &[&str] = if bad.contains("kernel") { &["--emit-ptx", "-o", "p.ptx"] } else { &["--emit-llvm", "-o", "p.ll"] };
        let (ok, log) = compile(&format!("slot_bad_{i}"), bad, args);
        if ok || !log.contains(want) {
            failures.push(format!("slot {i}: not refused with \"{want}\":\n{bad}\n{}", brief(&log)));
        }
        let (ok, log) = compile(&format!("slot_good_{i}"), good, args);
        if !ok {
            failures.push(format!("slot {i}: the accepted form failed:\n{good}\n{}", brief(&log)));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// Every backend without intervals refuses a program that uses them, by
/// name; the same backend does not say so for the program without them.
#[test]
fn backends_without_intervals_refuse_them_by_name() {
    let with = "fn f(a: F64) -> F64 {\n    let x: Interval = interval(a, a);\n    return hi(x);\n}\nfn main() -> I32 {\n    return 0;\n}\n";
    let without = "fn f(a: F64) -> F64 {\n    return a;\n}\nfn main() -> I32 {\n    return 0;\n}\n";
    let mut failures = Vec::new();
    for flag in ["--emit-cpu", "--emit-native", "--target=r1cs", "--emit-coprocessor", "--emit-zk-ptx"] {
        let want = format!("{flag} has no interval arithmetic");
        let (ok, log) = compile("backend_with", with, &[flag, "-o", "out"]);
        if ok || !log.contains("function `f` uses `Interval`") || !log.contains(&want) {
            failures.push(format!("{flag}: not refused by name:\n{log}"));
        }
        let (_, log) = compile("backend_without", without, &[flag, "-o", "out"]);
        if log.contains(&want) {
            failures.push(format!("{flag}: refused a program without intervals:\n{log}"));
        }
    }
    // --portable takes AVX-512 away, and with it interval arithmetic on the CPU.
    let (ok, log) = compile("portable", with, &["--portable", "--emit-llvm", "-o", "p.ll"]);
    if ok || !log.contains("this host has no AVX-512 (or --portable was given)") {
        failures.push(format!("--portable: not refused:\n{log}"));
    }
    let (ok, log) = compile("portable_without", without, &["--portable", "--emit-llvm", "-o", "p.ll"]);
    if !ok {
        failures.push(format!("--portable: refused a program without intervals:\n{log}"));
    }
    if host_avx512() {
        let (ok, log) = compile("avx512", with, &["--emit-llvm", "-o", "p.ll"]);
        if !ok {
            failures.push(format!("the default LLVM backend refused intervals on an AVX-512 host:\n{log}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

// ───────────────────────────── the floating-point state ─────────────────────────────

/// A process whose MXCSR flushes subnormals (FTZ, DAZ) or rounds other than
/// to nearest must not compute intervals: the function stops, with its
/// line, before it computes anything. With the default state it runs.
#[test]
fn a_flushing_or_rounding_mxcsr_stops_the_program() {
    if !have("clang") || !host_avx512() {
        eprintln!("SKIP: needs clang and AVX-512");
        return;
    }
    let dir = scratch("mxcsr");
    let src = "fn third(a: F64) -> F64 {\n    let x: Interval = interval(a, a) / 3;\n    return hi(x);\n}\nfn main() -> I32 {\n    return 0;\n}\n";
    std::fs::write(dir.join("m.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "m.ysu", &["--emit-llvm", "-o", "m.ll"]);
    assert!(ok, "{log}");
    let c = "#include <stdio.h>\n#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n#include <xmmintrin.h>\n\
             double third(double);\nint main(int argc, char **argv) {\n  unsigned set = (unsigned)strtoul(argv[1], 0, 16);\n  \
             _mm_setcsr(_mm_getcsr() | set);\n  double r = third(1.0);\n  uint64_t b; memcpy(&b, &r, 8);\n  \
             printf(\"%016llx\\n\", (unsigned long long)b);\n  return 0;\n}\n";
    std::fs::write(dir.join("m.c"), c).unwrap();
    for opt in ["-O0", "-O2"] {
        let bin = dir.join(format!("m{opt}"));
        let built = Command::new("clang").args([opt, "-Wno-override-module", "-o"]).arg(&bin).arg(dir.join("m.c")).arg(dir.join("m.ll")).output().unwrap();
        assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
        // Default state, and an exception flag (not a mode): it runs, and
        // 1/3 rounded up is 0x3FD5555555555556.
        for set in ["0", "1"] {
            let run = Command::new(&bin).arg(set).output().unwrap();
            assert!(run.status.success(), "{opt} MXCSR |= {set}: {}", String::from_utf8_lossy(&run.stdout));
            assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "3fd5555555555556", "{opt} MXCSR |= {set}");
        }
        for (set, what) in [("8000", "FTZ"), ("40", "DAZ"), ("2000", "round down"), ("4000", "round up"), ("6000", "round to zero")] {
            let run = Command::new(&bin).arg(set).output().unwrap();
            let out = String::from_utf8_lossy(&run.stdout);
            assert_eq!(run.status.code(), Some(1), "{opt} {what}: the program must stop, printed {out}");
            assert!(out.contains("Y: line 1: the CPU's floating-point control register"), "{opt} {what}: {out}");
            assert!(!out.contains("3fd5"), "{opt} {what}: a result was printed after the stop: {out}");
        }
    }
}

// ───────────────────────────── what survives the optimizers ─────────────────────────────

/// The x86 assembly at -O0 and -O2: every scalar add, subtract, multiply,
/// divide and square root in the interval functions carries `{rd-sae}` or
/// `{ru-sae}`, both appear, and nothing is fused into an FMA. `mid` (round
/// to nearest by its rule) is left out.
#[test]
fn the_cpu_assembly_keeps_each_rounding() {
    if !have("clang") {
        eprintln!("SKIP: no clang");
        return;
    }
    let dir = scratch("asm");
    std::fs::write(dir.join("iv.ysu"), host_source()).unwrap();
    let (ok, log) = y(&dir, "iv.ysu", &["--emit-llvm", "-o", "iv.ll"]);
    if !ok && log.contains("no AVX-512") {
        eprintln!("SKIP: no AVX-512");
        return;
    }
    assert!(ok, "{log}");
    for opt in ["-O0", "-O2"] {
        let out = Command::new("clang").args([opt, "-S", "-Wno-override-module", "-o", "-"]).arg(dir.join("iv.ll")).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let asm = String::from_utf8_lossy(&out.stdout);
        // Each r_NAME, and the full operations its fast path calls (kept out
        // of line, so not part of any r_NAME).
        let fulls = ["add", "sub", "mul", "div", "sqrt", "square", "neg"].map(|n| format!("__y_iv_{n}_full"));
        let names = ["add", "sub", "mul", "div", "sqrt", "square", "pow", "width", "lt", "contains"].map(|n| format!("r_{n}"));
        for name in names.iter().chain(fulls.iter()) {
            let name = name.as_str();
            let start = asm.find(&format!("\n{name}:")).unwrap_or_else(|| panic!("no {name} in the {opt} assembly"));
            let body = &asm[start..];
            let body = &body[..body.find("\n.Lfunc_end").unwrap_or(body.len())];
            let mut down = 0;
            let mut up = 0;
            for l in body.lines() {
                let l = l.trim();
                if l.contains("fmadd") || l.contains("fmsub") {
                    panic!("{opt} {name}: fused multiply-add `{l}`");
                }
                let m = l.split_whitespace().next().unwrap_or("");
                if ["vaddsd", "vsubsd", "vmulsd", "vdivsd", "vsqrtsd", "addsd", "subsd", "mulsd", "divsd", "sqrtsd"].contains(&m) {
                    if l.contains("{rd-sae}") {
                        down += 1;
                    } else if l.contains("{ru-sae}") {
                        up += 1;
                    } else {
                        panic!("{opt} {name}: `{l}` rounds by MXCSR, not by the instruction");
                    }
                }
            }
            // `width` rounds up only; the comparisons round nothing; `-x`
            // rounds only to make a zero end +0 (`x + 0` rounded up).
            let (need_down, need_up) = match name {
                "r_lt" | "r_contains" => (false, false),
                "r_width" | "__y_iv_neg_full" => (false, true),
                _ => (true, true),
            };
            assert!(
                (!need_down || down > 0) && (!need_up || up > 0) && (need_down || down == 0),
                "{opt} {name}: {down} rounded down, {up} rounded up"
            );
        }
    }
}

/// The PTX and the SASS ptxas makes from it. The PTX: every `.f64`
/// operation carries `.rm`, `.rp` or (`mid`'s five) `.rn`, and nothing is `.ftz`,
/// `.approx` or `.f32`. The SASS: an interval `x * y + z` is six `DMUL.RM`
/// and six `DMUL.RP` (two each on the multiplication's fast path, four on
/// its full one), two `DADD.RM`, five `DADD.RP` (one each on the addition's
/// two paths, and one for each `interval(a, b)`: its test, `b - a` rounded
/// up) and no `DFMA` (nothing contracted); division and the square root end
/// in `DFMA.RM` / `DFMA.RP`.
#[test]
fn the_gpu_code_keeps_each_rounding() {
    let dir = scratch("sass");
    std::fs::write(dir.join("k.ysu"), kernel_source()).unwrap();
    let (ok, log) = y(&dir, "k.ysu", &["--emit-ptx", "-o", "k.ptx"]);
    assert!(ok, "{log}");
    let ptx = std::fs::read_to_string(dir.join("k.ptx")).unwrap();
    let mut counts = std::collections::BTreeMap::new();
    for l in ptx.lines() {
        let l = l.trim();
        assert!(!l.contains(".ftz") && !l.contains(".approx"), "{l}");
        let op = l.split_whitespace().next().unwrap_or("");
        if op.ends_with(".f64") && ["add.", "sub.", "mul.", "div.", "sqrt.", "fma."].iter().any(|p| op.starts_with(p)) {
            assert!(op.contains(".rm.") || op.contains(".rp.") || op.contains(".rn."), "`{l}` has no rounding of its own");
            *counts.entry(op.to_string()).or_insert(0) += 1;
        }
        if op.ends_with(".f32") && ["add.", "sub.", "mul.", "div.", "sqrt.", "fma.", "rcp."].iter().any(|p| op.starts_with(p)) {
            panic!("f32 arithmetic in the interval kernel: {l}");
        }
    }
    for want in ["add.rm.f64", "add.rp.f64", "sub.rm.f64", "sub.rp.f64", "mul.rm.f64", "mul.rp.f64", "div.rm.f64", "div.rp.f64", "sqrt.rm.f64", "sqrt.rp.f64"] {
        assert!(counts.contains_key(want), "no {want} in the kernel: {counts:?}");
    }
    let rn: usize = counts.iter().filter(|(k, _)| k.contains(".rn.")).map(|(_, v)| v).sum();
    // `mid` alone rounds to nearest: lo + hi, its half, and lo / 2 + hi / 2.
    assert_eq!(rn, 5, "only mid's two sums and three halvings round to nearest: {counts:?}");

    if !have("ptxas") || !have("cuobjdump") {
        eprintln!("SKIP: no ptxas or cuobjdump, so the SASS was not read");
        return;
    }
    let sass_of = |src: &str, tag: &str| -> String {
        std::fs::write(dir.join(format!("{tag}.ysu")), src).unwrap();
        let (ok, log) = y(&dir, &format!("{tag}.ysu"), &["--emit-ptx", "-o", &format!("{tag}.ptx")]);
        assert!(ok, "{log}");
        let cubin = dir.join(format!("{tag}.cubin"));
        let a = Command::new("ptxas").args(["-arch=sm_89", "-o"]).arg(&cubin).arg(dir.join(format!("{tag}.ptx"))).output().unwrap();
        assert!(a.status.success(), "ptxas: {}", String::from_utf8_lossy(&a.stderr));
        let d = Command::new("cuobjdump").arg("-sass").arg(&cubin).output().unwrap();
        String::from_utf8_lossy(&d.stdout).into_owned()
    };
    let count = |sass: &str, m: &str| sass.lines().filter(|l| l.split_whitespace().any(|w| w == m)).count();
    let fma_src = "kernel k(X: GlobalMemory<F64>, Out: GlobalMemory<F64>) {\n    \
                   let x: Interval = interval(X[0], X[1]);\n    let y: Interval = interval(X[2], X[3]);\n    \
                   let z: Interval = interval(X[4], X[5]);\n    let r: Interval = x * y + z;\n    \
                   Out[0] = lo(r);\n    Out[1] = hi(r);\n}\nfn main() {}\n";
    let s = sass_of(fma_src, "fma");
    for (m, n) in [("DMUL.RM", 6), ("DMUL.RP", 6), ("DADD.RM", 2), ("DADD.RP", 5)] {
        assert_eq!(count(&s, m), n, "{m} in the SASS of x * y + z:\n{s}");
    }
    for m in ["DFMA", "DMUL", "DADD", "DFMA.RM", "DFMA.RP"] {
        assert_eq!(count(&s, m), 0, "{m} in the SASS of x * y + z:\n{s}");
    }
    for (op, tag) in [("x / y", "div"), ("sqrt(x)", "sqrt")] {
        let src = format!(
            "kernel k(X: GlobalMemory<F64>, Out: GlobalMemory<F64>) {{\n    let x: Interval = interval(X[0], X[1]);\n    \
             let y: Interval = interval(X[2], X[3]);\n    let r: Interval = {op};\n    Out[0] = lo(r);\n    Out[1] = hi(r);\n}}\nfn main() {{}}\n"
        );
        let s = sass_of(&src, tag);
        assert!(count(&s, "DFMA.RM") > 0 && count(&s, "DFMA.RP") > 0, "{op}: no directed final step:\n{s}");
    }
}

// ───────────────────────────── loops, assignment, the debugger ─────────────────────────────

/// An interval assigned in a loop (`+=`, `*=`, `=`) gives the same bits on
/// the JIT and the GPU, and an F64 taken from it before the loop
/// (`lo(x)`) keeps its value when the interval changes.
#[test]
fn loops_and_assignment_agree_between_the_jit_and_the_gpu() {
    let body = "    let s: Interval = 0.0;\n    let keep: F64 = lo(x);\n    \
                @invariant(j >= 0)\n    for j in 0..12 {\n        s += x;\n        s *= 0.5;\n        x = x * 1.5;\n    }\n";
    let inputs = [(1.0f64, 2.0f64), (0.1, 0.3), (-3.0, 7.0), (1e-310, 2e-310), (1e300, 1e301)];
    let host = format!(
        "fn run(a: F64, b: F64, which: I32) -> F64 {{\n    let x: Interval = interval(a, b);\n{body}    \
         if which == 0 {{ return lo(s); }}\n    if which == 1 {{ return hi(s); }}\n    \
         if which == 2 {{ return keep; }}\n    if which == 3 {{ return lo(x); }}\n    return hi(x);\n}}\n\
         fn main() -> I32 {{\n    return 0;\n}}\n"
    );
    let kernel = format!(
        "kernel k(X: GlobalMemory<F64>, Out: GlobalMemory<F64>) {{\n    let i: I32 = thread_idx_x();\n    \
         let x: Interval = interval(X[2 * i], X[2 * i + 1]);\n{body}    Out[5 * i] = lo(s);\n    \
         Out[5 * i + 1] = hi(s);\n    Out[5 * i + 2] = keep;\n    Out[5 * i + 3] = lo(x);\n    Out[5 * i + 4] = hi(x);\n}}\nfn main() {{}}\n"
    );
    let dir = scratch("loops");
    std::fs::write(dir.join("k.ysu"), &kernel).unwrap();
    let (ok, log) = y(&dir, "k.ysu", &["--emit-ptx", "-o", "k.ptx"]);
    assert!(ok, "{log}");
    if !host_avx512() {
        eprintln!("SKIP: no AVX-512");
        return;
    }
    use y::cpu_jit::{CpuJit, JitValue};
    let jit = CpuJit::compile(&host).expect("the JIT compiles the loop");
    let mut cpu = Vec::new();
    for (a, b) in inputs {
        for which in 0..5 {
            match unsafe { jit.call("run", &[JitValue::F64(a), JitValue::F64(b), JitValue::I32(which)]) }.unwrap() {
                JitValue::F64(v) => cpu.push(v.to_bits()),
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(cpu[cpu.len() - 3], a.to_bits(), "keep changed when x was assigned");
    }
    let Some(ctx) = y::cuda_runtime::CudaContext::new() else {
        eprintln!("SKIP: no CUDA driver");
        return;
    };
    let ptx = std::fs::read_to_string(dir.join("k.ptx")).unwrap();
    let module = ctx.load_ptx(&ptx, "k").unwrap();
    let input: Vec<u8> = inputs.iter().flat_map(|(a, b)| [a.to_le_bytes(), b.to_le_bytes()]).flatten().collect();
    let xin = ctx.alloc(input.len()).unwrap();
    ctx.memcpy_htod_at(&xin, 0, &input).unwrap();
    let n = inputs.len() * 5 * 8;
    let out = ctx.alloc(n).unwrap();
    ctx.memcpy_htod_at(&out, 0, &vec![0xABu8; n]).unwrap();
    ctx.launch(&module, (1, 1, 1), (inputs.len() as u32, 1, 1), 0, &[xin.device_ptr(), out.device_ptr()]).unwrap();
    ctx.synchronize().unwrap();
    let mut got = vec![0u8; n];
    ctx.memcpy_dtoh_at(&mut got, &out, 0).unwrap();
    let gpu: Vec<u64> = got.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(gpu, cpu, "the GPU and the JIT differ");
}

/// gdb shows an interval local as its two ends and a Tribool by name.
#[test]
fn the_debugger_shows_intervals_and_tribools() {
    if !have("gdb") || !have("clang") || !host_avx512() {
        eprintln!("SKIP: needs gdb, clang and AVX-512");
        return;
    }
    let dir = scratch("gdb");
    let src = "fn main() -> I32 {\n    let x: Interval = interval(1.0, 2.0);\n    let c: Tribool = x < 3;\n    \
               let u: Tribool = x < 1.5;\n    let w: F64 = width(x);\n    print_int(w);\n    return 0;\n}\n";
    std::fs::write(dir.join("g.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "g.ysu", &["-g", "-o", "g"]);
    assert!(ok, "{log}");
    std::fs::write(dir.join("g.cmd"), "set debuginfod enabled off\nbreak g.ysu:6\nrun\nprint x\nprint c\nprint u\nkill\nquit\n").unwrap();
    let out = Command::new("gdb").args(["-q", "-batch", "-x"]).arg(dir.join("g.cmd")).arg(dir.join("g")).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("= {lo = 1, hi = 2}"), "{text}");
    assert!(text.contains("= true"), "{text}");
    assert!(text.contains("= unknown"), "{text}");
}

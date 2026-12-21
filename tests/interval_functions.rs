//! `sin`, `cos`, `tan`, `log`, `exp` and `pi()` on intervals
//! (`src/interval/elementary.rs` and its two lowerings), on every backend
//! that has them, against `tests/interval_functions_oracle.py`, written
//! separately: mpmath at 600 bits, sharing nothing with the compiler.
//!
//! Each result must hold the function's true range over its operand, follow
//! the rules for NaI, the empty set and the domains, and be at most the
//! oracle's budget of F64s wider than the tightest result on each side. The
//! cases: special points (zeros, subnormals, near 1, near the reduction's
//! edges, near overflow and underflow), the F64s closest to multiples of
//! pi/2 below 300,000 pi/2, intervals around peaks, dips and poles, infinite
//! ends, the empty set, NaI, and random ones; run natively (`--emit-llvm`
//! linked with a C harness at -O0 and -O2), under the JIT and in a kernel on
//! the GPU, every backend's bits compared with every other's.
//! `IVF_N` sets the number of random cases (default 3000), `IVF_SEED` the
//! seed, `IVF_KEEP=<dir>` keeps the cases and results.
#[path = "common/pinned.rs"]
mod pinned;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

const FUNCS: [&str; 6] = ["sin", "cos", "tan", "log", "exp", "pi"];

const POS_INF: u64 = 0x7FF0_0000_0000_0000;
const NEG_INF: u64 = 0xFFF0_0000_0000_0000;
const QNAN: u64 = 0x7FF8_0000_0000_0000;
const SIGN: u64 = 1 << 63;

fn f(b: u64) -> f64 {
    f64::from_bits(b)
}
fn num(x: f64) -> u64 {
    x.to_bits()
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

/// The F64s nearest k pi/2 that are closest to it, for k up to 300,000
/// (`interval_functions_oracle.py near_pio2 12 300000`): the hardest
/// arguments to reduce.
const NEAR_PIO2: [u64; 12] = [
    0x41139c6fd67805a7,
    0x41193c05c9ed3cbc,
    0x410bf9b3c6059d24,
    0x411bf9b3c6059d24,
    0x4100dec1da5fa53f,
    0x4110dec1da5fa53f,
    0x40f65a1dd290660f,
    0x41065a1dd290660f,
    0x41165a1dd290660f,
    0x40e67e57cdd4dc54,
    0x40f67e57cdd4dc54,
    0x41067e57cdd4dc54,
];

/// Special points: each with its neighbours and negation.
fn specials() -> Vec<u64> {
    use std::f64::consts::*;
    let mut base: Vec<f64> = vec![
        0.0,
        f64::MIN_POSITIVE,
        1e-300,
        1e-150,
        1e-20,
        1e-8,
        1e-4,
        0.1,
        0.25,
        0.5,
        LN_2,
        0.75,
        FRAC_PI_4,
        FRAC_1_SQRT_2,
        1.0,
        SQRT_2,
        FRAC_PI_2,
        2.0,
        E,
        3.0,
        PI,
        4.0,
        3.0 * FRAC_PI_2,
        5.0,
        TAU,
        7.0,
        10.0,
        100.0,
        355.0,
        1000.0,
        1e5,
        1e6,
        2097152.0, // 2^21
        3e6,
        1e7,
        1e9,
        1e10,
        1e15,
        1125899906842624.0, // 2^50
        2251799813685248.0, // 2^51
        1e20,
        1e300,
        f64::MAX,
        // exp's edges: ln MAX = 709.78..., EXP_X_MAX = 709.8, the subnormal
        // threshold ln 2^-1022 = -708.39..., ln 2^-1074 = -744.44...,
        // ln 2^-1075 = -745.13..., EXP_X_MIN = -745.2.
        709.0,
        709.782712893384,
        709.7827128933841,
        709.8,
        710.0,
        708.3964185322641,
        744.4400719213812,
        745.1332191019411,
        745.2,
        746.0,
        36.0,
        37.0,
        // k ln 2 for exp's reduction: halfway points of rint.
        0.5 * LN_2,
        1.5 * LN_2,
        1000.5 * LN_2,
    ];
    for k in [1.0f64, 2.0, 3.0, 5.0, 7.0, 100.0, 1000.0, 65536.0, 1048575.0] {
        base.push(k * FRAC_PI_2);
    }
    let mut out = vec![1u64]; // the least subnormal
    out.push(0x000F_FFFF_FFFF_FFFF); // the greatest subnormal
    out.push(0x0000_0000_0000_1234);
    for x in base {
        let b = num(x);
        for v in [b, b.wrapping_add(1), b.wrapping_sub(1)] {
            if f(v).is_finite() {
                out.push(v);
                out.push(v ^ SIGN);
            }
        }
    }
    for b in NEAR_PIO2 {
        for v in [b, b + 1, b - 1] {
            out.push(v);
            out.push(v ^ SIGN);
        }
    }
    out.retain(|&b| b != SIGN); // -0 becomes +0 in an interval anyway
    out.sort_unstable();
    out.dedup();
    out
}

fn ordered(a: u64, b: u64) -> (u64, u64) {
    if f(a) <= f(b) {
        (a, b)
    } else {
        (b, a)
    }
}

fn random_value(r: &mut Rng, sp: &[u64]) -> u64 {
    match r.below(8) {
        0..=2 => sp[r.below(sp.len())],
        3..=4 => {
            // An F64 of magnitude 2^-30 to 2^60, either sign.
            let e = 993 + r.below(91) as u64; // biased exponents 993..=1083
            (r.next() & (SIGN | ((1 << 52) - 1))) | (e << 52)
        }
        5 => {
            // Any finite F64, uniform over the bits.
            loop {
                let b = r.next();
                if f(b).is_finite() {
                    return b;
                }
            }
        }
        6 => {
            // Inside exp's range.
            let x = (r.next() >> 11) as f64 / (1u64 << 53) as f64;
            num(-745.5 + 1456.0 * x)
        }
        _ => {
            // Near 1, where log is hardest to keep tight.
            let d = r.below(1 << 20) as u64;
            if r.below(2) == 0 {
                num(1.0) + d
            } else {
                num(1.0) - d
            }
        }
    }
}

/// The cases: `(xl, xh)` bits; `(+inf, -inf)` is the empty set.
fn cases() -> Vec<(u64, u64)> {
    let sp = specials();
    let mut out: Vec<(u64, u64)> = sp.iter().map(|&b| (b, b)).collect();
    // Around peaks, dips and poles: [c - w, c + w] and one-sided ones.
    use std::f64::consts::FRAC_PI_2;
    for k in -9i32..=9 {
        let c = f64::from(k) * FRAC_PI_2;
        for w in [1e-12, 1e-6, 0.1, 1.0] {
            out.push((num(c - w), num(c + w)));
            out.push((num(c), num(c + w)));
            out.push((num(c - w), num(c)));
        }
    }
    // Wide and infinite ones, and the special ones.
    for (a, b) in [
        (num(0.0), num(1.0)),
        (num(-1.0), num(1.0)),
        (num(0.5), num(2.0)),
        (num(1.0), num(1e300)),
        (num(1e-300), num(1.0)),
        (1, num(1.0)),
        (num(-1.0), num(0.0)),
        (num(0.0), num(0.0)),
        (num(0.0), POS_INF),
        (num(1.0), POS_INF),
        (NEG_INF, num(0.0)),
        (NEG_INF, num(-700.0)),
        (NEG_INF, POS_INF),
        (num(-800.0), num(800.0)),
        (num(700.0), num(720.0)),
        (num(-750.0), num(-740.0)),
        (num(3.0), num(4.0)),
        (num(0.0), num(7.0)),
        (num(1e15), num(1e15 + 8.0)),
        (num(1e10), num(1e10 + 100.0)),
        (num(1e20), num(1e20)),
        (POS_INF, NEG_INF), // the empty set
        (QNAN, QNAN),       // NaI
        (num(2.0), num(1.0)),
        (POS_INF, POS_INF),
        (NEG_INF, NEG_INF),
        (num(1.0), QNAN),
    ] {
        out.push((a, b));
    }
    let seed = std::env::var("IVF_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(20261220u64);
    let n = std::env::var("IVF_N").ok().and_then(|s| s.parse().ok()).unwrap_or(3000usize);
    let mut r = Rng(seed);
    for _ in 0..n {
        let a = random_value(&mut r, &sp);
        let c = match r.below(4) {
            0 => (a, a),
            1 => ordered(a, a.wrapping_add(1 + r.below(8) as u64)),
            2 => ordered(a, random_value(&mut r, &sp)),
            _ => {
                // A narrow interval: a to a + |a| * 2^-e.
                let e = 1 + r.below(40) as i32;
                let b = f(a) + f(a).abs() * 2f64.powi(-e);
                if b.is_finite() {
                    ordered(a, num(b))
                } else {
                    (a, a)
                }
            }
        };
        if f(c.0).is_finite() && f(c.1).is_finite() {
            out.push(c);
        }
    }
    out
}

fn write_cases(dir: &Path, cs: &[(u64, u64)]) {
    let mut s = String::new();
    for (i, c) in cs.iter().enumerate() {
        writeln!(s, "{i} {:016x} {:016x}", c.0, c.1).unwrap();
    }
    std::fs::write(dir.join("cases.txt"), s).unwrap();
}

// ───────────────────────────── the programs ─────────────────────────────

const MK: &str = "fn mk(a: F64, b: F64) -> Interval {
    if f64_to_bits(a) == 9218868437227405312 {
        if f64_to_bits(-b) == 9218868437227405312 {
            return empty();
        }
    }
    return interval(a, b);
}
";

fn call(name: &str) -> String {
    if name == "pi" {
        "pi()".into()
    } else {
        format!("{name}(x)")
    }
}

/// `r_<f>(al, ah, which)`: the low end (`which` 0) or high end of `f(x)`.
fn host_source() -> String {
    let mut s = String::from(MK);
    for name in FUNCS {
        writeln!(
            s,
            "fn r_{name}(al: F64, ah: F64, which: I32) -> F64 {{\n    let x: Interval = mk(al, ah);\n    \
             let r: Interval = {};\n    if which == 0 {{ return lo(r); }}\n    return hi(r);\n}}",
            call(name)
        )
        .unwrap();
    }
    s.push_str("fn main() -> I32 {\n    return 0;\n}\n");
    s
}

/// One kernel computing every function of case `i` into `Out`.
fn kernel_source() -> String {
    let per = 2 * FUNCS.len();
    let mut s = String::from(
        "kernel k(C: GlobalMemory<F64>, Out: GlobalMemory<F64>, N: I32) {\n    \
         let i: I32 = block_idx_x() * 128 + thread_idx_x();\n    if i < N {\n        \
         let al: F64 = C[2 * i];\n        let ah: F64 = C[2 * i + 1];\n        \
         let x: Interval = interval(al, ah);\n        \
         if f64_to_bits(al) == 9218868437227405312 {\n            \
         if f64_to_bits(-ah) == 9218868437227405312 { x = empty(); }\n        }\n",
    );
    for (j, name) in FUNCS.iter().enumerate() {
        writeln!(
            s,
            "        let r{j}: Interval = {};\n        Out[{per} * i + {}] = lo(r{j});\n        \
             Out[{per} * i + {}] = hi(r{j});",
            call(name),
            2 * j,
            2 * j + 1
        )
        .unwrap();
    }
    s.push_str("    }\n}\nfn main() {}\n");
    s
}

// ───────────────────────────── running ─────────────────────────────

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("ivf_{tag}"), pinned::SM_PINNED)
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

fn have(tool: &str) -> bool {
    Command::new(tool).arg("--version").output().is_ok_and(|o| o.status.success())
}

fn host_avx512() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
}

fn oracle() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/interval_functions_oracle.py")
}

/// Runs the oracle; panics with its report on any failure.
fn check_with_oracle(dir: &Path, results: &[String]) -> String {
    let out = Command::new("python3")
        .arg(oracle())
        .arg("check")
        .arg(dir.join("cases.txt"))
        .args(results.iter().map(|r| dir.join(r)))
        .output()
        .expect("python3 is needed for the oracle");
    let report = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    if let Ok(to) = std::env::var("IVF_KEEP") {
        let to = PathBuf::from(to);
        std::fs::create_dir_all(&to).unwrap();
        for name in std::iter::once(&"cases.txt".to_string()).chain(results.iter()) {
            let _ = std::fs::copy(dir.join(name), to.join(name));
        }
        std::fs::write(to.join("report.txt"), &report).unwrap();
    }
    assert!(
        !report.contains("No module named 'mpmath'"),
        "the oracle needs mpmath (pip install mpmath); this test does not skip without it:\n{report}"
    );
    assert!(out.status.success(), "the oracle found failures:\n{report}");
    report
}

fn line(backend: &str, op: &str, idx: usize, r0: u64, r1: u64) -> String {
    format!("{backend} {op} {idx} {r0:016x} {r1:016x}\n")
}

/// Natively at -O0 and -O2: the results files written.
fn run_native(dir: &Path) -> Vec<String> {
    std::fs::write(dir.join("f.ysu"), host_source()).unwrap();
    let (ok, log) = y(dir, "f.ysu", &["--emit-llvm", "-o", "f.ll"]);
    assert!(ok, "--emit-llvm failed:\n{log}");
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n");
    c.push_str("static double d(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }\n");
    c.push_str("static uint64_t u(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }\n");
    for name in FUNCS {
        writeln!(c, "double r_{name}(double, double, int32_t);").unwrap();
    }
    c.push_str(
        "int main(int argc, char **argv) {\n  FILE *f = fopen(argv[1], \"r\");\n  \
         unsigned long long i, al, ah;\n  \
         while (fscanf(f, \"%llu %llx %llx\", &i, &al, &ah) == 3) {\n",
    );
    for name in FUNCS {
        writeln!(
            c,
            "    printf(\"%s {name} %llu %016llx %016llx\\n\", argv[2], i, \
             (unsigned long long)u(r_{name}(d(al), d(ah), 0)), (unsigned long long)u(r_{name}(d(al), d(ah), 1)));"
        )
        .unwrap();
    }
    c.push_str("  }\n  return 0;\n}\n");
    std::fs::write(dir.join("harness.c"), c).unwrap();
    let mut files = Vec::new();
    for opt in ["-O0", "-O2"] {
        let bin = dir.join(format!("f{opt}"));
        let built = Command::new("clang")
            .args([opt, "-Wno-override-module", "-o"])
            .arg(&bin)
            .arg(dir.join("harness.c"))
            .arg(dir.join("f.ll"))
            .output()
            .unwrap();
        assert!(built.status.success(), "clang {opt}: {}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new(&bin).arg(dir.join("cases.txt")).arg(format!("native{opt}")).output().unwrap();
        assert!(run.status.success(), "the harness failed: {}", String::from_utf8_lossy(&run.stderr));
        let name = format!("results_native{opt}.txt");
        std::fs::write(dir.join(&name), &run.stdout).unwrap();
        files.push(name);
    }
    files
}

fn run_jit(dir: &Path, cs: &[(u64, u64)]) -> String {
    use y::cpu_jit::{CpuJit, JitValue};
    let jit = CpuJit::compile(&host_source()).expect("the JIT compiles the harness");
    let mut out = String::new();
    for (i, c) in cs.iter().enumerate() {
        for name in FUNCS {
            let call = |which: i32| -> u64 {
                let args = [JitValue::F64(f(c.0)), JitValue::F64(f(c.1)), JitValue::I32(which)];
                match unsafe { jit.call(&format!("r_{name}"), &args) }.expect("JIT call") {
                    JitValue::F64(r) => r.to_bits(),
                    other => panic!("r_{name} returned {other:?}"),
                }
            };
            out.push_str(&line("jit", name, i, call(0), call(1)));
        }
    }
    std::fs::write(dir.join("results_jit.txt"), out).unwrap();
    "results_jit.txt".into()
}

/// On the GPU; `None` if there is no CUDA driver (the PTX is still built).
fn run_gpu(dir: &Path, cs: &[(u64, u64)]) -> Option<String> {
    use y::cuda_runtime::CudaContext;
    std::fs::write(dir.join("k.ysu"), kernel_source()).unwrap();
    let (ok, log) = y(dir, "k.ysu", &["--emit-ptx", "-o", "k.ptx"]);
    assert!(ok, "--emit-ptx failed:\n{log}");
    let ptx = std::fs::read_to_string(dir.join("k.ptx")).unwrap();
    let ctx = CudaContext::new()?;
    let module = ctx.load_ptx(&ptx, "k").expect("the PTX loads");
    let per = 2 * FUNCS.len();
    let mut input = Vec::with_capacity(cs.len() * 16);
    for c in cs {
        input.extend_from_slice(&c.0.to_le_bytes());
        input.extend_from_slice(&c.1.to_le_bytes());
    }
    let out_len = cs.len() * per * 8;
    let bufs = [input, vec![0xABu8; out_len]];
    let mut dev = Vec::new();
    for b in &bufs {
        let d = ctx.alloc(b.len()).unwrap();
        ctx.memcpy_htod_at(&d, 0, b).unwrap();
        dev.push(d);
    }
    let mut args: Vec<u64> = dev.iter().map(|b| b.device_ptr()).collect();
    args.push(cs.len() as u64);
    let blocks = cs.len().div_ceil(128) as u32;
    ctx.launch(&module, (blocks, 1, 1), (128, 1, 1), 0, &args).expect("launch");
    ctx.synchronize().expect("the kernel completes");
    let mut got = vec![0u8; out_len];
    ctx.memcpy_dtoh_at(&mut got, &dev[1], 0).unwrap();
    let word = |k: usize| u64::from_le_bytes(got[k * 8..k * 8 + 8].try_into().unwrap());
    let mut out = String::new();
    for i in 0..cs.len() {
        for (j, name) in FUNCS.iter().enumerate() {
            out.push_str(&line("gpu", name, i, word(per * i + 2 * j), word(per * i + 2 * j + 1)));
        }
    }
    std::fs::write(dir.join("results_gpu.txt"), out).unwrap();
    Some("results_gpu.txt".into())
}

#[test]
fn every_function_holds_the_true_range_on_every_backend_with_the_same_bits() {
    let dir = scratch("all");
    let cs = cases();
    write_cases(&dir, &cs);
    let mut files = Vec::new();
    let mut ran = Vec::new();
    if have("clang") && host_avx512() {
        files.extend(run_native(&dir));
        ran.push("native -O0 and -O2");
    } else {
        eprintln!("SKIP native: needs clang and an AVX-512 CPU");
    }
    if host_avx512() {
        files.push(run_jit(&dir, &cs));
        ran.push("JIT");
    } else {
        eprintln!("SKIP JIT: this CPU has no AVX-512, which interval arithmetic on the CPU needs");
    }
    match run_gpu(&dir, &cs) {
        Some(name) => {
            files.push(name);
            ran.push("GPU");
        }
        None => eprintln!("SKIP GPU run: no CUDA driver (the PTX was built)"),
    }
    if files.is_empty() {
        eprintln!("SKIP: no backend could run here");
        return;
    }
    let report = check_with_oracle(&dir, &files);
    eprintln!("ran: {}\n{report}", ran.join(", "));
}

// ───────────────────────────── series ─────────────────────────────

/// The sums of `interval_functions_oracle.py series`: name, first term,
/// ratio, how it is written (`let`, an assignment inside a `while`, or
/// `return` from a function), and the index's name.
const SUMS: [(&str, &str, &str, &str, &str); 6] = [
    ("exp", "interval(1.0, 1.0)", "x / (k + 1)", "let", "k"),
    ("geom", "interval(1.0, 1.0)", "x", "return", "k"),
    ("ln2", "interval(0.5, 0.5)", "0.5 - 0.5 / (k + 2)", "let", "k"),
    ("sin", "x", "-square(x) / ((2 * j + 2) * (2 * j + 3))", "assign", "j"),
    ("zeta2", "interval(1.0, 1.0)", "square(k + 1) / square(k + 2)", "let", "k"),
    ("leibniz", "interval(1.0, 1.0)", "-(2 * k + 1) / (2 * k + 3)", "return", "k"),
];

/// `(xl, xh, n)`: x within [-1.5, 1.5], n from -2 to 80.
fn series_cases() -> Vec<(f64, f64, i32)> {
    // The last two reach past 1 in magnitude and hold 0: their later terms
    // hold 0 as well, so a bound worked out for a ratio of 1 or more would
    // be 0 where it must be NaI.
    let xs: [(f64, f64); 17] = [
        (0.0, 0.0),
        (0.25, 0.25),
        (0.5, 0.5),
        (-0.5, -0.5),
        (0.75, 0.75),
        (0.9, 0.9),
        (-0.9, -0.9),
        (1.0, 1.0),
        (-1.0, -1.0),
        (1.25, 1.25),
        (1.5, 1.5),
        (-1.5, -1.5),
        (0.25, 0.5),
        (-0.75, 0.5),
        (0.5, 0.9),
        (-0.5, 1.25),
        (-1.25, 0.5),
    ];
    let mut out = Vec::new();
    for &(xl, xh) in &xs {
        for n in [-2, -1, 0, 1, 2, 3, 5, 10, 20, 40, 60, 80] {
            out.push((xl, xh, n));
        }
    }
    out
}

fn series_host_source() -> String {
    let mut s = String::new();
    for (name, first, ratio, form, idx) in SUMS {
        match form {
            "return" => writeln!(
                s,
                "fn sum_{name}(x: Interval, n: I32) -> Interval {{\n    return series({idx}, n, {first}, {ratio});\n}}\n\
                 fn s_{name}(al: F64, ah: F64, n: I32, which: I32) -> F64 {{\n    let x: Interval = interval(al, ah);\n    \
                 let r: Interval = sum_{name}(x, n);\n    if which == 0 {{ return lo(r); }}\n    return hi(r);\n}}"
            ),
            "assign" => writeln!(
                s,
                "fn s_{name}(al: F64, ah: F64, n: I32, which: I32) -> F64 {{\n    let x: Interval = interval(al, ah);\n    \
                 let r: Interval = empty();\n    let once: I32 = 0;\n    \
                 @invariant(once >= 0)\n    while once < 1 {{\n        r = series({idx}, n, {first}, {ratio});\n        \
                 once = once + 1;\n    }}\n    \
                 if which == 0 {{ return lo(r); }}\n    return hi(r);\n}}"
            ),
            _ => writeln!(
                s,
                "fn s_{name}(al: F64, ah: F64, n: I32, which: I32) -> F64 {{\n    let x: Interval = interval(al, ah);\n    \
                 let r: Interval = series({idx}, n, {first}, {ratio});\n    \
                 if which == 0 {{ return lo(r); }}\n    return hi(r);\n}}"
            ),
        }
        .unwrap();
    }
    s.push_str("fn main() -> I32 {\n    return 0;\n}\n");
    s
}

/// Every sum of case `i` into `Out` (a kernel cannot call a function
/// taking an interval, so each is a `let` here).
fn series_kernel_source() -> String {
    let per = 2 * SUMS.len();
    let mut s = String::from(
        "kernel k(C: GlobalMemory<F64>, NS: GlobalMemory<I32>, Out: GlobalMemory<F64>, N: I32) {\n    \
         let i: I32 = block_idx_x() * 64 + thread_idx_x();\n    if i < N {\n        \
         let x: Interval = interval(C[2 * i], C[2 * i + 1]);\n        let n: I32 = NS[i];\n",
    );
    for (j, (_, first, ratio, _, idx)) in SUMS.iter().enumerate() {
        writeln!(
            s,
            "        let r{j}: Interval = series({idx}, n, {first}, {ratio});\n        \
             Out[{per} * i + {}] = lo(r{j});\n        Out[{per} * i + {}] = hi(r{j});",
            2 * j,
            2 * j + 1
        )
        .unwrap();
    }
    s.push_str("    }\n}\nfn main() {}\n");
    s
}

fn check_series_with_oracle(dir: &Path, results: &[String]) -> String {
    let out = Command::new("python3")
        .arg(oracle())
        .arg("series")
        .arg(dir.join("series_cases.txt"))
        .args(results.iter().map(|r| dir.join(r)))
        .output()
        .expect("python3 is needed for the oracle");
    let report = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    if let Ok(to) = std::env::var("IVF_KEEP") {
        let to = PathBuf::from(to);
        std::fs::create_dir_all(&to).unwrap();
        for name in std::iter::once(&"series_cases.txt".to_string()).chain(results.iter()) {
            let _ = std::fs::copy(dir.join(name), to.join(name));
        }
        std::fs::write(to.join("series_report.txt"), &report).unwrap();
    }
    assert!(out.status.success(), "the oracle found failures:\n{report}");
    report
}

#[test]
fn series_holds_the_sum_or_is_nai_on_every_backend_with_the_same_bits() {
    let dir = scratch("series");
    let cs = series_cases();
    let mut text = String::new();
    for (i, c) in cs.iter().enumerate() {
        writeln!(text, "{i} {:016x} {:016x} {}", c.0.to_bits(), c.1.to_bits(), c.2).unwrap();
    }
    std::fs::write(dir.join("series_cases.txt"), text).unwrap();
    let mut files = Vec::new();
    if have("clang") && host_avx512() {
        std::fs::write(dir.join("s.ysu"), series_host_source()).unwrap();
        let (ok, log) = y(&dir, "s.ysu", &["--emit-llvm", "-o", "s.ll"]);
        assert!(ok, "--emit-llvm failed:\n{log}");
        let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n");
        c.push_str("static uint64_t u(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }\n");
        c.push_str("static double d(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }\n");
        for (name, ..) in SUMS {
            writeln!(c, "double s_{name}(double, double, int32_t, int32_t);").unwrap();
        }
        c.push_str(
            "int main(int argc, char **argv) {\n  FILE *f = fopen(argv[1], \"r\");\n  \
             unsigned long long i, al, ah; int n;\n  \
             while (fscanf(f, \"%llu %llx %llx %d\", &i, &al, &ah, &n) == 4) {\n",
        );
        for (name, ..) in SUMS {
            writeln!(
                c,
                "    printf(\"%s {name} %llu %016llx %016llx\\n\", argv[2], i, \
                 (unsigned long long)u(s_{name}(d(al), d(ah), n, 0)), (unsigned long long)u(s_{name}(d(al), d(ah), n, 1)));"
            )
            .unwrap();
        }
        c.push_str("  }\n  return 0;\n}\n");
        std::fs::write(dir.join("series_harness.c"), c).unwrap();
        for opt in ["-O0", "-O2"] {
            let bin = dir.join(format!("s{opt}"));
            let built = Command::new("clang")
                .args([opt, "-Wno-override-module", "-o"])
                .arg(&bin)
                .arg(dir.join("series_harness.c"))
                .arg(dir.join("s.ll"))
                .output()
                .unwrap();
            assert!(built.status.success(), "clang {opt}: {}", String::from_utf8_lossy(&built.stderr));
            let run =
                Command::new(&bin).arg(dir.join("series_cases.txt")).arg(format!("native{opt}")).output().unwrap();
            assert!(run.status.success(), "the harness failed: {}", String::from_utf8_lossy(&run.stderr));
            let name = format!("series_native{opt}.txt");
            std::fs::write(dir.join(&name), &run.stdout).unwrap();
            files.push(name);
        }
    } else {
        eprintln!("SKIP native: needs clang and an AVX-512 CPU");
    }
    if host_avx512() {
        use y::cpu_jit::{CpuJit, JitValue};
        let jit = CpuJit::compile(&series_host_source()).expect("the JIT compiles the sums");
        let mut out = String::new();
        for (i, c) in cs.iter().enumerate() {
            for (name, ..) in SUMS {
                let call = |which: i32| -> u64 {
                    let args = [JitValue::F64(c.0), JitValue::F64(c.1), JitValue::I32(c.2), JitValue::I32(which)];
                    match unsafe { jit.call(&format!("s_{name}"), &args) }.expect("JIT call") {
                        JitValue::F64(r) => r.to_bits(),
                        other => panic!("s_{name} returned {other:?}"),
                    }
                };
                out.push_str(&line("jit", name, i, call(0), call(1)));
            }
        }
        std::fs::write(dir.join("series_jit.txt"), out).unwrap();
        files.push("series_jit.txt".into());
    }
    {
        use y::cuda_runtime::CudaContext;
        std::fs::write(dir.join("sk.ysu"), series_kernel_source()).unwrap();
        let (ok, log) = y(&dir, "sk.ysu", &["--emit-ptx", "-o", "sk.ptx"]);
        assert!(ok, "--emit-ptx failed:\n{log}");
        if let Some(ctx) = CudaContext::new() {
            let ptx = std::fs::read_to_string(dir.join("sk.ptx")).unwrap();
            let module = ctx.load_ptx(&ptx, "k").expect("the PTX loads");
            let per = 2 * SUMS.len();
            let mut xs = Vec::new();
            let mut ns = Vec::new();
            for c in &cs {
                xs.extend_from_slice(&c.0.to_bits().to_le_bytes());
                xs.extend_from_slice(&c.1.to_bits().to_le_bytes());
                ns.extend_from_slice(&c.2.to_le_bytes());
            }
            let out_len = cs.len() * per * 8;
            let bufs = [xs, ns, vec![0xABu8; out_len]];
            let mut dev = Vec::new();
            for b in &bufs {
                let d = ctx.alloc(b.len()).unwrap();
                ctx.memcpy_htod_at(&d, 0, b).unwrap();
                dev.push(d);
            }
            let mut args: Vec<u64> = dev.iter().map(|b| b.device_ptr()).collect();
            args.push(cs.len() as u64);
            ctx.launch(&module, (cs.len().div_ceil(64) as u32, 1, 1), (64, 1, 1), 0, &args).expect("launch");
            ctx.synchronize().expect("the kernel completes");
            let mut got = vec![0u8; out_len];
            ctx.memcpy_dtoh_at(&mut got, &dev[2], 0).unwrap();
            let word = |k: usize| u64::from_le_bytes(got[k * 8..k * 8 + 8].try_into().unwrap());
            let mut out = String::new();
            for i in 0..cs.len() {
                for (j, (name, ..)) in SUMS.iter().enumerate() {
                    out.push_str(&line("gpu", name, i, word(per * i + 2 * j), word(per * i + 2 * j + 1)));
                }
            }
            std::fs::write(dir.join("series_gpu.txt"), out).unwrap();
            files.push("series_gpu.txt".into());
        } else {
            eprintln!("SKIP GPU run: no CUDA driver (the PTX was built)");
        }
    }
    if files.is_empty() {
        eprintln!("SKIP: no backend could run here");
        return;
    }
    let report = check_series_with_oracle(&dir, &files);
    eprintln!("{report}");
}

// ───────────────────────────── refusals ─────────────────────────────

/// Each misuse is refused with a message naming it, and its twin, one
/// change away, is accepted.
#[test]
fn every_misuse_is_refused_by_name_next_to_an_accepted_twin() {
    let main = "fn main() -> I32 {\n    return 0;\n}\n";
    let cases: [(&str, String, String, &str); 9] = [
        (
            "sin of an F64",
            "fn f(a: F64) -> F64 {\n    return sin(a);\n}\n".into(),
            "fn f(a: F64) -> F64 {\n    return hi(sin(interval(a, a)));\n}\n".into(),
            "Y has these functions only on intervals",
        ),
        (
            "atan, still refused",
            "fn f(x: Interval) -> Interval {\n    return atan(x);\n}\n".into(),
            "fn f(x: Interval) -> Interval {\n    return tan(x);\n}\n".into(),
            "sin, cos, tan, log, exp and pi()",
        ),
        (
            "sin with two arguments in a prove block",
            "prove p: forall x in [0, 1] { sin(x, x) <= 1 }\n".into(),
            "prove p: forall x in [0, 1] { sin(x) <= 1 }\n".into(),
            "sin takes 1 argument, not 2",
        ),
        (
            "pi with an argument in a prove block",
            "prove p: forall x in [0, 1] { x <= pi(x) }\n".into(),
            "prove p: forall x in [0, 1] { x <= pi() }\n".into(),
            "pi takes no argument, not 1",
        ),
        (
            "series inside an expression",
            "fn f(x: Interval) -> Interval {\n    let y: Interval = 2 * series(k, 10, x, x / (k + 1));\n    return y;\n}\n".into(),
            "fn f(x: Interval) -> Interval {\n    let s: Interval = series(k, 10, x, x / (k + 1));\n    let y: Interval = 2 * s;\n    return y;\n}\n".into(),
            "must be the whole value of a `let`",
        ),
        (
            "series with 3 arguments",
            "fn f(x: Interval) -> Interval {\n    let y: Interval = series(k, 10, x);\n    return y;\n}\n".into(),
            "fn f(x: Interval) -> Interval {\n    let y: Interval = series(k, 10, x, x);\n    return y;\n}\n".into(),
            "series takes 4 arguments, not 3",
        ),
        (
            "an index that is not a name",
            "fn f(x: Interval) -> Interval {\n    let y: Interval = series(1, 10, x, x);\n    return y;\n}\n".into(),
            "fn f(x: Interval) -> Interval {\n    let y: Interval = series(i, 10, x, x);\n    return y;\n}\n".into(),
            "first argument names the index",
        ),
        (
            "series into an F64",
            "fn f(x: Interval) -> F64 {\n    let y: F64 = series(k, 10, x, x);\n    return y;\n}\n".into(),
            "fn f(x: Interval) -> F64 {\n    let y: Interval = series(k, 10, x, x);\n    return hi(y);\n}\n".into(),
            "series(...) gives an Interval",
        ),
        (
            "series inside series",
            "fn f(x: Interval) -> Interval {\n    let y: Interval = series(k, 10, series(j, 5, x, x), x);\n    return y;\n}\n".into(),
            "fn f(x: Interval) -> Interval {\n    let a: Interval = series(j, 5, x, x);\n    let y: Interval = series(k, 10, a, x);\n    return y;\n}\n".into(),
            "series(...) inside series(...) is not supported",
        ),
    ];
    let dir = scratch("refuse");
    let mut failures = Vec::new();
    for (what, bad, good, msg) in cases {
        std::fs::write(dir.join("bad.ysu"), format!("{bad}{main}")).unwrap();
        std::fs::write(dir.join("good.ysu"), format!("{good}{main}")).unwrap();
        let (ok_bad, log_bad) = y(&dir, "bad.ysu", &["--emit-llvm", "-o", "bad.ll"]);
        let (ok_good, log_good) = y(&dir, "good.ysu", &["--emit-llvm", "-o", "good.ll"]);
        if ok_bad || !log_bad.contains(msg) {
            failures.push(format!("{what}: expected a refusal containing {msg:?}, got (ok = {ok_bad}):\n{log_bad}"));
        }
        if !ok_good {
            failures.push(format!("{what}: the twin was refused:\n{log_good}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// A program's own `sin`, `exp` and `series` are called, not the built-ins
/// or the C library's: the program returns 3 + 4 + 1 = 8 at every -O and
/// under the JIT. Before every call of a program's own function carried
/// `nobuiltin`, LLVM folded `sin(2.0)` and `exp(0.0)` to the C library's
/// values from -O1 (0.909... and 1.0), so the program returned 0 + 4 + 2 = 6
/// there.
#[test]
fn a_programs_own_sin_and_series_are_its_own() {
    if !have("clang") {
        eprintln!("SKIP: no clang, so the program was not built and run");
        return;
    }
    let dir = scratch("own");
    let src = "fn sin(x: F64) -> F64 {\n    return x + 1.0;\n}\n\
               fn exp(x: F64) -> F64 {\n    return x + 0.5;\n}\n\
               fn series(a: I32, b: I32, c: I32, d: I32) -> I32 {\n    return a + b + c + d;\n}\n\
               fn main() -> I32 {\n    let s: F64 = sin(2.0);\n    let e: F64 = exp(0.0) * 2.0;\n    \
               let t: I32 = series(1, 1, 1, 1);\n    return (s as I32) + t + (e as I32);\n}\n";
    std::fs::write(dir.join("own.ysu"), src).unwrap();
    let mut failures = Vec::new();
    for opt in ["-O0", "-O1", "-O2", "-O3"] {
        let exe = format!("own{opt}");
        let (ok, log) = y(&dir, "own.ysu", &[opt, "-o", &exe]);
        if !ok {
            failures.push(format!("{opt}: the program was refused:\n{log}"));
            continue;
        }
        let st = Command::new(dir.join(&exe)).status().unwrap();
        if st.code() != Some(8) {
            failures.push(format!("{opt}: exit {:?}, not 8", st.code()));
        }
    }
    let jit = Command::new(env!("CARGO_BIN_EXE_Y"))
        .current_dir(&dir)
        .arg(dir.join("own.ysu"))
        .arg("--jit")
        .output()
        .unwrap();
    if jit.status.code() != Some(8) {
        failures.push(format!(
            "--jit: exit {:?}, not 8:\n{}",
            jit.status.code(),
            String::from_utf8_lossy(&jit.stderr)
        ));
    }
    assert!(failures.is_empty(), "the program's own functions were not the ones called:\n{}", failures.join("\n"));
}

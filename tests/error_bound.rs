//! `@error_bound(abs = E, rel = R)` (`src/error_bound.rs`, the LLVM and PTX
//! lowerings): a float function's rounding error, proved for the code each
//! backend emits, checked against an exact oracle written separately
//! (`tests/error_bound_oracle.py`, Python `fractions`, sharing nothing with
//! the compiler).
//!
//! Each test function is run on many inputs inside its parameters' `@bounds`
//! (random ones, the ends of the bounds and their neighbours, and points
//! chosen for each function: cancellation, a small divisor, the subnormal
//! range) through the LLVM backend natively (`--emit-llvm` linked with a C
//! harness at -O0 and -O2), under the JIT, and from a kernel on the GPU. No
//! result may be further from the exact value than the bound, and a bound
//! set below the largest error measured on a backend must be refused there.
//! `EB_N` sets the number of random inputs per function (default 2000),
//! `EB_SEED` the seed, and `EB_KEEP=<dir>` keeps the cases and results.
//!
//! The other tests: the refusals (the subset, the attribute, other backends),
//! each next to the accepted form; the run-time checks (an argument outside
//! its `@bounds` or NaN, and a CPU rounding mode other than to nearest, stop
//! the program; on the GPU they trap); and the oracle's own controls.
#[path = "common/pinned.rs"]
mod pinned;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A test function: its name, `@error_bound` arguments, parameters (name,
/// type, low and high end of `@bounds` as written), return type, body, and
/// points worth trying (one value per parameter; `None` for a random one).
struct Func {
    name: &'static str,
    bound: &'static str,
    params: &'static [(&'static str, &'static str, &'static str, &'static str)],
    ret: &'static str,
    body: &'static str,
    special: &'static [&'static [Option<f64>]],
}

const FUNCS: &[Func] = &[
    Func {
        name: "doppler",
        bound: "abs = 3e-13",
        params: &[("u", "F64", "-100", "100"), ("v", "F64", "20", "20000"), ("t", "F64", "-30", "50")],
        ret: "F64",
        body: "    let t1: F64 = 331.4 + 0.6 * t;\n    return (-t1 * v) / ((t1 + u) * (t1 + u));\n",
        // The smallest denominator: u = -100, t = -30.
        special: &[&[Some(-100.0), Some(20000.0), Some(-30.0)], &[Some(-100.0), None, Some(-30.0)]],
    },
    Func {
        name: "rigid",
        bound: "abs = 1e-12",
        params: &[("a", "F64", "-15", "15"), ("b", "F64", "-15", "15"), ("c", "F64", "-15", "15")],
        ret: "F64",
        body: "    return -a * b - 2.0 * b * c - a - c;\n",
        special: &[&[Some(15.0), Some(15.0), Some(15.0)], &[Some(-15.0), Some(15.0), Some(-15.0)]],
    },
    Func {
        name: "poly32",
        bound: "abs = 1e-5",
        params: &[("x", "F32", "-2", "2")],
        ret: "F32",
        body: "    return x * x * x - 2.0 * x + 1.0;\n",
        // Near the roots 1, 0.618... and -1.618...
        special: &[&[Some(1.0)], &[Some(0.618034)], &[Some(-1.618034)], &[Some(2.0)]],
    },
    Func {
        name: "ratio32",
        bound: "abs = 1e-5",
        params: &[("x", "F32", "-10", "10"), ("y", "F32", "-10", "10")],
        ret: "F32",
        body: "    return (x + 1.0) / (y * y + 1.0);\n",
        special: &[&[Some(-1.0), Some(0.0)], &[Some(10.0), Some(0.0)], &[Some(-0.999999), Some(0.001)]],
    },
    Func {
        name: "mixed",
        bound: "abs = 2e-6",
        params: &[("x", "F32", "0.5", "4"), ("y", "F32", "-3", "3")],
        ret: "F32",
        body: "    return x * y - 0.1 * x;\n",
        // x * y - 0.1 * x cancels at y = 0.1.
        special: &[&[None, Some(0.1)], &[Some(4.0), Some(0.1)], &[Some(4.0), Some(3.0)]],
    },
    Func {
        name: "relfma",
        bound: "rel = 1e-15",
        params: &[("a", "F64", "1", "2"), ("b", "F64", "1", "2"), ("c", "F64", "1", "2")],
        ret: "F64",
        body: "    return a * b + c;\n",
        special: &[&[Some(2.0), Some(2.0), Some(2.0)]],
    },
    Func {
        name: "tiny32",
        bound: "abs = 1e-45",
        params: &[
            ("x", "F32", "0.0000000000000000000001", "0.00000000000000000001"),
            ("y", "F32", "0.0000000000000000000001", "0.00000000000000000001"),
        ],
        ret: "F32",
        body: "    return x * y;\n",
        // Products from 1e-44 (subnormal) to 1e-40.
        special: &[&[None, None]],
    },
    Func {
        name: "tiny64",
        // The true error is at most 2^-1075 (about 2.5e-324); the prover's
        // F64 intervals cannot separate numbers below the least subnormal
        // (about 4.9e-324), so the least bound it proves is about 1e-323.
        bound: "abs = 1e-322",
        params: &[
            ("x", "F64", "0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001", "0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001"),
            ("y", "F64", "0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001", "0.00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000001"),
        ],
        ret: "F64",
        body: "    return x * y;\n",
        // Products from 1e-320 to 1e-310, all subnormal F64s.
        special: &[&[None, None]],
    },
    Func {
        name: "chain",
        bound: "abs = 2e-16",
        params: &[("x", "F64", "1", "1.001"), ("y", "F64", "1", "1.002"), ("z", "F64", "-0.001", "0.001")],
        ret: "F64",
        // `y - s` cancels, so its result is small and its error is mostly
        // the error of its right operand `s`; that error then passes through
        // the right operand of `z + d` and a factor of a fused multiply-add
        // on the GPU, where it is most of the error too.
        body: "    let s: F64 = x * x;\n    let d: F64 = y - s;\n    let e: F64 = z + d;\n    return e * x + z;\n",
        special: &[&[Some(1.0005), None, Some(0.0)], &[Some(1.001), Some(1.002), Some(0.001)], &[None, Some(1.001), Some(-0.001)]],
    },
    Func {
        name: "tinydiv32",
        bound: "abs = 5e-45",
        params: &[("x", "F32", "0.00000000000000000000000000000000000000000001", "0.00000000000000000000000000000000000000001"), ("y", "F32", "1", "2")],
        ret: "F32",
        body: "    return x / y;\n",
        // Quotients from 5e-45 to 1e-41, subnormal F32s; on the GPU by
        // div.approx.f32.
        special: &[&[None, Some(1.0)], &[None, Some(2.0)], &[None, Some(1.5)]],
    },
];

fn source_of(f: &Func, bound: &str) -> String {
    let params: Vec<String> =
        f.params.iter().map(|(n, t, lo, hi)| format!("@bounds({lo}, {hi}) {n}: {t}")).collect();
    format!("@error_bound({bound})\nfn {}({}) -> {} {{\n{}}}\n", f.name, params.join(", "), f.ret, f.body)
}

/// Every test function, and `main`.
fn host_source() -> String {
    let mut s = String::new();
    for f in FUNCS {
        s.push_str(&source_of(f, f.bound));
    }
    s.push_str("fn main() -> I32 {\n    return 0;\n}\n");
    s
}

/// One kernel per function: `k_NAME(A, O, N)` reads its arguments from `A`
/// and writes the result to `O[i]`.
fn kernel_source() -> String {
    let mut s = String::new();
    for f in FUNCS {
        s.push_str(&source_of(f, f.bound));
    }
    for f in FUNCS {
        let t = f.params[0].1;
        let n = f.params.len();
        writeln!(
            s,
            "kernel k_{}(A: GlobalMemory<{t}>, O: GlobalMemory<{}>, N: I32) {{\n    \
             let i: I32 = block_idx_x() * 256 + thread_idx_x();\n    if i < N {{",
            f.name, f.ret
        )
        .unwrap();
        // The kernel's names are the function's, so the inlined body must
        // hide them.
        for (k, (p, ty, ..)) in f.params.iter().enumerate() {
            assert_eq!(*ty, t, "a kernel reads one array type");
            writeln!(s, "        let {p}: {t} = A[{n} * i + {k}];").unwrap();
        }
        let args: Vec<&str> = f.params.iter().map(|p| p.0).collect();
        writeln!(s, "        O[i] = {}({});\n    }}\n}}", f.name, args.join(", ")).unwrap();
    }
    s.push_str("fn main() {}\n");
    s
}

// ───────────────────────────── the cases ─────────────────────────────

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `x` as a float of type `ty` (an F32 as the F64 of the same value).
fn round_to(ty: &str, x: f64) -> f64 {
    if ty == "F32" {
        x as f32 as f64
    } else {
        x
    }
}

fn step(ty: &str, x: f64, up: bool) -> f64 {
    if ty == "F32" {
        let f = x as f32;
        (if up { f.next_up() } else { f.next_down() }) as f64
    } else if up {
        x.next_up()
    } else {
        x.next_down()
    }
}

/// The ends of a parameter's `@bounds` as floats of its type, inside it: a
/// whole-number end is exact; another is moved one step inward, which is
/// inside whichever way the decimal rounded.
fn ends(ty: &str, lo: &str, hi: &str) -> (f64, f64) {
    let exact = |d: &str| !d.contains('.');
    let a = round_to(ty, lo.parse().unwrap());
    let b = round_to(ty, hi.parse().unwrap());
    (if exact(lo) { a } else { step(ty, a, true) }, if exact(hi) { b } else { step(ty, b, false) })
}

/// A value of the parameter: random (uniform, or log-uniform over a range
/// of one sign), an end, an end's neighbour, or 0 or ±1 when inside.
fn value(r: &mut Rng, ty: &str, lo: &str, hi: &str) -> f64 {
    let (a, b) = ends(ty, lo, hi);
    let clamp = |x: f64| -> f64 {
        let x = round_to(ty, x);
        if x < a {
            a
        } else if x > b {
            b
        } else {
            x
        }
    };
    match r.next() % 20 {
        0 => a,
        1 => b,
        2 => clamp(step(ty, a, true)),
        3 => clamp(step(ty, b, false)),
        4 => clamp(0.0),
        5 => clamp(1.0),
        6 => clamp(-1.0),
        7..=9 if a > 0.0 => clamp((a.ln() + r.unit() * (b.ln() - a.ln())).exp()),
        _ => clamp(a + r.unit() * (b - a)),
    }
}

/// Each function's inputs, as the F64 values of its arguments.
fn cases() -> Vec<(usize, Vec<f64>)> {
    let n: usize = std::env::var("EB_N").ok().and_then(|v| v.parse().ok()).unwrap_or(2000);
    let seed: u64 = std::env::var("EB_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(20261214);
    let mut r = Rng(seed);
    let mut out = Vec::new();
    for (fi, f) in FUNCS.iter().enumerate() {
        for sp in f.special {
            for _ in 0..4 {
                let xs = f
                    .params
                    .iter()
                    .zip(sp.iter())
                    .map(|((_, ty, lo, hi), s)| match s {
                        Some(v) => {
                            let (a, b) = ends(ty, lo, hi);
                            round_to(ty, *v).clamp(a, b)
                        }
                        None => value(&mut r, ty, lo, hi),
                    })
                    .collect();
                out.push((fi, xs));
            }
        }
        for _ in 0..n {
            out.push((fi, f.params.iter().map(|(_, ty, lo, hi)| value(&mut r, ty, lo, hi)).collect()));
        }
    }
    out
}

fn write_cases(dir: &Path, cs: &[(usize, Vec<f64>)]) {
    let mut s = String::new();
    for (i, (fi, xs)) in cs.iter().enumerate() {
        write!(s, "{} {i}", FUNCS[*fi].name).unwrap();
        for x in xs {
            write!(s, " {:016x}", x.to_bits()).unwrap();
        }
        s.push('\n');
    }
    std::fs::write(dir.join("cases.txt"), s).unwrap();
}

// ───────────────────────────── running ─────────────────────────────

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("error_bound_{tag}"), pinned::SM_PINNED)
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

fn oracle() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/error_bound_oracle.py")
}

/// Runs the oracle on `results`; panics with its report if any result is
/// above its bound. Returns the report.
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
    assert!(out.status.success(), "the oracle found a result above its bound:\n{report}");
    report
}

fn keep(dir: &Path, results: &[&str]) {
    let Ok(to) = std::env::var("EB_KEEP") else { return };
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    let tag = name.trim_start_matches("y_pinned_").rsplitn(3, '_').last().unwrap().to_string();
    let to = PathBuf::from(to).join(tag);
    std::fs::create_dir_all(&to).unwrap();
    for name in std::iter::once(&"cases.txt").chain(results.iter()) {
        let _ = std::fs::copy(dir.join(name), to.join(name));
    }
}

/// A number as the oracle prints it (`2.470329e-324`): a power of 10 and a
/// mantissa in [1, 10), so an error below the least F64 keeps its value.
/// Zero has the least power. Ordered by size.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
struct Sci {
    e: i32,
    m: f64,
}

impl Sci {
    fn parse(t: &str) -> Sci {
        let (m, e) = t.split_once('e').unwrap_or_else(|| panic!("`{t}` is not in scientific notation"));
        let m: f64 = m.parse().unwrap();
        if m == 0.0 {
            Sci { e: i32::MIN, m: 0.0 }
        } else {
            Sci { e: e.parse().unwrap(), m }
        }
    }
}

/// The oracle's figure for `name` on `backend`: the largest error (`which`
/// = "error") or the largest relative error ("relative").
fn reported(report: &str, backend: &str, name: &str, which: &str) -> Sci {
    for l in report.lines() {
        let w: Vec<&str> = l.split_whitespace().collect();
        // `BACKEND NAME N results  largest error E  largest relative error R  bound ...`
        if w.len() > 10 && w[0] == backend && w[1] == name && w[4..6] == ["largest", "error"] && w[7..10] == ["largest", "relative", "error"] {
            return Sci::parse(if which == "error" { w[6] } else { w[10] });
        }
    }
    panic!("no line for {backend} {name} in\n{report}")
}

fn largest_error(report: &str, backend: &str, name: &str) -> Sci {
    reported(report, backend, name, "error")
}

fn relative_error(report: &str, backend: &str, name: &str) -> Sci {
    reported(report, backend, name, "relative")
}

/// A decimal below `x` by one part in 100,000, for a bound set just below a
/// measured error. (The oracle prints an error rounded up to 7 digits, so
/// this is below the error itself too.)
fn below(x: Sci) -> String {
    let (m, e) = if x.m * 0.99999 < 1.0 { (x.m * 9.9999, x.e - 1) } else { (x.m * 0.99999, x.e) };
    format!("{m:.6}e{e}")
}

/// `f` with its bound set below `measured`, on `args` (`--emit-llvm` or
/// `--emit-ptx`), must be refused: a proved bound is at least the largest
/// error, and the largest error is at least the largest measured.
fn assert_refused_below(f: &Func, measured: Sci, args: &[&str], tag: &str) {
    if measured.m == 0.0 {
        return; // nothing is below an exact result
    }
    let which = if f.bound.starts_with("abs") { "abs" } else { "rel" };
    let bound = format!("{which} = {}", below(measured));
    let dir = scratch(tag);
    let mut src = source_of(f, &bound);
    if args.contains(&"--emit-ptx") {
        let t = f.params[0].1;
        let n = f.params.len();
        let reads: Vec<String> = (0..n).map(|k| format!("A[{n} * i + {k}]")).collect();
        write!(
            src,
            "kernel k(A: GlobalMemory<{t}>, O: GlobalMemory<{}>, N: I32) {{\n    \
             let i: I32 = block_idx_x() * 256 + thread_idx_x();\n    if i < N {{ O[i] = {}({}); }}\n}}\nfn main() {{}}\n",
            f.ret,
            f.name,
            reads.join(", ")
        )
        .unwrap();
    } else {
        src.push_str("fn main() -> I32 {\n    return 0;\n}\n");
    }
    std::fs::write(dir.join("b.ysu"), &src).unwrap();
    let (ok, log) = y(&dir, "b.ysu", args);
    assert!(!ok, "{} with {bound} (below the measured {}e{}) was accepted by {args:?}:\n{log}", f.name, measured.m, measured.e);
    assert!(log.contains("is not proved for"), "{} with {bound}: refused for another reason:\n{log}", f.name);
}

fn c_type(t: &str) -> &'static str {
    if t == "F32" {
        "float"
    } else {
        "double"
    }
}

#[test]
fn every_function_is_within_its_bound_natively() {
    if !have("clang") {
        eprintln!("SKIP: no clang, so the emitted LLVM was not linked and run");
        return;
    }
    let dir = scratch("native");
    let cs = cases();
    write_cases(&dir, &cs);
    std::fs::write(dir.join("eb.ysu"), host_source()).unwrap();
    let (ok, log) = y(&dir, "eb.ysu", &["--emit-llvm", "-o", "eb.ll"]);
    assert!(ok, "--emit-llvm failed:\n{log}");
    for f in FUNCS {
        assert!(
            log.contains(&format!("@error_bound on `{}` proved for the LLVM backend", f.name)),
            "no proof reported for {}:\n{log}",
            f.name
        );
    }
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n");
    c.push_str("static double d(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }\n");
    c.push_str("static uint64_t u(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }\n");
    for f in FUNCS {
        let ps: Vec<&str> = f.params.iter().map(|p| c_type(p.1)).collect();
        writeln!(c, "{} {}({});", c_type(f.ret), f.name, ps.join(", ")).unwrap();
    }
    c.push_str(
        "int main(int argc, char **argv) {\n  FILE *f = fopen(argv[1], \"r\");\n  char name[32]; unsigned long long i, a[3];\n  \
         while (fscanf(f, \"%31s %llu\", name, &i) == 2) {\n    double r = 0;\n",
    );
    for f in FUNCS {
        let n = f.params.len();
        let reads: Vec<String> = (0..n).map(|k| format!("&a[{k}]")).collect();
        let fmt = vec!["%llx"; n].join(" ");
        let args: Vec<String> = f.params.iter().enumerate().map(|(k, p)| format!("({})d(a[{k}])", c_type(p.1))).collect();
        writeln!(
            c,
            "    if (strcmp(name, \"{0}\") == 0) {{ if (fscanf(f, \" {fmt}\", {1}) != {n}) return 2; r = (double){0}({2}); }}",
            f.name,
            reads.join(", "),
            args.join(", ")
        )
        .unwrap();
    }
    c.push_str("    printf(\"%s %s %llu %016llx\\n\", argv[2], name, i, (unsigned long long)u(r));\n  }\n  return 0;\n}\n");
    std::fs::write(dir.join("harness.c"), c).unwrap();
    let mut files = Vec::new();
    for opt in ["-O0", "-O2"] {
        let bin = dir.join(format!("eb{opt}"));
        let built = Command::new("clang")
            .args([opt, "-Wno-override-module", "-o"])
            .arg(&bin)
            .arg(dir.join("harness.c"))
            .arg(dir.join("eb.ll"))
            .output()
            .unwrap();
        assert!(built.status.success(), "clang {opt}: {}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new(&bin).arg(dir.join("cases.txt")).arg(format!("native{opt}")).output().unwrap();
        assert!(run.status.success(), "the harness failed: {}{}", String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
        let name = format!("results_native{opt}.txt");
        std::fs::write(dir.join(&name), &run.stdout).unwrap();
        files.push(name);
    }
    let names: Vec<&str> = files.iter().map(String::as_str).collect();
    let report = check_with_oracle(&dir, &names);
    eprintln!("{report}");
    // A bound below the largest error measured is refused.
    for f in FUNCS {
        let (a, b) = if f.bound.starts_with("rel") {
            (relative_error(&report, "native-O0", f.name), relative_error(&report, "native-O2", f.name))
        } else {
            (largest_error(&report, "native-O0", f.name), largest_error(&report, "native-O2", f.name))
        };
        let m = if a > b { a } else { b };
        assert_refused_below(f, m, &["--emit-llvm", "-o", "b.ll"], &format!("below_llvm_{}", f.name));
    }
}

#[test]
fn every_function_is_within_its_bound_under_the_jit() {
    use y::cpu_jit::{CpuJit, JitValue};
    let dir = scratch("jit");
    let cs = cases();
    write_cases(&dir, &cs);
    let jit = CpuJit::compile(&host_source()).expect("the JIT compiles the functions");
    let mut out = String::new();
    for (i, (fi, xs)) in cs.iter().enumerate() {
        let f = &FUNCS[*fi];
        let args: Vec<JitValue> = f
            .params
            .iter()
            .zip(xs)
            .map(|(p, x)| if p.1 == "F32" { JitValue::F32(*x as f32) } else { JitValue::F64(*x) })
            .collect();
        let r = match unsafe { jit.call(f.name, &args) }.expect("JIT call") {
            JitValue::F64(r) => r,
            JitValue::F32(r) => r as f64,
            other => panic!("{} returned {other:?}", f.name),
        };
        writeln!(out, "jit {} {i} {:016x}", f.name, r.to_bits()).unwrap();
    }
    std::fs::write(dir.join("results_jit.txt"), out).unwrap();
    let report = check_with_oracle(&dir, &["results_jit.txt"]);
    eprintln!("{report}");
    // A bound below the largest error measured is refused.
    for f in FUNCS {
        let m = if f.bound.starts_with("rel") {
            relative_error(&report, "jit", f.name)
        } else {
            largest_error(&report, "jit", f.name)
        };
        assert_refused_below(f, m, &["--emit-llvm", "-o", "b.ll"], &format!("below_jit_{}", f.name));
    }
}

#[test]
fn every_function_is_within_its_bound_on_the_gpu() {
    use y::cuda_runtime::CudaContext;
    let dir = scratch("gpu");
    let cs = cases();
    write_cases(&dir, &cs);
    std::fs::write(dir.join("k.ysu"), kernel_source()).unwrap();
    let (ok, log) = y(&dir, "k.ysu", &["--emit-ptx", "-o", "k.ptx"]);
    assert!(ok, "--emit-ptx failed:\n{log}");
    for f in FUNCS {
        assert!(
            log.contains(&format!("@error_bound on `{}` proved for the PTX backend", f.name)),
            "no proof reported for {}:\n{log}",
            f.name
        );
    }
    let ptx = std::fs::read_to_string(dir.join("k.ptx")).unwrap();
    let Some(ctx) = CudaContext::new() else {
        eprintln!("SKIP: no CUDA driver, so the kernels were not run on a GPU");
        return;
    };
    let mut out = String::new();
    for (fi, f) in FUNCS.iter().enumerate() {
        let module = ctx.load_ptx(&ptx, &format!("k_{}", f.name)).expect("the PTX loads");
        let mine: Vec<(usize, &Vec<f64>)> = cs.iter().enumerate().filter(|(_, c)| c.0 == fi).map(|(i, c)| (i, &c.1)).collect();
        let f32_in = f.params[0].1 == "F32";
        let f32_out = f.ret == "F32";
        let mut input = Vec::new();
        for (_, xs) in &mine {
            for x in xs.iter() {
                if f32_in {
                    input.extend_from_slice(&(*x as f32).to_le_bytes());
                } else {
                    input.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        let width = if f32_out { 4 } else { 8 };
        let out_len = mine.len() * width;
        let a = ctx.alloc(input.len()).unwrap();
        ctx.memcpy_htod_at(&a, 0, &input).unwrap();
        let o = ctx.alloc(out_len).unwrap();
        ctx.memcpy_htod_at(&o, 0, &vec![0xABu8; out_len]).unwrap();
        let args = [a.device_ptr(), o.device_ptr(), mine.len() as u64];
        let blocks = mine.len().div_ceil(256) as u32;
        ctx.launch(&module, (blocks, 1, 1), (256, 1, 1), 0, &args).expect("launch");
        ctx.synchronize().expect("the kernel completes");
        let mut got = vec![0u8; out_len];
        ctx.memcpy_dtoh_at(&mut got, &o, 0).unwrap();
        for (j, (i, _)) in mine.iter().enumerate() {
            let r = if f32_out {
                f32::from_le_bytes(got[4 * j..4 * j + 4].try_into().unwrap()) as f64
            } else {
                f64::from_le_bytes(got[8 * j..8 * j + 8].try_into().unwrap())
            };
            writeln!(out, "gpu {} {i} {:016x}", f.name, r.to_bits()).unwrap();
        }
    }
    std::fs::write(dir.join("results_gpu.txt"), out).unwrap();
    let report = check_with_oracle(&dir, &["results_gpu.txt"]);
    eprintln!("{report}");
    for f in FUNCS {
        let m = if f.bound.starts_with("rel") {
            relative_error(&report, "gpu", f.name)
        } else {
            largest_error(&report, "gpu", f.name)
        };
        assert_refused_below(f, m, &["--emit-ptx", "-o", "b.ptx"], &format!("below_ptx_{}", f.name));
    }
}

// ───────────────────────────── the oracle's controls ─────────────────────────────

/// The oracle must fail a result one bound away from the exact value, a
/// NaN, a missing result and an input outside its bounds, and pass the
/// correctly rounded result.
#[test]
fn the_oracle_fails_results_above_the_bound_and_passes_the_rounded_one() {
    let dir = scratch("oracle");
    let run = |cases: &str, results: &str| -> (bool, String) {
        std::fs::write(dir.join("cases.txt"), cases).unwrap();
        std::fs::write(dir.join("r.txt"), results).unwrap();
        let out = Command::new("python3").arg(oracle()).arg("check").arg(dir.join("cases.txt")).arg(dir.join("r.txt")).output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stdout).into_owned())
    };
    // rigid(1, 2, 3) = -2 - 12 - 1 - 3 = -18, exactly.
    let case = format!("rigid 0 {:016x} {:016x} {:016x}\n", 1f64.to_bits(), 2f64.to_bits(), 3f64.to_bits());
    let r = |x: f64| format!("t rigid 0 {:016x}\n", x.to_bits());
    assert!(run(&case, &r(-18.0)).0, "the exact result must pass");
    assert!(run(&case, &r(-18.0 + 1e-12)).0, "an error of 1e-12 (the bound, as an F64 below it) passes");
    let (ok, out) = run(&case, &r(-18.0 + 3e-12));
    assert!(!ok && out.contains("above abs"), "an error above the bound must fail: {out}");
    assert!(!run(&case, &r(f64::NAN)).0, "a NaN must fail");
    assert!(!run(&case, "").0, "a missing result must fail");
    let outside = format!("rigid 0 {:016x} {:016x} {:016x}\n", 16f64.to_bits(), 2f64.to_bits(), 3f64.to_bits());
    assert!(!run(&outside, &r(-18.0)).0, "an input outside @bounds must fail");
    // relfma's relative bound: 1 * 1 + 1 = 2.
    let case = format!("relfma 0 {:016x} {:016x} {:016x}\n", 1f64.to_bits(), 1f64.to_bits(), 1f64.to_bits());
    let r = |x: f64| format!("t relfma 0 {:016x}\n", x.to_bits());
    assert!(run(&case, &r(2.0)).0);
    let (ok, out) = run(&case, &r(2.0f64.next_up().next_up().next_up().next_up().next_up()));
    assert!(!ok && out.contains("above rel"), "5 ulp of 2 is above rel = 1e-15: {out}");
}

// ───────────────────────────── refusals ─────────────────────────────

fn compile(tag: &str, src: &str, args: &[&str]) -> (bool, String) {
    let dir = scratch(tag);
    std::fs::write(dir.join("p.ysu"), src).unwrap();
    y(&dir, "p.ysu", args)
}

fn with_main(s: &str) -> String {
    format!("{s}fn main() -> I32 {{\n    return 0;\n}}\n")
}

/// Each misuse is refused, naming what is wrong, next to a form that is
/// accepted and differs only there.
#[test]
fn misuses_are_refused_by_name_next_to_the_accepted_form() {
    let ok_fn = "@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\n";
    let cases: &[(&str, &str, &str)] = &[
        // (accepted, refused, what the message names)
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1;\n}\n", "integer literal 1"),
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y = x * x;\n    return y + 1.0;\n}\n", "has no type"),
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\n", "has no `@bounds"),
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    if y > 0.5 {\n        return y;\n    }\n    return y + 1.0;\n}\n", "`if`"),
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = g(x);\n    return y + 1.0;\n}\nfn g(a: F64) -> F64 {\n    return a;\n}\n", "a call"),
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64, n: I32) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\n", "is not F32 or F64"),
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return 2.0 * 3.0 + y;\n}\n", "two literals"),
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> I32 {\n    let y: F64 = x * x;\n    return 1;\n}\n", "must return F32 or F64"),
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(@bounds(1, -1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\n", "is empty"),
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    y = y + 1.0;\n    return y;\n}\n", "assignment"),
        (ok_fn, "@error_bound(abs = -1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\n", "must be above 0"),
        (ok_fn, "@error_bound(abs = 0)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\n", "must be above 0"),
        (ok_fn, "@error_bound(abs = 1e-12)\n@error_bound(abs = 1e-11)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\n", "is given twice"),
        (ok_fn, "@error_bound(abs = 1e-12, abs = 1e-11)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\n", "given twice"),
        (ok_fn, "@error_bound(ulp = 1)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\n", "takes `abs = E` and `rel = R`"),
        (ok_fn, "@error_bound(abs = 1e-12x)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\n", "is not a number"),
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x % 0.5;\n    return y + 1.0;\n}\n", "the operator"),
        (ok_fn, "@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    let y2: F64 = y;\n    let y: F64 = y2;\n    return y + 1.0;\n}\n", "names a value defined above"),
        (ok_fn, "module m {\n@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    return x + 1.0;\n}\n}\n", "inside a module"),
        (ok_fn, "struct P {\n    a: F64,\n}\nimpl P {\n    @error_bound(abs = 1e-12)\n    fn f(self) -> F64 {\n        return 1.0;\n    }\n}\n", "not a method"),
        (ok_fn, "@error_bound(abs = 1e-12)\nkernel f(A: GlobalMemory<F64>) {\n}\n", "applies to a `fn`"),
    ];
    for (i, (good, bad, what)) in cases.iter().enumerate() {
        let (ok, log) = compile(&format!("ok{i}"), &with_main(good), &["--emit-llvm", "-o", "p.ll"]);
        assert!(ok, "case {i}: the accepted form was refused:\n{log}");
        let (ok, log) = compile(&format!("bad{i}"), &with_main(bad), &["--emit-llvm", "-o", "p.ll"]);
        assert!(!ok, "case {i}: refused form accepted:\n{bad}");
        assert!(log.contains(what), "case {i}: the message does not name `{what}`:\n{log}");
    }
}

/// A bound the analysis cannot give is refused, naming what fails, next to
/// the same function where it holds: a divisor that can reach 0, a product
/// that can overflow F32, a bound below the rounding of the result.
#[test]
fn unprovable_bounds_are_refused_next_to_provable_twins() {
    // A number written out: 10^e.
    let big = |e: usize| format!("1{}.0", "0".repeat(e));
    let f64_overflow = |hi: usize| {
        format!(
            "@error_bound(abs = 1e293)\nfn f(@bounds({0}, {1}) x: F64, @bounds({0}, {1}) y: F64) -> F64 {{\n    return x * y;\n}}\n",
            big(150),
            big(hi)
        )
    };
    // 1.2e-38 is above 2^-126 (about 1.1755e-38), 1e-38 below.
    let above = format!("0.{}12", "0".repeat(37));
    let below = format!("0.{}1", "0".repeat(37));
    let small_x = format!("@bounds(0.{0}1, 0.{0}2) x: F32", "0".repeat(29));
    // (provable, unprovable, the reason named, backend)
    let cases: Vec<(String, String, &str, &str)> = vec![
        (
            "@error_bound(abs = 1e-15)\nfn f(@bounds(0.5, 1) x: F64) -> F64 {\n    return 1.0 / x;\n}\n".into(),
            "@error_bound(abs = 1e-15)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    return 1.0 / x;\n}\n".into(),
            "keeps away from 0",
            "llvm",
        ),
        (
            "@error_bound(abs = 1e32)\nfn f(@bounds(1000000000000000000.0, 10000000000000000000.0) x: F32, @bounds(1000000000000000000.0, 10000000000000000000.0) y: F32) -> F32 {\n    return x * y;\n}\n".into(),
            "@error_bound(abs = 1e32)\nfn f(@bounds(1000000000000000000.0, 100000000000000000000.0) x: F32, @bounds(1000000000000000000.0, 100000000000000000000.0) y: F32) -> F32 {\n    return x * y;\n}\n".into(),
            "cannot overflow F32",
            "llvm",
        ),
        // 10^308 is below F64's largest value, 10^310 above.
        (f64_overflow(154), f64_overflow(155), "cannot overflow F64", "llvm"),
        (
            "@error_bound(abs = 2e-16)\nfn f(@bounds(0, 1) x: F64, @bounds(0, 1) y: F64) -> F64 {\n    return x * y;\n}\n".into(),
            "@error_bound(abs = 1e-16)\nfn f(@bounds(0, 1) x: F64, @bounds(0, 1) y: F64) -> F64 {\n    return x * y;\n}\n".into(),
            "the bound abs = 0.0000000000000001",
            "llvm",
        ),
        // div.approx.f32 is within 2 ulp only for a divisor of magnitude at
        // least 2^-126 (about 1.18e-38).
        (
            format!("@error_bound(abs = 100)\nfn f({small_x}, @bounds({above}, 1) y: F32) -> F32 {{\n    return x / y;\n}}\n"),
            format!("@error_bound(abs = 100)\nfn f({small_x}, @bounds({below}, 1) y: F32) -> F32 {{\n    return x / y;\n}}\n"),
            "magnitude of at least 2^-126",
            "ptx",
        ),
        // ... and at most 2^126 (about 8.51e37); above it the ISA says it
        // returns 0.
        (
            format!("@error_bound(abs = 1e-30)\nfn f(@bounds(1, 2) x: F32, @bounds({}, {}) y: F32) -> F32 {{\n    return x / y;\n}}\n", big(37), big(37).replacen('1', "5", 1)),
            format!("@error_bound(abs = 1e-30)\nfn f(@bounds(1, 2) x: F32, @bounds({}, {}) y: F32) -> F32 {{\n    return x / y;\n}}\n", big(37), big(38)),
            "magnitude of at most 2^126",
            "ptx",
        ),
        // ... and Y keeps its quotient below 2^127 (about 1.70e38).
        (
            format!("@error_bound(abs = 1e32)\nfn f(@bounds({}, 150000000000000000000000000000000000000.0) x: F32, @bounds(1, 2) y: F32) -> F32 {{\n    return x / y;\n}}\n", big(38)),
            format!("@error_bound(abs = 1e32)\nfn f(@bounds({}, 150000000000000000000000000000000000000.0) x: F32, @bounds(0.5, 2) y: F32) -> F32 {{\n    return x / y;\n}}\n", big(38)),
            "cannot overflow 2^127",
            "ptx",
        ),
    ];
    for (i, (good, bad, what, backend)) in cases.iter().enumerate() {
        let wrap = |src: &str| -> String {
            if *backend == "llvm" {
                return with_main(src);
            }
            let (head, _) = src.split_once(") -> ").unwrap();
            let n = head.matches(": F").count();
            let ty = if head.contains(": F32") { "F32" } else { "F64" };
            let reads: Vec<String> = (0..n).map(|k| format!("A[{n} * i + {k}]")).collect();
            format!(
                "{src}kernel k(A: GlobalMemory<{ty}>, O: GlobalMemory<{ty}>, N: I32) {{\n    \
                 let i: I32 = block_idx_x() * 256 + thread_idx_x();\n    if i < N {{ O[i] = f({}); }}\n}}\nfn main() {{}}\n",
                reads.join(", ")
            )
        };
        let args: &[&str] = if *backend == "llvm" { &["--emit-llvm", "-o", "p.ll"] } else { &["--emit-ptx", "-o", "p.ptx"] };
        let label = if *backend == "llvm" { "the LLVM backend" } else { "the PTX backend" };
        let (ok, log) = compile(&format!("prov{i}"), &wrap(good), args);
        assert!(ok && log.contains(&format!("proved for {label}")), "case {i}: the provable twin was refused:\n{log}");
        let (ok, log) = compile(&format!("unprov{i}"), &wrap(bad), args);
        assert!(!ok, "case {i}: an unprovable bound was accepted:\n{log}");
        assert!(
            log.contains(&format!("is not proved for {label}")) && log.contains(what),
            "case {i}: does not name `{what}`:\n{log}"
        );
    }
}

/// The backends that do not prove error bounds refuse them by name.
#[test]
fn backends_without_error_bounds_refuse_them_by_name() {
    let src = with_main("@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    return x * x + 1.0;\n}\n");
    for flag in ["--emit-cpu", "--emit-native", "--target=r1cs", "--emit-zk-ptx", "--emit-coprocessor"] {
        let (ok, log) = compile(&format!("backend{}", flag.trim_start_matches('-').replace('=', "_")), &src, &[flag]);
        assert!(!ok, "{flag} accepted a function with @error_bound:\n{log}");
        assert!(log.contains("has @error_bound") && log.contains(flag), "{flag}: {log}");
    }
    // The C API checks a program through the CPU emitter without the command
    // line's checks, and the native emitter may be called from the library:
    // each refuses on its own.
    let src_c = std::ffi::CString::new(src.clone()).unwrap();
    let mut err: *mut std::os::raw::c_char = std::ptr::null_mut();
    let rc = unsafe { y::c_api::y_interpret_kernel(src_c.as_ptr(), &mut err) };
    assert!(!err.is_null(), "y_interpret_kernel gave no message (returned {rc})");
    let msg = unsafe { std::ffi::CStr::from_ptr(err) }.to_string_lossy().into_owned();
    unsafe { y::c_api::y_free_string(err) };
    assert!(rc != 0 && msg.contains("has @error_bound") && msg.contains("--emit-cpu"), "{rc}: {msg}");
    let prog = y::parser::Parser::new(y::lexer::Lexer::new(&src).tokenize()).parse_program().unwrap();
    let mut native = y::native_emitter::NativeEmitter::new();
    let _ = native.emit_program(&prog);
    assert!(
        native.emit_errors.iter().any(|e| e.contains("has @error_bound") && e.contains("--emit-native")),
        "{:?}",
        native.emit_errors
    );
    // The same program without the attribute is not refused for it.
    let plain = with_main("fn f(x: F64) -> F64 {\n    return x * x + 1.0;\n}\n");
    let (_, log) = compile("backend_plain", &plain, &["--emit-cpu"]);
    assert!(!log.contains("@error_bound"), "{log}");
}

// ───────────────────────────── run-time checks ─────────────────────────────

/// An argument outside its parameter's `@bounds`, or NaN, stops the program
/// before the function computes anything; an argument at the ends runs. A
/// flushing or non-nearest MXCSR stops it too.
#[test]
fn arguments_outside_the_bounds_and_a_wrong_mxcsr_stop_the_program() {
    if !have("clang") {
        eprintln!("SKIP: needs clang");
        return;
    }
    let dir = scratch("runtime");
    let src = with_main("@error_bound(abs = 1e-6)\nfn h(@bounds(-1.5, 2) x: F32, @bounds(0.1, 3) y: F64) -> F64 {\n    return (x as F64) * y + 1.0;\n}\n");
    std::fs::write(dir.join("h.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "h.ysu", &["--emit-llvm", "-o", "h.ll"]);
    assert!(ok, "{log}");
    let c = "#include <stdio.h>\n#include <stdlib.h>\n#include <xmmintrin.h>\n\
             double h(float, double);\nint main(int argc, char **argv) {\n  float x = strtof(argv[1], 0);\n  double y = strtod(argv[2], 0);\n  \
             unsigned set = (unsigned)strtoul(argv[3], 0, 16);\n  _mm_setcsr(_mm_getcsr() | set);\n  \
             printf(\"r=%a\\n\", h(x, y));\n  return 0;\n}\n";
    std::fs::write(dir.join("h.c"), c).unwrap();
    for opt in ["-O0", "-O2"] {
        let bin = dir.join(format!("h{opt}"));
        let built = Command::new("clang").args([opt, "-Wno-override-module", "-o"]).arg(&bin).arg(dir.join("h.c")).arg(dir.join("h.ll")).output().unwrap();
        assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
        let run = |x: &str, y: &str, set: &str| {
            let o = Command::new(&bin).args([x, y, set]).output().unwrap();
            (o.status.code(), String::from_utf8_lossy(&o.stdout).into_owned())
        };
        // Inside, and at each end: it runs.
        for (x, yv) in [("1", "2"), ("-1.5", "0.1"), ("2", "3")] {
            let (code, out) = run(x, yv, "0");
            assert_eq!(code, Some(0), "{opt} h({x}, {yv}): {out}");
            assert!(out.contains("r="), "{opt}: {out}");
        }
        // 0.1 as an F64 is above the decimal 0.1, so it is inside; the F64
        // below it is outside.
        for (x, yv, k) in [("2.0000002", "1", "1"), ("-1.5000001", "1", "1"), ("1", "3.0000000000000004", "2"), ("1", "0.09999999999999999", "2"), ("nan", "1", "1"), ("1", "nan", "2")] {
            let (code, out) = run(x, yv, "0");
            assert_eq!(code, Some(1), "{opt} h({x}, {yv}) must stop: {out}");
            assert!(out.contains(&format!("argument {k} is outside its parameter's @bounds")), "{opt} h({x}, {yv}): {out}");
            assert!(!out.contains("r="), "{opt}: a result was printed after the stop: {out}");
        }
        for (set, what) in [("8000", "FTZ"), ("40", "DAZ"), ("2000", "round down"), ("4000", "round up"), ("6000", "round to zero")] {
            let (code, out) = run("1", "2", set);
            assert_eq!(code, Some(1), "{opt} {what}: the program must stop: {out}");
            assert!(out.contains("Y: line 2: the CPU's floating-point control register"), "{opt} {what}: {out}");
        }
    }
}

/// On the GPU an argument outside its `@bounds` traps. A trap ends the CUDA
/// context of its process, so it runs in a child process: this test runs
/// the ignored test `gpu_trap_child` in a copy of this test binary.
#[test]
fn an_argument_outside_the_bounds_traps_on_the_gpu() {
    if y::cuda_runtime::CudaContext::new().is_none() {
        eprintln!("SKIP: no CUDA driver");
        return;
    }
    for (x, traps) in [("1.5", false), ("2.5", true), ("nan", true)] {
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "gpu_trap_child", "--ignored", "--nocapture"])
            .env("EB_TRAP_ARG", x)
            .output()
            .unwrap();
        let log = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        if traps {
            assert!(log.contains("EB_CHILD launch failed"), "x = {x} must trap:\n{log}");
        } else {
            assert!(log.contains("EB_CHILD result 0x"), "x = {x} must run:\n{log}");
        }
    }
}

#[test]
#[ignore]
fn gpu_trap_child() {
    use y::cuda_runtime::CudaContext;
    let Ok(arg) = std::env::var("EB_TRAP_ARG") else { return };
    let x: f64 = arg.parse().unwrap_or(f64::NAN);
    let dir = scratch("trap_child");
    let src = "@error_bound(abs = 1e-12)\nfn g(@bounds(-2, 2) x: F64) -> F64 {\n    return x * x + 1.0;\n}\n\
               kernel k(A: GlobalMemory<F64>, O: GlobalMemory<F64>) {\n    O[0] = g(A[0]);\n}\nfn main() {}\n";
    std::fs::write(dir.join("t.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "t.ysu", &["--emit-ptx", "-o", "t.ptx"]);
    assert!(ok, "{log}");
    let ctx = CudaContext::new().unwrap();
    let m = ctx.load_ptx(&std::fs::read_to_string(dir.join("t.ptx")).unwrap(), "k").unwrap();
    let a = ctx.alloc(8).unwrap();
    ctx.memcpy_htod_at(&a, 0, &x.to_le_bytes()).unwrap();
    let o = ctx.alloc(8).unwrap();
    let r = ctx.launch(&m, (1, 1, 1), (1, 1, 1), 0, &[a.device_ptr(), o.device_ptr()]).and_then(|_| ctx.synchronize());
    match r {
        Ok(()) => {
            let mut got = [0u8; 8];
            ctx.memcpy_dtoh_at(&mut got, &o, 0).unwrap();
            println!("EB_CHILD result 0x{:016x}", u64::from_le_bytes(got));
        }
        Err(e) => println!("EB_CHILD launch failed: {e}"),
    }
}

// ───────────────────────────── the code is the model's ─────────────────────────────

fn parse_fn(src: &str, name: &str) -> y::ast::FuncDecl {
    let tokens = y::lexer::Lexer::new(src).tokenize();
    let prog = y::parser::Parser::new(tokens).parse_program().expect("parses");
    prog.items
        .into_iter()
        .find_map(|i| match i {
            y::ast::Item::Func(f) if f.name == name => Some(f),
            _ => None,
        })
        .expect("the function")
}

/// The emitted code of a function, read back, is the model's; the same code
/// with one change is not, and is refused: another operation, operands
/// swapped, a constant one ulp away, an instruction the model does not know,
/// a branch that could skip a store, and on PTX a decimal constant, a
/// flushing or approximate instruction, and a multiply and add that were
/// fused.
#[test]
fn code_that_differs_from_the_model_is_refused() {
    use y::error_bound::{conforms, Backend};
    let src = with_main(
        "@error_bound(abs = 1e-12)\nfn f(@bounds(-2, 2) x: F64, @bounds(1, 2) y: F64) -> F64 {\n    let p: F64 = x * y;\n    let q: F64 = p - 0.1 * x;\n    return q / y;\n}\n",
    );
    let f = parse_fn(&src, "f");
    let dir = scratch("conform_llvm");
    std::fs::write(dir.join("c.ysu"), &src).unwrap();
    let (ok, log) = y(&dir, "c.ysu", &["--emit-llvm", "-o", "c.ll"]);
    assert!(ok, "{log}");
    let ll = std::fs::read_to_string(dir.join("c.ll")).unwrap();
    let start = ll.find("define double @f(").expect("f is defined");
    let end = start + ll[start..].find("\n}\n").unwrap() + 3;
    let text = &ll[start..end];
    conforms(&f, Backend::Llvm, text).expect("the emitted function is the model's");
    let first = |from: &str, to: &str| -> String {
        assert!(text.contains(from), "the emitted code has no `{from}`:\n{text}");
        text.replacen(from, to, 1)
    };
    let fsub = text.lines().find(|l| l.contains("= fsub double")).unwrap().to_string();
    let w: Vec<&str> = fsub.split_whitespace().collect();
    let swapped = format!("  {} = fsub double {} {}", w[0], w[5], w[4].trim_end_matches(','));
    let swapped = format!("{}, {}", swapped.rsplit_once(' ').unwrap().0, swapped.rsplit_once(' ').unwrap().1);
    let mutants: Vec<(&str, String)> = vec![
        ("fmul became fadd", first("= fmul double", "= fadd double")),
        ("fdiv became fmul", first("= fdiv double", "= fmul double")),
        ("fsub operands swapped", text.replacen(&fsub, &swapped, 1)),
        ("0.1 one ulp up", first("0x3FB999999999999A", "0x3FB999999999999B")),
        ("an fma call", first("= fmul double", "= call double @llvm.fma.f64(double 1.0, double 1.0, double 1.0) ; ")),
        ("the result negated", {
            let ret = text.lines().find(|l| l.trim_start().starts_with("ret double ")).unwrap().to_string();
            let r = ret.trim().trim_start_matches("ret double ").to_string();
            text.replacen(&ret, &format!("  %y_extra = fneg double {r}\n  ret double %y_extra"), 1)
        }),
        ("a fast-math flag", first("= fdiv double", "= fdiv fast double")),
        // The run-time checks the proof relies on.
        ("x's low end -2 moved to -3", first("0xC000000000000000", "0xC008000000000000")),
        ("a check's branch goes on when it fails", {
            let br = text.lines().find(|l| l.trim_start().starts_with("br i1 ")).unwrap().to_string();
            let w: Vec<&str> = br.split_whitespace().collect();
            text.replacen(&br, &format!("  br i1 {} label {}, label {}", w[2], w[6], w[4].trim_end_matches(',')), 1)
        }),
        ("a check's branch made unconditional", {
            let br = text.lines().find(|l| l.trim_start().starts_with("br i1 ")).unwrap().to_string();
            let w: Vec<&str> = br.split_whitespace().collect();
            text.replacen(&br, &format!("  br label {}", w[4].trim_end_matches(',')), 1)
        }),
        ("q / x in place of q / y", {
            let load_y = "load double, ptr %y\n";
            let i = text.rfind(load_y).expect("a load of y");
            format!("{}load double, ptr %x\n{}", &text[..i], &text[i + load_y.len()..])
        }),
        ("a check's stop block goes on to the next block", {
            let call = text.lines().find(|l| l.contains("@__y_eb_bounds_fail(")).unwrap().to_string();
            let br = text.lines().find(|l| l.trim_start().starts_with("br i1 ")).unwrap().to_string();
            let next = br.split_whitespace().nth(4).unwrap().trim_end_matches(',').to_string();
            text.replacen(&format!("{call}\n  unreachable\n"), &format!("{call}\n  br label {next}\n"), 1)
        }),
        ("the MXCSR check removed", {
            let c = text.lines().find(|l| l.contains("@__y_eb_check_fpenv(")).unwrap().to_string();
            text.replacen(&format!("{c}\n"), "", 1)
        }),
    ];
    for (what, m) in &mutants {
        assert_ne!(m.as_str(), text, "{what}: the mutation changed nothing");
        assert!(conforms(&f, Backend::Llvm, m).is_err(), "{what} was accepted:\n{m}");
    }
    // A branch to a block that is not a stop could skip code.
    let branchy = text.replacen("entry:\n", "entry:\n  br i1 true, label %skip, label %go\nskip:\n  br label %go\ngo:\n", 1);
    assert!(conforms(&f, Backend::Llvm, &branchy).is_err(), "a branch around code was accepted:\n{branchy}");

    // PTX: the inlined region of a kernel's call.
    let ksrc = format!(
        "{}kernel k(A: GlobalMemory<F64>, O: GlobalMemory<F64>) {{\n    O[0] = f(A[0], A[1]);\n}}\nfn main() {{}}\n",
        src.split("fn main()").next().unwrap()
    );
    let dir = scratch("conform_ptx");
    std::fs::write(dir.join("k.ysu"), &ksrc).unwrap();
    let (ok, log) = y(&dir, "k.ysu", &["--emit-ptx", "-o", "k.ptx"]);
    assert!(ok, "{log}");
    let ptx = std::fs::read_to_string(dir.join("k.ptx")).unwrap();
    let b = ptx.find(y::error_bound::PTX_BEGIN).expect("a begin marker");
    let e = b + ptx[b..].find(y::error_bound::PTX_END).unwrap();
    let e = e + ptx[e..].find('\n').unwrap();
    let region = &ptx[b..e];
    conforms(&f, Backend::Ptx, region).expect("the inlined code is the model's");
    let first = |from: &str, to: &str| -> String {
        assert!(region.contains(from), "the region has no `{from}`:\n{region}");
        region.replacen(from, to, 1)
    };
    let mutants: Vec<(&str, String)> = vec![
        ("div.rn became div.approx", first("div.rn.f64", "div.approx.f64")),
        ("mul.rn became mul.rn.ftz", first("mul.rn.f64", "mul.rn.ftz.f64")),
        ("fma became mul", first("fma.rn.f64", "mad.lo.f64")),
        ("an exact constant became decimal", {
            let l = region.lines().find(|l| l.contains("mov.f64") && l.contains("0d")).expect("an F64 constant");
            let hex = l.split("0d").nth(1).unwrap().trim_end_matches(';').to_string();
            region.replacen(&format!("0d{hex}"), "0.1", 1)
        }),
        ("an rcp.approx", first("div.rn.f64", "rcp.approx.f64")),
        // The run-time checks the proof relies on.
        ("x's low end -2 moved to -3", first("0dC000000000000000", "0dC008000000000000")),
        ("a trap removed", {
            let t = region.lines().find(|l| l.trim_end().ends_with(" trap;")).unwrap().to_string();
            region.replacen(&format!("{t}\n"), "", 1)
        }),
        ("an unordered compare made ordered (NaN passes)", first("setp.ltu.f64", "setp.lt.f64")),
    ];
    for (what, m) in &mutants {
        assert_ne!(m.as_str(), region, "{what}: the mutation changed nothing");
        assert!(conforms(&f, Backend::Ptx, m).is_err(), "{what} was accepted:\n{m}");
    }

    // A function that computes nothing: the end marker follows the checks,
    // and a trap removed there is refused too.
    let id_src = "@error_bound(abs = 1e-300)\nfn id(@bounds(0, 1) x: F64) -> F64 {\n    return x;\n}\n";
    let id = parse_fn(&with_main(id_src), "id");
    let dir = scratch("conform_ptx_id");
    std::fs::write(
        dir.join("k.ysu"),
        format!("{id_src}kernel k(A: GlobalMemory<F64>, O: GlobalMemory<F64>) {{\n    O[0] = id(A[0]);\n}}\nfn main() {{}}\n"),
    )
    .unwrap();
    let (ok, log) = y(&dir, "k.ysu", &["--emit-ptx", "-o", "k.ptx"]);
    assert!(ok, "{log}");
    let ptx = std::fs::read_to_string(dir.join("k.ptx")).unwrap();
    let b = ptx.find(y::error_bound::PTX_BEGIN).expect("a begin marker");
    let e = b + ptx[b..].find(y::error_bound::PTX_END).unwrap();
    let e = e + ptx[e..].find('\n').unwrap();
    let region = &ptx[b..e];
    conforms(&id, Backend::Ptx, region).expect("the inlined code is the model's");
    for t in region.lines().filter(|l| l.trim_end().ends_with(" trap;")) {
        let m = region.replacen(&format!("{t}\n"), "", 1);
        assert!(conforms(&id, Backend::Ptx, &m).is_err(), "`{}` removed was accepted:\n{m}", t.trim());
    }
}

// ───────────────────────────── Gappa ─────────────────────────────

/// Gappa (`Y_GAPPA`, else `gappa` on the PATH), or `None`: then the Gappa
/// test is skipped, unless `Y_REQUIRE_GAPPA=1`.
fn gappa() -> Option<PathBuf> {
    let exe = std::env::var_os("Y_GAPPA").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("gappa"));
    if have(exe.to_str().unwrap_or("gappa")) {
        return Some(exe);
    }
    assert!(
        std::env::var("Y_REQUIRE_GAPPA").as_deref() != Ok("1"),
        "Y_REQUIRE_GAPPA=1, and Gappa was not found (set Y_GAPPA or put gappa on the PATH)"
    );
    None
}

/// Runs Gappa on `script`: whether it proved every goal, and its output.
fn run_gappa(exe: &Path, script: &Path) -> (bool, String) {
    let out = Command::new(exe).arg(script).output().expect("run gappa");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success() && !text.contains("Warning"), text)
}

#[test]
fn gappa_checks_every_proved_bound_and_rejects_broken_twins() {
    let Some(exe) = gappa() else {
        eprintln!("SKIP: no Gappa, so the scripts --emit-gappa writes were not checked");
        return;
    };
    let dir = scratch("gappa");
    std::fs::write(dir.join("host.ysu"), host_source()).unwrap();
    std::fs::write(dir.join("kern.ysu"), kernel_source()).unwrap();
    let (ok, log) = y(&dir, "host.ysu", &["--emit-llvm", "-o", "host.ll", "--emit-gappa"]);
    assert!(ok, "{log}");
    let (ok2, log2) = y(&dir, "kern.ysu", &["--emit-ptx", "-o", "kern.ptx", "--emit-gappa"]);
    assert!(ok2, "{log2}");
    // Each script and its twins on its own thread: Gappa takes up to about
    // 16 s to give up on a twin.
    let mut jobs = Vec::new();
    for f in FUNCS {
        for (stem, backend, log) in [("host", "llvm", log.clone()), ("kern", "ptx", log2.clone())] {
            let (dir, exe) = (dir.clone(), exe.clone());
            jobs.push(std::thread::spawn(move || {
            let script = dir.join(format!("{stem}.{}.{backend}.g", f.name));
            assert!(
                log.contains(&format!("Gappa script {}", script.display())),
                "the report does not name {}:\n{log}",
                script.display()
            );
            let text = std::fs::read_to_string(&script).unwrap();
            // Gappa takes a div.approx.f32's error as given: it must be the
            // PTX ISA's 2 ulp read as Y reads it, within 3 * 2^-23 of the
            // quotient plus 3 * 2^-149.
            for w in text.split(" /\\ ") {
                let w = w.trim_start_matches(|c: char| c == '{' || c == ' ');
                if w.starts_with('d') && w.contains(" in [") {
                    assert!(w.ends_with(" in [-3b-23, 3b-23]"), "{}: `{w}`", script.display());
                }
                if w.starts_with('f') && w.contains(" in [") {
                    assert!(w.split(" ->").next().unwrap().ends_with(" in [-3b-149, 3b-149]"), "{}: `{w}`", script.display());
                }
            }
            let (proved, out) = run_gappa(&exe, &script);
            assert!(proved, "Gappa did not prove {}:\n{text}\n{out}", script.display());
            // Twin 1: the first rounded operation rounds to 8 bits, so the
            // error is far above the bound; with no rounded operation (only
            // a div.approx.f32), its subnormal error term is 2^10 times wider.
            let twin = dir.join(format!("{stem}.{}.{backend}.coarse.g", f.name));
            // The first rounded operation (`nK = rP(...)`; a parameter's
            // `xI = rP(...)` is exact either way).
            let op = text
                .lines()
                .find(|l| l.starts_with('n') && (l.contains(" = r64(") || l.contains(" = r32(")))
                .map(str::to_string);
            let coarse = match op {
                Some(op) => text
                    .replacen("@r32 = float<ieee_32, ne>;", "@r32 = float<ieee_32, ne>;\n@r8 = float<8, -1074, ne>;", 1)
                    .replacen(&op, &op.replacen(" = r64(", " = r8(", 1).replacen(" = r32(", " = r8(", 1), 1),
                None => {
                    assert!(
                        text.contains(" in [-3b-149, 3b-149]"),
                        "{} has no rounded operation and no div.approx.f32:\n{text}",
                        script.display()
                    );
                    text.replacen(" in [-3b-149, 3b-149]", " in [-3b-139, 3b-139]", 1)
                }
            };
            std::fs::write(&twin, &coarse).unwrap();
            let (proved, out) = run_gappa(&exe, &twin);
            assert!(!proved, "Gappa proved a coarser rounding within the bound ({}):\n{coarse}\n{out}", twin.display());
            // Twin 2: a bound of 0, which a rounded result cannot meet.
            let zero = dir.join(format!("{stem}.{}.{backend}.zero.g", f.name));
            let z = text
                .lines()
                .map(|l| {
                    if let Some(i) = l.find("| <= ") {
                        format!("{}| <= 0 }}", &l[..i])
                    } else if let Some(i) = l.find(" in [-") {
                        if l.contains(") / ") { format!("{} in [-0, 0] }}", &l[..i]) } else { l.to_string() }
                    } else {
                        l.to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            assert_ne!(z, text, "{}: the bound was not replaced", script.display());
            std::fs::write(&zero, &z).unwrap();
            let (proved, out) = run_gappa(&exe, &zero);
            assert!(!proved, "Gappa proved a bound of 0 ({}):\n{z}\n{out}", zero.display());
            }));
        }
    }
    let checked = jobs.into_iter().map(|j| j.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).count();
    assert_eq!(checked, 2 * FUNCS.len());
    // --emit-gappa with no @error_bound is refused.
    std::fs::write(dir.join("plain.ysu"), "fn main() -> I32 {\n    return 0;\n}\n").unwrap();
    let (ok, log) = y(&dir, "plain.ysu", &["--emit-llvm", "-o", "plain.ll", "--emit-gappa"]);
    assert!(!ok && log.contains("--emit-gappa"), "{log}");
}

#[test]
fn prove_options_set_the_limits_of_an_error_bound() {
    let dir = scratch("options");
    let f = &FUNCS[0];
    assert_eq!(f.name, "doppler");
    let mut src = source_of(f, f.bound);
    src.push_str("fn main() -> I32 {\n    return 0;\n}\n");
    std::fs::write(dir.join("d.ysu"), &src).unwrap();
    let pieces = |log: &str| -> u64 {
        let l = log.lines().find(|l| l.contains("@error_bound on `doppler` proved")).unwrap_or_else(|| panic!("{log}"));
        let open = l.rfind('(').unwrap();
        l[open + 1..].split_whitespace().next().unwrap().parse().unwrap()
    };
    let (ok, all) = y(&dir, "d.ysu", &["--emit-llvm", "-o", "d.ll"]);
    assert!(ok, "{all}");
    let (ok, one) = y(&dir, "d.ysu", &["--emit-llvm", "-o", "d.ll", "--prove-threads=1"]);
    assert!(ok, "{one}");
    assert_eq!(pieces(&all), pieces(&one), "one thread and all threads split the box alike");
    assert!(pieces(&all) > 10, "the proof needs more than 10 pieces:\n{all}");
    // The same bound, with too few pieces allowed, is not proved.
    let (ok, few) = y(&dir, "d.ysu", &["--emit-llvm", "-o", "d.ll", "--prove-boxes=10"]);
    assert!(!ok && few.contains("is not proved for the LLVM backend") && few.contains("limit of 10 pieces"), "{few}");
    let (ok, shallow) = y(&dir, "d.ysu", &["--emit-llvm", "-o", "d.ll", "--prove-depth=1"]);
    assert!(!ok && shallow.contains("is not proved for the LLVM backend"), "{shallow}");
    // Error bounds are proved on the CPU and write no Lean file.
    for flag in ["--prove-on=gpu", "--prove-lean"] {
        let (ok, log) = y(&dir, "d.ysu", &["--emit-llvm", "-o", "d.ll", flag]);
        assert!(!ok && log.contains(&format!("{flag} applies to prove blocks")), "{flag}:\n{log}");
    }
    let (ok, log) = y(&dir, "d.ysu", &["--emit-llvm", "-o", "d.ll", "--prove-colour=red"]);
    assert!(!ok && log.contains("--prove-colour"), "{log}");
}

/// Whether `f` with `bound` (`abs = ...` or `rel = ...`) is proved for
/// `backend` ("llvm" or "ptx"); with `gappa`, also writes the Gappa script
/// and returns its path.
fn proves(dir: &Path, f: &Func, bound: &str, backend: &str, gappa: bool) -> (bool, Option<PathBuf>) {
    let mut src = source_of(f, bound);
    let n = f.params.len();
    let (file, args): (String, Vec<&str>) = if backend == "llvm" {
        src.push_str("fn main() -> I32 {\n    return 0;\n}\n");
        (format!("{}_llvm.ysu", f.name), vec!["--emit-llvm", "-o", "out.ll"])
    } else {
        let reads: Vec<String> = (0..n).map(|k| format!("A[{n} * i + {k}]")).collect();
        write!(
            src,
            "kernel k(A: GlobalMemory<{}>, O: GlobalMemory<{}>, N: I32) {{\n    \
             let i: I32 = block_idx_x() * 256 + thread_idx_x();\n    if i < N {{ O[i] = {}({}); }}\n}}\nfn main() {{}}\n",
            f.params[0].1,
            f.ret,
            f.name,
            reads.join(", ")
        )
        .unwrap();
        (format!("{}_ptx.ysu", f.name), vec!["--emit-ptx", "-o", "out.ptx"])
    };
    std::fs::write(dir.join(&file), &src).unwrap();
    let mut args = args;
    if gappa {
        args.push("--emit-gappa");
    }
    let (ok, log) = y(dir, &file, &args);
    let proved = ok && log.contains(&format!("@error_bound on `{}` proved for", f.name));
    assert!(proved || log.contains("is not proved for"), "{} with {bound}: neither proved nor refused:\n{log}", f.name);
    let script = dir.join(format!("{}_{backend}.{}.{backend}.g", f.name, f.name));
    (proved, (proved && gappa).then_some(script))
}

/// The least bound Y proves is one Gappa proves: Gappa, which reads the
/// script's rounding by its own rules, cannot prove a bound below the
/// largest error, so a change that makes Y's analysis claim too little
/// error (a dropped term, a smaller unit roundoff) fails here even where the
/// tests' fixed bounds stay far above the error.
#[test]
fn the_least_bound_y_proves_is_one_gappa_proves() {
    let Some(exe) = gappa() else {
        eprintln!("SKIP: no Gappa, so the least bounds Y proves were not checked");
        return;
    };
    let mut jobs = Vec::new();
    for (fi, f) in FUNCS.iter().enumerate() {
        for backend in ["llvm", "ptx"] {
            let exe = exe.clone();
            jobs.push(std::thread::spawn(move || {
                let dir = scratch(&format!("least_{fi}_{backend}"));
                let (kind, given) = f.bound.split_once(" = ").unwrap();
                // A bound as its base-10 logarithm, so bounds below the least
                // F64 (tiny64's) are written exactly as decimals.
                let at = |t: f64| {
                    let e = t.floor();
                    format!("{kind} = {:.6}e{}", 10f64.powf(t - e), e as i64)
                };
                let (m, e) = given.split_once('e').unwrap();
                // From the bound the other tests prove, down by tens to a
                // bound that is refused, then halve the gap to 2%.
                let mut hi: f64 = m.parse::<f64>().unwrap().log10() + e.parse::<f64>().unwrap();
                assert!(proves(&dir, f, &at(hi), backend, false).0, "{} {backend}: {} is not proved", f.name, f.bound);
                let mut lo = hi - 1.0;
                while proves(&dir, f, &at(lo), backend, false).0 {
                    hi = lo;
                    lo -= 1.0;
                    assert!(lo > -400.0, "{} {backend}: every bound is proved", f.name);
                }
                while hi - lo > 1.02f64.log10() {
                    let mid = (hi + lo) / 2.0;
                    if proves(&dir, f, &at(mid), backend, false).0 {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                let (ok, script) = proves(&dir, f, &at(hi), backend, true);
                assert!(ok, "{} {backend}: {} was proved, then not", f.name, at(hi));
                let script = script.unwrap();
                let (proved, out) = run_gappa(&exe, &script);
                let text = std::fs::read_to_string(&script).unwrap();
                assert!(
                    proved,
                    "{} {backend}: Y proves {}, and Gappa does not:\n{text}\n{out}",
                    f.name,
                    at(hi)
                );
                format!("{} {backend}: least bound Y proves {} (refused at {}), Gappa proves it", f.name, at(hi), at(lo))
            }));
        }
    }
    for j in jobs {
        eprintln!("{}", j.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
    }
}

/// A literal's rounding is in the Gappa script: for `x * 0.1` on [1, 2],
/// Gappa rejects a bound of 2e-17 with the F64 nearest 0.1 as Y wrote it,
/// and proves it once the constant is made the exact 0.1.
#[test]
fn the_gappa_script_carries_a_literals_rounding() {
    let Some(exe) = gappa() else {
        eprintln!("SKIP: no Gappa");
        return;
    };
    let dir = scratch("gappa_literal");
    let src = "@error_bound(abs = 4e-17)\nfn lit(@bounds(1, 2) x: F64) -> F64 {\n    return x * 0.1;\n}\nfn main() -> I32 {\n    return 0;\n}\n";
    std::fs::write(dir.join("lit.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "lit.ysu", &["--emit-llvm", "-o", "lit.ll", "--emit-gappa"]);
    assert!(ok, "{log}");
    let text = std::fs::read_to_string(dir.join("lit.lit.llvm.g")).unwrap();
    assert!(run_gappa(&exe, &dir.join("lit.lit.llvm.g")).0, "{text}");
    let tight = text.replace("<= 0.00000000000000004 }", "<= 0.00000000000000002 }");
    assert_ne!(tight, text);
    std::fs::write(dir.join("tight.g"), &tight).unwrap();
    let (proved, out) = run_gappa(&exe, &dir.join("tight.g"));
    assert!(!proved, "Gappa proved 2e-17 with 0.1 rounded:\n{tight}\n{out}");
    // The constant's line is the one before `mK = 0.1;`.
    let lines: Vec<&str> = tight.lines().collect();
    let k = lines.iter().position(|l| l.starts_with('m') && l.ends_with(" = 0.1;")).expect("the exact 0.1");
    let (name, _) = lines[k - 1].split_once(" = ").unwrap();
    assert!(lines[k - 1].contains("3602879701896397b-55"), "{}", lines[k - 1]);
    let exact = tight.replace(lines[k - 1], &format!("{name} = 0.1;"));
    std::fs::write(dir.join("exact.g"), &exact).unwrap();
    // (Gappa warns that two names now have one definition; its exit status
    // says whether it proved the goal.)
    let out = Command::new(&exe).arg(dir.join("exact.g")).output().unwrap();
    assert!(out.status.success(), "with an exact 0.1 Gappa should prove 2e-17:\n{exact}\n{}", String::from_utf8_lossy(&out.stderr));
}

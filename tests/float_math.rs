//! `sqrt`, `fma`, `exp`, `log`, `sin`, `cos` and `pow` on F32 and F64
//! (manual 8.5): every result is the exact real result rounded once, so
//! every backend gives the same bits.
//!
//! The reference is `tests/fixtures/float_math_oracle.txt`, 8,429 calls whose
//! results `tools/float_math/oracle.py` computed with mpmath (`sqrt` and `fma`
//! with exact integers): NaN, the infinities, both zeros, subnormal arguments
//! and results, both ends of `exp`, arguments next to 1 and to multiples of
//! pi/2, `pow` results that are exact or halfway between two floats, and 52
//! arguments the 128-bit path alone would round the wrong way. The same table
//! runs natively (three builds: -O0, -O2 for any x86-64, where `fma` is the C
//! library's, and -O2 for this CPU), in the JIT, as `--emit-cpu`'s Rust and on
//! the GPU. NaN results are compared as bits too, except `sqrt` and `fma`
//! outside `@reproducible` code, whose NaN is the machine's.
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/one_thread_launch.rs"]
mod one_thread_launch;
#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

const TABLE: &str = include_str!("fixtures/float_math_oracle.txt");
const FUNCTIONS: [(&str, usize); 7] =
    [("sqrt", 1), ("exp", 1), ("log", 1), ("sin", 1), ("cos", 1), ("pow", 2), ("fma", 3)];

struct Call<'a> {
    name: &'a str,
    bits: u32,
    args: Vec<u64>,
    want: u64,
}

fn table() -> Vec<Call<'static>> {
    let calls: Vec<Call> = TABLE
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let mut w = l.split(' ');
            let (name, bits) = (w.next().unwrap(), w.next().unwrap().parse().unwrap());
            let mut args: Vec<u64> = w.map(|x| u64::from_str_radix(x, 16).unwrap()).collect();
            let want = args.pop().unwrap();
            Call { name, bits, args, want }
        })
        .collect();
    assert_eq!(calls.len(), 8429);
    for (name, n) in FUNCTIONS {
        for bits in [32, 64] {
            let of: Vec<&Call> = calls.iter().filter(|c| c.name == name && c.bits == bits).collect();
            assert!(of.len() > 300 && of.iter().all(|c| c.args.len() == n), "{name} {bits}: {} calls", of.len());
        }
    }
    calls
}

/// `y_exp_64(x: F64) -> F64 { return exp(x); }` and so on, 14 functions.
fn source(attribute: &str) -> String {
    let mut s = String::new();
    for (name, n) in FUNCTIONS {
        for bits in [64, 32] {
            let params: Vec<String> = (0..n).map(|i| format!("x{i}: F{bits}")).collect();
            let args: Vec<String> = (0..n).map(|i| format!("x{i}")).collect();
            writeln!(
                s,
                "{attribute}fn y_{name}_{bits}({}) -> F{bits} {{ return {name}({}); }}",
                params.join(", "),
                args.join(", ")
            )
            .unwrap();
        }
    }
    s
}

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("float_math_{tag}"), pinned::SM_PINNED)
}

fn y(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).args(args).current_dir(dir).output().expect("run Y");
    (out.status.code(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// What a backend got wrong, as text; empty when nothing.
fn differences(calls: &[Call], got: impl Fn(usize, &Call) -> u64) -> String {
    let mut wrong = String::new();
    let mut n = 0;
    for (i, c) in calls.iter().enumerate() {
        let r = got(i, c);
        if r != c.want {
            n += 1;
            if n <= 10 {
                writeln!(wrong, "  {}({:x?}), F{}: {r:x}, the rounded value is {:x}", c.name, c.args, c.bits, c.want).unwrap();
            }
        }
    }
    if n > 0 {
        write!(wrong, "  {n} of {} wrong", calls.len()).unwrap();
    }
    wrong
}

/// The results a harness printed, one hexadecimal word a line.
fn printed(out: &std::process::Output, calls: &[Call]) -> Vec<u64> {
    assert!(out.status.success(), "{:?}\n{}", out.status, String::from_utf8_lossy(&out.stdout));
    let text = String::from_utf8_lossy(&out.stdout);
    let got: Vec<u64> = text.lines().map(|l| u64::from_str_radix(l, 16).unwrap_or_else(|_| panic!("{l:?}"))).collect();
    assert_eq!(got.len(), calls.len(), "the harness printed {} results", got.len());
    got
}

#[test]
fn every_result_is_rounded_once_natively() {
    if !verification::clang_host() {
        return;
    }
    let calls = table();
    let dir = scratch("native");
    std::fs::write(dir.join("f.ysu"), source("@reproducible\n")).unwrap();
    let (code, log) = y(&dir, &["f.ysu", "--emit-llvm", "-o", "f.ll"]);
    assert_eq!(code, Some(0), "{log}");
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n");
    let ty = |bits| if bits == 64 { "double" } else { "float" };
    for (name, n) in FUNCTIONS {
        for bits in [64, 32] {
            writeln!(c, "{0} y_{name}_{bits}({1});", ty(bits), vec![ty(bits); n].join(", ")).unwrap();
        }
    }
    c.push_str(
        "static double d(uint64_t w) { double v; memcpy(&v, &w, 8); return v; }\n\
         static float f(uint64_t w) { float v; uint32_t h = w; memcpy(&v, &h, 4); return v; }\n\
         static void pd(double v) { uint64_t w; memcpy(&w, &v, 8); printf(\"%llx\\n\", (unsigned long long)w); }\n\
         static void pf(float v) { uint32_t w; memcpy(&w, &v, 4); printf(\"%x\\n\", w); }\n\
         int main(void) {\n  char name[8]; int bits; unsigned long long a[4];\n  char line[200];\n  \
         while (fgets(line, sizeof line, stdin)) {\n    \
         if (sscanf(line, \"%7s %d %llx %llx %llx %llx\", name, &bits, a, a + 1, a + 2, a + 3) < 4) continue;\n",
    );
    for (name, n) in FUNCTIONS {
        for (bits, get, put) in [(64, "d", "pd"), (32, "f", "pf")] {
            let args: Vec<String> = (0..n).map(|i| format!("{get}(a[{i}])")).collect();
            writeln!(
                c,
                "    if (bits == {bits} && !strcmp(name, \"{name}\")) {put}(y_{name}_{bits}({}));",
                args.join(", ")
            )
            .unwrap();
        }
    }
    c.push_str("  }\n  return 0;\n}\n");
    std::fs::write(dir.join("h.c"), c).unwrap();
    let own_cpu = |on: bool| if on { "-march=native" } else { "-march=x86-64" };
    for (tag, args) in [("O0", ["-O0", own_cpu(true)]), ("O2 any x86-64", ["-O2", own_cpu(false)]), ("O2 this CPU", ["-O2", own_cpu(true)])] {
        let mut ll = std::fs::read_to_string(dir.join("f.ll")).unwrap();
        if args[1] == own_cpu(false) {
            // The module names the CPU it was compiled for; without it `fma` is a call of the C library's.
            let at = ll.find("attributes #0 = {").expect("the module's CPU");
            let end = at + ll[at..].find('\n').unwrap();
            ll.replace_range(at..end, "attributes #0 = { \"target-cpu\"=\"x86-64\" }");
        }
        std::fs::write(dir.join("b.ll"), ll).unwrap();
        let built = Command::new("clang")
            .args(args)
            .args(["-Wno-override-module", "-o", "h", "h.c", "b.ll", "-lm"])
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(built.status.success(), "clang {tag}: {}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new(dir.join("h"))
            .stdin(std::fs::File::open(pinned::repo().join("tests/fixtures/float_math_oracle.txt")).unwrap())
            .output()
            .unwrap();
        let got = printed(&run, &calls);
        let wrong = differences(&calls, |i, _| got[i]);
        assert!(wrong.is_empty(), "natively, {tag}:\n{wrong}");
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn every_result_is_rounded_once_in_the_jit() {
    use y::cpu_jit::{CpuJit, JitOptions, JitValue as V};
    let calls = table();
    for opt_level in [0, 3] {
        let options = JitOptions { opt_level, ..JitOptions::default() };
        let jit = CpuJit::compile_with_options(&source("@reproducible\n"), options).unwrap();
        let wrong = differences(&calls, |_, c| {
            let args: Vec<V> = c
                .args
                .iter()
                .map(|w| if c.bits == 64 { V::F64(f64::from_bits(*w)) } else { V::F32(f32::from_bits(*w as u32)) })
                .collect();
            match unsafe { jit.call(&format!("y_{}_{}", c.name, c.bits), &args) }.unwrap() {
                V::F64(r) => r.to_bits(),
                V::F32(r) => r.to_bits() as u64,
                other => panic!("{other:?}"),
            }
        });
        assert!(wrong.is_empty(), "in the JIT at level {opt_level}:\n{wrong}");
    }
}

fn rustc() -> bool {
    verification::prerequisite_available(
        Command::new("rustc").arg("--version").output().is_ok_and(|o| o.status.success()),
        "rustc, which builds --emit-cpu's Rust",
    )
}

#[test]
fn every_result_is_rounded_once_in_the_printed_rust() {
    if !rustc() {
        return;
    }
    let calls = table();
    let dir = scratch("rust");
    std::fs::write(dir.join("f.ysu"), source("")).unwrap();
    let (code, log) = y(&dir, &["f.ysu", "--emit-cpu", "-o", "f.rs"]);
    assert_eq!(code, Some(0), "{log}");
    let mut rs = std::fs::read_to_string(dir.join("f.rs")).unwrap();
    rs.push_str(
        "\nfn main() {\n    for line in std::io::stdin().lines() {\n        let line = line.unwrap();\n        \
         let w: Vec<&str> = line.split(' ').collect();\n        if w[0] == \"#\" { continue; }\n        \
         let a: Vec<u64> = w[2..].iter().map(|x| u64::from_str_radix(x, 16).unwrap()).collect();\n        \
         #[allow(unused_unsafe)]\n        let r: u64 = unsafe { match (w[0], w[1]) {\n",
    );
    for (name, n) in FUNCTIONS {
        for bits in [64, 32] {
            let args: Vec<String> = (0..n).map(|i| format!("f{bits}::from_bits(a[{i}] as u{bits})")).collect();
            writeln!(rs, "            (\"{name}\", \"{bits}\") => y_{name}_{bits}({}).to_bits() as u64,", args.join(", "))
                .unwrap();
        }
    }
    rs.push_str("            _ => panic!(),\n        } };\n        println!(\"{r:x}\");\n    }\n}\n");
    std::fs::write(dir.join("h.rs"), rs).unwrap();
    for cpu in ["x86-64", "native"] {
        let built = Command::new("rustc")
            .args(["--edition", "2021", "-O", "-A", "warnings", "-C", &format!("target-cpu={cpu}"), "-o", "h", "h.rs"])
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(built.status.success(), "rustc: {}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new(dir.join("h"))
            .stdin(std::fs::File::open(pinned::repo().join("tests/fixtures/float_math_oracle.txt")).unwrap())
            .output()
            .unwrap();
        let got = printed(&run, &calls);
        // Rust, as LLVM, leaves the bits of a NaN open.
        let quiet = |c: &Call, w: u64| {
            let nan = if c.bits == 64 { f64::from_bits(w).is_nan() } else { f32::from_bits(w as u32).is_nan() };
            if nan && matches!(c.name, "sqrt" | "fma") { if c.bits == 64 { 0x7ff8 << 48 } else { 0x7fc0 << 16 } } else { w }
        };
        let wrong = differences(&calls, |i, c| quiet(c, got[i]));
        assert!(wrong.is_empty(), "--emit-cpu for {cpu}:\n{wrong}");
    }
}

/// A `@reproducible` kernel for each function and width: `Out[i] = f(A[i], ...)`.
fn kernels() -> String {
    let mut s = String::new();
    for (name, n) in FUNCTIONS {
        for bits in [64, 32] {
            let names = &["A", "B", "C"][..n];
            let params: Vec<String> = names.iter().map(|p| format!("@min_len(n) {p}: GlobalMemory<F{bits}>")).collect();
            let args: Vec<String> = names.iter().map(|p| format!("{p}[i]")).collect();
            writeln!(
                s,
                "@reproducible\nkernel k_{name}_{bits}({}, @min_len(n) Out: GlobalMemory<F{bits}>, n: I32) {{\n    \
                 let i = global_thread_id();\n    if i < n {{ Out[i] = {name}({}); }}\n}}",
                params.join(", "),
                args.join(", ")
            )
            .unwrap();
        }
    }
    s
}

#[test]
fn every_result_is_rounded_once_on_the_gpu() {
    let Some(ctx) = y::cuda_runtime::CudaContext::new() else {
        verification::prerequisite_available(false, "an NVIDIA GPU, which runs the float functions' PTX");
        return;
    };
    let calls = table();
    let dir = scratch("gpu");
    std::fs::write(dir.join("k.ysu"), kernels()).unwrap();
    let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
    assert_eq!(code, Some(0), "{log}");
    let ptx = std::fs::read_to_string(dir.join("k.ptx")).unwrap();
    let mut wrong = String::new();
    for (name, n) in FUNCTIONS {
        for bits in [64u32, 32] {
            let of: Vec<Call> = table().into_iter().filter(|c| c.name == name && c.bits == bits).collect();
            let size = bits as usize / 8;
            let entry = format!("k_{name}_{bits}");
            let module = ctx.load_ptx(&ptx, &entry).expect("load");
            let mut buffers = Vec::new();
            for i in 0..n {
                let bytes: Vec<u8> = of.iter().flat_map(|c| c.args[i].to_le_bytes()[..size].to_vec()).collect();
                let b = ctx.alloc(bytes.len()).unwrap();
                ctx.memcpy_htod_at(&b, 0, &bytes).unwrap();
                buffers.push(b);
            }
            let out = ctx.alloc(of.len() * size).unwrap();
            ctx.memset_u8(&out, 0xA5).unwrap();
            let mut args: Vec<u64> = buffers.iter().map(|b| b.device_ptr()).collect();
            args.push(out.device_ptr());
            args.push(of.len() as u64);
            let blocks = of.len().div_ceil(128) as u32;
            ctx.launch(&module, (blocks, 1, 1), (128, 1, 1), 0, &args).expect("launch");
            ctx.synchronize().expect("the kernel stopped");
            let mut got = vec![0u8; of.len() * size];
            ctx.memcpy_dtoh_at(&mut got, &out, 0).unwrap();
            let d = differences(&of, |i, _| {
                let mut w = [0u8; 8];
                w[..size].copy_from_slice(&got[i * size..(i + 1) * size]);
                u64::from_le_bytes(w)
            });
            if !d.is_empty() {
                writeln!(wrong, "{d}").unwrap();
            }
        }
    }
    assert!(wrong.is_empty(), "on the GPU:\n{wrong}");
    eprintln!("{}: {} results equal the table's", ctx.device_name(), calls.len());
}

/// No argument is known that the slow path leaves undecided, so this runs the
/// library's own source as a program and calls the slow path's last step,
/// `__y_mp_round`, with numbers next to 1 + 2^-53, which is halfway between 1
/// and the next F64. It takes them to be up to 2^32 units of 2^-320 off: from
/// farther away than that it rounds, from nearer the program must stop and
/// say so. `__y_exp_slow` is called too with a k one above the floor of
/// x log2 e, which its fast path never gives it: the result must be the same.
#[test]
fn a_rounding_that_320_bits_do_not_decide_stops_the_program() {
    let library = include_str!("../src/stdlib/math.ysu").replace("__y_", "lib_").replace("lib_math_", "__y_math_");
    let near = "@reproducible
@unsafe
fn near(units: U64, below: U64) -> U64 {
    let a: [U32; 12] = {};
    let d: [U32; 12] = {};
    let one: U64 = 1;
    lib_mp_whole(&mut a, one);
    lib_mp_put(&mut a, one, 267);
    lib_mp_put(&mut d, units, 0);
    if below == 1 { lib_mp_sub(&mut a, &d); } else { lib_mp_add(&mut a, &d); }
    return lib_mp_round(&a, 0, 0, 53, 1);
}
@reproducible
@unsafe
fn slow(x: F64, k: I64) -> I64 {
    return lib_exp_slow(f64_to_bits(x), k) as I64;
}
";
    let dir = scratch("undecided");
    let hw = y::sentinel::HardwareProfile { sm_version: "80".into(), ..Default::default() };
    let parsed = |source: &str| {
        let program = y::parser::Parser::new(y::lexer::Lexer::new(source).tokenize()).parse_program().unwrap();
        let mut checker = y::type_checker::TypeChecker::new();
        checker.math_library = true;
        checker.check_program(&program);
        assert!(checker.errors.is_empty(), "{:?}", checker.errors);
        program
    };
    let stop = "Y: exp, log, sin, cos or pow could not decide how to round a result; please report the program\n";
    let (one, next) = (1.0f64.to_bits(), 1.0f64.to_bits() + 1);
    let (e, inverse) = (y_exp(1.0).to_bits(), y_exp(-1.0).to_bits());
    let limit = 1u64 << 32;
    let cases = [
        (limit - 1, 0, None),
        (limit + 1, 0, Some(next)),
        (limit - 1, 1, None),
        (limit + 1, 1, Some(one)),
        (0, 0, None),
        (1, 0, None),
        (1, 1, None),
    ];
    let text = |want: Option<u64>| {
        format!("{e}\n{e}\n{inverse}\n{inverse}\n{}", want.map_or(stop.to_string(), |w| w.to_string()))
    };
    let body = "    let p: F64 = 1.0;
    let k: I64 = 1;
    print_int(slow(p, k)); println(\"\");
    print_int(slow(p, k + 1)); println(\"\");
    print_int(slow(-p, -k - 1)); println(\"\");
    print_int(slow(-p, -k)); println(\"\");
    print_int(near(u, b) as I64);
";
    if verification::clang_host() {
        // The call of `exp` brings the library, and with it the stop.
        let host = format!("{library}{near}fn run(u: U64, b: U64) -> F64 {{\n{body}    return exp(p);\n}}\n");
        let mut emitter = y::llvm_emitter::LlvmEmitter::new();
        let ll = emitter.emit_program(&parsed(&host), &hw);
        assert!(emitter.emit_errors.is_empty(), "{:?}", emitter.emit_errors);
        std::fs::write(dir.join("n.ll"), ll).unwrap();
        std::fs::write(
            dir.join("h.c"),
            "#include <stdio.h>\n#include <stdlib.h>\ndouble run(unsigned long long, unsigned long long);\n\
             int print_int(long long v) { return printf(\"%lld\", v); }\n\
             int main(int c, char **v) { run(strtoull(v[1], 0, 10), strtoull(v[2], 0, 10)); return 0; }\n",
        )
        .unwrap();
        for level in ["-O0", "-O2"] {
            let built = Command::new("clang")
                .args([level, "-Wno-override-module", "n.ll", "h.c", "-lm", "-o", "n"])
                .current_dir(&dir)
                .output()
                .unwrap();
            assert!(built.status.success(), "clang: {}", String::from_utf8_lossy(&built.stderr));
            for (units, below, want) in cases {
                let run = Command::new(dir.join("n")).args([units.to_string(), below.to_string()]).output().unwrap();
                assert_eq!(String::from_utf8_lossy(&run.stdout), text(want), "{units} {below} natively at {level}");
                assert_eq!(run.status.code(), Some(want.is_none() as i32), "{units} {below} natively at {level}");
            }
        }
    }
    let gpu = one_thread_launch::launcher();
    verification::prerequisite_available(gpu.is_some(), "an NVIDIA GPU and clang, which run the stop on the GPU");
    for (units, below, want) in &cases[..if gpu.is_some() { 4 } else { 0 }] {
        let kernel = format!("{library}{near}kernel k() {{\n    let u: U64 = {units};\n    let b: U64 = {below};\n{body}}}\n");
        let mut emitter = y::ptx_emitter::PtxEmitter::new_with_profile(&hw);
        let ptx = emitter.emit_program(&parsed(&kernel), &hw);
        assert!(emitter.emit_errors.is_empty(), "{:?}", emitter.emit_errors);
        std::fs::write(dir.join("k.ptx"), ptx).unwrap();
        let run = Command::new(gpu.as_ref().unwrap()).args(["k.ptx", "k"]).current_dir(&dir).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout), text(*want), "{units} {below} on the GPU");
        assert_eq!(run.status.code(), Some(if want.is_none() { 3 } else { 0 }), "{units} {below} on the GPU");
    }
    // --emit-cpu's Rust, whose check is turned round for one argument that
    // needs the slow path.
    let src = "fn main() -> I32 {\n    let h: U64 = 3213242517;\n    let l: U64 = 643145202;\n    \
               let x: F64 = f64_from_bits((h << 32) | l);\n    println(\"start\");\n    print_f64(exp(x));\n    return 0;\n}\n";
    std::fs::write(dir.join("r.ysu"), src).unwrap();
    let (code, log) = y(&dir, &["r.ysu", "--emit-cpu", "-o", "r.rs"]);
    assert_eq!(code, Some(0), "{log}");
    if rustc() {
        let rs = std::fs::read_to_string(dir.join("r.rs")).unwrap();
        assert_eq!(rs.matches("if (above != below)").count(), 1);
        let hard = f64::from_bits(3213242517 << 32 | 643145202);
        for (text, want, code) in [
            (rs.clone(), format!("start\n{}", y_exp(hard)), 0),
            (rs.replace("if (above != below)", "if (above == below)"), format!("start\n{stop}"), 1),
        ] {
            std::fs::write(dir.join("r.rs"), text).unwrap();
            let built = Command::new("rustc")
                .args(["--edition", "2021", "-O", "-A", "warnings", "-o", "r", "r.rs"])
                .current_dir(&dir)
                .output()
                .unwrap();
            assert!(built.status.success(), "rustc: {}", String::from_utf8_lossy(&built.stderr));
            let run = Command::new(dir.join("r")).output().unwrap();
            assert_eq!(String::from_utf8_lossy(&run.stdout), want, "--emit-cpu");
            assert_eq!(run.status.code(), Some(code), "--emit-cpu");
        }
    }
}

/// The table's `exp` of an argument in it.
fn y_exp(x: f64) -> f64 {
    let c = table().into_iter().find(|c| c.name == "exp" && c.bits == 64 && c.args[0] == x.to_bits());
    f64::from_bits(c.expect("an argument of the table").want)
}

/// `sqrt` and `fma` are one instruction each, with one rounding and
/// subnormal numbers kept; the others hold no float instruction at all.
#[test]
fn the_gpu_code_rounds_once_and_keeps_subnormals() {
    let dir = scratch("ptx");
    std::fs::write(dir.join("k.ysu"), kernels()).unwrap();
    for (sm, arch) in [("8.0", "sm_80"), ("7.5", "sm_75"), ("6.1", "sm_61"), ("9.0", "sm_90")] {
        pinned::pin(&dir, sm);
        let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
        assert_eq!(code, Some(0), "{log}");
        let ptx = std::fs::read_to_string(dir.join("k.ptx")).unwrap();
        for (want, n) in [("sqrt.rn.f64", 1), ("sqrt.rn.f32", 1), ("fma.rn.f64", 1), ("fma.rn.f32", 1)] {
            assert_eq!(ptx.matches(want).count(), n, "{want} at {arch}");
        }
        for never in [".ftz", ".approx", "mul.rn", "add.rn", "div.rn", "mad.rn"] {
            assert!(!ptx.contains(never), "`{never}` at {arch}");
        }
        // One body of each library function, however many kernels call it.
        for f in ["__y_exp_f64", "__y_exp_f32", "__y_pow_f64", "__y_pow_f32", "__y_sincos_slow"] {
            assert_eq!(ptx.matches(&format!("{f}(.param")).count(), 2, "{f}: a declaration and a body, at {arch}");
        }
        let ptxas = Command::new("ptxas").arg(format!("-arch={arch}")).args(["-o", "k.o", "k.ptx"]).current_dir(&dir).output();
        match ptxas {
            Ok(o) => {
                let err = String::from_utf8_lossy(&o.stderr).into_owned() + &String::from_utf8_lossy(&o.stdout);
                // A ptxas without an old architecture says so; that is not this module's fault.
                let gone = err.contains("is not defined for option 'gpu-name'") || err.contains("not supported");
                assert!(o.status.success() || gone, "ptxas {arch}: {err}");
            }
            Err(_) => {
                verification::prerequisite_available(false, "ptxas, which assembles the float functions' PTX");
            }
        }
    }
}

/// (tag, statements, the message). Each is inside
/// `let x: F64 = 2.0; let f: F32 = 2.0; let n: I32 = 3;`.
const REFUSED: &[(&str, &str, &str)] = &[
    ("types", "let y: F64 = pow(x, f);", "the arguments of `pow` have one type: argument 1 is F64 and argument 2 is F32; convert one with `as`"),
    ("types_fma", "let y: F32 = fma(f, f, x);", "the arguments of `fma` have one type: argument 1 is F32 and argument 3 is F64"),
    ("integer", "let y: F64 = exp(n);", "argument 1 of `exp` must be an F32, an F64 or an Interval, got `I32` (convert a number with `as`)"),
    ("integer_fma", "let y: F64 = fma(x, x, n);", "argument 3 of `fma` must be an F32 or an F64, got `I32`"),
    ("integer_literal", "let y: F64 = pow(x, 2);", "argument 2 of `pow` is an integer literal; write `2.0`"),
    ("literals", "let y: F64 = fma(1.0, 2.0, 3.0);", "`fma` of literals only: bind one to a typed `let x: F64 = ...;`"),
    ("arithmetic", "let y: F64 = pow(x, 1.0 / 3.0);", "argument 2 of `pow` is arithmetic on literals, which have no type of their own"),
    ("arity", "let y: F64 = pow(x);", "`pow` takes 2 arguments, got 1"),
    ("arity_sqrt", "let y: F64 = sqrt(x, x);", "`sqrt` takes 1 argument, got 2"),
    ("result", "let y: F32 = sqrt(x);", "`y` is declared `F32` and its value is `F64`"),
    ("literal_interval", "let y: F64 = sqrt(2.0);", "(`sqrt` of a literal is the interval function; for a number, bind the literal to a typed `let` first)"),
    ("sqrtf", "let y: F64 = sqrtf(x);", "(`sqrtf` takes and gives an F32; `sqrt` takes and gives an F32 or an F64)"),
    ("tan", "let y: F64 = tan(x);", "Y has `tan` only on intervals"),
    ("integer_beside", "let y: F64 = exp(0.5 * n);", "binary operands mismatch: expected F32, got I32"),
    ("types_beside", "let y: F64 = sqrt(1.0 + x * f);", "binary operands mismatch: expected F64, got F32"),
    ("bool", "let y: F64 = exp(n > 2);", "argument 1 of `exp` must be an F32, an F64 or an Interval, got `bool`"),
];

#[test]
fn wrong_calls_are_refused_by_name() {
    let dir = scratch("refused");
    let program = |body: &str| {
        format!("fn main() -> I32 {{\n    let x: F64 = 2.0;\n    let f: F32 = 2.0;\n    let n: I32 = 3;\n    {body}\n    return 0;\n}}\n")
    };
    for (tag, body, message) in REFUSED {
        std::fs::write(dir.join("r.ysu"), program(body)).unwrap();
        for flag in ["--emit-llvm", "--emit-cpu"] {
            let (code, log) = y(&dir, &["r.ysu", flag, "-o", "r.out"]);
            assert_ne!(code, Some(0), "{tag} compiled with {flag}");
            assert!(log.contains(message), "{tag}, {flag}: {log}");
            assert!(log.contains("Line 5"), "{tag}, {flag}: no line in {log}");
        }
    }
    // The controls: the same calls written right.
    for body in [
        "let y: F64 = pow(x, f as F64);",
        "let y: F32 = fma(f, f, x as F32);",
        "let y: F64 = exp(n as F64);",
        "let y: F64 = pow(x, 2.0);",
        "let y: F64 = fma(1.0, x, 3.0);",
        "let c: F64 = 1.0 / 3.0;\n    let y: F64 = pow(x, c);",
        "let y: F64 = sqrt(x);",
        "let y: F32 = sqrt(f);",
        "let y: Interval = sqrt(2.0);",
        "let y: Interval = pow(interval(1.0, 2.0), 2);",
        "let y: F64 = exp(-x * 0.5 + 1.0);",
    ] {
        std::fs::write(dir.join("r.ysu"), program(body)).unwrap();
        let (code, log) = y(&dir, &["r.ysu", "--emit-llvm", "-o", "r.out"]);
        assert_eq!(code, Some(0), "{body}: {log}");
    }
}

/// What only a backend knows, or does not lower: refused there, by name.
#[test]
fn the_backends_refuse_what_they_do_not_compute() {
    let dir = scratch("backends");
    let run = |src: &str, flags: &[&str]| {
        std::fs::write(dir.join("r.ysu"), src).unwrap();
        let mut args = vec!["r.ysu"];
        args.extend(flags);
        y(&dir, &args)
    };
    let kernel = |ty: &str, body: &str| {
        format!("kernel k(X: GlobalMemory<{ty}>, Out: GlobalMemory<F64>) {{\n    let i: I32 = thread_idx_x();\n    {body}\n}}\n")
    };
    let ptx: &[&str] = &["--emit-ptx", "-o", "r.ptx"];
    for (ty, body, message) in [
        ("F16", "let y: F64 = exp(X[i]);", "argument 1 of `exp` must be an F32, an F64 or an Interval, got `F16`"),
        ("I32", "let y: F64 = exp(X[i]);", "argument 1 of `exp` must be an F32, an F64 or an Interval, got `I32`"),
        ("F32", "let d: F64 = 1.0;\n    let y: F64 = fma(d, X[i], d);", "the arguments of `fma` have one type"),
        ("F64", "let y: F64 = pow(X[i], 2);", "argument 2 of `pow` is an integer literal; write `2.0`"),
    ] {
        let (code, log) = run(&kernel(ty, &format!("{body}\n    Out[i] = y;")), ptx);
        assert_ne!(code, Some(0), "{ty} {body} compiled");
        assert!(log.contains(message), "{ty} {body}: {log}");
    }
    let (code, log) = run(&kernel("F16", "let y: F64 = exp(X[i] as F64);\n    Out[i] = y;"), ptx);
    assert_eq!(code, Some(0), "{log}");
    // The older names have no lowering there, and the refusal says what to write.
    let host = |name: &str| format!("fn main() -> I32 {{\n    let x: F32 = 2.0;\n    let y: F32 = {name}(x);\n    return 0;\n}}\n");
    for name in ["sqrtf", "math_sqrt"] {
        let gpu = kernel("F32", &format!("let y: F32 = {name}(X[i]);\n    Out[i] = y as F64;"));
        for (src, flags) in [(host(name), &["--emit-llvm", "-o", "r.ll"][..]), (host(name), &["--emit-cpu", "-o", "r.rs"]), (gpu, ptx)] {
            let (code, log) = run(&src, flags);
            assert_ne!(code, Some(0), "{name} compiled with {flags:?}");
            assert!(log.contains("For a square root write `sqrt(x)`, which takes an F32 or an F64"), "{flags:?}: {log}");
            let (code, log) = run(&src.replace(name, "sqrt"), flags);
            assert_eq!(code, Some(0), "{log}");
        }
    }
    // --emit-native computes integers only.
    for (name, call) in [("exp", "exp(x)"), ("sqrt", "sqrt(x)"), ("fma", "fma(x, x, x)")] {
        let src = format!("fn f(x: F64) -> F64 {{ return {call}; }}\nfn main() -> I32 {{ return 0; }}\n");
        let (code, log) = run(&src, &["--emit-native"]);
        assert_ne!(code, Some(0), "--emit-native took {name}");
        assert!(log.contains("[Native x86-64 Backend]"), "{log}");
    }
    let (code, log) = run("fn f(x: I32) -> I32 { return x + 1; }\nfn main() -> I32 { return f(1) - 2; }\n", &["--emit-native"]);
    assert_eq!(code, Some(0), "{log}");
    // The library's names are not a program's when the program uses the library.
    let own = "fn __y_exp_f64(x: U64) -> U64 { return x; }\nfn main() -> I32 {\n    let x: F64 = 1.0;\n    let y: F64 = exp(x);\n    return 0;\n}\n";
    for flags in [&["--emit-llvm", "-o", "r.ll"][..], &["--emit-cpu", "-o", "r.rs"]] {
        let (code, log) = run(own, flags);
        assert_ne!(code, Some(0), "{flags:?}");
        assert!(log.contains("this program defines a function named `__y_exp_f64`, a name of the compiler's own"), "{log}");
        let (code, log) = run(&own.replace("exp(x)", "x"), flags);
        assert_eq!(code, Some(0), "{log}");
    }
    // Nor is the C library's, which `fma` calls on a CPU without FMA.
    let own = "fn fmaf(x: F32, y: F32, z: F32) -> F32 { return x; }\nfn main() -> I32 {\n    let x: F32 = 1.0;\n    let y: F32 = fma(x, x, x);\n    return 0;\n}\n";
    let (code, log) = run(own, &["--emit-llvm", "-o", "r.ll"]);
    assert_ne!(code, Some(0), "fma beside the program's own fmaf");
    assert!(log.contains("this program defines a function named `fmaf`, the name of the C library function that `fma` uses"), "{log}");
    let (code, log) = run(&own.replace("F32", "F64"), &["--emit-llvm", "-o", "r.ll"]);
    assert_eq!(code, Some(0), "an F64 fma beside the program's own fmaf: {log}");
    // Its two built-ins are not a program's to call.
    for call in ["__y_math_undecided();", "__y_math_puts(x);"] {
        let (code, log) = run(&format!("fn main() -> I32 {{\n    let x: F64 = 1.0;\n    {call}\n    return 0;\n}}\n"), &["--emit-llvm", "-o", "r.ll"]);
        assert_ne!(code, Some(0), "{call}");
        assert!(log.contains("Unknown function `__y_math_"), "{log}");
    }
}

/// `exp` and the rest are the program's own when it defines them, on every
/// backend, also with a constant argument, which LLVM would fold as C's.
#[test]
fn a_program_s_own_function_of_the_name_is_called() {
    let dir = scratch("own");
    let src = "fn exp(x: F64) -> F64 { return x + 100.0; }\nfn sqrt(x: F64) -> F64 { return x + 200.0; }\n\
               fn pow(x: F64, y: F64) -> F64 { return x + y + 300.0; }\nfn fma(x: F64, y: F64, z: F64) -> F64 { return x - y - z; }\n\
               fn clz_u64(x: U64) -> U64 { return x + 5; }\nfn mul_hi_u64(x: U64, y: U64) -> U64 { return x + y; }\n\
               fn main() -> I32 {\n    let x: F64 = 1.0;\n    print_f64(exp(x));\n    print_f64(sqrt(x));\n    print_f64(pow(x, x));\n    \
               print_f64(fma(x, x, x));\n    print_f64(log(x) + cos(x));\n    let w: U64 = 1;\n    print_int(clz_u64(w) as I64);\n    \
               print_int(mul_hi_u64(w, w) as I64);\n    println(\"\");\n    return 0;\n}\n";
    // log(1) + cos(1) is the library's, whose own clz_u64 and mul_hi_u64 are the built-ins.
    let want = "101201302-10.540302305868139862\n";
    std::fs::write(dir.join("o.ysu"), src).unwrap();
    let (code, log) = y(&dir, &["o.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(log.contains(&format!("Running main...\n{want}")), "{log}");
    if verification::clang_host() {
        let (code, log) = y(&dir, &["o.ysu", "-o", "o"]);
        assert_eq!(code, Some(0), "{log}");
        let run = Command::new(dir.join("o")).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout), want);
    }
    if rustc() {
        let (code, log) = y(&dir, &["o.ysu", "--emit-cpu", "-o", "o.rs"]);
        assert_eq!(code, Some(0), "{log}");
        let built = Command::new("rustc")
            .args(["--edition", "2021", "-O", "-A", "warnings", "-o", "ors", "o.rs"])
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new(dir.join("ors")).output().unwrap();
        assert_eq!(String::from_utf8_lossy(&run.stdout), want);
    }
}

/// In a kernel too: a `@reproducible` function of the name is the one that
/// runs, and a plain one, which a kernel cannot call, is refused. (The
/// built-in used to be emitted in its place: `popcount_u32` gave 2 for 3 on
/// the GPU where the program's own function said 1003.)
#[test]
fn a_kernel_calls_the_program_s_own_function_or_refuses() {
    let dir = scratch("own_gpu");
    let calls = [
        ("exp", "x: F64", "F64", "x + 100.0", "print_f64(exp(x));"),
        ("sqrt", "x: F64", "F64", "x + 200.0", "print_f64(sqrt(x));"),
        ("clz_u64", "w: U64", "U64", "w + 5", "print_int(clz_u64(w) as I32);"),
        ("popcount_u32", "n: U32", "U32", "n + 1000", "print_int(popcount_u32(n) as I32);"),
        ("print_f32", "n: U32", "U32", "n + 7", "print_int(print_f32(n) as I32);"),
    ];
    let mut all = String::new();
    let mut body = String::new();
    for (name, param, ret, value, call) in calls {
        let own = format!("fn {name}({param}) -> {ret} {{ return {value}; }}\n");
        let kernel = |calls: &str| {
            format!("kernel k() {{\n    let x: F64 = 1.0;\n    let w: U64 = 3;\n    let n: U32 = 3;\n    {calls}\n    println(\"\");\n}}\n")
        };
        std::fs::write(dir.join("p.ysu"), format!("{own}{}", kernel(call))).unwrap();
        let (code, log) = y(&dir, &["p.ysu", "--emit-ptx", "-o", "p.ptx"]);
        assert_ne!(code, Some(0), "the kernel's {name} is not the program's:\n{log}");
        let want = format!("[PTX] Line 6: kernel `k` calls `{name}`, a function of this program that is neither `@reproducible` nor `@error_bound`");
        assert!(log.contains(&want), "{log}");
        write!(all, "@reproducible\n{own}").unwrap();
        write!(body, "{call} print_int(0); ").unwrap();
        std::fs::write(dir.join("p.ysu"), format!("{all}{}", kernel(&body))).unwrap();
    }
    let (code, log) = y(&dir, &["p.ysu", "--emit-ptx", "-o", "p.ptx"]);
    assert_eq!(code, Some(0), "{log}");
    let Some(gpu) = one_thread_launch::launcher() else {
        eprintln!("SKIP: no GPU or no clang, so the program's own functions did not run in a kernel");
        return;
    };
    let run = Command::new(gpu).arg(dir.join("p.ptx")).arg("k").output().unwrap();
    assert!(run.status.success(), "{run:?}");
    assert_eq!(String::from_utf8_lossy(&run.stdout), "101020108010030100\n");
}

/// Expressions with a literal in front of arithmetic: each literal is of the
/// type the names beside it have (`1.0 + x * x` was read as an F32 plus an
/// F64, and `exp(-0.3 * A[i])`, of a kernel's buffer, as an F32's `exp`).
const BESIDE: [&str; 7] = [
    "sqrt(0.1 + X * X)",
    "0.7 + 0.3 * sqrt(0.1 + X)",
    "fma(0.1 + X * X, X, 0.3)",
    "exp(-0.3 * X)",
    "log(X * 0.3 + 0.1)",
    "pow(X, 0.1 + X * x)",
    "0.7 / (0.3 + exp(-(0.1 * X * X)))",
];

/// `e` with a name in place of each literal, which `lets` declares.
fn named(e: &str) -> String {
    e.replace("0.1", "a").replace("0.3", "b").replace("0.7", "c")
}

fn lets(ty: &str) -> String {
    format!("let a: {ty} = 0.1;\n    let b: {ty} = 0.3;\n    let c: {ty} = 0.7;")
}

#[test]
fn a_literal_beside_arithmetic_has_its_type_natively() {
    if !verification::clang_host() {
        return;
    }
    let dir = scratch("beside");
    let mut src = String::new();
    let mut main = String::new();
    for (k, e) in BESIDE.iter().enumerate() {
        for bits in [64, 32] {
            let ty = format!("F{bits}");
            let (short, long) = (e.replace('X', "x"), named(&e.replace('X', "x")));
            writeln!(src, "@reproducible\nfn s{k}_{bits}(x: {ty}) -> {ty} {{ return {short}; }}").unwrap();
            writeln!(src, "@reproducible\nfn l{k}_{bits}(x: {ty}) -> {ty} {{\n    {}\n    return {long};\n}}", lets(&ty)).unwrap();
            writeln!(main, "    print_f{bits}(s{k}_{bits}(x{bits}));\n    println(\"\");").unwrap();
            writeln!(main, "    print_f{bits}(l{k}_{bits}(x{bits}));\n    println(\"\");").unwrap();
        }
    }
    // Printed without a name first, too.
    writeln!(main, "    print_f64(0.1 + x64 * x64);\n    println(\"\");\n    print_f32(0.1 + x32 * x32);\n    println(\"\");").unwrap();
    let (x, f) = (1.7f64, 1.7f32);
    write!(src, "fn main() -> I32 {{\n    let x64: F64 = 1.7;\n    let x32: F32 = 1.7;\n{main}    return 0;\n}}\n").unwrap();
    std::fs::write(dir.join("b.ysu"), &src).unwrap();
    let (code, log) = y(&dir, &["b.ysu", "-o", "b"]);
    assert_eq!(code, Some(0), "{log}");
    let run = Command::new(dir.join("b")).output().unwrap();
    let text = String::from_utf8_lossy(&run.stdout);
    let got: Vec<&str> = text.lines().collect();
    assert_eq!(got.len(), 4 * BESIDE.len() + 2, "{text}");
    for (k, e) in BESIDE.iter().enumerate() {
        for (i, bits) in [64, 32].into_iter().enumerate() {
            let at = 4 * k + 2 * i;
            assert_eq!(got[at], got[at + 1], "{e}, F{bits}: the literals are not F{bits}");
        }
    }
    // Three of them against Rust, whose sqrt and mul_add round once.
    for (k, v, w) in [
        (0, (0.1 + x * x).sqrt(), (0.1 + f * f).sqrt()),
        (1, 0.7 + 0.3 * (0.1 + x).sqrt(), 0.7 + 0.3 * (0.1 + f).sqrt()),
        (2, (0.1 + x * x).mul_add(x, 0.3), (0.1 + f * f).mul_add(f, 0.3)),
    ] {
        assert_eq!((got[4 * k], got[4 * k + 2]), (v.to_string().as_str(), w.to_string().as_str()), "{}", BESIDE[k]);
    }
    assert_eq!(got[4 * BESIDE.len()], (0.1 + x * x).to_string());
    assert_eq!(got[4 * BESIDE.len() + 1], (0.1 + f * f).to_string());
}

#[test]
fn a_literal_beside_a_buffer_s_element_has_its_type() {
    let dir = scratch("beside_gpu");
    let mut src = String::new();
    for (k, e) in BESIDE.iter().enumerate() {
        for bits in [64, 32] {
            let ty = format!("F{bits}");
            let (short, long) = (e.replace('X', "A[i]"), named(&e.replace('X', "A[i]")));
            // `S` gets the value with no typed name on its way, `T` with one.
            write!(
                src,
                "kernel k{k}_{bits}(A: GlobalMemory<{ty}>, S: GlobalMemory<{ty}>, T: GlobalMemory<{ty}>, L: GlobalMemory<{ty}>) {{\n    \
                 let i: I32 = global_thread_id();\n    let x: {ty} = A[i];\n    {}\n    S[i] = {short};\n    \
                 let t: {ty} = {short};\n    T[i] = t;\n    L[i] = {long};\n}}\n",
                lets(&ty)
            )
            .unwrap();
        }
    }
    std::fs::write(dir.join("b.ysu"), &src).unwrap();
    let (code, log) = y(&dir, &["b.ysu", "--emit-ptx", "-o", "b.ptx"]);
    assert_eq!(code, Some(0), "{log}");
    // What still has a wrong type is refused: an integer buffer, and a typed
    // name beside the element, which decides the call's type.
    for (elem, body, why) in [
        ("I32", "S[0] = exp(-0.3 * A[0]);", "argument 1 of `exp` must be an F32, an F64 or an Interval, got `I32`"),
        ("F64", "let x: F64 = A[0]; let r: F32 = exp(0.1 + A[0] * x); S[0] = r;", "`r` is declared `F32` and its value is `F64`"),
    ] {
        let wrong = format!("kernel k(A: GlobalMemory<{elem}>, S: GlobalMemory<F64>) {{\n    {body}\n}}\n");
        std::fs::write(dir.join("w.ysu"), &wrong).unwrap();
        let (code, log) = y(&dir, &["w.ysu", "--emit-ptx", "-o", "w.ptx"]);
        assert!(code != Some(0) && log.contains(why), "{wrong}{log}");
    }
    let Some(ctx) = y::cuda_runtime::CudaContext::new() else {
        verification::prerequisite_available(false, "an NVIDIA GPU, which runs the float functions' PTX");
        return;
    };
    let ptx = std::fs::read_to_string(dir.join("b.ptx")).unwrap();
    for (k, e) in BESIDE.iter().enumerate() {
        for size in [8usize, 4] {
            let bytes: Vec<u8> = (1..=128)
                .flat_map(|j| {
                    let v = j as f64 * 0.037;
                    if size == 8 { v.to_le_bytes().to_vec() } else { (v as f32).to_le_bytes().to_vec() }
                })
                .collect();
            let module = ctx.load_ptx(&ptx, &format!("k{k}_{}", size * 8)).expect("load");
            let input = ctx.alloc(bytes.len()).unwrap();
            ctx.memcpy_htod_at(&input, 0, &bytes).unwrap();
            let out: Vec<_> = (0..3).map(|_| ctx.alloc(bytes.len()).unwrap()).collect();
            let mut args = vec![input.device_ptr()];
            for b in &out {
                ctx.memset_u8(b, 0xA5).unwrap();
                args.push(b.device_ptr());
            }
            ctx.launch(&module, (1, 1, 1), (128, 1, 1), 0, &args).expect("launch");
            ctx.synchronize().expect("the kernel stopped");
            let got: Vec<Vec<u8>> = out
                .iter()
                .map(|b| {
                    let mut v = vec![0u8; bytes.len()];
                    ctx.memcpy_dtoh_at(&mut v, b, 0).unwrap();
                    v
                })
                .collect();
            assert!(got[0] == got[2] && got[1] == got[2], "{e}, F{}: the literals are not of the buffer's type", size * 8);
            assert_ne!(got[2][..size], got[2][size..2 * size], "{e}: every thread wrote the same");
        }
    }
}

/// A checker that types a call's argument twice doubles its time with each
/// level of a nested call: 1.3 s at 24 levels, a day at 40.
#[test]
fn a_deeply_nested_call_compiles_at_once() {
    let dir = scratch("nested");
    for (k, call) in ["exp(E)", "fma(E, x, 1.0)", "sqrt(1.0 + x * E)", "pow(E, x)"].iter().enumerate() {
        let nest = |inner: &str| (0..40).fold(inner.to_string(), |e, _| call.replace('E', &e));
        let kernel = format!(
            "kernel k(A: GlobalMemory<F64>, S: GlobalMemory<F64>) {{\n    let x: F64 = 0.5;\n    S[0] = {};\n}}\n",
            nest("A[0]")
        );
        let host = format!("fn f(x: F64) -> F64 {{ return {}; }}\nfn main() -> I32 {{\n    print_f64(f(0.5));\n    return 0;\n}}\n", nest("x"));
        for (src, flag) in [(&kernel, "--emit-ptx"), (&host, "--emit-llvm"), (&host, "--emit-cpu")] {
            let file = format!("n{k}.ysu");
            std::fs::write(dir.join(&file), src).unwrap();
            let mut child = Command::new(env!("CARGO_BIN_EXE_Y"))
                .args([&file, flag, "-o", "n.out"])
                .current_dir(&dir)
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .unwrap();
            let start = std::time::Instant::now();
            let status = loop {
                if let Some(s) = child.try_wait().unwrap() {
                    break s;
                }
                if start.elapsed().as_secs() >= 60 {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    panic!("{call}, 40 deep, still compiles with {flag} after 60 s");
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            };
            assert!(status.success(), "{call}, {flag}: {status}");
        }
    }
}

/// A result is the same on every thread when the arguments are, so a barrier
/// under a test of it is accepted; of a value from memory it is refused.
#[test]
fn a_result_is_as_shared_as_its_arguments() {
    let dir = scratch("shared");
    for (name, n) in FUNCTIONS {
        for bits in [64, 32] {
            for (arg, shared) in [("s", true), ("A[t]", false)] {
                let mut args = vec!["s"; n];
                args[n - 1] = arg;
                let src = format!(
                    "kernel k(A: GlobalMemory<F{bits}>, Out: GlobalMemory<F{bits}>, s: F{bits}) {{\n    let t: I32 = global_thread_id();\n    \
                     if {name}({}) > 3.0 {{\n        barrier_sync();\n    }}\n    Out[t] = 1.0;\n}}\n",
                    args.join(", ")
                );
                std::fs::write(dir.join("b.ysu"), &src).unwrap();
                let (code, log) = y(&dir, &["b.ysu", "--emit-ptx", "-o", "b.ptx"]);
                assert_eq!(code == Some(0), shared, "{src}{log}");
                let why = "[PTX] Line 4: this statement emits `bar.sync`, which every thread of the block must reach, but it runs \
                           under the `if` on line 3, whose condition reads a value loaded from memory";
                assert!(shared || log.contains(why), "{src}{log}");
            }
        }
    }
}

/// A circuit computes in a finite field, not in floats: each call is refused
/// by name and no circuit is written.
#[cfg(feature = "zk")]
#[test]
fn a_circuit_refuses_the_float_functions_by_name() {
    let dir = scratch("circuit");
    let circuit = |ty: &str, body: &str| {
        let _ = std::fs::remove_file(dir.join("c.r1cs"));
        std::fs::write(dir.join("c.ysu"), format!("fn main(a: {ty}) -> {ty} {{ {body} }}\n")).unwrap();
        let (code, log) = y(&dir, &["c.ysu", "--target=r1cs"]);
        (code, log, dir.join("c.r1cs").exists())
    };
    let (code, log, written) = circuit("I64", "return a * a;");
    assert!(code == Some(0) && written, "{log}");
    let mut calls: Vec<(String, String)> = FUNCTIONS
        .iter()
        .map(|(name, n)| (name.to_string(), format!("return {name}({});", vec!["a"; *n].join(", "))))
        .collect();
    calls.push(("print_f64".into(), "print_f64(a); return a;".into()));
    for (name, body) in calls {
        let (code, log, written) = circuit("F64", &body);
        assert!(code == Some(1) && !written, "{name}: {code:?} {log}");
        assert!(log.contains(&format!("Undefined function {name} called. Line 1")), "{log}");
    }
}

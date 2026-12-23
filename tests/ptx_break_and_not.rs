//! `break` and logical NOT (`!`) in GPU code. Until 2026-12-24 the PTX
//! backend refused both by name, so a `@reproducible` function that used
//! either compiled for the CPU and not for a kernel. Now `break` branches to
//! the innermost loop's exit label and `!b` is 1 where `b` is 0.
//!
//! The same `@reproducible` functions (loops left by `break` at the first
//! bit that says so, nested loops whose inner `break` must leave only the
//! inner loop, a function with its own `break` called inside a loop with
//! another, `!` in `if` and `while` conditions) run inlined into kernels on
//! the GPU, through `--emit-llvm` at -O0 and -O2 and through `--emit-cpu`'s
//! Rust, against a Rust model of each, on 512 words. A kernel uses both in
//! its own body too.
//!
//! A `break` some threads take sends them out of the loop at iterations of
//! their own: a barrier or shuffle later in the loop, or under a test of a
//! value the loop counted, is refused (with controls that compile).
//! `!` of a number is refused by the checker: the backends disagreed on it
//! (LLVM flipped one bit, the emitted Rust all of them).
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

const FUNCTIONS: &str = r#"@reproducible
fn first_set(x: U64) -> I64 {
    let j: I32 = 0;
    let one: U64 = 1;
    @invariant(j >= 0)
    while j < 64 {
        if ((x >> j) & one) != 0 {
            break;
        }
        j = j + 1;
    }
    return j as I64;
}

@reproducible
fn sum_until(x: U64) -> I64 {
    let s: I64 = 0;
    let seven: U64 = 7;
    let five: U64 = 5;
    @invariant(i >= 0)
    for i in 0..20 {
        if ((x >> (3 * i)) & seven) == five {
            break;
        }
        s = s + (i as I64) * 3 + 1;
    }
    return s;
}

@reproducible
fn nested(x: U64) -> I64 {
    let total: I64 = 0;
    let one: U64 = 1;
    let mask: U64 = 65535;
    @invariant(o >= 0)
    for o in 0..4 {
        let k: I32 = 0;
        let part: U64 = (x >> (16 * o)) & mask;
        @invariant(k >= 0)
        while k < 16 {
            if ((part >> k) & one) == 0 {
                break;
            }
            k = k + 1;
        }
        total = total * 17 + (k as I64);
    }
    return total;
}

@reproducible
fn nots(x: U64) -> I64 {
    let m: U64 = 255;
    let a: I64 = (x & m) as I64;
    let b: I64 = ((x >> 8) & m) as I64;
    let lt: bool = a < b;
    let r: I64 = 0;
    if !lt {
        r = r + 1;
    }
    if !(a == b) {
        r = r + 2;
    }
    if !!lt {
        r = r + 4;
    }
    let k: I64 = 0;
    @invariant(k >= 0 && k <= 100)
    while k < 100 && !(k * 37 > a) {
        k = k + 1;
    }
    let done: bool = false;
    if !done {
        r = r + 8;
    }
    done = k > 3;
    if !done {
        r = r + 16;
    }
    return r * 1000 + k;
}

@reproducible
fn deep(x: U64) -> I64 {
    let s: I64 = 0;
    let i: I32 = 0;
    let one: U64 = 1;
    @invariant(i >= 0)
    while i < 64 {
        let bit: U64 = (x >> i) & one;
        if bit == one {
            if i > 40 {
                break;
            } else {
                s = s + 1;
            }
        } else {
            s = s + 100;
            if s > 2000 {
                break;
            }
        }
        i = i + 1;
    }
    return s * 64 + (i as I64);
}

@reproducible
fn low_zero_run(v: U64) -> I32 {
    let j: I32 = 0;
    let one: U64 = 1;
    @invariant(j >= 0)
    while j < 8 {
        if ((v >> j) & one) == one {
            break;
        }
        j = j + 1;
    }
    return j;
}

@reproducible
fn calls_in_loop(x: U64) -> I64 {
    let t: I64 = 0;
    let m: U64 = 255;
    @invariant(o >= 0)
    for o in 0..8 {
        let byte: U64 = (x >> (8 * o)) & m;
        let z: I32 = low_zero_run(byte);
        if z == 8 {
            break;
        }
        t = t * 9 + (z as I64);
    }
    return t;
}
"#;

const NAMES: [&str; 7] = ["first_set", "sum_until", "nested", "nots", "deep", "calls_in_loop", "direct"];

fn model(name: &str, x: u64) -> i64 {
    match name {
        "first_set" => (0..64).find(|j| (x >> j) & 1 != 0).unwrap_or(64) as i64,
        "sum_until" => {
            let mut s = 0i64;
            for i in 0..20 {
                if (x >> (3 * i)) & 7 == 5 {
                    break;
                }
                s += i as i64 * 3 + 1;
            }
            s
        }
        "nested" => (0..4).fold(0i64, |t, o| {
            let part = (x >> (16 * o)) & 0xFFFF;
            t * 17 + (0..16).find(|k| (part >> k) & 1 == 0).unwrap_or(16) as i64
        }),
        "nots" => {
            let (a, b) = ((x & 255) as i64, ((x >> 8) & 255) as i64);
            let k = (0..).find(|k| k * 37 > a).unwrap();
            let r = (if a >= b { 1 } else { 0 }) + (if a != b { 2 } else { 0 }) + (if a < b { 4 } else { 0 })
                + 8 + (if k <= 3 { 16 } else { 0 });
            r * 1000 + k
        }
        "deep" => {
            let (mut s, mut i) = (0i64, 0i64);
            while i < 64 {
                if (x >> i) & 1 == 1 {
                    if i > 40 {
                        break;
                    }
                    s += 1;
                } else {
                    s += 100;
                    if s > 2000 {
                        break;
                    }
                }
                i += 1;
            }
            s * 64 + i
        }
        "calls_in_loop" => {
            let mut t = 0i64;
            for o in 0..8 {
                let byte = (x >> (8 * o)) & 255;
                let z = (0..8).find(|j| (byte >> j) & 1 == 1).unwrap_or(8);
                if z == 8 {
                    break;
                }
                t = t * 9 + z as i64;
            }
            t
        }
        // The kernel's own loop: steps until two adjacent set bits, or 64.
        "direct" => (0..64).position(|j| (x >> j) & 3 == 3).map_or(64, |p| p as i64 + 1),
        _ => unreachable!("{name}"),
    }
}

/// 512 words: patterns at the edges (no bits, all bits, a run at each end,
/// alternating, single bits), then xorshift64 from a fixed seed.
fn inputs() -> Vec<u64> {
    let mut v: Vec<u64> = vec![0, 1, 3, u64::MAX, 1 << 63, 0x8000_0000_0000_0001, 0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA, 0xFFFF_0000_FFFF_0000, 0x0000_FFFF_0000_FFFF, 0x00FF_00FF_00FF_00FF,
        0xFF00_FF00_FF00_FF00, 0x0101_0101_0101_0101, 0xB6DB_6DB6_DB6D_B6DB, 0x0000_0000_0000_FFFF,
        0x0000_0300_0000_0000, 0x7FFF_FFFF_FFFF_FFFF, 0x0123_4567_89AB_CDEF];
    for i in 0..64 {
        v.push(1 << i);
        v.push(!(1u64 << i));
    }
    let mut s: u64 = 0x2545_F491_4F6C_DD1D;
    while v.len() < 512 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.push(s);
    }
    v
}

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("break_not_{tag}"), pinned::SM_PINNED)
}

fn y(dir: &Path, file: &str, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(dir.join(file)).args(args)
        .current_dir(dir).output().expect("run Y");
    (out.status.success(),
     format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// Lines `<name> <input hex> <result>`, checked against `model`; every name
/// in `names` must appear once per input.
fn check_results(what: &str, names: &[&str], printed: &str) -> usize {
    let mut seen = 0;
    let mut wrong = Vec::new();
    for line in printed.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() != 3 || !names.contains(&p[0]) {
            continue;
        }
        let x = u64::from_str_radix(p[1], 16).unwrap();
        let got: i64 = p[2].parse().unwrap();
        let want = model(p[0], x);
        if got != want {
            wrong.push(format!("{}({x:#x}) = {got}, the model gives {want}", p[0]));
        }
        seen += 1;
    }
    let total = names.len() * inputs().len();
    assert_eq!(seen, total, "{what}: the harness printed {seen} of {total} results");
    assert!(wrong.is_empty(), "{what}: {} of {seen} differ:\n{}", wrong.len(),
            wrong.iter().take(20).cloned().collect::<Vec<_>>().join("\n"));
    seen
}

const DIRECT_KERNEL: &str = "kernel k_direct(X: GlobalMemory<U64>, Out: GlobalMemory<I64>) {
    let i: I32 = thread_idx_x();
    let x: U64 = X[i];
    let three: U64 = 3;
    let n: I64 = 0;
    let j: I32 = 0;
    let stop: bool = false;
    @invariant(j >= 0)
    while j < 1000 {
        if !(j < 64) {
            break;
        }
        if ((x >> j) & three) == three {
            stop = true;
        }
        n = n + 1;
        j = j + 1;
        if !(!stop) {
            break;
        }
    }
    Out[i] = n;
}
";

#[test]
fn break_and_not_on_the_gpu_match_the_model() {
    let Some(ctx) = y::cuda_runtime::CudaContext::new() else {
        eprintln!("SKIP: no CUDA device, so the kernels were not run");
        return;
    };
    let dir = scratch("ptx");
    let mut src = String::from(FUNCTIONS);
    for name in &NAMES[..6] {
        writeln!(src, "kernel k_{name}(X: GlobalMemory<U64>, Out: GlobalMemory<I64>) {{\n    \
                       let i: I32 = thread_idx_x();\n    let x: U64 = X[i];\n    Out[i] = {name}(x);\n}}").unwrap();
    }
    src.push_str(DIRECT_KERNEL);
    src.push_str("fn main() {}\n");
    std::fs::write(dir.join("k.ysu"), &src).unwrap();
    let (ok, log) = y(&dir, "k.ysu", &["--emit-ptx", "-o", "k.ptx"]);
    assert!(ok, "--emit-ptx failed:\n{log}");
    let ptx = std::fs::read_to_string(dir.join("k.ptx")).unwrap();
    // A `break` is a branch to its loop's exit label, and `!` a compare with 0.
    assert!(ptx.lines().any(|l| l.trim().starts_with("bra $WHILE_END")), "no branch to a while's exit:\n{ptx}");
    assert!(ptx.lines().any(|l| l.trim().starts_with("bra $LOOP_END")), "no branch to a for's exit:\n{ptx}");
    assert!(ptx.contains("selp.u32"), "no selp for `!`:\n{ptx}");

    let xs = inputs();
    let bytes: Vec<u8> = xs.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut printed = String::new();
    for name in NAMES {
        let module = ctx.load_ptx(&ptx, &format!("k_{name}")).expect("load");
        let x = ctx.alloc(bytes.len()).unwrap();
        let out = ctx.alloc(xs.len() * 8).unwrap();
        ctx.memcpy_htod_at(&x, 0, &bytes).unwrap();
        ctx.memset_u8(&out, 0xA5).unwrap();
        ctx.launch(&module, (1, 1, 1), (xs.len() as u32, 1, 1), 0, &[x.device_ptr(), out.device_ptr()])
            .expect("launch");
        ctx.synchronize().unwrap();
        let mut got = vec![0u8; xs.len() * 8];
        ctx.memcpy_dtoh_at(&mut got, &out, 0).unwrap();
        for (k, v) in xs.iter().enumerate() {
            let r = i64::from_le_bytes(got[k * 8..k * 8 + 8].try_into().unwrap());
            writeln!(printed, "{name} {v:x} {r}").unwrap();
        }
    }
    let n = check_results("PTX on the GPU", &NAMES, &printed);
    eprintln!("PTX on {}: {n} results equal the model", ctx.device_name());
}

#[test]
fn break_and_not_through_llvm_match_the_model() {
    let have_clang = Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success());
    if !have_clang {
        eprintln!("SKIP: no clang, so the emitted LLVM was not linked and run");
        return;
    }
    let dir = scratch("llvm");
    std::fs::write(dir.join("f.ysu"), format!("{FUNCTIONS}fn main() -> I32 {{\n    return 0;\n}}\n")).unwrap();
    let (ok, log) = y(&dir, "f.ysu", &["--emit-llvm", "-o", "f.ll"]);
    assert!(ok, "--emit-llvm failed:\n{log}");
    let names = &NAMES[..6];
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n");
    for name in names {
        writeln!(c, "int64_t {name}(uint64_t);").unwrap();
    }
    c.push_str("int main(void) {\n");
    for name in names {
        for x in inputs() {
            writeln!(c, "  printf(\"{name} {x:x} %lld\\n\", (long long){name}(0x{x:x}ull));").unwrap();
        }
    }
    c.push_str("  return 0;\n}\n");
    std::fs::write(dir.join("harness.c"), c).unwrap();
    for opt in ["-O0", "-O2"] {
        let bin = dir.join(format!("f{opt}"));
        let built = Command::new("clang").args([opt, "-Wno-override-module", "-o"]).arg(&bin)
            .arg(dir.join("harness.c")).arg(dir.join("f.ll")).output().unwrap();
        assert!(built.status.success(), "clang {opt}: {}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new(&bin).output().unwrap();
        assert!(run.status.success());
        let n = check_results(&format!("LLVM {opt}"), names, &String::from_utf8_lossy(&run.stdout));
        eprintln!("LLVM {opt}: {n} results equal the model");
    }
}

#[test]
fn break_and_not_through_emitted_rust_match_the_model() {
    let dir = scratch("rust");
    // `--emit-cpu` refuses `@reproducible` code by name (it promises nothing
    // about its bits), so the same functions go in as plain ones.
    let plain = FUNCTIONS.replace("@reproducible\n", "");
    std::fs::write(dir.join("f.ysu"), format!("{plain}fn main() -> I32 {{\n    return 0;\n}}\n")).unwrap();
    let (ok, log) = y(&dir, "f.ysu", &["--emit-cpu", "-o", "f_emitted.rs"]);
    assert!(ok, "--emit-cpu failed:\n{log}");
    let emitted = std::fs::read_to_string(dir.join("f_emitted.rs")).unwrap();
    assert!(emitted.contains("pub fn __y_main() -> i32"), "{emitted}");
    let mut rs = emitted.replace("fn main() {\n    std::process::exit((__y_main()) as i32);\n}", "")
        .replace("pub fn __y_main() -> i32", "pub fn y_main() -> i32");
    rs.push_str("\nfn main() {\n    let _ = y_main();\n");
    let names = &NAMES[..6];
    for name in names {
        for x in inputs() {
            writeln!(rs, "    println!(\"{name} {x:x} {{}}\", {name}({x}u64));").unwrap();
        }
    }
    rs.push_str("}\n");
    std::fs::write(dir.join("f_harness.rs"), rs).unwrap();
    let bin = dir.join("f_rs");
    let Ok(built) = Command::new("rustc").args(["--edition", "2021", "-O", "-A", "warnings", "-o"])
        .arg(&bin).arg(dir.join("f_harness.rs")).output() else {
        eprintln!("SKIP: no rustc, so the emitted Rust was not run");
        return;
    };
    assert!(built.status.success(), "rustc: {}", String::from_utf8_lossy(&built.stderr));
    let run = Command::new(&bin).output().unwrap();
    assert!(run.status.success());
    let n = check_results("emitted Rust", names, &String::from_utf8_lossy(&run.stdout));
    eprintln!("emitted Rust: {n} results equal the model");
}

/// Line 2 binds `t`; the case's own lines start at line 3.
fn kernel(body: &str) -> String {
    format!("kernel k(A: GlobalMemory<F32>, Out: GlobalMemory<F32>, N: I32) {{\n    \
             let t: I32 = global_thread_id();\n{body}}}\nfn main() {{}}\n")
}

#[test]
fn a_collective_after_a_break_some_threads_take_is_refused() {
    let dir = scratch("divergent");
    let refused: &[(&str, &str, &[&str])] = &[
        (
            // The threads that broke out are not at the next iteration's barrier.
            "barrier_in_loop",
            "    @invariant(i >= 0)\n    for i in 0..N {\n        if A[t] > 0.0 {\n            break;\n        }\n        \
             barrier_sync();\n    }\n",
            &["Line 8:", "this statement emits `bar.sync`",
              "in the loop on line 4, which threads can leave at different iterations (through the exit on line 6)"],
        ),
        (
            // `c` counts iterations, and each thread stopped at its own.
            "counted_value",
            "    let c: I32 = 0;\n    @invariant(i >= 0)\n    for i in 0..N {\n        if A[t] > 0.0 {\n            break;\n        }\n        \
             c = c + 1;\n    }\n    if c == 3 {\n        Out[t] = warp_reduce_sum(A[t]);\n    }\n",
            &["Line 12:", "whose condition reads `c`",
              "which threads can leave at different iterations (through the `break` on line 7)"],
        ),
        (
            "while_shuffle",
            "    let j: I32 = 0;\n    @invariant(j >= 0)\n    while j < N {\n        if A[t] > 0.0 {\n            break;\n        }\n        \
             Out[t] = warp_reduce_sum(A[j]);\n        j = j + 1;\n    }\n",
            &["Line 9:", "this statement emits `shfl.sync.bfly.b32`",
              "which threads can leave at different iterations (through the `break` on line 7)"],
        ),
    ];
    for (tag, body, phrases) in refused {
        let src = kernel(body);
        std::fs::write(dir.join(format!("{tag}.ysu")), &src).unwrap();
        let (ok, log) = y(&dir, &format!("{tag}.ysu"), &["--emit-ptx", "-o", "x.ptx"]);
        assert!(!ok, "{tag}: compiled:\n{src}\n{log}");
        for p in phrases.iter() {
            assert!(log.contains(p), "{tag}: the refusal does not say {p:?}:\n{src}\n{log}");
        }
    }
    // Controls: a break every thread takes at the same iteration, a barrier
    // after the loop (every thread is back), and a break that leaves only an
    // inner loop, with the barrier in the outer one.
    let accepted: &[(&str, &str)] = &[
        ("uniform_break", "    let c: I32 = 0;\n    @invariant(i >= 0)\n    for i in 0..N {\n        if i > 5 {\n            break;\n        }\n        \
                           barrier_sync();\n        c = c + 1;\n    }\n    if c == 3 {\n        Out[t] = warp_reduce_sum(A[t]);\n    }\n"),
        ("after_loop", "    @invariant(i >= 0)\n    for i in 0..N {\n        if A[t] > 0.0 {\n            break;\n        }\n    }\n    \
                        barrier_sync();\n    Out[t] = warp_reduce_sum(A[t]);\n"),
        ("inner_loop", "    @invariant(o >= 0)\n    for o in 0..N {\n        let j: I32 = 0;\n        @invariant(j >= 0)\n        while j < N {\n            \
                        if A[t] > 0.0 {\n                break;\n            }\n            j = j + 1;\n        }\n        \
                        barrier_sync();\n    }\n"),
    ];
    for (tag, body) in accepted {
        let src = kernel(body);
        std::fs::write(dir.join(format!("{tag}.ysu")), &src).unwrap();
        let (ok, log) = y(&dir, &format!("{tag}.ysu"), &["--emit-ptx", "-o", "x.ptx"]);
        assert!(ok, "{tag}: refused:\n{src}\n{log}");
    }
}

#[test]
fn not_of_a_number_is_refused_on_every_backend() {
    let dir = scratch("refuse");
    for (tag, decl) in [("i32", "let x: I32 = 6;"), ("u64", "let x: U64 = 6;"), ("f32", "let x: F32 = 6.0;")] {
        let ty = decl.split(':').nth(1).unwrap().split('=').next().unwrap().trim();
        let src = format!("fn main() -> I32 {{\n    {decl}\n    let y: {ty} = !x;\n    return 0;\n}}\n");
        std::fs::write(dir.join(format!("{tag}.ysu")), &src).unwrap();
        for backend in [["--emit-llvm", "-o", "x.ll"], ["--emit-ptx", "-o", "x.ptx"], ["--emit-cpu", "-o", "x.rs"]] {
            let (ok, log) = y(&dir, &format!("{tag}.ysu"), &backend);
            assert!(!ok, "{tag} compiled with {}:\n{src}\n{log}", backend[0]);
            let want = format!("Line 3: `!` is logical NOT and takes a `Bool`, not `{ty}`");
            assert!(log.contains(&want), "{tag} ({}): expected {want:?} in:\n{log}", backend[0]);
        }
    }
    // Control: `!` of a Bool, and of a comparison, compiles.
    let src = "fn main() -> I32 {\n    let x: I32 = 6;\n    let b: bool = x > 3;\n    let c: bool = !b;\n    \
               let d: bool = !(x == 2);\n    return 0;\n}\n";
    std::fs::write(dir.join("ok.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "ok.ysu", &["--emit-llvm", "-o", "ok.ll"]);
    assert!(ok, "{log}");
}

/// The LLVM backend panicked on a `break` outside a loop ("'break' statement
/// outside of loop", exit 101): the checker refuses it now, by line.
#[test]
fn a_break_outside_a_loop_is_refused() {
    let dir = scratch("outside");
    let cases = [
        ("main", "fn main() -> I32 {\n    let x: I32 = 1;\n    break;\n    return x;\n}\n"),
        ("in_if", "fn f(x: I32) -> I32 {\n    if x > 0 {\n        break;\n    }\n    return x;\n}\nfn main() -> I32 {\n    return f(1);\n}\n"),
        ("reproducible", "@reproducible\nfn f(x: I32) -> I32 {\n    break;\n    return x;\n}\nfn main() -> I32 {\n    return f(1);\n}\n"),
    ];
    for (tag, src) in cases {
        std::fs::write(dir.join(format!("{tag}.ysu")), src).unwrap();
        for backend in [["--emit-llvm", "-o", "x.ll"], ["--emit-ptx", "-o", "x.ptx"], ["--emit-cpu", "-o", "x.rs"]] {
            let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(dir.join(format!("{tag}.ysu"))).args(backend)
                .current_dir(&dir).output().expect("run Y");
            let log = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert_eq!(out.status.code(), Some(1), "{tag} ({}): not a plain refusal:\n{src}\n{log}", backend[0]);
            assert!(log.contains("Line 3: `break` outside a loop."), "{tag} ({}):\n{log}", backend[0]);
            assert!(!log.contains("panicked"), "{tag} ({}):\n{log}", backend[0]);
        }
    }
    // Control: the same break inside a loop, and inside an `if` in one.
    let src = "fn main() -> I32 {\n    let x: I32 = 0;\n    @invariant(x >= 0)\n    while x < 10 {\n        \
               if x == 3 {\n            break;\n        }\n        x = x + 1;\n    }\n    return x;\n}\n";
    std::fs::write(dir.join("ok.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "ok.ysu", &["--emit-llvm", "-o", "ok.ll"]);
    assert!(ok, "{log}");
}

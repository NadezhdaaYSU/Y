//! Integer arithmetic and its stops, the same on every backend (manual 20.1).
//!
//! Each case is a small program. What it prints, or the stop it makes, is
//! written here by hand from the manual's rule; nothing is computed by code
//! the compiler shares. Each stop sits next to a twin: the same code with an
//! operand that does not stop, which prints the value the rule gives.
//!
//! Every case runs natively (the LLVM backend), under `--jit`, and through
//! `--emit-cpu` built by rustc. A case using only 32- and 64-bit integers
//! also runs as a kernel on the GPU: one thread in a child process
//! (`common/one_thread_launch.rs`), because a stop ends in `trap` and a trap
//! poisons the CUDA context of the process that launched it. The PTX backend
//! refuses 8- and 16-bit integers in a kernel by name; that refusal is tested
//! here too. `--emit-native` compiles I32 only and prints nothing but its
//! stops, so it has cases of its own.

use std::path::Path;
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

#[path = "common/verification.rs"]
mod verification;

#[path = "common/one_thread_launch.rs"]
mod one_thread_launch;

/// Lines 2 and 3 declare the operands; line 4 is the operation, where every
/// stop is; line 5 ends the printed line.
struct Case {
    name: &'static str,
    a: &'static str,
    b: &'static str,
    line4: &'static str,
    /// Everything the program prints. A stop is its last line.
    want: &'static str,
}

const fn c(name: &'static str, a: &'static str, b: &'static str, line4: &'static str, want: &'static str) -> Case {
    Case { name, a, b, line4, want }
}

const CASES: &[Case] = &[
    // Division by zero, and its twins.
    c("i32_div_zero", "let a: I32 = 7;", "let b: I32 = 0;", "print_int(a / b);", "Y: line 4: division by zero\n"),
    c("i32_div_zero_twin", "let a: I32 = 7;", "let b: I32 = 2;", "print_int(a / b);", "3\n"),
    c("i32_rem_zero", "let a: I32 = 7;", "let b: I32 = 0;", "print_int(a % b);", "Y: line 4: division by zero\n"),
    c("i32_rem_zero_twin", "let a: I32 = 7;", "let b: I32 = 4;", "print_int(a % b);", "3\n"),
    c("i32_literal_zero", "let a: I32 = 7;", "let b: I32 = 1;", "print_int(a / 0);", "Y: line 4: division by zero\n"),
    c("i32_literal_zero_twin", "let a: I32 = 7;", "let b: I32 = 1;", "print_int(a / 7);", "1\n"),
    c("u32_div_zero", "let a: U32 = 4294967295;", "let b: U32 = 0;", "print_int(a / b);", "Y: line 4: division by zero\n"),
    c("u32_div_zero_twin", "let a: U32 = 4294967295;", "let b: U32 = 1;", "print_int(a / b);", "4294967295\n"),
    c("u64_rem_zero", "let a: U64 = 5;", "let b: U64 = 0;", "print_int((a % b) as I64);", "Y: line 4: division by zero\n"),
    c("u64_rem_zero_twin", "let a: U64 = 5;", "let b: U64 = 3;", "print_int((a % b) as I64);", "2\n"),
    // The signed least value divided by -1.
    c(
        "i32_div_min",
        "let a: I32 = -2147483647 - 1;",
        "let b: I32 = -1;",
        "print_int(a / b);",
        "Y: line 4: -2147483648 / -1 does not fit in 32 bits\n",
    ),
    c("i32_div_min_twin", "let a: I32 = -2147483647;", "let b: I32 = -1;", "print_int(a / b);", "2147483647\n"),
    c(
        "i32_rem_min",
        "let a: I32 = -2147483647 - 1;",
        "let b: I32 = -1;",
        "print_int(a % b);",
        "Y: line 4: -2147483648 % -1 does not fit in 32 bits\n",
    ),
    c("i32_rem_min_twin", "let a: I32 = -2147483647 - 1;", "let b: I32 = 3;", "print_int(a % b);", "-2\n"),
    c(
        "i64_div_min",
        "let a: I64 = -9223372036854775807 - 1;",
        "let b: I64 = -1;",
        "print_int(a / b);",
        "Y: line 4: -9223372036854775808 / -1 does not fit in 64 bits\n",
    ),
    c("i64_div_min_twin", "let a: I64 = -9223372036854775807;", "let b: I64 = -1;", "print_int(a / b);", "9223372036854775807\n"),
    // The same bits unsigned: 2^31 / (2^32 - 1) is 0, no stop.
    c("u32_all_ones_divisor", "let a: U32 = 2147483648;", "let b: U32 = 4294967295;", "print_int(a / b);", "0\n"),
    c(
        "i8_div_min",
        "let a: I8 = -128;",
        "let b: I8 = -1;",
        "print_int(a / b);",
        "Y: line 4: -128 / -1 does not fit in 8 bits\n",
    ),
    c("i8_div_min_twin", "let a: I8 = -128;", "let b: I8 = 2;", "print_int(a / b);", "-64\n"),
    // Shift amounts: the amount is printed as the right operand's value.
    c("i32_shl_32", "let a: I32 = 1;", "let b: I32 = 32;", "print_int(a << b);", "Y: line 4: shift amount 32 is outside 0 to 31\n"),
    c("i32_shl_32_twin", "let a: I32 = 1;", "let b: I32 = 31;", "print_int(a << b);", "-2147483648\n"),
    c("i32_shr_neg", "let a: I32 = -8;", "let b: I32 = -1;", "print_int(a >> b);", "Y: line 4: shift amount -1 is outside 0 to 31\n"),
    c("i32_shr_neg_twin", "let a: I32 = -8;", "let b: I32 = 1;", "print_int(a >> b);", "-4\n"),
    c("i64_shr_64", "let a: I64 = -1;", "let b: I64 = 64;", "print_int(a >> b);", "Y: line 4: shift amount 64 is outside 0 to 63\n"),
    c("i64_shr_64_twin", "let a: I64 = -1;", "let b: I64 = 63;", "print_int(a >> b);", "-1\n"),
    c(
        "i64_shl_u32_amount",
        "let a: I64 = 1;",
        "let b: U32 = 4294967295;",
        "print_int(a << b);",
        "Y: line 4: shift amount 4294967295 is outside 0 to 63\n",
    ),
    c("i64_shl_u32_amount_twin", "let a: I64 = 1;", "let b: U32 = 40;", "print_int(a << b);", "1099511627776\n"),
    c("u32_shl_i32_amount", "let a: U32 = 1;", "let b: I32 = -1;", "print_int(a << b);", "Y: line 4: shift amount -1 is outside 0 to 31\n"),
    c("u32_shl_i32_amount_twin", "let a: U32 = 1;", "let b: I32 = 31;", "print_int(a << b);", "2147483648\n"),
    c("u32_shr_32", "let a: U32 = 4294967295;", "let b: I32 = 32;", "print_int(a >> b);", "Y: line 4: shift amount 32 is outside 0 to 31\n"),
    c("u32_shr_32_twin", "let a: U32 = 4294967295;", "let b: I32 = 28;", "print_int(a >> b);", "15\n"),
    c("i32_literal_amount", "let a: I32 = 1;", "let b: I32 = 0;", "print_int(a << 40);", "Y: line 4: shift amount 40 is outside 0 to 31\n"),
    c("i32_literal_amount_twin", "let a: I32 = 1;", "let b: I32 = 0;", "print_int(a << 30);", "1073741824\n"),
    c("i16_shl_16", "let a: I16 = 1;", "let b: I16 = 16;", "print_int(a << b);", "Y: line 4: shift amount 16 is outside 0 to 15\n"),
    c("i16_shl_16_twin", "let a: I16 = 1;", "let b: I16 = 15;", "print_int(a << b);", "-32768\n"),
    // 8- and 16-bit arithmetic: a literal is an I32, so I8 + 1 is computed in
    // 32 bits; an unsigned type of at most 32 bits beside a literal it can
    // hold keeps its type; two narrow operands wrap at their width; a `let`
    // wraps to its type.
    c("i8_plus_literal", "let a: I8 = 127;", "let b: I8 = 0;", "print_int(a + 1);", "128\n"),
    c("i8_let_wraps", "let a: I8 = 127;", "let b: I8 = a + 1;", "print_int(b);", "-128\n"),
    c("u8_plus_literal", "let a: U8 = 255;", "let b: U8 = 0;", "print_int(a + 1);", "0\n"),
    c("i16_times_i16", "let a: I16 = 300;", "let b: I16 = 300;", "print_int(a * b);", "24464\n"),
    c("i16_plus_literal", "let a: I16 = 32767;", "let b: I16 = 0;", "print_int(a + 1);", "32768\n"),
    c("u16_minus_u16", "let a: U16 = 1;", "let b: U16 = 2;", "print_int(a - b);", "65535\n"),
    c("i8_plus_u8", "let a: I8 = -1;", "let b: U8 = 255;", "print_int(a + b);", "254\n"),
    c("i8_negate_min", "let a: I8 = -128;", "let b: I8 = 0;", "print_int(-a);", "-128\n"),
    // Literals: one too wide for I32 is an I64.
    c("u32_plus_wide_literal", "let a: U32 = 1;", "let b: U32 = 0;", "print_int(a + 4294967295);", "0\n"),
    c("i32_plus_wide_literal", "let a: I32 = 1;", "let b: I32 = 0;", "print_int(a + 3000000000);", "3000000001\n"),
    c("negative_wide_literal", "let a: I32 = 1;", "let b: I32 = 0;", "print_int(-3000000000);", "-3000000000\n"),
    // The one negative literal the parser makes: an unsigned value beside it
    // does not keep its type (rule 2 is for a literal from 0), so the sum is
    // an I64, 255 - 2^63.
    c(
        "u32_plus_least_i64_literal",
        "let a: U32 = 255;",
        "let b: U32 = 0;",
        "print_int(a + -9223372036854775808);",
        "-9223372036854775553\n",
    ),
    // Comparisons: I64 against U32 is signed in 64 bits; I32 against U32 is
    // unsigned in 32 bits.
    c("i64_lt_u32", "let a: I64 = -1;", "let b: U32 = 1;", "if a < b { print_int(1); } else { print_int(0); }", "1\n"),
    c("i32_lt_u32", "let a: I32 = -1;", "let b: U32 = 1;", "if a < b { print_int(1); } else { print_int(0); }", "0\n"),
    // `&&` and `||` do not evaluate their right side when the left decides.
    c(
        "and_guards_a_division",
        "let a: I32 = 7;",
        "let b: I32 = 0;",
        "if b != 0 && a / b > 1 { print_int(1); } else { print_int(0); }",
        "0\n",
    ),
    c(
        "and_unguarded_division",
        "let a: I32 = 7;",
        "let b: I32 = 0;",
        "if a / b > 1 && b != 0 { print_int(1); } else { print_int(0); }",
        "Y: line 4: division by zero\n",
    ),
    c(
        "or_guards_a_shift",
        "let a: I32 = 7;",
        "let b: I32 = 40;",
        "if b > 31 || (a << b) > 1 { print_int(1); } else { print_int(0); }",
        "1\n",
    ),
    c(
        "or_unguarded_shift",
        "let a: I32 = 7;",
        "let b: I32 = 40;",
        "if (a << b) > 1 || b > 31 { print_int(1); } else { print_int(0); }",
        "Y: line 4: shift amount 40 is outside 0 to 31\n",
    ),
];

fn host_source(k: &Case) -> String {
    format!(
        "fn main() -> I32 {{\n    {}\n    {}\n    {}\n    println(\"\");\n    return 0;\n}}\n",
        k.a, k.b, k.line4
    )
}

fn kernel_source(k: &Case) -> String {
    format!("kernel k() {{\n    {}\n    {}\n    {}\n    println(\"\");\n}}\n", k.a, k.b, k.line4)
}

fn narrow(k: &Case) -> bool {
    let text = format!("{} {} {}", k.a, k.b, k.line4);
    ["I8", "U8", "I16", "U16"].iter().any(|t| text.contains(&format!(": {t} ")))
}

fn stops(k: &Case) -> bool {
    k.want.contains("Y: line 4: ")
}

struct Ran {
    code: Option<i32>,
    out: String,
    err: String,
}

fn run(cmd: &mut Command, dir: &Path) -> Ran {
    let o = cmd.current_dir(dir).output().expect("start a process");
    Ran {
        code: o.status.code(),
        out: String::from_utf8_lossy(&o.stdout).into_owned(),
        err: String::from_utf8_lossy(&o.stderr).into_owned(),
    }
}

/// The compiler under test; `XB_Y` names another one, to show what an
/// older compiler does with the same cases.
fn y() -> Command {
    match std::env::var_os("XB_Y") {
        Some(other) => Command::new(other),
        None => Command::new(env!("CARGO_BIN_EXE_Y")),
    }
}

/// `None` when the backend printed `want` and exited with `code`.
fn verdict(r: &Ran, want: &str, code: i32) -> Option<String> {
    if r.out == want && r.code == Some(code) {
        return None;
    }
    Some(format!(
        "exit {:?} (want {code}), printed {:?} (want {want:?}); stderr: {}",
        r.code,
        r.out,
        r.err.lines().filter(|l| !l.trim().is_empty()).last().unwrap_or("")
    ))
}

/// Runs one case on every host backend and, when it uses only 32- and 64-bit
/// integers and there is a GPU, on the GPU. Returns (backend, problem) pairs
/// and whether the GPU ran it.
fn check(k: &Case, gpu: Option<&Path>) -> (Vec<(String, String)>, bool) {
    let dir = pinned::pinned_scratch(&format!("isteb_{}", k.name), pinned::SM_PINNED);
    std::fs::write(dir.join("p.ysu"), host_source(k)).unwrap();
    let host_code = if stops(k) { 1 } else { 0 };
    let mut bad = Vec::new();

    let b = run(y().args(["p.ysu", "-o", "p.bin"]), &dir);
    if b.code != Some(0) {
        bad.push(("LLVM".into(), format!("did not compile: {}{}", b.out, b.err)));
    } else {
        let r = run(&mut Command::new(dir.join("p.bin")), &dir);
        if let Some(v) = verdict(&r, k.want, host_code) {
            bad.push(("native".into(), v));
        }
    }

    let mut j = run(y().args(["p.ysu", "--jit"]), &dir);
    let marker = "Running main...\n";
    match j.out.find(marker) {
        Some(i) => {
            j.out = j.out[i + marker.len()..].to_string();
            if let Some(v) = verdict(&j, k.want, host_code) {
                bad.push(("--jit".into(), v));
            }
        }
        None => bad.push(("--jit".into(), format!("did not run main: {}{}", j.out, j.err))),
    }

    let e = run(y().args(["p.ysu", "--emit-cpu", "-o", "p.rs"]), &dir);
    if e.code != Some(0) {
        bad.push(("--emit-cpu".into(), format!("did not compile: {}{}", e.out, e.err)));
    } else {
        let rc = run(Command::new("rustc").args(["--edition", "2021", "-O", "-A", "warnings", "-o", "p_rs", "p.rs"]), &dir);
        if rc.code != Some(0) {
            bad.push(("--emit-cpu".into(), format!("rustc refused the Rust: {}", rc.err)));
        } else {
            let r = run(&mut Command::new(dir.join("p_rs")), &dir);
            if let Some(v) = verdict(&r, k.want, host_code) {
                bad.push(("--emit-cpu".into(), v));
            }
        }
    }

    let mut on_gpu = false;
    if let (false, Some(launcher)) = (narrow(k), gpu) {
        std::fs::write(dir.join("k.ysu"), kernel_source(k)).unwrap();
        let p = run(y().args(["k.ysu", "--emit-ptx", "-o", "k.ptx"]), &dir);
        if p.code != Some(0) {
            bad.push(("PTX".into(), format!("did not compile: {}{}", p.out, p.err)));
        } else {
            on_gpu = true;
            let r = run(Command::new(launcher).args(["k.ptx", "k"]), &dir);
            if let Some(v) = verdict(&r, k.want, if stops(k) { 3 } else { 0 }) {
                bad.push(("GPU".into(), v));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    (bad, on_gpu)
}

fn rustc_available() -> bool {
    verification::prerequisite_available(
        Command::new("rustc").arg("--version").output().is_ok_and(|o| o.status.success()),
        "rustc, which builds --emit-cpu's Rust",
    )
}

#[test]
fn every_backend_prints_and_stops_as_the_rule_says() {
    if !verification::clang_host() || !rustc_available() {
        return;
    }
    let gpu = one_thread_launch::launcher();
    let have_gpu = verification::prerequisite_available(gpu.is_some(), "an NVIDIA GPU, which runs the PTX cases");

    // The table itself: every stop has a twin of the same name that does not
    // stop, and the stops cover each kind.
    for k in CASES.iter().filter(|k| stops(k) && !k.name.starts_with("and_") && !k.name.starts_with("or_")) {
        let twin = format!("{}_twin", k.name);
        let t = CASES.iter().find(|t| t.name == twin).unwrap_or_else(|| panic!("{} has no twin", k.name));
        assert!(!stops(t), "{twin} stops");
    }
    for kind in ["division by zero", "does not fit in 32 bits", "does not fit in 64 bits", "does not fit in 8 bits", "shift amount"] {
        assert!(CASES.iter().any(|k| k.want.contains(kind)), "no case stops with `{kind}`");
    }

    let results: Vec<(&Case, Vec<(String, String)>, bool)> = std::thread::scope(|sc| {
        let chunks: Vec<_> = CASES
            .chunks(CASES.len().div_ceil(4))
            .map(|chunk| {
                let gpu = gpu.clone();
                sc.spawn(move || chunk.iter().map(|k| { let (b, g) = check(k, gpu.as_deref()); (k, b, g) }).collect::<Vec<_>>())
            })
            .collect();
        chunks.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });

    let mut report = String::new();
    for (k, bad, _) in &results {
        for (backend, why) in bad {
            report.push_str(&format!("{} on {backend}: {why}\n", k.name));
        }
    }
    assert!(report.is_empty(), "{report}");

    let wide = CASES.iter().filter(|k| !narrow(k)).count();
    let gpu_runs = results.iter().filter(|(_, _, g)| *g).count();
    eprintln!("{} cases on native, --jit and --emit-cpu; {gpu_runs} of {wide} wide ones on the GPU", CASES.len());
    if have_gpu {
        assert_eq!(gpu_runs, wide, "a wide case did not run on the GPU");
    }
}

/// The PTX backend has no 8- or 16-bit register, so a kernel parameter of
/// such a type would hold a 32-bit value that does not wrap at its width: it
/// is refused by name, next to the same kernel with a 32-bit parameter.
#[test]
fn ptx_refuses_a_narrow_kernel_parameter_by_name() {
    let dir = pinned::pinned_scratch("isteb_narrow_param", pinned::SM_PINNED);
    for (t, wide) in [("U8", "U32"), ("I8", "I32"), ("U16", "U32"), ("I16", "I32")] {
        for (ty, refused) in [(t, true), (wide, false)] {
            let src = format!("kernel k(x: {ty}, out: GlobalMemory<I32>) {{\n    let v: I32 = 1;\n    out[0] = v;\n}}\n");
            std::fs::write(dir.join("k.ysu"), src).unwrap();
            let _ = std::fs::remove_file(dir.join("k.ptx"));
            let r = run(y().args(["k.ysu", "--emit-ptx", "-o", "k.ptx"]), &dir);
            let text = format!("{}{}", r.out, r.err);
            if refused {
                assert_ne!(r.code, Some(0), "{ty}: compiled");
                assert!(!dir.join("k.ptx").exists(), "{ty}: refused but wrote PTX");
                assert!(
                    text.contains(&format!("PTX has no sub-word register class, so `{ty}`")),
                    "{ty}: not refused by name:\n{text}"
                );
            } else {
                assert_eq!(r.code, Some(0), "{ty}: refused:\n{text}");
                assert!(dir.join("k.ptx").exists(), "{ty}: wrote no PTX");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `print_int` prints a signed 64-bit value, so a `U64` is refused. The type
/// it checks is the one the rule gives the argument: a shift has its left
/// operand's type, so `I64 << U64` is accepted and `U64 >> I64` refused;
/// `I64 * U64` is a U64 and refused, and its twin with a cast is accepted.
/// `-x` has `x`'s type, so the negated shift is accepted too.
#[test]
fn print_int_checks_the_type_the_rule_gives() {
    let dir = pinned::pinned_scratch("isteb_print_int", pinned::SM_PINNED);
    let cases = [
        ("print_int(v9 * v1);", None),
        ("print_int(v9 * (v1 as I64));", Some("15")),
        ("print_int((5 * v9) << v1);", Some("480")),
        ("print_int(-((5 * v9) << v1));", Some("-480")),
        ("print_int(v1 >> v9);", None),
        ("print_int((v1 >> v9) as I64);", Some("0")),
    ];
    for (line, want) in cases {
        let src = format!("fn main() -> I32 {{\n    let v9: I64 = 3;\n    let v1: U64 = 5;\n    {line}\n    println(\"\");\n    return 0;\n}}\n");
        std::fs::write(dir.join("p.ysu"), src).unwrap();
        let _ = std::fs::remove_file(dir.join("p.bin"));
        let b = run(y().args(["p.ysu", "-o", "p.bin"]), &dir);
        let text = format!("{}{}", b.out, b.err);
        match want {
            None => {
                assert_ne!(b.code, Some(0), "`{line}` compiled");
                assert!(text.contains("`print_int` takes one integer") && text.contains("not `U64`"), "`{line}`:\n{text}");
            }
            Some(v) => {
                assert_eq!(b.code, Some(0), "`{line}` refused:\n{text}");
                let r = run(&mut Command::new(dir.join("p.bin")), &dir);
                assert_eq!((r.code, r.out.as_str()), (Some(0), format!("{v}\n").as_str()), "`{line}`");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A kernel prints text as the host does: `println` writes its text and a
/// newline, a `%` in the text is printed as it is (it is not a format), and
/// `print_int` writes the value with no newline.
#[test]
fn a_kernel_prints_text_as_the_host_does() {
    let Some(launcher) = one_thread_launch::launcher() else {
        verification::prerequisite_available(false, "an NVIDIA GPU, which runs the kernel");
        return;
    };
    let body = "    println(\"100% sure, %d %s %%\");\n    print_int(42);\n    print_int(-7);\n    println(\"\");\n    println(\"end\");\n";
    let want = "100% sure, %d %s %%\n42-7\nend\n";
    let dir = pinned::pinned_scratch("isteb_print_text", pinned::SM_PINNED);
    std::fs::write(dir.join("p.ysu"), format!("fn main() -> I32 {{\n{body}    return 0;\n}}\n")).unwrap();
    std::fs::write(dir.join("k.ysu"), format!("kernel k() {{\n{body}}}\n")).unwrap();
    let b = run(y().args(["p.ysu", "-o", "p.bin"]), &dir);
    assert_eq!(b.code, Some(0), "{}{}", b.out, b.err);
    let host = run(&mut Command::new(dir.join("p.bin")), &dir);
    assert_eq!((host.code, host.out.as_str()), (Some(0), want), "native");
    let p = run(y().args(["k.ysu", "--emit-ptx", "-o", "k.ptx"]), &dir);
    assert_eq!(p.code, Some(0), "{}{}", p.out, p.err);
    let g = run(Command::new(launcher).args(["k.ptx", "k"]), &dir);
    assert_eq!((g.code, g.out.as_str()), (Some(0), want), "GPU; stderr: {}", g.err);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--emit-native` (I32 only, no print) stops as the LLVM backend does: the
/// message on standard output and exit status 1. Each stop next to its twin,
/// whose result is the exit status.
#[test]
fn emit_native_stops_like_the_llvm_backend() {
    let cases: &[(&str, &str, &str, Result<i32, &str>)] = &[
        ("let a: I32 = 7;", "let b: I32 = 0;", "return a / b;", Err("Y: line 4: division by zero\n")),
        ("let a: I32 = 7;", "let b: I32 = 2;", "return a / b;", Ok(3)),
        ("let a: I32 = 7;", "let b: I32 = 0;", "return a % b;", Err("Y: line 4: division by zero\n")),
        ("let a: I32 = 7;", "let b: I32 = 4;", "return a % b;", Ok(3)),
        (
            "let a: I32 = 0 - 2147483647 - 1;",
            "let b: I32 = 0 - 1;",
            "return a / b;",
            Err("Y: line 4: -2147483648 / -1 does not fit in 32 bits\n"),
        ),
        ("let a: I32 = 0 - 2147483647;", "let b: I32 = 0 - 1;", "return a / b - 2147483646;", Ok(1)),
        (
            "let a: I32 = 0 - 2147483647 - 1;",
            "let b: I32 = 0 - 1;",
            "return a % b;",
            Err("Y: line 4: -2147483648 % -1 does not fit in 32 bits\n"),
        ),
        ("let a: I32 = 0 - 2147483647 - 1;", "let b: I32 = 3;", "return a % b + 4;", Ok(2)),
        ("let a: I32 = 1;", "let b: I32 = 32;", "return a << b;", Err("Y: line 4: shift amount 32 is outside 0 to 31\n")),
        ("let a: I32 = 1;", "let b: I32 = 6;", "return a << b;", Ok(64)),
        ("let a: I32 = 64;", "let b: I32 = 0 - 1;", "return a >> b;", Err("Y: line 4: shift amount -1 is outside 0 to 31\n")),
        ("let a: I32 = 64;", "let b: I32 = 3;", "return a >> b;", Ok(8)),
        (
            "let a: I32 = 64;",
            "let b: I32 = 0 - 2147483647 - 1;",
            "return a >> b;",
            Err("Y: line 4: shift amount -2147483648 is outside 0 to 31\n"),
        ),
        ("let a: I32 = 64;", "let b: I32 = 2147483647;", "return a >> b;", Err("Y: line 4: shift amount 2147483647 is outside 0 to 31\n")),
        // A literal divisor or amount is checked unless it cannot stop.
        ("let a: I32 = 7;", "let b: I32 = 2;", "return a / 0;", Err("Y: line 4: division by zero\n")),
        ("let a: I32 = 7;", "let b: I32 = 2;", "return a / 7;", Ok(1)),
        ("let a: I32 = 1;", "let b: I32 = 2;", "return a << 40;", Err("Y: line 4: shift amount 40 is outside 0 to 31\n")),
        ("let a: I32 = 1;", "let b: I32 = 2;", "return a << 5;", Ok(32)),
    ];
    let dir = pinned::pinned_scratch("isteb_native", pinned::SM_PINNED);
    for (a, b, line4, want) in cases {
        let src = format!("fn main() -> I32 {{\n    {a}\n    {b}\n    {line4}\n}}\n");
        std::fs::write(dir.join("p.ysu"), &src).unwrap();
        let bin = dir.join("p.elf");
        let _ = std::fs::remove_file(&bin);
        let c = run(y().arg("p.ysu").arg("--emit-native").arg(format!("--output={}", bin.display())), &dir);
        assert_eq!(c.code, Some(0), "{src}: {}{}", c.out, c.err);
        let r = run(&mut Command::new(&bin), &dir);
        match want {
            Ok(v) => assert_eq!((r.code, r.out.as_str()), (Some(*v), ""), "{src}"),
            Err(m) => assert_eq!((r.code, r.out.as_str()), (Some(1), *m), "{src}"),
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

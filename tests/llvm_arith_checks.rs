//! Integer `/` and `%` by 0, the least value of a signed type divided by -1,
//! and a shift by an amount outside 0 to the width - 1 stop the program on
//! the LLVM backend and the JIT, with the line (since 2026-12-12). Each is
//! undefined in LLVM, and until then the program went on with whatever the
//! optimizer left, in strict code too: `7 / d` with `d = 0` printed 4194304
//! in one program, 1 in another, and exited 0. Every case here sits next to
//! the same operation on values that are defined, which must still give the
//! right answer.
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

#[path = "common/verification.rs"]
mod verification;

fn source(tag: &str, src: &str) -> PathBuf {
    let dir = pinned::pinned_scratch(&format!("arith_{tag}"), pinned::SM_PINNED);
    let path = dir.join(format!("{tag}.ysu"));
    std::fs::write(&path, src).unwrap();
    path
}

fn build(path: &Path, args: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(path).args(args).current_dir(path.parent().unwrap()).output().unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{} did not build:\n{text}", path.display());
    text
}

/// The program's line holding `marker` (counted from 1); it must hold once.
fn line_of(src: &str, marker: &str) -> usize {
    let hits: Vec<usize> = src.lines().enumerate().filter(|(_, l)| l.contains(marker)).map(|(i, _)| i + 1).collect();
    assert_eq!(hits.len(), 1, "`{marker}` is on lines {hits:?}");
    hits[0]
}

/// Call k picks the bad operands of case k (`choose(n, k, bad, good)`, or
/// inside `q16` and `narrow`, as `as` makes no `I16` or `U8`), and the good
/// ones of every other case. Strict functions and `@unsafe` ones,
/// `/`, `%` and `/=`, `<<` and `>>`, signed and unsigned, 8 to 64 bits.
const CASES: &str = "\
fn quot(a: I32, b: I32) -> I32 {
    return a / b;
}

fn rem64(a: I64, b: I64) -> I64 {
    return a % b;
}

@unsafe
fn uquot(a: U32, b: U32) -> U32 {
    return a / b;
}

@unsafe
fn q16(n: I64, a: I16, good: I16, bad: I16) -> I64 {
    let mut b: I16 = good;
    if n == 6 {
        b = bad;
    }
    return (a / b) as I64;
}

@unsafe
fn shrink(a: I32, b: I32) -> I32 {
    let mut x: I32 = a;
    x /= b;
    return x;
}

fn shl(a: I32, s: I32) -> I32 {
    return a << s;
}

@unsafe
fn shr64(a: I64, s: I64) -> I64 {
    return a >> s;
}

@unsafe
fn ushr(a: U32, s: U32) -> U32 {
    return a >> s;
}

@unsafe
fn narrow(n: I64, y: U8, good: U8, bad: U8) -> I64 {
    let mut s: U8 = good;
    if n == 13 {
        s = bad;
    }
    return (y << s) as I64;
}

@unsafe
fn choose(n: I64, k: I64, bad: I64, good: I64) -> I64 {
    if n == k {
        return bad;
    }
    return good;
}

fn show(x: I64) {
    print_int(x);
    println(\"\");
}

fn main() -> I32 {
    let n: I64 = args_len();
    let least: I64 = 0 - 2147483647 - 1;
    let least64: I64 = 0 - 9223372036854775807 - 1;
    show(quot(7, choose(n, 1, 0, 2) as I32) as I64);
    show(rem64(7, choose(n, 2, 0, 4)));
    show(quot(choose(n, 3, least, least) as I32, choose(n, 3, 0 - 1, 1) as I32) as I64);
    show(rem64(choose(n, 4, least64, least64), choose(n, 4, 0 - 1, 2)));
    show(uquot(choose(n, 5, 2147483648, 2147483648) as U32, choose(n, 5, 0, 4294967295) as U32) as I64);
    show(q16(n, -32768, 2, -1));
    show(shrink(choose(n, 7, 9, 9) as I32, choose(n, 7, 0, 2) as I32) as I64);
    show(shrink(choose(n, 8, least, 9) as I32, choose(n, 8, 0 - 1, 3) as I32) as I64);
    show(shl(choose(n, 9, 7, 1) as I32, choose(n, 9, 32, 31) as I32) as I64);
    show(shl(5, choose(n, 10, 0 - 1, 0) as I32) as I64);
    show(shr64(0 - 8, choose(n, 11, 64, 63)));
    show(ushr(4294967295, choose(n, 12, 4294967295, 31) as U32) as I64);
    show(narrow(n, 1, 7, 8));
    show(quot(7, 0 - 1) as I64);
    show(rem64(least64 + 1, 0 - 1));
    show(quot(least as I32, 2) as I64);
    println(\"end\");
    return 0;
}
";

/// What each case prints on its good operands: call k prints the first
/// k - 1 of these before it stops.
const GOOD: [&str; 13] = [
    "3",
    "3",
    "-2147483648",
    "0",
    "0",
    "-16384",
    "4",
    "3",
    "-2147483648",
    "5",
    "-1",
    "1",
    "128",
];
/// The function each stop is in, its line counted from the function's name
/// (1: the line after it), and the message after `Y: line N: `.
const STOPS: [(&str, usize, &str); 13] = [
    ("quot", 1, "division by zero"),
    ("rem64", 1, "division by zero"),
    ("quot", 1, "-2147483648 / -1 does not fit in 32 bits"),
    ("rem64", 1, "-9223372036854775808 % -1 does not fit in 64 bits"),
    ("uquot", 1, "division by zero"),
    ("q16", 5, "-32768 / -1 does not fit in 16 bits"),
    ("shrink", 2, "division by zero"),
    ("shrink", 2, "-2147483648 / -1 does not fit in 32 bits"),
    ("shl", 1, "shift amount 32 is outside 0 to 31"),
    ("shl", 1, "shift amount -1 is outside 0 to 31"),
    ("shr64", 1, "shift amount 64 is outside 0 to 63"),
    ("ushr", 1, "shift amount 4294967295 is outside 0 to 31"),
    ("narrow", 5, "shift amount 8 is outside 0 to 7"),
];

fn expected(k: usize) -> (Option<i32>, String) {
    let mut out: String = GOOD[..k - 1].iter().map(|g| format!("{g}\n")).collect();
    let (name, offset, msg) = STOPS[k - 1];
    let line = line_of(CASES, &format!("fn {name}(")) + offset;
    out.push_str(&format!("Y: line {line}: {msg}\n"));
    (Some(1), out)
}

#[test]
fn each_undefined_division_and_shift_stops_at_its_line() {
    if !verification::clang_host() {
        return;
    }
    let path = source("cases", CASES);
    build(&path, &["-o", "cases.bin"]);
    let call = |k: usize| {
        let r = Command::new(path.with_extension("bin")).args(vec!["x"; k]).output().unwrap();
        (r.status.code(), format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr)))
    };
    // Call 0: every case on its good operands, then a divisor of -1 beside
    // a value other than the least, and the least beside another divisor.
    let all: String = GOOD.iter().map(|g| format!("{g}\n")).collect::<String>() + "-7\n0\n-1073741824\nend\n";
    assert_eq!(call(0), (Some(0), all));
    for k in 1..=GOOD.len() {
        assert_eq!(call(k), expected(k), "call {k}");
    }
}

#[test]
fn the_jit_stops_at_the_same_lines() {
    if !verification::clang_host() {
        return;
    }
    // The JIT has no `args_len`: each call made by a constant.
    for k in [1, 3, 6, 8, 10, 12, 13] {
        let src = CASES.replace("args_len()", &k.to_string());
        let path = source(&format!("jit{k}"), &src);
        let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(&path).arg("--jit").current_dir(path.parent().unwrap()).output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let after = text.split("Running main...").nth(1).unwrap_or(&text).trim_start_matches('\n').replace("\u{1b}[0m", "");
        let (code, want) = expected(k);
        assert_eq!((out.status.code(), after), (code, want), "call {k} under --jit");
    }
}

/// A literal divisor other than 0 and a literal amount inside the width are
/// not checked, and a program with only those has no helper; a literal 0 and
/// a literal amount past the width are checked like any other value; and a
/// division alone, or a shift alone, brings the helpers it calls.
const LITERALS: &str = "\
fn lits(a: I32) -> I32 {
    return a / 4 + a % 3 + (a >> 2) + (a << 31) + a / 1;
}

fn main() -> I32 {
    print_int(lits(100) as I64);
    println(\"\");
    return 0;
}
";

const LITERAL_FAULTS: &str = "\
@unsafe
fn by_zero(a: I32) -> I32 {
    return a / 0;
}

fn too_far(a: I32) -> I32 {
    return a << 40;
}

fn main() -> I32 {
    let n: I64 = args_len();
    if n == 1 {
        print_int(by_zero(7) as I64);
    }
    if n == 2 {
        print_int(too_far(7) as I64);
    }
    println(\"end\");
    return 0;
}
";

/// A division and no shift: the helpers come with the division's check alone.
const DIVISION_ONLY: &str = "\
@unsafe
fn d(a: I32, b: I32) -> I32 {
    return a / b;
}

fn main() -> I32 {
    let n: I64 = args_len();
    print_int(d(7, n as I32) as I64);
    println(\"\");
    return 0;
}
";

/// A shift and no division: the helpers come with the shift's check alone.
const SHIFT_ONLY: &str = "\
@unsafe
fn s(a: I32, k: I32) -> I32 {
    return a << k;
}

fn main() -> I32 {
    let n: I64 = args_len();
    print_int(s(1, (n as I32) + 31) as I64);
    println(\"\");
    return 0;
}
";

#[test]
fn literal_operands_need_no_check_unless_they_are_undefined() {
    if !verification::clang_host() {
        return;
    }
    let path = source("lits", LITERALS);
    build(&path, &["--emit-llvm", "-o", "lits.ll"]);
    let ir = std::fs::read_to_string(path.with_extension("ll")).unwrap();
    for helper in ["__y_div_zero", "__y_div_overflow", "__y_shift_range"] {
        assert!(!ir.contains(helper), "{helper} in a module with literal operands only:\n{ir}");
    }
    build(&path, &["-o", "lits.bin"]);
    let r = Command::new(path.with_extension("bin")).output().unwrap();
    // 25 + 1 + 25 + 0 (100 << 31 wraps to 0 in 32 bits) + 100
    assert_eq!((r.status.code(), String::from_utf8_lossy(&r.stdout).into_owned()), (Some(0), "151\n".to_string()));

    let path = source("lit_faults", LITERAL_FAULTS);
    build(&path, &["-o", "lit_faults.bin"]);
    let call = |k: usize| {
        let r = Command::new(path.with_extension("bin")).args(vec!["x"; k]).output().unwrap();
        (r.status.code(), String::from_utf8_lossy(&r.stdout).into_owned())
    };
    assert_eq!(call(0), (Some(0), "end\n".to_string()));
    assert_eq!(call(1), (Some(1), format!("Y: line {}: division by zero\n", line_of(LITERAL_FAULTS, "a / 0"))));
    assert_eq!(
        call(2),
        (Some(1), format!("Y: line {}: shift amount 40 is outside 0 to 31\n", line_of(LITERAL_FAULTS, "a << 40")))
    );

    let path = source("division_only", DIVISION_ONLY);
    build(&path, &["-o", "division_only.bin"]);
    let call = |k: usize| {
        let r = Command::new(path.with_extension("bin")).args(vec!["x"; k]).output().unwrap();
        (r.status.code(), String::from_utf8_lossy(&r.stdout).into_owned())
    };
    assert_eq!(call(0), (Some(1), format!("Y: line {}: division by zero\n", line_of(DIVISION_ONLY, "a / b"))));
    assert_eq!(call(1), (Some(0), "7\n".to_string()));

    let path = source("shift_only", SHIFT_ONLY);
    build(&path, &["-o", "shift_only.bin"]);
    let call = |k: usize| {
        let r = Command::new(path.with_extension("bin")).args(vec!["x"; k]).output().unwrap();
        (r.status.code(), String::from_utf8_lossy(&r.stdout).into_owned())
    };
    assert_eq!(call(0), (Some(0), "-2147483648\n".to_string()));
    assert_eq!(call(1), (Some(1), format!("Y: line {}: shift amount 32 is outside 0 to 31\n", line_of(SHIFT_ONLY, "a << k"))));
}

/// The checks are emitted for every divisor and amount that is not a literal;
/// LLVM's optimizer removes those it can show never fail. After `clang -O2`:
/// `a / (k | 1)` keeps only the MIN / -1 check (`k | 1` is never 0, but can
/// be -1), `a >> (k & 31)` keeps none, `a / b` keeps both.
const OPTIMIZED: &str = "\
fn plain(a: I32, b: I32) -> I32 {
    return a / b;
}

fn odd(a: I32, k: I32) -> I32 {
    return a / (k | 1);
}

fn masked(a: I32, k: I32) -> I32 {
    return a >> (k & 31);
}

fn main() -> I32 {
    let n: I32 = args_len() as I32;
    print_int((plain(7, n) + odd(9, n) + masked(64, n)) as I64);
    return 0;
}
";

#[test]
fn the_optimizer_removes_the_checks_it_can_prove() {
    if !verification::clang_host() {
        return;
    }
    let path = source("optimized", OPTIMIZED);
    build(&path, &["--emit-llvm", "-o", "optimized.ll"]);
    let opt = path.with_file_name("optimized.O2.ll");
    let out = Command::new("clang")
        .args(["-O2", "-S", "-emit-llvm", "-Wno-override-module", "-o"])
        .arg(&opt)
        .arg(path.with_extension("ll"))
        .output()
        .unwrap();
    assert!(out.status.success(), "clang -O2:\n{}", String::from_utf8_lossy(&out.stderr));
    let ir = std::fs::read_to_string(&opt).unwrap();
    let body = |name: &str| {
        let head = format!("@{name}(");
        let start = ir
            .match_indices("\ndefine ")
            .map(|(i, _)| i + 1)
            .find(|&i| ir[i..].lines().next().unwrap().contains(&head))
            .unwrap_or_else(|| panic!("no definition of {name}:\n{ir}"));
        let end = start + ir[start..].find("\n}\n").unwrap();
        ir[start..end].to_string()
    };
    let calls = |name: &str| {
        let b = body(name);
        ["__y_div_zero", "__y_div_overflow", "__y_shift_range"].into_iter().filter(|h| b.contains(&format!("@{h}("))).collect::<Vec<_>>()
    };
    assert_eq!(calls("plain"), ["__y_div_zero", "__y_div_overflow"]);
    assert_eq!(calls("odd"), ["__y_div_overflow"]);
    assert_eq!(calls("masked"), Vec::<&str>::new());
}

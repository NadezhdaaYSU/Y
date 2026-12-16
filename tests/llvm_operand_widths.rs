//! Four faults of the LLVM backend (and so of the JIT) found on 2026-12-11
//! by `tests/proof_fuzz.rs`, each set next to the case that was right:
//!
//! - An unsigned operand beside an integer literal of a wider type was
//!   computed in the literal's type: `one + 4294967295` with `one: U32 = 1`
//!   was 4294967296 and `y + 1` with `y: U8 = 255` was 256 wherever they
//!   were not stored straight into their type - printed, compared (`== 0`
//!   was false), cast, or used as an index - though the type checker, z3 and
//!   `--emit-cpu` take each as a sum in the unsigned type, 0.
//! - An 8- or 16-bit array index went into `getelementptr` as it was, and
//!   LLVM reads an `i8` index as signed: `a[x]` with `x: U8 = 200` into 256
//!   elements read element -56, in strict code, where the index is proved and
//!   has no check. Where it was checked, the check compared an `i8` as an
//!   `i64`, which clang refused.
//! - `i as I64` of a `for` loop's variable was refused: the backend did not
//!   record the variable's Y type, which `as` reads.
//! - A `U32` array index that stopped the program was named as signed
//!   (3000000000 as -1294967296).
use std::path::PathBuf;
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

#[path = "common/verification.rs"]
mod verification;

fn source(tag: &str, src: &str) -> PathBuf {
    let dir = pinned::pinned_scratch(&format!("low_{tag}"), pinned::SM_PINNED);
    let path = dir.join(format!("{tag}.ysu"));
    std::fs::write(&path, src).unwrap();
    path
}

/// Build with the default backend and run: (exit code, what it printed).
fn run(tag: &str, src: &str) -> (Option<i32>, String) {
    let path = source(tag, src);
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .arg(&path)
        .args(["-o", &format!("{tag}.bin")])
        .current_dir(path.parent().unwrap())
        .output()
        .unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{tag} did not build:\n{text}");
    let r = Command::new(path.with_extension("bin")).output().expect("run the program");
    (r.status.code(), format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr)))
}

/// The same under `--jit`: what the program printed after the JIT's banner.
fn jit(tag: &str, src: &str) -> (Option<i32>, String) {
    let path = source(&format!("{tag}_jit"), src);
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(&path).arg("--jit").current_dir(path.parent().unwrap()).output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let after = text.split("Running main...").nth(1).unwrap_or(&text).trim_start_matches('\n').to_string();
    (out.status.code(), after.replace("\u{1b}[0m", ""))
}

/// The index facts of `--emit-guarantees`: (what, status) in order.
fn index_facts(tag: &str, src: &str) -> Vec<(String, String)> {
    let path = source(&format!("{tag}_g"), src);
    let dir = path.parent().unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(&path).args(["--emit-guarantees", "-o", "g.json"]).current_dir(dir).output().unwrap();
    assert!(out.status.success(), "{tag}: no table:\n{}", String::from_utf8_lossy(&out.stdout));
    let table = std::fs::read_to_string(dir.join("g.json")).unwrap();
    let field = |f: &str, k: &str| {
        let key = format!("\"{k}\": \"");
        let i = f.find(&key).unwrap() + key.len();
        f[i..i + f[i..].find('"').unwrap()].to_string()
    };
    table
        .split("{\"item\": ")
        .filter(|f| f.contains("\"kind\": \"index\""))
        .map(|f| (field(f, "what"), field(f, "status")))
        .collect()
}

const U32_LITERAL: &str = "\
@unsafe
fn g(one: U32, zero: U32) -> I64 {
    print_int(one + 4294967295);
    println(\"\");
    if one + 4294967295 == 0 {
        println(\"wraps\");
    } else {
        println(\"does not wrap\");
    }
    print_int((one + 4294967295) as I64);
    println(\"\");
    print_int((zero + 4294967295) / 2);
    println(\"\");
    if zero + 4294967295 > 5 {
        println(\"unsigned\");
    } else {
        println(\"signed\");
    }
    let a: [I32; 4] = {};
    a[0] = 11;
    print_int(a[one + 4294967295]);
    println(\"\");
    let v: Vec<I32> = Vec::filled(4, 7);
    print_int(v[one + 4294967295]);
    println(\"\");
    let big: U32 = 4294967295;
    print_int(one + big);
    println(\"\");
    let q: I64 = 1;
    print_int(q + 4294967295);
    println(\"\");
    print_int(one + 2147483647);
    println(\"\");
    let x: I32 = 5;
    print_int(x + 3000000000);
    println(\"\");
    return 0;
}

fn main() -> I32 {
    print_int(g(1, 0));
    println(\"\");
    return 0;
}
";

/// 1 + 4294967295 as `U32`s is 0 in every use; 0 + 4294967295 is
/// 4294967295, so halving it and comparing it read it unsigned. A `U32`
/// beside a `U32` variable was right already, an `I64` beside the same
/// literal stays 64 bits, and a literal inside `I32` is unchanged. A signed
/// `I32` beside a literal above its range is computed in the wider type, as
/// z3 models two signed operands (so do `--emit-cpu` and PTX since
/// 2026-12-15: manual 20.1, `tests/integer_stops_every_backend.rs`).
const U32_EXPECTED: &str = "0\nwraps\n0\n2147483647\nunsigned\n11\n7\n0\n4294967296\n2147483648\n3000000005\n0\n";

#[test]
fn a_u32_beside_a_wide_literal_wraps_at_32_bits() {
    if !verification::clang_host() {
        return;
    }
    let (code, out) = run("u32_literal", U32_LITERAL);
    assert_eq!((code, out.as_str()), (Some(0), U32_EXPECTED));
    let (code, out) = jit("u32_literal", U32_LITERAL);
    assert_eq!((code, out.as_str()), (Some(0), U32_EXPECTED));
}

/// `a[x]` for `x: U8 = 200` and 255 and `z: U16 = 40000`, in strict code:
/// each index is proved, so nothing checks it when the program runs.
const NARROW_STRICT: &str = "\
fn main() -> I32 {
    let a: [I32; 256] = {};
    a[200] = 7;
    a[255] = 8;
    let x: U8 = 200;
    let y: U8 = 255;
    print_int(a[x]);
    println(\"\");
    print_int(a[y]);
    println(\"\");
    let b: [I32; 65536] = {};
    b[40000] = 9;
    let z: U16 = 40000;
    print_int(b[z]);
    println(\"\");
    return 0;
}
";

/// The same reads checked when the program runs (`@unsafe`, values from
/// parameters), and an `I16` index of -3, which must still read as -3.
const NARROW_CHECKED: &str = "\
@unsafe
fn g(x: U8, y: I16) -> I64 {
    let a: [I32; 256] = {};
    a[200] = 7;
    a[255] = 8;
    a[3] = 5;
    print_int(a[x]);
    println(\"\");
    print_int(a[y]);
    println(\"\");
    return 0;
}

fn main() -> I32 {
    print_int(g(200, 3));
    println(\"\");
    print_int(g(255, (-3)));
    println(\"\");
    return 0;
}
";

#[test]
fn a_narrow_index_is_widened_by_its_signedness() {
    if !verification::clang_host() {
        return;
    }
    let facts = index_facts("narrow_strict", NARROW_STRICT);
    for what in ["a[x]", "a[y]", "b[z]"] {
        assert!(facts.contains(&(what.to_string(), "proved".to_string())), "{what} proved: {facts:?}");
    }
    assert_eq!(run("narrow_strict", NARROW_STRICT), (Some(0), "7\n8\n9\n".to_string()));
    assert_eq!(jit("narrow_strict", NARROW_STRICT), (Some(0), "7\n8\n9\n".to_string()));
    let facts = index_facts("narrow_checked", NARROW_CHECKED);
    for what in ["a[x]", "a[y]"] {
        assert!(facts.contains(&(what.to_string(), "run-time".to_string())), "{what} checked: {facts:?}");
    }
    let (code, out) = run("narrow_checked", NARROW_CHECKED);
    assert_eq!(code, Some(1), "{out}");
    assert_eq!(out, "7\n5\n0\n8\nIndex out of bounds panic: index -3, array size 256\n");
}

/// `U8` and `U16` beside a literal that fits them (the fuzzer's program
/// read `v[(p ^ 0) * p]` with `p: U8 = 127` at index 16129, not 1). Next to
/// them, the forms the rule leaves alone: a literal outside `U8`, a shift,
/// a signed `I8`, which z3 combines with the literal in `I32` (`w - 128`
/// is -1, where an 8-bit difference read unsigned would print 255;
/// `--emit-cpu` computes these alike since 2026-12-15, and PTX refuses 8-
/// and 16-bit kernel values: manual 20.1), and
/// the one negative literal the parser makes, `-9223372036854775808`.
const NARROW_LITERAL: &str = "\
@unsafe
fn g(y: U8, z: U16, w: I8) -> I64 {
    print_int(y + 1);
    println(\"\");
    if y + 1 == 0 {
        println(\"wraps\");
    } else {
        println(\"does not wrap\");
    }
    print_int((y + 1) as I64);
    println(\"\");
    print_int(y * 2);
    println(\"\");
    print_int(y - 255 - 1);
    println(\"\");
    print_int(1 + y);
    println(\"\");
    print_int(z + 1);
    println(\"\");
    print_int(z + 40000);
    println(\"\");
    let a: [I32; 300] = {};
    a[0] = 11;
    a[256] = 12;
    print_int(a[y + 1]);
    println(\"\");
    let v: Vec<I32> = Vec::filled(300, 7);
    v[1] = 13;
    let p: U8 = 127;
    print_int(v[(p ^ 0) * p]);
    println(\"\");
    print_int(y + 300);
    println(\"\");
    print_int(y << 1);
    println(\"\");
    print_int(w + 1);
    println(\"\");
    print_int(w - 128);
    println(\"\");
    print_int(y + -9223372036854775808);
    println(\"\");
    return 0;
}

fn main() -> I32 {
    print_int(g(255, 65535, 127));
    println(\"\");
    return 0;
}
";

const NARROW_LITERAL_EXPECTED: &str = "0\nwraps\n0\n254\n255\n0\n0\n39999\n11\n13\n555\n510\n128\n-1\n-9223372036854775553\n0\n";

#[test]
fn a_narrow_unsigned_beside_a_literal_wraps_in_its_type() {
    if !verification::clang_host() {
        return;
    }
    let (code, out) = run("narrow_literal", NARROW_LITERAL);
    assert_eq!((code, out.as_str()), (Some(0), NARROW_LITERAL_EXPECTED));
    let (code, out) = jit("narrow_literal", NARROW_LITERAL);
    assert_eq!((code, out.as_str()), (Some(0), NARROW_LITERAL_EXPECTED));
}

/// A checked index that stops the program is named by its own signedness:
/// a `U32` of 3000000000 into an array was named -1294967296, where the same
/// index into a vector was named 3000000000. Call k is made when the program
/// gets k arguments.
const U32_INDEX_STOP: &str = "\
@unsafe
fn g(u: U32, k: I32) -> I64 {
    let a: [I32; 8] = {};
    let v: Vec<I32> = Vec::filled(8, 0);
    if k == 0 {
        print_int(a[u]);
    }
    if k == 1 {
        print_int(v[u]);
    }
    if k == 2 {
        print_int(a[k - 3]);
    }
    return 0;
}

fn main() -> I32 {
    let n: I64 = args_len();
    print_int(g(3000000000, n as I32));
    return 0;
}
";

#[test]
fn a_u32_index_that_stops_is_named_unsigned() {
    if !verification::clang_host() {
        return;
    }
    let path = source("u32_index_stop", U32_INDEX_STOP);
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(&path).args(["-o", "u32_index_stop.bin"]).current_dir(path.parent().unwrap()).output().unwrap();
    assert!(out.status.success(), "did not build:\n{}", String::from_utf8_lossy(&out.stdout));
    let call = |k: usize| {
        let r = Command::new(path.with_extension("bin")).args(vec!["x"; k]).output().unwrap();
        (r.status.code(), format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr)))
    };
    assert_eq!(call(0), (Some(1), "Index out of bounds panic: index 3000000000, array size 8\n".to_string()));
    assert_eq!(call(1), (Some(1), "Y: line 9: index 3000000000 is outside a Vec of length 8\n".to_string()));
    // An `I32` is still named signed.
    assert_eq!(call(2), (Some(1), "Index out of bounds panic: index -1, array size 8\n".to_string()));
    // The JIT has no `args_len`: the first call, made by a constant.
    let (code, out) = jit("u32_index_stop", &U32_INDEX_STOP.replace("args_len()", "0"));
    assert_eq!((code, out.as_str()), (Some(1), "Index out of bounds panic: index 3000000000, array size 8\n"));
}

const LOOP_CAST: &str = "\
fn main() -> I32 {
    let mut s: I64 = 0;
    let mut u: U32 = 0;
    @invariant(true)
    for i in 0..4 {
        s = s + (i as I64);
        u = u + (i as U32);
    }
    print_int(s);
    println(\"\");
    print_int(u);
    println(\"\");
    let st: I32 = (-2);
    let mut t: I64 = 0;
    @invariant(true)
    for k in st..2 {
        t = t + (k as I64);
    }
    print_int(t);
    println(\"\");
    return 0;
}
";

#[test]
fn a_loop_variable_can_be_cast() {
    if !verification::clang_host() {
        return;
    }
    // -2 + -1 + 0 + 1: the variable is read as signed.
    assert_eq!(run("loop_cast", LOOP_CAST), (Some(0), "6\n6\n-2\n".to_string()));
    assert_eq!(jit("loop_cast", LOOP_CAST), (Some(0), "6\n6\n-2\n".to_string()));
}

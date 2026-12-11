//! The range of a `for` loop's variable (2026-12-11).
//!
//! The type checker gave `for i in start..end step s` the range
//! [start, end - 1], and an index proved from it lost its run-time check.
//! That range holds only when each step is positive, `i + s` does not wrap,
//! and the header values are read as the loop reads them: each is converted
//! to the loop's `I32` (a `U32` of 2^31 or more reads as negative, a wider
//! value is cut to 32 bits). Three ways it did not hold, each a read outside
//! the array with no check and an index fact saying "proved":
//!
//! - `@unsafe` code, `step k` with `k = -1`: `v[i]` read `v[-1]`, `v[-2]`,
//!   ... (an array and a `@min_len` vector alike, the native build and the
//!   JIT alike). Checked code is safe here: the invariant's proof requires a
//!   positive step that does not wrap, and refuses the program otherwise;
//!   `@unsafe` code has no such proof.
//! - `@unsafe` code, `for i in 7..8 step 2147483641`: `i` went 7,
//!   -2147483648, ...
//! - `let st: U32 = 3000000000; for i in st..8`, in checked code too: the
//!   range was [3000000000, 7], which holds no value, so z3's proof was
//!   empty and `v[i]` was proved, and `i` ran from -1294967296. The same with
//!   an `I64` start of 6442450949 in `@unsafe` code (`i` = -2147483643), and
//!   an `I64` end of -8589934587, cut to 5: `v[i + 6]` read v[8] to v[10].
//! - With `Y_ALLOW_UNVERIFIED_INVARIANTS`, a loop proof the verifier cannot
//!   model is let through unproved, and its step rule with it: `step k`,
//!   `k = -1` read `v[-1]` under an invariant marked NOT verified.
//!
//! Now each header value is read as the loop reads it, and the variable's
//! lower bound is `start` only where the invariant's proof requires the step
//! rule or the ranges show it (a step of at least 1 that `end - 1 + step`
//! cannot push past `I32`). Each case is set next to the same loop whose range
//! holds, which must still be proved and run. Only the LLVM backend and the
//! JIT lower a local array or vector: PTX has no local arrays, `--emit-cpu`
//! cannot lower a zero-filled one, `--emit-native` has no loops over them,
//! and no backend accepts a shared-memory tile.
use std::path::PathBuf;
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

#[path = "common/verification.rs"]
mod verification;

fn source(tag: &str, src: &str) -> PathBuf {
    let dir = pinned::pinned_scratch(&format!("flr_{tag}"), pinned::SM_PINNED);
    let path = dir.join(format!("{tag}.ysu"));
    std::fs::write(&path, src).unwrap();
    path
}

/// Run the compiler on `src` with `args` (and `env`): (success, output).
fn y(tag: &str, src: &str, args: &[&str], env: &[(&str, &str)]) -> (bool, String, PathBuf) {
    let path = source(tag, src);
    let mut c = Command::new(env!("CARGO_BIN_EXE_Y"));
    c.arg(&path).args(args).current_dir(path.parent().unwrap());
    for (k, v) in env {
        c.env(k, v);
    }
    let out = c.output().expect("run Y");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text, path)
}

/// Build with the default backend and run: (exit code, what it printed).
fn run(tag: &str, src: &str, env: &[(&str, &str)]) -> (Option<i32>, String) {
    let (ok, text, path) = y(tag, src, &["-o", &format!("{tag}.bin")], env);
    assert!(ok, "{tag} did not build:\n{text}");
    let r = Command::new(path.with_extension("bin")).output().expect("run the program");
    (r.status.code(), format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr)))
}

/// Run under `--jit`: (exit code, what it printed).
fn jit(tag: &str, src: &str) -> (Option<i32>, String) {
    let path = source(tag, src);
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(&path).arg("--jit").current_dir(path.parent().unwrap()).output().unwrap();
    (out.status.code(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// The status of the one `index` fact about `what` in `--emit-guarantees`.
fn index_status(tag: &str, src: &str, what: &str, env: &[(&str, &str)]) -> String {
    let dir = pinned::pinned_scratch(&format!("flr_g_{tag}"), pinned::SM_PINNED);
    let path = dir.join(format!("{tag}.ysu"));
    std::fs::write(&path, src).unwrap();
    let g = dir.join("g.json");
    let mut c = Command::new(env!("CARGO_BIN_EXE_Y"));
    c.arg(&path).args(["--emit-guarantees", "-o"]).arg(&g).current_dir(&dir);
    for (k, v) in env {
        c.env(k, v);
    }
    let out = c.output().unwrap();
    let table = std::fs::read_to_string(&g).unwrap_or_else(|_| {
        panic!("{tag}: no table:\n{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
    });
    let facts: Vec<&str> = table
        .split("{\"item\": ")
        .filter(|f| f.contains("\"kind\": \"index\"") && f.contains(&format!("\"what\": \"{what}\"")))
        .collect();
    assert_eq!(facts.len(), 1, "{tag}: one index fact `{what}` in:\n{table}");
    let f = facts[0];
    let i = f.find("\"status\": \"").unwrap() + "\"status\": \"".len();
    f[i..i + f[i..].find('"').unwrap()].to_string()
}

/// `g(kk)` walks `for i in 0..5 step k` over eight elements, `@PARAM@` the
/// `let` of `k` from `kk`; main calls it with `@ARG@`. At most four
/// iterations, so a step the wrong way stops after a few reads.
const STEP: &str = "\
@unsafe
fn g(kk: I32) -> I32 {
    @PARAM@
    let v: [I32; 8] = {};
    v[0] = 1; v[1] = 2; v[2] = 4; v[3] = 8; v[4] = 16;
    let mut s: I32 = 0;
    let mut n: I32 = 0;
    for i in 0..5 step k {
        s = s + v[i];
        n = n + 1;
        if n > 3 { break; }
    }
    return s;
}

fn main() -> I32 {
    print_int(g(@ARG@));
    return 0;
}
";

/// The same walk over a `@min_len(8)` vector.
const STEP_VEC: &str = "\
@unsafe
fn g(kk: I32) -> I32 {
    @PARAM@
    @min_len(8) let v: Vec<I32> = Vec::filled(8, 0);
    v[0] = 1; v[1] = 2; v[2] = 4; v[3] = 8; v[4] = 16;
    let mut s: I32 = 0;
    let mut n: I32 = 0;
    for i in 0..5 step k {
        s = s + v[i];
        n = n + 1;
        if n > 3 { break; }
    }
    return s;
}

fn main() -> I32 {
    print_int(g(@ARG@));
    return 0;
}
";

fn step(template: &str, decl: &str, arg: &str) -> String {
    template.replace("@PARAM@", decl).replace("@ARG@", arg)
}

#[test]
fn a_negative_step_in_unsafe_code_keeps_the_check() {
    if !verification::clang_host() {
        return;
    }
    let array = step(STEP, "let k: I32 = kk;", "0 - 1");
    assert_eq!(index_status("neg_arr", &array, "v[i]", &[]), "run-time");
    let (code, out) = run("neg_arr", &array, &[]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("Index out of bounds panic: index -1, array size 8"), "{out}");
    let (code, out) = jit("neg_arr_jit", &array);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("Index out of bounds panic: index -1, array size 8"), "{out}");

    // An invariant in `@unsafe` code is not checked, so it proves no step.
    let with_inv = array.replace("    for i in 0..5 step k {", "    @invariant(i >= 0)\n    for i in 0..5 step k {");
    assert!(with_inv.contains("@invariant"));
    assert_eq!(index_status("neg_inv", &with_inv, "v[i]", &[]), "run-time");
    let (code, out) = run("neg_inv", &with_inv, &[]);
    assert_eq!(code, Some(1), "{out}");
    // A step whose range holds -1 is not known to be positive.
    let maybe = step(STEP, "@bounds(-1, 4) let k: I32 = kk;", "0 - 1");
    assert_eq!(index_status("neg_maybe", &maybe, "v[i]", &[]), "run-time");
    let (code, out) = run("neg_maybe", &maybe, &[]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("Index out of bounds panic: index -1, array size 8"), "{out}");

    let vector = step(STEP_VEC, "let k: I32 = kk;", "0 - 1");
    assert_eq!(index_status("neg_vec", &vector, "v[i]", &[]), "run-time");
    let (code, out) = run("neg_vec", &vector, &[]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("index -1 is outside a Vec of length 8"), "{out}");

    // The step's range shows it is positive and cannot wrap (`@bounds` on
    // the `let`, checked when the program runs): proved, and the walk reads
    // v[0] + v[1] + v[2] + v[3] = 15.
    for (tag, template) in [("pos_arr", STEP), ("pos_vec", STEP_VEC)] {
        let src = step(template, "@bounds(1, 4) let k: I32 = kk;", "1");
        assert_eq!(index_status(tag, &src, "v[i]", &[]), "proved", "{tag}");
        let (code, out) = run(tag, &src, &[]);
        assert_eq!((code, out.trim()), (Some(0), "15"), "{tag}");
    }
    // Step 1 that the range does not know: checked, and runs the same.
    let (code, out) = run("unknown_one", &step(STEP, "let k: I32 = kk;", "1"), &[]);
    assert_eq!((code, out.trim()), (Some(0), "15"));
}

/// `for i in @START@..8 step @STEP@` over eight elements in `@unsafe` code,
/// printing each `i` it reads with.
const WALK: &str = "\
@unsafe
fn g() -> I32 {
    let v: [I32; 8] = {};
    let mut s: I32 = 0;
    let mut n: I32 = 0;
    for i in @START@..8 step @STEP@ {
        print_int(i);
        print_int(s + v[i]);
        n = n + 1;
        if n > 2 { break; }
    }
    return s;
}

fn main() -> I32 {
    return g();
}
";

#[test]
fn a_step_that_wraps_keeps_the_check() {
    if !verification::clang_host() {
        return;
    }
    // 7 + 2147483641 is 2^31: the next `i` is -2147483648, below 8.
    let wraps = WALK.replace("@START@", "7").replace("@STEP@", "2147483641");
    assert_eq!(index_status("wraps", &wraps, "v[i]", &[]), "run-time");
    let (code, out) = run("wraps", &wraps, &[]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("Index out of bounds panic: index -2147483648, array size 8"), "{out}");
    // 7 + 2147483640 is the largest `I32`: no wrap, proved.
    let fits = WALK.replace("@START@", "7").replace("@STEP@", "2147483640");
    assert_eq!(index_status("fits", &fits, "v[i]", &[]), "proved");
    let (code, out) = run("fits", &fits, &[]);
    assert_eq!((code, out.as_str()), (Some(0), "70"));
    let two = WALK.replace("@START@", "0").replace("@STEP@", "2");
    assert_eq!(index_status("two", &two, "v[i]", &[]), "proved");
    assert_eq!(run("two", &two, &[]), (Some(0), "002040".to_string()));
}

/// `for i in st..8` over eight elements, `st` a `@TY@` holding `@ST@`.
const START: &str = "\
fn main() -> I32 {
    let v: [I32; 8] = {};
    let mut s: I32 = 0;
    let st: @TY@ = @ST@;
    let mut n: I32 = 0;
    @invariant(true)
    for i in st..8 {
        print_int(i);
        s = s + v[i];
        n = n + 1;
        if n > 1 { break; }
    }
    return s;
}
";

#[test]
fn a_bound_is_read_as_the_loop_reads_it() {
    if !verification::clang_host() {
        return;
    }
    let checked = |ty: &str, st: &str| START.replace("@TY@", ty).replace("@ST@", st);
    let unsafe_ = |ty: &str, st: &str| format!("@unsafe\n{}", checked(ty, st).replace("    @invariant(true)\n", ""));
    // A U32 of 2^31 or more is read as negative: 3000000000 is -1294967296.
    for (tag, src) in [("u32_checked", checked("U32", "3000000000")), ("u32_unsafe", unsafe_("U32", "3000000000"))] {
        let (ok, text, _) = y(tag, &src, &["--emit-guarantees", "-o", "g.json"], &[]);
        assert!(!ok, "{tag} compiled");
        assert!(text.contains("possible negative index access (inferred min: -1294967296)"), "{tag}: {text}");
    }
    // A wider value is cut to 32 bits: 6442450949 is -2147483643.
    let (ok, text, _) = y("i64_unsafe", &unsafe_("I64", "6442450949"), &["--emit-guarantees", "-o", "g.json"], &[]);
    assert!(!ok, "i64_unsafe compiled");
    assert!(text.contains("possible negative index access (inferred min: -2147483648)"), "{text}");
    // The same loops from 6: proved, and they run (6, then 7).
    for (tag, src) in [
        ("u32_six", checked("U32", "6")),
        ("u32_six_unsafe", unsafe_("U32", "6")),
        ("i64_six_unsafe", unsafe_("I64", "6")),
    ] {
        assert_eq!(index_status(tag, &src, "v[i]", &[]), "proved", "{tag}");
        assert_eq!(run(tag, &src, &[]), (Some(0), "67".to_string()), "{tag}");
    }
}

/// `for i in 0..en`, `en` an `I64` holding `@EN@`, reading `v[i + 6]`.
const END: &str = "\
@unsafe
fn g() -> I32 {
    let v: [I32; 8] = {};
    let mut s: I32 = 0;
    let en: I64 = @EN@;
    for i in 0..en {
        print_int(i + 6);
        s = s + v[i + 6];
    }
    return s;
}
fn main() -> I32 {
    print_int(g());
    return 0;
}
";

/// An end bound is read as the loop reads it too: -8589934587 is cut to 5,
/// so the loop runs `i` = 0..4 and reads v[6] to v[10]. Its range as written
/// was [0, -8589934588], which holds no value, and `v[i + 6]` was proved:
/// v[8], v[9] and v[10] were read with no check and the program exited 0.
#[test]
fn an_end_bound_is_read_as_the_loop_reads_it() {
    if !verification::clang_host() {
        return;
    }
    let cut = END.replace("@EN@", "0 - 8589934587");
    assert_eq!(index_status("end_cut", &cut, "v[i + 6]", &[]), "run-time");
    let (code, out) = run("end_cut", &cut, &[]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.starts_with("678Index out of bounds panic: index 8, array size 8"), "{out}");
    let two = END.replace("@EN@", "2");
    assert_eq!(index_status("end_two", &two, "v[i + 6]", &[]), "proved");
    assert_eq!(run("end_two", &two, &[]), (Some(0), "670".to_string()));
}

/// Checked code whose loop proof the verifier cannot model (a loop-local
/// `x` shadows another): only Y_ALLOW_UNVERIFIED_INVARIANTS lets it through.
const UNVERIFIED: &str = "\
fn main() -> I32 {
    let v: [I32; 8] = {};
    let mut s: I32 = 0;
    let k: I32 = @STEP@;
    let x: I32 = 0;
    let mut n: I32 = 0;
    @invariant(true)
    for i in 0..5 step k {
        let x: I32 = i;
        print_int(x);
        s = s + v[i];
        n = n + 1;
        if n > 2 { break; }
    }
    return 0;
}
";

#[test]
fn an_unproved_loop_lends_no_range() {
    if !verification::clang_host() {
        return;
    }
    let env = [("Y_ALLOW_UNVERIFIED_INVARIANTS", "1")];
    let back = UNVERIFIED.replace("@STEP@", "0 - 1");
    let (ok, text, _) = y("unverified_back", &back, &["--emit-guarantees", "-o", "g.json"], &env);
    assert!(!ok, "the loop that steps back compiled:\n{text}");
    assert!(text.contains("NOT verified"), "{text}");
    assert!(text.contains("Line 11: [Strict Safety] Array access is unsafe: index has no statically provable bounds"), "{text}");
    // A step the range shows is positive still proves the index.
    let forward = UNVERIFIED.replace("@STEP@", "1");
    assert_eq!(index_status("unverified_fwd", &forward, "v[i]", &env), "proved");
    assert_eq!(run("unverified_fwd", &forward, &env), (Some(0), "012".to_string()));
    // Without the variable the program is refused, as before.
    let (ok, text, _) = y("unverified_off", &forward, &["--emit-guarantees", "-o", "g.json"], &[]);
    assert!(!ok && text.contains("shadows an existing binding"), "{text}");
}

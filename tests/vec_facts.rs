//! Range facts for typed vectors (2026-12-09): `@min_len(e)` and
//! `@elems(lo, hi)` on a vector's `let` or parameter, and `@bounds(lo, hi)` on
//! an integer parameter, let the type checker prove indexes in bounds, and the
//! LLVM backend then emits them without the length check.
//!
//! What a fact promises is kept true: a `@min_len` vector cannot shrink, a
//! store into an `@elems` vector is proved or checked when the program runs,
//! a fact vector cannot be copied, and a call proves its callee's parameter
//! facts or checks them (at the call when its arguments can be evaluated
//! again, else on the callee's entry).
//!
//! These tests RUN the programs and read the module the compiler handed to
//! clang: each removed check next to the same program without the fact, each
//! run-time stop next to a run that passes, each refusal next to the accepted
//! program.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[path = "common/pinned.rs"]
mod pinned;

/// A `clang` that keeps a copy of the module it compiles at `$Y_TEST_KEEP_LL`
/// and runs the real one. Made once, long before any compiler runs it.
fn clang_wrapper() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let real = std::env::var_os("PATH")
            .and_then(|p| std::env::split_paths(&p).map(|d| d.join("clang")).find(|c| c.is_file()))
            .expect("clang on PATH");
        let dir = pinned::scratch("vec_facts_clang");
        let tmp = dir.join("clang.tmp");
        std::fs::write(
            &tmp,
            format!(
                "#!/bin/sh\nfor a in \"$@\"; do case \"$a\" in *.tmp.ll) cp \"$a\" \"$Y_TEST_KEEP_LL\";; esac; done\nexec '{}' \"$@\"\n",
                real.display()
            ),
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::rename(&tmp, dir.join("clang")).unwrap();
        dir
    })
}

struct Built {
    bin: PathBuf,
    ir: String,
}

/// Build `src` to a native program; the compiler's messages on failure.
fn build(tag: &str, src: &str) -> Result<Built, String> {
    let dir = pinned::pinned_scratch(&format!("vf_{tag}"), pinned::SM_PINNED);
    let path = dir.join(format!("{tag}.ysu"));
    std::fs::write(&path, src).unwrap();
    let bin = dir.join(format!("{tag}.bin"));
    let keep = dir.join(format!("{tag}.kept.ll"));
    let path_var = format!("{}:{}", clang_wrapper().display(), std::env::var("PATH").unwrap_or_default());
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .arg(&path)
        .args(["-o", bin.to_str().unwrap()])
        .current_dir(&dir)
        .env("PATH", path_var)
        .env("Y_TEST_KEEP_LL", &keep)
        .output()
        .expect("run Y");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    if !out.status.success() || !bin.exists() {
        return Err(text);
    }
    let ir = std::fs::read_to_string(&keep).unwrap_or_else(|_| panic!("{tag}: the wrapper kept no module: {text}"));
    Ok(Built { bin, ir })
}

fn built(tag: &str, src: &str) -> Built {
    build(tag, src).unwrap_or_else(|e| panic!("{tag} did not build: {e}"))
}

/// Run a built program: (exit code, stdout and stderr).
fn run(b: &Built) -> (Option<i32>, String) {
    let r = Command::new(&b.bin).output().expect("run the program");
    (r.status.code(), format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr)))
}

/// The compiler's messages for a program it must refuse.
fn refused(tag: &str, src: &str) -> String {
    match build(tag, src) {
        Ok(_) => panic!("{tag} built, and must not"),
        Err(e) => e,
    }
}

/// The run-time checks left in one function: (kind, line), sorted, one
/// entry a call site. Kinds: `vec_oob` (an index against the length),
/// `fact_fail` (a value against its `@elems`/`@bounds`), `vec_short` (a
/// length against its `@min_len`).
fn checks(ir: &str, function: &str) -> Vec<(String, usize)> {
    let start = ir
        .find(&format!(" @{function}("))
        .and_then(|i| ir[..i].rfind("define ").map(|d| (d, i)))
        .map(|(d, _)| d)
        .unwrap_or_else(|| panic!("no definition of {function}"));
    let body = &ir[start..start + ir[start..].find("\n}").unwrap()];
    let mut out = Vec::new();
    for line in body.lines() {
        for kind in ["vec_oob", "fact_fail", "vec_short"] {
            let pat = format!("call void @__y_{kind}(i32 ");
            if let Some(i) = line.find(&pat) {
                let rest = &line[i + pat.len()..];
                let n: usize = rest[..rest.find(',').unwrap()].trim().parse().unwrap();
                out.push((kind.to_string(), n));
            }
        }
    }
    out.sort();
    out
}

fn c(kind: &str, line: usize) -> (String, usize) {
    (kind.to_string(), line)
}

const PROVED: &str = "fn main() -> I64 {
    let src: Vec<I64> = Vec::new();
    src.push(6);
    @bounds(0, 1000) let n: I64 = src[0];
    @min_len(2 * n + 2) let v: Vec<I64> = Vec::filled(2 * n + 2, 1);
    v[0] = 5;
    v[2 * n + 1] = 7;
    v[n] = 3;
    print_int(v[0] + v[2 * n + 1] + v[n] + v[(2 * n + 1) >> 1]);
    println(\"\");
    return 0;
}
";

/// `@min_len(2n + 2)` proves `v[0]`, `v[2n + 1]`, `v[n]` and
/// `v[(2n + 1) >> 1]`: 7 checks go, `src[0]`'s stays, and the program prints
/// what the same program without the fact prints. One past the end is not
/// proved and still stops.
#[test]
fn proved_indexes_lose_their_checks_and_compute_the_same() {
    let with = built("proved", PROVED);
    assert_eq!(checks(&with.ir, "ysu_main"), vec![c("vec_oob", 4)]);
    assert_eq!(run(&with), (Some(0), "18\n".to_string()));

    let control = PROVED.replace("@min_len(2 * n + 2) let v", "let v");
    let without = built("unproved", &control);
    let left = checks(&without.ir, "ysu_main");
    assert_eq!(left.len(), 8, "{left:?}");
    assert_eq!(run(&without), (Some(0), "18\n".to_string()));

    let past = PROVED.replace("    v[n] = 3;\n", "    v[n] = 3;\n    print_int(v[2 * n + 2]);\n");
    let past = built("past_end", &past);
    assert!(checks(&past.ir, "ysu_main").contains(&c("vec_oob", 9)));
    let (code, out) = run(&past);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("Y: line 9: index 14 is outside a Vec of length 14"), "{out}");
}

const ELEMS: &str = "fn main() -> I64 {
    let src: Vec<I64> = Vec::new();
    src.push(7);
    src.push(SECOND);
    @elems(2, 19) let w: Vec<I64> = Vec::new();
    w.push(5);
    w.push(src[0]);
    @min_len(20) let u: Vec<I64> = Vec::filled(20, 1);
    u[w[1]] = 4;
    w[0] = src[1];
    print_int(u[w[0]] + u[w[1]]);
    println(\"\");
    let x: I64 = w.pop();
    print_int(u[x]);
    println(\"\");
    return 0;
}
";

/// `@elems(2, 19)`: the literal push is proved, the pushes and stores of
/// unknown values are checked (and stop outside the range, either side), and
/// every read of `w`, a popped one too, indexes `u` without a check.
#[test]
fn stores_into_an_elems_vector_are_proved_or_checked() {
    let ok = built("elems_ok", &ELEMS.replace("SECOND", "7"));
    assert_eq!(
        checks(&ok.ir, "ysu_main"),
        vec![
            c("fact_fail", 7),
            c("fact_fail", 10),
            c("vec_oob", 7),
            c("vec_oob", 9),
            c("vec_oob", 10),
            c("vec_oob", 10),
            c("vec_oob", 11),
            c("vec_oob", 11),
        ]
    );
    assert_eq!(run(&ok), (Some(0), "8\n4\n".to_string()));
    for (second, shown) in [("1", "1"), ("20", "20")] {
        let b = built(&format!("elems_{second}"), &ELEMS.replace("SECOND", second));
        let (code, out) = run(&b);
        assert_eq!(code, Some(1), "{out}");
        assert!(
            out.contains(&format!("Y: line 10: {shown} is outside [2, 19], the range its @elems or @bounds states")),
            "{out}"
        );
    }
}

const SHORT: &str = "fn main() -> I64 {
    let src: Vec<I64> = Vec::new();
    src.push(9);
    @bounds(0, 1000) let n: I64 = src[0];
    @min_len(n) let f: Vec<I64> = Vec::filled(src[0] - LESS, 2);
    print_int(f.len() + f[n - 1]);
    println(\"\");
    return 0;
}
";

/// A `@min_len` the `let` does not prove is checked right after it; a
/// negative `Vec::filled` length stops before anything is allocated.
#[test]
fn a_min_len_not_proved_is_checked_after_its_let() {
    let ok = built("short_ok", &SHORT.replace("LESS", "0"));
    assert!(checks(&ok.ir, "ysu_main").contains(&c("vec_short", 5)));
    assert_eq!(run(&ok), (Some(0), "11\n".to_string()));
    let (code, out) = run(&built("short_3", &SHORT.replace("LESS", "3")));
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("Y: line 5: a Vec of length 6 is shorter than its @min_len 9"), "{out}");
    let (code, out) = run(&built("short_neg", &SHORT.replace("LESS", "20")));
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("Y: line 5: Vec::filled of a negative length -11"), "{out}");
}

const REFUSALS: &str = "fn keep(@min_len(4) v: &mut Vec<I64>) {
    v[3] = 1;
}
fn plain(v: &mut Vec<I64>) {
    v.push(1);
}
fn look(v: &Vec<I64>) -> I64 {
    return v.len();
}
fn narrow(@elems(0, 5) v: &mut Vec<I64>) {
    v.push(5);
}
fn fix(@bounds(0, 9) i: I64) -> I64 {
    FIXBODY
    return i;
}
fn main() -> I64 {
    let src: Vec<I64> = Vec::new();
    src.push(9);
    @bounds(0, 1000) let n: I64 = src[0];
    @min_len(4) let v: Vec<I64> = Vec::filled(4, 0);
    @elems(0, 9) let w: Vec<I64> = Vec::new();
    keep(&mut v);
    w.push(3);
    print_int(look(&v) + w[0] + fix(4));
    println(\"\");
    BAD
    return 0;
}
";

/// Each way a fact could stop being true is refused, one at a time, next to
/// the program without it, which builds and runs.
#[test]
fn what_could_break_a_fact_is_refused() {
    let ok = built("refusals_ok", &REFUSALS.replace("BAD", "").replace("FIXBODY", ""));
    assert_eq!(run(&ok), (Some(0), "11\n".to_string()));
    for (tag, bad, fix, message) in [
        ("pop", "v.pop();", "", "`v` carries `@min_len`, so `pop` (which shrinks it) is refused."),
        ("clear", "v.clear();", "", "`v` carries `@min_len`, so `clear` (which shrinks it) is refused."),
        ("free", "v.free();", "", "`v` carries `@min_len`, so `free` (which shrinks it) is refused."),
        ("copy", "let b: Vec<I64> = v;", "", "`v` carries `@min_len`/`@elems`, so it can only be indexed"),
        ("unannotated", "plain(&mut v);", "", "`v` carries facts; `plain`'s parameter `v` does not"),
        ("narrower", "narrow(&mut w);", "", "`w`'s elements [0, 9] are not proved to fit `v`'s `@elems(0, 5)`"),
        ("compound", "w[0] += 1;", "", "`w` carries `@elems`; write `v[i] = v[i] op x`"),
        ("assigned", "", "i = 3;", "parameter `i` has `@bounds`, so it cannot be assigned in `fix`."),
        (
            "wraps",
            "@min_len(n * n * n * n * n * n * n) let z: Vec<I64> = Vec::new();",
            "",
            "that cannot wrap",
        ),
        (
            "not_new",
            "@min_len(4) let z: Vec<I64> = src;",
            "",
            "so it must start as a new vector",
        ),
    ] {
        let out = refused(&format!("refuse_{tag}"), &REFUSALS.replace("BAD", bad).replace("FIXBODY", fix));
        assert!(out.contains(message), "{tag}: {out}");
    }
}

const CALLS: &str = "fn get(@bounds(0, n - 1) i: I64, @min_len(n) v: &Vec<I64>, @bounds(1, 1000000) n: I64) -> I64 {
    return v[i];
}
fn main() -> I64 {
    let src: Vec<I64> = Vec::new();
    src.push(3);
    src.push(5);
    let n: I64 = 8;
    @min_len(n) let v: Vec<I64> = Vec::filled(n, 7);
    let mut s: I64 = 0;
    let mut k: I64 = 0;
    @invariant(k >= 0)
    while k < 8 {
        s = s + get(n - 1, &v, n);
        k = k + 1;
    }
    let j: I64 = src[0] + src[1];
    s = s + get(j - 1, &v, n);
    print_int(s);
    println(\"\");
    LAST
    print_int(s);
    println(\"\");
    return 0;
}
";

/// Parameter facts: the call in the loop proves all three, so it has no
/// check; the call with `j - 1` proves all but `i`'s bound and checks that
/// one at the call; `get` itself checks nothing on entry, since every call of
/// it is one of these (`@get.vf_entry` false). A call whose argument cannot
/// be evaluated again (it indexes a vector) leaves `get` its entry checks.
#[test]
fn a_call_checks_only_the_facts_it_did_not_prove() {
    let ok = built("calls_ok", &CALLS.replace("LAST", ""));
    assert_eq!(checks(&ok.ir, "ysu_main"), vec![c("fact_fail", 18), c("vec_oob", 17), c("vec_oob", 17)]);
    assert!(ok.ir.contains("@get.vf_entry = internal constant i1 false"), "{}", ok.ir);
    assert_eq!(run(&ok), (Some(0), "63\n63\n".to_string()));

    let bad_index = built(
        "calls_index",
        &CALLS.replace("LAST", "let bad: I64 = src[1] * 2;\n    s = s + get(bad - 1, &v, n);"),
    );
    assert!(bad_index.ir.contains("@get.vf_entry = internal constant i1 false"));
    let (code, out) = run(&bad_index);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("63\nY: line 22: 9 is outside [0, 7]"), "{out}");

    let short = built(
        "calls_short",
        &CALLS.replace("LAST", "@min_len(3) let short: Vec<I64> = Vec::filled(3, 1);\n    s = s + get(0, &short, n);"),
    );
    assert!(checks(&short.ir, "ysu_main").contains(&c("vec_short", 22)));
    let (code, out) = run(&short);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("63\nY: line 22: a Vec of length 3 is shorter than its @min_len 8"), "{out}");

    let impure = built("calls_impure", &CALLS.replace("LAST", "s = s + get(src[1] * 2 - 1, &v, n);"));
    assert!(impure.ir.contains("@get.vf_entry = internal constant i1 true"), "{}", impure.ir);
    let (code, out) = run(&impure);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("63\nY: line 1: 9 is outside [0, 7]"), "{out}");
}

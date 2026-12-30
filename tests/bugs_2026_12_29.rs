//! Bugs found on 2026-12-29 by random programs run against a model of
//! manual 20.1 and by reading the code. Each test fails without its fix.
//!
//! In circuits (`--features zk`):
//!
//! * A variable whose value was a constant was looked up by its name alone,
//!   in one table for the whole program. `fn h(v: I32)` called with an input
//!   read the `5` of the caller's `let v = 5`, and the circuit proved the
//!   wrong answer.
//! * `c == a` counted as checking the `@hint` value `c`, so `@zk_safe` let
//!   through a circuit whose output the prover chooses.
//! * A circuit that takes the bits of a value merged by an `if`, or tests
//!   `a && b`, had no witness.
//! * A circuit whose `if` changes two variables had a different wire order
//!   each time it was compiled.
//! * `let mut acc: Field = 0;` was refused, and an expression no circuit has was
//!   shown as the compiler's own tree.
//!
//! In programs:
//!
//! * A generic call took its type from the LEFT operand of arithmetic whose
//!   other operand was a method call or a generic call: `id(a + m.get(1))`
//!   with `a: I32` and an `I64` map was `id<I32>`, and the value was cut.
//! * `v[0].x = f(&mut v)` took the field's address before `f` moved the
//!   vector, and stored into freed memory; so did `v[0].x += f(&mut v)`.
//! * `&mut v[0].x` was accepted where `&mut v[0]` is refused.
//! * The copies of a generic function share the text's positions, so arrays
//!   of 4 and of 8 elements were checked against one length.
//! * `{}` for a vector, a map, a reference or a function value, and a function
//!   returning one that ends without `return`, gave a null address: strict
//!   code crashed. A reference to a local could be returned or stored in the
//!   caller's struct, and read whatever the next call left there.
//! * `ystr_eq_cstr(s, "ab")` was false for every `s` in a native program.
//! * `==` of two `String`s, of two enum values that hold something or of two
//!   vectors compared addresses or variants; `match` cut a literal to the
//!   type of the value, and a text never matched. Each is refused now.
//! * `yfile_read_to_string` crashed on a folder and on a pipe, read a `/proc`
//!   file as empty and stopped at a 0 byte; `str_to_i64("12abc")` was 12
//!   natively and 0 in the JIT.
//! * `f({})`, `return {};`, `mk().a[1]` and `h.r.a` reached clang as invalid
//!   IR; `-4 =>` and `'a' =>` were syntax errors, as was `import lib::a;`,
//!   the form the manual shows; seven syntax errors gave no line.
//! * `const N: I32 = 4;` was read and checked, and no backend had a value for
//!   `N`: clang refused the module, kernels and circuits the name.
//! * `ypm test` compiled the tests and never ran them: a test whose `main`
//!   returned 1 passed.
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("bugs_2026_12_29_{tag}"), pinned::SM_PINNED)
}

fn y(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).args(args).current_dir(dir).output().expect("run Y");
    (out.status.code(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// What the program prints in the JIT and, where clang is here, natively at
/// -O0 and -O2, one text a way.
fn texts(dir: &Path, name: &str, src: &str) -> Vec<String> {
    std::fs::write(dir.join(format!("{name}.ysu")), src).unwrap();
    let file = format!("{name}.ysu");
    let (_, log) = y(dir, &[&file, "--jit"]);
    let marker = "Running main...\n";
    let from = log.find(marker).unwrap_or_else(|| panic!("--jit ran no main: {log}")) + marker.len();
    // These programs end without a newline, so the JIT's line follows on.
    let to = log.rfind("[CPU JIT]").filter(|i| *i >= from).unwrap_or(log.len());
    let mut all = vec![log[from..to.max(from)].to_string()];
    if verification::clang_host() {
        for o in ["-O0", "-O2"] {
            let exe = format!("{name}{o}");
            let (code, log) = y(dir, &[&file, o, "-o", &exe]);
            assert_eq!(code, Some(0), "{log}");
            let out = Command::new(dir.join(&exe)).current_dir(dir).output().unwrap();
            all.push(String::from_utf8_lossy(&out.stdout).into_owned());
        }
    }
    all
}

fn prints(dir: &Path, name: &str, src: &str, want: &str) {
    for t in texts(dir, name, src) {
        assert_eq!(t.split_whitespace().collect::<Vec<_>>().join(" "), want, "{name}\n{src}");
    }
}

#[test]
fn a_generic_call_takes_the_type_the_arithmetic_has() {
    let dir = scratch("types");
    let head = "fn id<T>(x: T) -> T { return x; }\n";
    let main = |body: &str| format!("{head}fn main() -> I32 {{\n{body}\n    return 0;\n}}\n");
    prints(
        &dir,
        "get",
        &main(
            "    let mut m: HashMap<I64, I64> = HashMap::new(); m.insert(1, 5000000000);\n    let a: I32 = 1;\n    \
             print_int(id(a + m.get(1))); print(\" \"); print_int(id(m.get(1) + a));",
        ),
        "5000000001 5000000001",
    );
    prints(
        &dir,
        "pop_len",
        &main(
            "    let mut v: Vec<I64> = Vec::new(); v.push(5000000000);\n    let a: I32 = 1;\n    \
             print_int(id(a + v.pop())); print(\" \");\n    let w: Vec<U8> = Vec::filled(300, 0);\n    let k: U8 = 3;\n    \
             print_int(id(k + w.len()));",
        ),
        "5000000001 303",
    );
    prints(
        &dir,
        "nested",
        &main("    let a: I32 = 1;\n    let b: I64 = 5000000000;\n    print_int(id(id(a) + b)); print(\" \"); print_int(id(id<I32>(a) + b));"),
        "5000000001 5000000001",
    );
}

const P: &str = "struct In { b: I64 }\nstruct P { x: I32, inner: In }\n\
@unsafe fn grow(v: &mut Vec<P>) -> I32 {\n    for i in 0..100000 { v.push(P { x: 1, inner: In { b: 2 } }); }\n    return 7;\n}\n";

#[test]
fn a_field_of_an_element_is_stored_where_the_vector_is_after_the_value() {
    let dir = scratch("fields");
    let src = format!(
        "{P}@unsafe fn main() -> I32 {{\n    let mut v: Vec<P> = Vec::new();\n    v.push(P {{ x: 10, inner: In {{ b: 20 }} }});\n    \
         v[0].x = grow(&mut v); print_int(v[0].x); print(\" \");\n    v[0].x += grow(&mut v); print_int(v[0].x); print(\" \");\n    \
         v[0].inner.b = grow(&mut v); print_int(v[0].inner.b); print(\" \");\n    \
         v[0].inner.b += grow(&mut v); print_int(v[0].inner.b);\n    return 0;\n}}\n"
    );
    prints(&dir, "stores", &src, "7 14 7 14");
}

#[test]
fn a_reference_to_a_field_of_an_element_is_refused() {
    let dir = scratch("refs");
    for (k, place) in ["v[0]", "v[0].x", "v[0].inner", "v[0].inner.b"].iter().enumerate() {
        let src = format!(
            "{P}@unsafe fn main() -> I32 {{\n    let mut v: Vec<P> = Vec::new();\n    let r = &mut {place};\n    return 0;\n}}\n"
        );
        let name = format!("r{k}.ysu");
        std::fs::write(dir.join(&name), src).unwrap();
        let (code, log) = y(&dir, &[&name, "--emit-llvm"]);
        assert_eq!(code, Some(1), "{place}: {log}");
        assert!(log.contains("Line 9: a reference to a `Vec` element is refused"), "{place}: {log}");
    }
    // A field of a plain struct still has an address.
    let src = format!("{P}@unsafe fn main() -> I32 {{\n    let mut p = P {{ x: 1, inner: In {{ b: 2 }} }};\n    let r: &mut I32 = &mut p.x;\n    *r = 5;\n    print_int(p.x);\n    return 0;\n}}\n");
    prints(&dir, "plain", &src, "5");
}

#[test]
fn each_copy_of_a_generic_function_checks_its_own_array() {
    let dir = scratch("arrays");
    let src = |first: &str, second: &str| {
        format!(
            "@unsafe fn rd<S>(a: &S, i: I32) -> I32 {{ return a[i]; }}\n@unsafe fn main() -> I32 {{\n    let mut s: [I32; 4] = {{}};\n    \
             let mut b: [I32; 8] = {{}};\n    b[6] = 60;\n    s[1] = 1;\n    let six: I32 = 6;\n    let one: I32 = 1;\n    \
             print_int({first}); print(\" \");\n    print_int({second});\n    return 0;\n}}\n"
        )
    };
    prints(&dir, "valid", &src("rd(&b, six)", "rd(&s, one)"), "60 1");
    prints(&dir, "valid_too", &src("rd(&s, one)", "rd(&b, six)"), "1 60");
    for (name, a, b) in [("bad", "rd(&s, six)", "rd(&b, six)"), ("bad_too", "rd(&b, six)", "rd(&s, six)")] {
        for t in texts(&dir, name, &src(a, b)) {
            assert!(t.contains("index 6, array size 4"), "{name}: {t}");
        }
    }
}

/// Each program is refused with `want` in the message.
fn refused(dir: &Path, cases: &[(&str, &str)]) {
    for (src, want) in cases {
        std::fs::write(dir.join("r.ysu"), src).unwrap();
        let (code, log) = y(dir, &["r.ysu", "--emit-llvm"]);
        assert_eq!(code, Some(1), "{src}\n{log}");
        assert!(log.contains(want), "{src}\nwants: {want}\n{log}");
    }
}

#[test]
fn an_empty_literal_is_no_handle_and_no_reference() {
    let dir = scratch("empty");
    let main = |body: &str| format!("struct S {{ a: I32 }}\nstruct H {{ k: I32, r: &S }}\nfn g(v: Vec<I32>) -> I64 {{ return v.len(); }}\nfn main() -> I32 {{ {body} return 0; }}\n");
    let cases: Vec<(String, &str)> = [
        ("let mut v: Vec<I32> = {}; v.push(3);", "Line 4: `{}` is no `Vec<I32>`"),
        ("let m: HashMap<I32, I32> = {};", "Line 4: `{}` is no `HashMap<I32, I32>`"),
        ("let r: &S = {};", "Line 4: `{}` is no `&S`"),
        ("let f: fn(I32) -> I32 = {};", "Line 4: `{}` is no `fn(I32) -> I32`"),
        ("let h: H = {};", "Line 4: `{}` is no"),
        ("print_int(g({}));", "Line 4: `{}` is no `Vec<I32>`"),
    ]
    .map(|(b, w)| (main(b), w))
    .to_vec();
    refused(&dir, &cases.iter().map(|(s, w)| (s.as_str(), *w)).collect::<Vec<_>>());
    refused(
        &dir,
        &[(
            "fn f(x: I32) -> Vec<I32> {\n    if x > 0 { let v: Vec<I32> = Vec::new(); return v; }\n}\nfn main() -> I32 { let v: Vec<I32> = f(0); return 0; }\n",
            "`f` can reach its end without a `return`",
        )],
    );
    // The zero of a struct and of an array, as an argument and as a result.
    prints(
        &dir,
        "zeros",
        "struct S { z: U8, a: [I64; 2] }\nstruct Q { a: I32, b: I32 }\n\
         @unsafe fn arr(a: [I64; 2]) -> I64 { return a[1] + 1; }\n@unsafe fn q(s: Q) -> I32 { return s.b + 2; }\n\
         @unsafe fn zero() -> Q { return {}; }\n@unsafe fn mk() -> S { let mut s: S = S { z: 1, a: {} }; s.a[1] = 7; return s; }\n\
         @unsafe fn main() -> I32 { print_int(arr({})); print(\" \"); print_int(q({})); print(\" \"); let s: Q = zero(); print_int(s.a + 3); print(\" \"); print_int(mk().a[1]); return 0; }\n",
        "1 2 3 7",
    );
    // A function every path of which returns still compiles.
    prints(
        &dir,
        "all_paths",
        "@unsafe fn f(x: I32) -> Vec<I32> { let v: Vec<I32> = Vec::new(); if x > 0 { return v; } else { while true { return v; } } }\n\
         fn g(x: I32) -> Vec<I32> { let v: Vec<I32> = Vec::new(); if x > 0 { return v; } else { return v; } }\n\
         fn main() -> I32 { let v: Vec<I32> = f(0); let w: Vec<I32> = g(1); print_int(v.len() + w.len()); return 0; }\n",
        "0",
    );
}

#[test]
fn a_reference_to_a_local_stays_in_its_function() {
    let dir = scratch("locals");
    let s = "struct S { a: I32 }\nstruct H { r: &S }\nfn id(s: &S) -> &S { return s; }\n";
    let of = |f: &str| format!("{s}{f}\nfn main() -> I32 {{ return 0; }}\n");
    let cases = [
        "fn mk() -> &S { let s: S = S { a: 4 }; return &s; }",
        "fn mk(s: S) -> &S { return &s; }",
        "fn mk() -> &S { let s: S = S { a: 4 }; let r: &S = &s; return r; }",
        "fn mk() -> &S { let s: S = S { a: 4 }; return id(&s); }",
        "fn mk() -> H { let s: S = S { a: 4 }; let h: H = H { r: &s }; return h; }",
        "fn mk(h: &mut H) { let s: S = S { a: 4 }; h.r = &s; }",
    ]
    .map(of);
    refused(&dir, &cases.iter().map(|c| (c.as_str(), "Line 4: ")).collect::<Vec<_>>());
    prints(
        &dir,
        "own",
        &format!(
            "{s}fn part(h: H) -> &S {{ return h.r; }}\nfn main() -> I32 {{ let s: S = S {{ a: 1 }}; let t: S = S {{ a: 4 }}; let mut h: H = H {{ r: &s }}; \
             print_int(h.r.a); h.r = &t; let p: &mut H = &mut h; p.r = &t; print_int(h.r.a); let q: &S = part(h); print_int(q.a); print_int(id(&s).a); return 0; }}\n"
        ),
        "1441",
    );
}

#[test]
fn texts_compare_by_what_they_say() {
    let dir = scratch("texts");
    prints(
        &dir,
        "eq",
        "fn p(b: bool) { if b { print(\"T\"); } else { print(\"F\"); } }\n@unsafe fn by_ref(a: &String, b: &String) { p(ystr_eq_cstr(a, b)); }\n\
         @unsafe fn main() -> I32 { let mut s: String = \"ab\"; let mut t: String = \"ab\"; p(ystr_eq_cstr(s, \"ab\")); p(ystr_eq_cstr(s, \"ac\")); \
         p(ystr_eq_cstr(s, \"\")); p(ystr_eq_cstr(s, t)); p(ystr_eq_cstr(s, &t)); by_ref(&s, &t); return 0; }\n",
        "TFFTTT",
    );
    let main = |body: &str| format!("struct P {{ x: I32 }}\nenum Co {{ Red(I32), Gre }}\nfn main() -> I32 {{ {body} return 0; }}\n");
    let cases: Vec<(String, &str)> = [
        ("let s: String = \"ab\"; if s == \"ab\" { print_int(1); }", "Line 3: `==` on two `String` values: it would compare where the texts are stored"),
        ("let s: String = \"ab\"; if s != \"ab\" { print_int(1); }", "Line 3: `!=` on two `String` values"),
        ("let s: String = \"ab\"; match s { \"ab\" => print_int(1), _ => print_int(2) }", "Line 3: `match` on `String` would compare"),
        ("let a: Co = Co::Red(3); if a == Co::Red(4) { print_int(1); }", "Line 3: `==` on two `Co` values: it would compare the variants"),
        ("let a: Vec<I32> = Vec::new(); let b: Vec<I32> = Vec::new(); if a == b { print_int(1); }", "Line 3: `==` on two `Vec<I32>` values"),
        ("let a: P = P { x: 1 }; let b: P = a; if a == b { print_int(1); }", "Line 3: `==` on two `P` values: compare the fields"),
        ("let a: [I32; 2] = {}; let b: [I32; 2] = {}; if a == b { print_int(1); }", "Line 3: `==` on two `[I32; 2]` values: compare the elements"),
    ]
    .map(|(b, w)| (main(b), w))
    .to_vec();
    refused(&dir, &cases.iter().map(|(s, w)| (s.as_str(), *w)).collect::<Vec<_>>());
    // Against a variant that holds nothing, `==` says what it should.
    prints(
        &dir,
        "bare",
        "enum Co { Red(I32), Gre }\nenum Two { One, Other }\nfn main() -> I32 { let a: Co = Co::Gre; let b: Co = Co::Red(1); let c: Two = Two::One; let d: Two = Two::Other; \
         if a == Co::Gre { print_int(1); } if b != Co::Gre { print_int(2); } if c != d { print_int(3); } return 0; }\n",
        "123",
    );
}

#[test]
fn a_match_compares_whole_values() {
    let dir = scratch("match");
    let main = |body: &str| format!("fn p(x: I32) {{ print_int(x); }}\n{body}\n");
    prints(
        &dir,
        "literals",
        &main(
            "fn i(x: I32) { match x { -4 => p(1), -2147483648 => p(2), 7 => p(3), _ => p(9) } }\n\
             fn b(x: I8) { match x { -128 => p(1), 127 => p(3), _ => p(9) } }\n\
             fn l(x: I64) { match x { -9223372036854775808 => p(1), 5000000000 => p(3), _ => p(9) } }\n\
             fn d(x: F64) { match x { -1.5 => p(1), 0.1 => p(2), _ => p(9) } }\n\
             fn f(x: F32) { match x { 0.5 => p(1), 0.1 => p(2), _ => p(9) } }\n\
             fn c(x: char) { match x { 'a' => p(1), 'b' => p(2), _ => p(9) } }\n\
             fn main() -> I32 { i(-4); i(-2147483648); i(7); i(4); b(-128); b(5); let m: I64 = -9223372036854775808; l(m); l(5000000000); l(705032704); \
             d(-1.5); d(0.1); d(1.5); f(0.5); f(0.1); c('a'); c('z'); return 0; }",
        ),
        "1239191391291919",
    );
    let cases: Vec<(String, &str)> = [
        ("fn f(c: U8) { match c { 300 => p(1), _ => p(2) } }", "Line 2: `300` is outside `U8` (0 to 255), so this arm would never run"),
        ("fn f(c: U32) { match c { -1 => p(1), _ => p(2) } }", "Line 2: `-1` is outside `U32`"),
        ("fn f(c: I32) { match c { 4294967297 => p(1), _ => p(2) } }", "Line 2: `4294967297` is outside `I32`"),
        ("fn f(c: I32) { match c { 1.0 => p(1), _ => p(2) } }", "Line 2: `match` on `I32` takes integer literals"),
        ("fn f(c: I32) { match c { true => p(1), _ => p(2) } }", "Line 2: `match` on `I32` takes integer literals"),
        ("fn f(c: F64) { match c { 4 => p(1), _ => p(2) } }", "Line 2: `match` on `F64` takes literals with a point"),
        ("fn f(c: &I32) { match c { 4 => p(1), _ => p(2) } }", "Line 2: `match` on `&I32` takes a name or `_`"),
    ]
    .map(|(b, w)| (format!("{}fn main() -> I32 {{ return 0; }}\n", main(b)), w))
    .to_vec();
    refused(&dir, &cases.iter().map(|(s, w)| (s.as_str(), *w)).collect::<Vec<_>>());
}

#[test]
fn files_and_numbers_are_read_alike_natively_and_in_the_jit() {
    let dir = scratch("files");
    std::fs::write(dir.join("zero.bin"), b"ab\0cd\n").unwrap();
    std::fs::write(dir.join("big.txt"), vec![b'a'; 200_000]).unwrap();
    let mut src = "@unsafe fn size(path: String) { let t = yfile_read_to_string(path); print_int(ystr_len(t)); print(\" \"); }\n\
         @unsafe fn main() -> I32 { size(\"zero.bin\"); size(\"big.txt\"); size(\"missing\"); size(\".\"); \
         yfile_write(\"copy.bin\", yfile_read_to_string(\"zero.bin\"));\n"
        .to_string();
    for text in ["12abc", "  -7", "+5", "- 5", "", "99999999999999999999", "-9223372036854775808"] {
        src += &format!("    print_int(str_to_i64(\"{text}\")); print(\" \");\n");
    }
    src += "    return 0;\n}\n";
    prints(&dir, "sizes", &src, "6 200000 0 0 12 -7 5 0 0 9223372036854775807 -9223372036854775808");
    assert_eq!(std::fs::read(dir.join("copy.bin")).unwrap(), b"ab\0cd\n");
    if cfg!(target_os = "linux") {
        // Its length is 0 until it is read.
        prints(
            &dir,
            "proc",
            "@unsafe fn main() -> I32 { let t = yfile_read_to_string(\"/proc/version\"); if ystr_len(t) > 5 { print_int(1); } return 0; }\n",
            "1",
        );
    }
}

#[test]
fn an_import_has_the_form_the_manual_shows() {
    let dir = scratch("imports");
    std::fs::create_dir_all(dir.join("lib/deep")).unwrap();
    std::fs::write(dir.join("lib/a.ysu"), "fn one() -> I32 { return 1; }\n").unwrap();
    std::fs::write(dir.join("lib/deep/b.ysu"), "import lib::a;\nfn two() -> I32 { return one() + 1; }\n").unwrap();
    for (name, dots) in [("colons", "::"), ("dots", ".")] {
        let src = format!("import lib{dots}a;\nimport lib{dots}deep{dots}b;\nfn main() -> I32 {{ print_int(one()); print_int(two()); return 0; }}\n");
        prints(&dir, name, &src, "12");
    }
}

#[test]
fn a_constant_has_its_value_everywhere() {
    let dir = scratch("constants");
    prints(
        &dir,
        "uses",
        "const K: I32 = N * 2 + 1;\nconst N: I32 = 4;\nconst BIG: I64 = 5000000000;\nconst HALF: F64 = 0.5;\nstruct P { a: I32 }\n\
         impl P { fn more(p: P) -> I32 { return p.a + K; } }\nfn id<T>(x: T) -> T { return x; }\nfn own(N: I32) -> I32 { return N; }\n\
         @unsafe fn main() -> I32 {\n    let mut v: [I32; 10] = {}; v[K] = 3; let mut s: I32 = 0; for i in 0..N { s = s + i; }\n    \
         print_int(K); print(\" \"); print_int(BIG * 2); print(\" \"); print_int(v[K]); print(\" \"); print_int(s); print(\" \");\n    \
         print_int(P::more(P { a: 1 })); print(\" \"); print_int(id(BIG)); print(\" \"); print_int(own(6)); print(\" \");\n    \
         if HALF + HALF == 1.0 { print_int(1); }\n    let N: I32 = 7; print_int(N);\n    return 0;\n}\n",
        "9 10000000000 3 6 10 5000000000 6 17",
    );
    refused(
        &dir,
        &[
            ("const N: I32 = 4;\nfn main() -> I32 { N = 5; return 0; }\n", "Line 2: `N` is a constant (line 1): it cannot be changed."),
            ("const N: I32 = 4;\nfn f(x: &mut I32) { }\nfn main() -> I32 { f(&mut N); return 0; }\n", "Line 3: `N` is a constant (line 1)"),
            ("const N: I32 = K;\nconst K: I32 = N;\nfn main() -> I32 { return N; }\n", "constant `N`: its value needs the constant itself"),
            ("fn f() -> I32 { return 3; }\nconst N: I32 = f();\nfn main() -> I32 { return N; }\n", "Line 2: constant `N`: a constant's value is made of literals"),
            ("const N: I32 = 1.5;\nfn main() -> I32 { return N; }\n", "Line 1: Type mismatch in let assignment: `N` is declared `I32`"),
        ],
    );
    std::fs::write(dir.join("k.ysu"), "const N: I32 = 4321;\nkernel k(out: GlobalMemory<I32>) { let i: I32 = thread_idx_x(); out[i] = N; }\n").unwrap();
    let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(std::fs::read_to_string(dir.join("k.ptx")).unwrap().contains(", 4321;"));
}

#[test]
fn ypm_test_runs_the_tests() {
    if !verification::clang_host() {
        return;
    }
    let dir = scratch("ypm");
    for sub in ["src", "tests", "dep/src"] {
        std::fs::create_dir_all(dir.join(sub)).unwrap();
    }
    std::fs::write(dir.join("Ysu.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[dependencies]\ndep = { path = \"dep\" }\n").unwrap();
    std::fs::write(dir.join("src/lib.ysu"), "fn two() -> I32 { return 2; }\n").unwrap();
    std::fs::write(dir.join("dep/src/more.ysu"), "fn three() -> I32 { return 3; }\n").unwrap();
    let test = "import lib;\nimport more;\nfn main() -> I32 { if two() + three() == WANT { return 0; } return 1; }\n";
    std::fs::write(dir.join("tests/right.ysu"), test.replace("WANT", "5")).unwrap();
    let run = || {
        let out = Command::new(env!("CARGO_BIN_EXE_ypm")).arg("test").current_dir(&dir).output().expect("run ypm");
        (out.status.code(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
    };
    let (code, log) = run();
    assert!(code == Some(0) && log.contains("Test Results: 1 passed, 0 failed"), "{log}");
    // Compiles and says no: it was counted as passed.
    std::fs::write(dir.join("tests/wrong.ysu"), test.replace("WANT", "6")).unwrap();
    std::fs::write(dir.join("tests/broken.ysu"), "fn main() -> I32 { return nope; }\n").unwrap();
    let (code, log) = run();
    assert!(code == Some(1) && log.contains("Test Results: 1 passed, 2 failed"), "{log}");
    assert!(log.contains("Test wrong.ysu failed (exit status: 1)."), "{log}");
}

#[test]
fn a_missing_name_is_reported_with_its_line() {
    let dir = scratch("names");
    refused(
        &dir,
        &[
            ("\nstruct I32 { a: I32 }\n", "Line 2: Expected struct name, found `I32`, which is a word of the language"),
            ("\nenum I32 { X }\n", "Line 2: Expected enum name, found `I32`, which is a word of the language"),
            ("\nfn I32() {}\n", "Line 2: Expected fn name, found `I32`, which is a word of the language"),
            ("\nfn f(1) {}\n", "Line 2: Expected param name, found `1`"),
            ("\nkernel I32() {}\n", "Line 2: Expected kernel name, found `I32`, which is a word of the language"),
            ("fn f() {\n    type I32 = I64;\n}\n", "Line 2: Expected type alias name, found `I32`"),
            ("fn f() {\n    for I32 in 0..3 { }\n}\n", "Line 2: Expected loop variable, found `I32`, which is a word of the language"),
        ],
    );
}

#[cfg(feature = "zk")]
mod circuits {
    use super::*;

    /// The output wire of the `.wtns` Y writes for `src`, or its log.
    fn solve(dir: &Path, src: &str, inputs: &str) -> Result<u64, String> {
        std::fs::write(dir.join("c.ysu"), src).unwrap();
        std::fs::write(dir.join("in.json"), inputs).unwrap();
        let _ = std::fs::remove_file(dir.join("c.wtns"));
        let (_, log) = y(dir, &["c.ysu", "--target=r1cs", "--witness", "in.json"]);
        let b = std::fs::read(dir.join("c.wtns")).map_err(|_| log)?;
        let mut o = 12;
        loop {
            let id = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            let len = u64::from_le_bytes(b[o + 4..o + 12].try_into().unwrap()) as usize;
            if id == 2 {
                assert!(b[o + 12 + 40..o + 12 + 64].iter().all(|x| *x == 0), "the output is small");
                return Ok(u64::from_le_bytes(b[o + 44..o + 52].try_into().unwrap()));
            }
            o += 12 + len;
        }
    }

    /// Every value is read by its own scope: functions share names here on
    /// purpose, one side a constant and the other an input.
    #[test]
    fn functions_that_share_a_name_do_not_share_its_value() {
        let dir = scratch("names_zk");
        for (src, want) in [
            // The callee's parameter, the caller's constant.
            ("fn h(v: I32) -> I32 { return v + 1; } fn main(a: I32, b: I32) -> I32 { let v: I32 = 5; return h(a); }", 4),
            ("fn h(v: I32) -> I32 { return v + 1; } fn main(a: I32, b: I32) -> I32 { let v: I32 = 5; return h(a) + v; }", 9),
            // The callee's constant, the caller's variable.
            ("fn h(x: I32) -> I32 { let v: I32 = 9; return x + v; } fn main(a: I32, b: I32) -> I32 { let v: I32 = a + 1; let q: I32 = h(b); return v; }", 4),
            ("fn h(x: I32) -> I32 { let v: I32 = 9; return x + v; } fn main(a: I32, b: I32) -> I32 { let v: I32 = 5; let q: I32 = h(b); return v * 100 + q; }", 514),
            // Two calls of one function.
            ("fn g(x: I32) -> I32 { let v: I32 = (x + x) & 65535; if (x > 7) || (x > 3) { return v; } return 0; } fn main(a: I32, b: I32) -> I32 { return g(g(194)); }", 776),
            // Loops, and a loop variable's name used again.
            ("fn h(x: I32) -> I32 { let mut s: I32 = 0; for i in 0..3 { s = s + x; } return s; } fn main(a: I32, b: I32) -> I32 { let mut s: I32 = 1; for i in 0..2 { s = s + h(i) + i; } return s; }", 5),
            ("fn main(a: I32, b: I32) -> I32 { let mut r: I32 = 0; for i in 0..3 { r = r + 1; } let i: I32 = a; return i + r; }", 6),
            // A block's own variable.
            ("fn main(a: I32, b: I32) -> I32 { let v: I32 = a; if b == 5 { let v: I32 = 7; } return v; }", 3),
        ] {
            let src = src.replace("fn ", "@unsafe fn ").replace("} @unsafe", "}\n@unsafe") + "\n";
            let got = solve(&dir, &src, "{\"a\": \"3\", \"b\": \"5\"}");
            assert_eq!(got.as_ref().ok(), Some(&want), "{src}{got:?}");
        }
    }

    #[test]
    fn a_circuit_reads_a_constant() {
        let dir = scratch("constant_zk");
        let src = "const N: I32 = 4;\n@unsafe fn main(a: I32) -> I32 { let mut s: I32 = N; for i in 0..N { s = s + a; } return s; }\n";
        assert_eq!(solve(&dir, src, "{\"a\": \"3\"}"), Ok(16));
    }

    /// `c == a` computes whether they are equal; nothing requires it, so the
    /// prover still chooses `c`, which is the output here.
    #[test]
    fn a_comparison_does_not_check_a_hint() {
        let dir = scratch("hint");
        let src = |body: &str| {
            format!(
                "@zk_target(field = \"bn254\", scheme = \"r1cs\", opt_level = 1)\nmodule M {{\n    @zk_safe\n    fn main(a: Field, b: Field) -> Field {{\n        \
                 let mut c: Field = a;\n        @hint(outputs = [c]) {{ c = a * b; }}\n        {body}\n        return c;\n    }}\n}}\n"
            )
        };
        for body in ["", "let ok: bool = c == a;", "let ok: bool = a == c;", "if c == a { let d: Field = a; }"] {
            std::fs::write(dir.join("h.ysu"), src(body)).unwrap();
            let (code, log) = y(&dir, &["h.ysu", "--target=r1cs"]);
            assert_eq!(code, Some(1), "{body}: {log}");
            assert!(log.contains("Z0042"), "{body}: {log}");
        }
    }

    /// It printed the compiler's own tree of the expression.
    #[test]
    fn an_expression_no_circuit_has_is_shown_as_written() {
        let dir = scratch("refused_zk");
        let log = solve(&dir, "@unsafe fn main(a: I32) -> I32 {\n    return -(a + 1);\n}\n", "{\"a\": \"3\"}").unwrap_err();
        assert!(log.contains("`-(a + 1)` is unsupported in ZK backends. Line 2"), "{log}");
    }

    #[test]
    fn a_value_an_if_changed_has_bits() {
        let dir = scratch("witness");
        for (body, a, b, want) in [
            ("if a > b { v = 3; } return v & 127;", 5, 3, 3),
            ("if a > b { v = 3; } return v & 127;", 3, 5, 1),
            ("if a > b { v = a; } else { v = b; } return v / 2;", 9, 3, 4),
            ("if a > b { v = 3; } if v < 2 { return 8; } return 9;", 5, 3, 9),
            ("if a > b && b < 9 { v = 4; } return v & 127;", 5, 3, 4),
            ("if a > b && b < 9 { v = 4; } return v & 127;", 50, 30, 1),
            ("if a > b { if b > 1 && a < 9 { v = 4; } else { v = a; } } return v % 3;", 5, 3, 1),
            ("if a > b { return v & 127; } v = a * b; return v & 127;", 3, 5, 15),
        ] {
            let src = format!("@unsafe fn main(a: I32, b: I32) -> I32 {{ let mut v: I32 = 1; {body} }}\n");
            let got = solve(&dir, &src, &format!("{{\"a\": \"{a}\", \"b\": \"{b}\"}}"));
            assert_eq!(got.as_ref().ok(), Some(&want), "{src} a = {a}, b = {b}: {got:?}");
        }
    }

    #[test]
    fn a_field_can_start_at_a_number() {
        let dir = scratch("field");
        let src = "@unsafe fn main(a: Field, b: Field) -> Field { let mut acc: Field = 2; for i in 0..3 { acc = acc + a * b; } return acc; }\n";
        assert_eq!(solve(&dir, src, "{\"a\": \"5\", \"b\": \"3\"}"), Ok(47));
        // A type the program does not define is still no type for a number.
        let src = "@unsafe fn main(a: Field) -> Field { let mut acc: Feild = 2; return a; }\n";
        let log = solve(&dir, src, "{\"a\": \"5\"}").unwrap_err();
        assert!(log.contains("Type mismatch in let assignment"), "{log}");
    }

    #[test]
    fn a_program_is_one_circuit() {
        let dir = scratch("order");
        let lets: String = (0..8).map(|i| format!("let mut v{i}: I32 = {i}; ")).collect();
        let sets: String = (0..8).map(|i| format!("v{i} = a * {}; ", i + 2)).collect();
        let sum: Vec<String> = (0..8).map(|i| format!("v{i} * b")).collect();
        let src = format!("@unsafe fn main(a: I32, b: I32) -> I32 {{ {lets}if a > b {{ {sets}}} return {}; }}\n", sum.join(" + "));
        std::fs::write(dir.join("c.ysu"), src).unwrap();
        let mut first = None;
        for _ in 0..6 {
            let (code, log) = y(&dir, &["c.ysu", "--target=r1cs"]);
            assert_eq!(code, Some(0), "{log}");
            let bytes = std::fs::read(dir.join("c.r1cs")).unwrap();
            assert!(*first.get_or_insert_with(|| bytes.clone()) == bytes, "two compiles gave two circuits");
        }
    }
}

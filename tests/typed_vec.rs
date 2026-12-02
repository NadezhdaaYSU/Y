//! Typed vectors: `Vec<T>`, T an integer, float or bool, in the LLVM host
//! backend (2026-12-02).
//!
//! Before this, host code had no typed heap data: a `ptr` could not be
//! indexed (its element type unknown), a `GlobalMemory<T>` local lost its
//! element type, and `Vec` was the C runtime's untyped vector (`Vec_new`,
//! every push and read a call, the element a `void*`, `@unsafe` only). A
//! solver needs growable arrays in its inner loops, read at the speed of C.
//!
//! A typed vector is a pointer to a header `{ data, len, cap }` on the heap;
//! `push`, `pop`, `len`, `clear`, `reserve`, `free` and `v[i]` are emitted
//! inline. Every index is compared with the length when the program runs (one
//! unsigned compare) and one outside stops the program with the line, the
//! index and the length, so the vector is allowed in `@safe`. `free` releases
//! the elements and empties the header but keeps it, so a vector freed through
//! one handle and read through another stops at the check instead of reading
//! freed memory. A store to an element evaluates its value first: a value
//! that grows the vector moves its elements. A reference to an element is
//! refused (it would dangle once the vector grows), which is also what lets
//! the invariant prover treat a vector's methods as unable to change the
//! variables it tracks.
//!
//! These tests RUN the programs: each run-time stop next to an in-bounds
//! control, each refusal next to the accepted form.
use std::path::Path;
use std::process::Command;

#[path = "common/verification.rs"]
mod verification;

#[path = "common/pinned.rs"]
mod pinned;

fn y(path: &Path, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .arg(path)
        .args(args)
        .current_dir(path.parent().unwrap())
        .output()
        .expect("run Y");
    (out.status.success(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

fn source(tag: &str, src: &str) -> std::path::PathBuf {
    let dir = pinned::pinned_scratch(&format!("tvec_{tag}"), pinned::SM_PINNED);
    let path = dir.join(format!("{tag}.ysu"));
    std::fs::write(&path, src).unwrap();
    path
}

/// Build with the default backend and run: (exit code, stdout and stderr).
fn run(tag: &str, src: &str) -> (Option<i32>, String) {
    let path = source(tag, src);
    let bin = path.with_extension("bin");
    let (ok, out) = y(&path, &["-o", bin.to_str().unwrap()]);
    assert!(ok, "{tag} did not build: {out}");
    let r = Command::new(&bin).output().expect("run the program");
    (r.status.code(), format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr)))
}

/// The compiler's verdict on a program that must be refused: its messages.
fn refused(tag: &str, src: &str) -> String {
    let path = source(tag, src);
    let bin = path.with_extension("bin");
    let (ok, out) = y(&path, &["-o", bin.to_str().unwrap()]);
    assert!(!ok && !bin.exists(), "{tag} built, and must not: {out}");
    out
}

const BASICS: &str = "fn fill(v: &mut Vec<I32>, n: I32) {
    let mut i: I32 = 0;
    @invariant(i >= 0)
    while i < n {
        v.push(i * 3);
        i = i + 1;
    }
}

fn sum(v: &Vec<I32>) -> I64 {
    let mut s: I64 = 0;
    let mut i: I64 = 0;
    let n: I64 = v.len();
    @invariant(i >= 0)
    while i < n {
        s = s + (v[i] as I64);
        i = i + 1;
    }
    return s;
}

fn main() -> I32 {
    let mut v: Vec<I32> = Vec::new();
    fill(&mut v, 1000);
    print_int(v.len());
    println(\"\");
    print_int(sum(&v));
    println(\"\");
    v[5] = 100;
    v[6] += 7;
    print_int(v[5] as I64);
    println(\"\");
    print_int(v[6] as I64);
    println(\"\");
    let last: I32 = v.pop();
    print_int(last as I64);
    println(\"\");
    print_int(v.len());
    println(\"\");
    let mut u: Vec<U32> = Vec::new();
    u.push(4000000000);
    let big: U32 = u[0];
    print_int(big as I64);
    println(\"\");
    let mut f: Vec<F64> = Vec::new();
    f.reserve(2);
    f.push(1.5);
    f.push(2.25);
    print_int((f[0] * f[1] * 4.0) as I64);
    println(\"\");
    let mut b: Vec<bool> = Vec::new();
    b.push(true);
    b.push(false);
    if b[0] && !b[1] {
        println(\"bools\");
    }
    let mut c: Vec<I8> = Vec::new();
    c.push(0 - 100);
    print_int(c[0] as I64);
    println(\"\");
    v.clear();
    print_int(v.len());
    println(\"\");
    v.free();
    u.free();
    f.free();
    b.free();
    c.free();
    return 0;
}
";

/// Push, read, write, `+=`, pop, len, clear, reserve, a `&mut` and a `&`
/// parameter, and elements of several widths and signs, under strict mode
/// (no `@unsafe` anywhere): the values a reading of the program gives.
#[test]
fn a_typed_vector_holds_its_values() {
    if !verification::clang_host() {
        return;
    }
    let (code, out) = run("basics", BASICS);
    assert_eq!(code, Some(0), "{out}");
    let want = "1000\n1498500\n100\n25\n2997\n999\n4000000000\n13\nbools\n-100\n0\n";
    assert_eq!(out, want);
}

fn index_program(index: &str) -> String {
    format!(
        "@unsafe
fn get(n: I64) -> I64 {{
    return n;
}}

fn main() -> I32 {{
    let mut v: Vec<I32> = Vec::new();
    v.push(11);
    v.push(22);
    let k: I64 = get({index});
    print_int(v[k] as I64);
    println(\"\");
    return 0;
}}
"
    )
}

/// An index at the length, past it, or negative stops the program with the
/// line, the index and the length; the last element is read (the control).
#[test]
fn an_index_outside_stops_the_program() {
    if !verification::clang_host() {
        return;
    }
    let (code, out) = run("in", &index_program("1"));
    assert_eq!((code, out.as_str()), (Some(0), "22\n"));
    for (tag, k, shown) in [("at_len", "2", "2"), ("past", "1000000", "1000000"), ("negative", "0 - 1", "-1")] {
        let (code, out) = run(tag, &index_program(k));
        assert_eq!(code, Some(1), "{tag}: {out}");
        assert!(out.contains(&format!("Y: line 11: index {shown} is outside a Vec of length 2")), "{tag}: {out}");
    }
}

/// A store to an element is checked too, and `pop` of an empty vector stops.
#[test]
fn a_store_outside_and_an_empty_pop_stop_the_program() {
    if !verification::clang_host() {
        return;
    }
    let (code, out) = run(
        "store_past",
        "fn main() -> I32 {
    let mut v: Vec<I64> = Vec::new();
    v.push(1);
    let k: I32 = 1;
    v[k] = 5;
    return 0;
}
",
    );
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("Y: line 5: index 1 is outside a Vec of length 1"), "{out}");
    // A negative I32 index is sign-extended: -1, not 4294967295.
    let (code, out) = run(
        "store_negative",
        "fn main() -> I32 {
    let mut v: Vec<I64> = Vec::new();
    v.push(1);
    let k: I32 = 0 - 1;
    v[k] = 5;
    return 0;
}
",
    );
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("Y: line 5: index -1 is outside a Vec of length 1"), "{out}");
    let (code, out) = run(
        "empty_pop",
        "fn main() -> I32 {
    let mut v: Vec<U8> = Vec::new();
    v.push(9);
    let a: U8 = v.pop();
    print_int(a as I64);
    println(\"\");
    let b: U8 = v.pop();
    return 0;
}
",
    );
    assert_eq!(code, Some(1), "{out}");
    assert!(out.starts_with("9\n") && out.contains("Y: line 7: pop from an empty Vec"), "{out}");
}

/// A vector freed through another handle is empty, so reading it stops at
/// the index check instead of reading freed memory; freeing twice is
/// harmless, and a freed vector can be used again.
#[test]
fn a_freed_vector_is_empty_through_every_handle() {
    if !verification::clang_host() {
        return;
    }
    let src = "fn drop_it(v: &mut Vec<I32>) {
    v.free();
}

fn main() -> I32 {
    let mut v: Vec<I32> = Vec::new();
    v.push(7);
    drop_it(&mut v);
    v.free();
    print_int(v.len());
    println(\"\");
    v.push(8);
    print_int(v[0] as I64);
    println(\"\");
    v.free();
    print_int(v[0] as I64);
    return 0;
}
";
    let (code, out) = run("freed", src);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.starts_with("0\n8\n"), "{out}");
    assert!(out.contains("Y: line 16: index 0 is outside a Vec of length 0"), "{out}");
}

/// `v[i] = f(&mut v)` and `v[i] += f(&mut v)` with an `f` that grows the
/// vector (100,000 pushes: its elements move): the store goes to the moved
/// element, as the value is evaluated before the element's address.
#[test]
fn a_store_whose_value_grows_the_vector_lands_in_the_vector() {
    if !verification::clang_host() {
        return;
    }
    let src = "fn grow(v: &mut Vec<I32>) -> I32 {
    let mut i: I32 = 0;
    @invariant(i >= 0)
    while i < 100000 {
        v.push(i);
        i = i + 1;
    }
    return 42;
}

fn main() -> I32 {
    let mut v: Vec<I32> = Vec::new();
    v.push(1);
    v[0] = grow(&mut v);
    v[1] += grow(&mut v);
    print_int(v[0] as I64);
    println(\"\");
    print_int(v[1] as I64);
    println(\"\");
    print_int(v[100001] as I64);
    println(\"\");
    print_int(v.len());
    println(\"\");
    return 0;
}
";
    let (code, out) = run("grow_store", src);
    assert_eq!((code, out.as_str()), (Some(0), "42\n42\n0\n200001\n"));
    // The IR: the call to `grow` comes before the element's address.
    let path = source("grow_store_ir", src);
    let ll = path.with_extension("ll");
    let (ok, msg) = y(&path, &["--emit-llvm", "-o", ll.to_str().unwrap()]);
    assert!(ok, "{msg}");
    let ir = std::fs::read_to_string(&ll).unwrap();
    let main = &ir[ir.find("@ysu_main(").unwrap()..];
    let call = main.find("call i32 @grow(").unwrap();
    let store = main.find("store i32 %").unwrap();
    assert!(call < store, "the value is evaluated after the element's address");
}

/// What is refused, each next to the accepted form above: a reference to an
/// element, a push of the wrong type, a change through a shared reference
/// (while a `&mut` vector passed where `&` is expected is accepted),
/// `Vec::new()` without an element type, a method a vector does not have, a
/// float index.
#[test]
fn what_a_typed_vector_refuses() {
    for (tag, body, says) in [
        (
            "element_ref",
            "let mut v: Vec<I32> = Vec::new();\n    v.push(1);\n    let r: &mut I32 = &mut v[0];",
            "a reference to a `Vec` element is refused",
        ),
        ("wrong_push", "let mut v: Vec<I32> = Vec::new();\n    v.push(1.5);", "`v.push` takes a `I32`"),
        ("no_type", "let v = Vec::new();", "`Vec::new()` takes its element type from an annotation"),
        ("no_method", "let mut v: Vec<I32> = Vec::new();\n    v.sort();", "`Vec` has no method `sort`"),
        (
            "float_index",
            "let mut v: Vec<I32> = Vec::new();\n    v.push(1);\n    let f: F64 = 0.0;\n    let x: I32 = v[f];",
            "a `Vec` index must be an integer",
        ),
        ("arity", "let mut v: Vec<I32> = Vec::new();\n    v.push(1, 2);", "`v.push` takes 1 argument, not 2"),
    ] {
        let out = refused(tag, &format!("fn main() -> I32 {{\n    {body}\n    return 0;\n}}\n"));
        assert!(out.contains(says), "{tag}: {out}");
    }
    // The other way round is accepted: a `&mut` vector read through `&`.
    let (code, out) = run(
        "mut_as_shared",
        "fn first(v: &Vec<I32>) -> I32 {
    return v[0];
}

fn bump(v: &mut Vec<I32>) -> I32 {
    v[0] = v[0] + 1;
    return first(v);
}

fn main() -> I32 {
    let mut v: Vec<I32> = Vec::new();
    v.push(41);
    print_int(bump(&mut v) as I64);
    print_int(first(&mut v) as I64);
    return 0;
}
",
    );
    assert_eq!((code, out.as_str()), (Some(0), "4242"));
    let out = refused(
        "shared_push",
        "fn add(v: &Vec<I32>) {
    v.push(3);
}

fn main() -> I32 {
    let mut v: Vec<I32> = Vec::new();
    add(&v);
    return 0;
}
",
    );
    assert!(out.contains("`v.push` changes the vector, and `v` is a shared reference"), "{out}");
}

/// The invariant prover accepts loops that push to and index a vector (they
/// change only the vector's own memory), and still refuses one whose
/// invariant a vector cannot make true: the control that the exemption does
/// not switch the prover off.
#[test]
fn the_invariant_prover_sees_through_a_vector_only() {
    if !verification::clang_host() {
        return;
    }
    let ok = "fn main() -> I32 {
    let mut v: Vec<I64> = Vec::new();
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < 10 {
        v.push(i);
        v[i] = v[i] + 1;
        i = i + 1;
    }
    print_int(v[9]);
    return 0;
}
";
    let (code, out) = run("prover_ok", ok);
    assert_eq!((code, out.as_str()), (Some(0), "10"));
    // A vector handed on in the loop: a `&mut Vec` parameter passed as it is
    // (`bump(v, i)`) and a local one by `&mut`.
    let handed = "fn bump(v: &mut Vec<I64>, k: I64) {
    v[k] = v[k] + 1;
}

fn run(v: &mut Vec<I64>) {
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < 10 {
        v.push(i);
        bump(v, i);
        i = i + 1;
    }
}

fn main() -> I32 {
    let mut w: Vec<I64> = Vec::new();
    run(&mut w);
    let mut j: I64 = 0;
    @invariant(j >= 0)
    while j < 10 {
        bump(&mut w, j);
        j = j + 1;
    }
    print_int(w[9]);
    return 0;
}
";
    let (code, out) = run("prover_handed", handed);
    assert_eq!((code, out.as_str()), (Some(0), "11"));
    let bad = ok.replace("i = i + 1;", "i = i - 1;").replace("while i < 10", "while i < 10 && i > 0 - 5");
    let out = refused("prover_bad", &bad);
    assert!(out.contains("Invariant `(i >= 0)` is not preserved by the loop body"), "{out}");
}

/// The prover models a typed vector's length and elements: each `v.len()`
/// and `v[i]` it encodes is a fresh unknown of its type (a length 0 to
/// 2^63 - 1), so `while i < v.len()` and an element read in a condition are
/// provable, and a call taking `&mut v` keeps the caller's range facts (a
/// vector reaches no variable). The control: nothing more is assumed about a
/// length, so `v.len() >= 1` after two pushes is NOT provable.
#[test]
fn the_prover_models_a_length_and_an_element() {
    if !verification::clang_host() {
        return;
    }
    let src = "fn sum(v: &Vec<I32>) -> I64 {
    let mut s: I64 = 0;
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < v.len() {
        s = s + (v[i] as I64);
        i = i + 1;
    }
    return s;
}

fn first_zero(v: &Vec<I32>, n: I64) -> I64 {
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < n && v[i] != 0 {
        i = i + 1;
    }
    return i;
}

fn add(v: &mut Vec<I32>, x: I32) {
    v.push(x);
}

fn main() -> I32 {
    let rounds: I64 = 5;
    let mut v: Vec<I32> = Vec::new();
    let mut r: I64 = 1;
    @invariant(r >= 1)
    while r <= rounds {
        add(&mut v, (r * 10) as I32);
        r = r + 1;
    }
    v.push(0);
    print_int(sum(&v));
    println(\"\");
    print_int(first_zero(&v, v.len()));
    println(\"\");
    let mut left: I64 = v.len();
    @invariant(left >= 0)
    while left > 0 {
        left = left - 1;
    }
    print_int(left);
    println(\"\");
    return 0;
}
";
    let (code, out) = run("prover_len", src);
    assert_eq!((code, out.as_str()), (Some(0), "150\n5\n0\n"));
    let out = refused(
        "prover_len_unknown",
        "fn main() -> I32 {
    let mut v: Vec<I32> = Vec::new();
    v.push(1);
    v.push(2);
    let mut k: I64 = 0;
    @invariant(v.len() >= 1)
    while k < 3 {
        k = k + 1;
    }
    return 0;
}
",
    );
    assert!(out.contains("may not hold on loop entry"), "{out}");
}

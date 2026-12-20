//! The LLVM backend reads a field of a value that is in no variable, and an
//! enum's `tag`, in every form the type checker accepts, or refuses the form
//! by name.
//!
//! Before 2026-12-20 the backend wrote IR clang refused for `e.tag` of an
//! enum with no payload (a `getelementptr` into `%E`, a type never defined:
//! such an enum is stored as its `i32` tag), for a field of a struct literal
//! or of a call's result (it took the address of a value that has none), and
//! for a field of a call returning a reference (it loaded the reference once
//! more, as if the call were a variable holding it). The type checker
//! accepted all of them. Each now runs natively at -O0 and -O2 and under
//! `--jit` (the same IR) with the values worked out by hand below; an enum
//! payload read from a call's result by value has no address and is refused
//! by name, while the same read through a `let` runs.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::path::Path;
use std::process::{Command, Output};

#[path = "common/pinned.rs"]
mod pinned;

const PROGRAM: &str = r#"
enum E { A, B, C }
enum F { X(I32), Y }
struct Q { a: U32, b: U32 }
struct P { lo: U32, q: Q }
fn mkq() -> P { return P { lo: 1, q: Q { a: 5, b: 7 } }; }
fn mkf() -> F { return F::Y; }
fn mke() -> E { return E::C; }
fn tag_of(e: &E) -> I32 { return e.tag; }
fn mkr(p: &P) -> &P { return p; }
fn er(e: &E) -> &E { return e; }
fn fr(f: &F) -> &F { return f; }
fn main() -> I32 {
    let e = E::C;
    let b = E::B;
    let f = F::X(3);
    let p = P { lo: 9, q: Q { a: 4, b: 6 } };
    println("<<");
    print_int(e.tag); println("");
    print_int(b.tag); println("");
    print_int(f.tag); println("");
    print_int(tag_of(&e)); println("");
    print_int(P { lo: 1, q: Q { a: 5, b: 7 } }.q.b as I32); println("");
    print_int(P { lo: 8, q: Q { a: 5, b: 7 } }.lo as I32 + 1); println("");
    print_int(mkq().q.a as I32); println("");
    print_int(mkq().lo as I32); println("");
    print_int(mkf().tag); println("");
    print_int(mke().tag); println("");
    print_int(mkr(&p).lo as I32); println("");
    print_int(mkr(&p).q.b as I32); println("");
    print_int(er(&b).tag); println("");
    print_int(fr(&f).tag); println("");
    print_int(fr(&f).data.X._0 as I32); println("");
    println(">>");
    return mke().tag + P { lo: 40, q: Q { a: 0, b: 0 } }.lo as I32;
}
"#;

/// e.tag, b.tag, f.tag, tag_of(&e), the literal's q.b, its lo + 1, mkq().q.a,
/// mkq().lo, mkf().tag (F::Y), mke().tag (E::C), mkr(&p).lo, mkr(&p).q.b,
/// er(&b).tag, fr(&f).tag (F::X), fr(&f).data.X._0.
const EXPECTED: &str = "<<\n2\n1\n0\n2\n7\n9\n5\n1\n1\n2\n9\n6\n1\n0\n3\n>>\n";
/// mke().tag + 40.
const EXIT: i32 = 42;

fn y(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_Y"))
        .current_dir(dir)
        .args(args)
        .output()
        .expect("run Y")
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

#[test]
fn fields_of_values_and_enum_tags_run_natively_and_under_the_jit() {
    let dir = pinned::pinned_scratch("llvm_fields_of_values", pinned::SM_PINNED);
    std::fs::write(dir.join("fields.ysu"), PROGRAM).unwrap();
    for level in ["-O0", "-O2"] {
        let exe = format!("fields{level}");
        let _ = std::fs::remove_file(dir.join(&exe));
        let out = y(&dir, &["fields.ysu", level, "-o", &exe]);
        assert!(out.status.success(), "{level}: not built:\n{}", text(&out));
        let run = Command::new(dir.join(&exe)).output().expect("run the program");
        assert_eq!(String::from_utf8_lossy(&run.stdout), EXPECTED, "{level}: wrong values");
        assert_eq!(run.status.code(), Some(EXIT), "{level}: wrong exit status");
    }
    let out = y(&dir, &["fields.ysu", "--jit"]);
    assert!(
        String::from_utf8_lossy(&out.stdout).contains(EXPECTED),
        "--jit: wrong values:\n{}",
        text(&out)
    );
    assert_eq!(out.status.code(), Some(EXIT), "--jit: wrong exit status:\n{}", text(&out));
}

/// An enum payload read from a call's result by value: refused by name, on
/// both host paths; its twin through a `let` runs.
#[test]
fn a_payload_read_from_a_value_is_refused_by_name_and_its_let_twin_runs() {
    let dir = pinned::pinned_scratch("llvm_fields_of_values_refused", pinned::SM_PINNED);
    let program = |body: &str| {
        format!(
            "enum F {{ X(I32), Y }}\nfn mkf() -> F {{ return F::X(3); }}\n\
             fn main() -> I32 {{\n{body}\n}}\n"
        )
    };
    std::fs::write(dir.join("refused.ysu"), program("    let a: I64 = mkf().data.X._0;\n    return a as I32;")).unwrap();
    std::fs::write(
        dir.join("twin.ysu"),
        program("    let g = mkf();\n    let a: I64 = g.data.X._0;\n    return a as I32;"),
    )
    .unwrap();
    let refusal = "[LLVM host backend] `._0` of a value that is not in a variable cannot be read; bind the value to a `let` first";
    let _ = std::fs::remove_file(dir.join("refused"));
    for args in [&["refused.ysu", "-o", "refused"][..], &["refused.ysu", "--jit"][..]] {
        let out = y(&dir, args);
        assert!(!out.status.success(), "{args:?} was not refused:\n{}", text(&out));
        assert!(text(&out).contains(refusal), "{args:?}: not refused by name:\n{}", text(&out));
        assert!(!text(&out).contains("error: '%"), "{args:?}: IR reached clang:\n{}", text(&out));
    }
    assert!(!dir.join("refused").exists(), "an executable was written");

    let out = y(&dir, &["twin.ysu", "-o", "twin"]);
    assert!(out.status.success(), "the twin was not built:\n{}", text(&out));
    let run = Command::new(dir.join("twin")).output().expect("run the twin");
    assert_eq!(run.status.code(), Some(3), "the twin read the wrong payload");
    let out = y(&dir, &["twin.ysu", "--jit"]);
    assert_eq!(out.status.code(), Some(3), "the twin under --jit:\n{}", text(&out));
}

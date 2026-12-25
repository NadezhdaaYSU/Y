//! A reference to a scalar is taken only where a reference to that very type
//! is expected.
//!
//! Integers of different types convert as values, and the checker applied
//! that rule behind a reference too: `set(&mut y)` with `y: I32` was accepted
//! for `p: &mut I64`. The callee stores the width it declares, so the call
//! wrote eight bytes over a four-byte variable. In a strict `main` at -O0 it
//! set the neighbouring variable to -1; at -O2 clang, seeing undefined
//! behaviour, dropped the store.
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

fn y(tag: &str, src: &str) -> (bool, String) {
    let dir = pinned::pinned_scratch(&format!("refwidth_{tag}"), pinned::SM_PINNED);
    std::fs::write(dir.join("p.ysu"), src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .args(["p.ysu", "--emit-llvm"])
        .current_dir(&dir)
        .output()
        .expect("run Y");
    (out.status.success(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

fn program(param: &str, local: &str, borrow: &str) -> String {
    format!(
        "@unsafe\nfn f(p: {param}) -> I64 {{ let q: I64 = *p as I64; return q; }}\n\n\
         fn main() -> I32 {{\n    let x: {local} = 5;\n    print_int(f({borrow}x));\n    return 0;\n}}\n"
    )
}

#[test]
fn a_reference_to_another_integer_type_is_refused() {
    for (k, (param, local, borrow)) in [
        ("&mut I64", "I32", "&mut "),
        ("&I64", "I8", "&"),
        ("&mut I32", "U32", "&mut "),
        ("&U8", "I64", "&"),
        ("&I32", "I64", "&mut "),
    ]
    .into_iter()
    .enumerate()
    {
        let (ok, out) = y(&format!("bad{k}"), &program(param, local, borrow));
        assert!(!ok && out.contains("argument 1 mismatch"), "{param} took {borrow}{local}:\n{out}");
    }
}

#[test]
fn a_binding_of_another_width_is_refused_too() {
    let src = "@unsafe\nfn main() -> I32 {\n    let y: I32 = 6;\n    let r: &mut I64 = &mut y;\n    *r = 1;\n    return y;\n}\n";
    let (ok, out) = y("let", src);
    assert!(!ok && out.contains("Type mismatch in let assignment"), "{out}");
}

#[test]
fn the_same_type_and_a_mutable_reference_for_a_shared_one_still_pass() {
    for (k, (param, local, borrow)) in
        [("&mut I64", "I64", "&mut "), ("&I8", "I8", "&"), ("&U32", "U32", "&mut ")].into_iter().enumerate()
    {
        let (ok, out) = y(&format!("good{k}"), &program(param, local, borrow));
        assert!(ok, "{param} refused {borrow}{local}:\n{out}");
    }
}

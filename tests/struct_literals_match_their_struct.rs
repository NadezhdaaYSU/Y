//! A struct literal gives every field of its struct once, by name, with a
//! value of the field's kind.
//!
//! Nothing checked this. `P { a: 1, c: 7 }` for `struct P { a: I32, b: I64, }`
//! compiled in strict mode: the LLVM backend stored the unknown field in the
//! FIRST one (`p.a` printed 7) and left `b` unset, so reading it printed
//! whatever was there (0 at -O0, an address at -O2). A field given twice kept
//! the last value, and `true` or `1.5` went into an `I32`.
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

fn y(tag: &str, literal: &str) -> (bool, String) {
    let dir = pinned::pinned_scratch(&format!("structlit_{tag}"), pinned::SM_PINNED);
    let src = format!(
        "struct P {{ a: I32, b: I64, f: F32, }}\n\nfn main() -> I32 {{\n    let k: I16 = 3;\n    let p: P = {literal};\n    print_int(p.b);\n    return p.a;\n}}\n"
    );
    std::fs::write(dir.join("p.ysu"), src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .args(["p.ysu", "--emit-llvm"])
        .current_dir(&dir)
        .output()
        .expect("run Y");
    (out.status.success(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

#[test]
fn a_literal_that_does_not_match_is_refused_by_name() {
    for (tag, literal, says) in [
        ("missing", "P { a: 1, f: 1.0 }", "gives no value for `b`"),
        ("missing2", "P { a: 1 }", "gives no value for `b`, `f`"),
        ("unknown", "P { a: 1, b: 2, f: 1.0, c: 7 }", "struct `P` has no field `c`"),
        ("twice", "P { a: 1, a: 2, b: 2, f: 1.0 }", "gives field `a` twice"),
        ("bool", "P { a: true, b: 2, f: 1.0 }", "field `a` of `P` mismatch"),
        ("float", "P { a: 1.5, b: 2, f: 1.0 }", "field `a` of `P` mismatch"),
    ] {
        let (ok, out) = y(tag, literal);
        assert!(!ok && out.contains(says), "{literal}:\n{out}");
    }
}

#[test]
fn a_matching_literal_in_any_order_still_compiles() {
    for (tag, literal) in [
        ("ordered", "P { a: 1, b: 2, f: 1.5 }"),
        ("reordered", "P { f: 2, b: k, a: k }"),
        ("zero", "{}"),
    ] {
        let (ok, out) = y(tag, literal);
        assert!(ok, "{literal}:\n{out}");
    }
}

//! A `for` header takes an expression in each place, as the manual's grammar
//! says: `for_stmt = "for" IDENT "in" Expr ".." Expr [ "step" Expr ] Block`.
//!
//! The parser read a primary expression, so `0..n - 1`, `0..v.len()` and
//! `-3..3` were syntax errors ("Expected '{' to begin block") and needed
//! parentheses or a `let` before the loop.
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

#[test]
fn each_place_of_the_header_is_an_expression() {
    let src = "@unsafe\nfn main() -> I32 {\n    let n: I32 = 5;\n    let mut v: Vec<I32> = Vec::new();\n    v.push(1); v.push(2);\n\
        for i in 0..n - 1 { print_int(i); print(\" \"); }\n    println(\"\");\n\
        for i in n - 7..n - 3 step 1 + 1 { print_int(i); print(\" \"); }\n    println(\"\");\n\
        for i in -3..3 step 2 { print_int(i); print(\" \"); }\n    println(\"\");\n\
        for i in 0..v.len() { print_int(v[i]); print(\" \"); }\n    println(\"\");\n\
        for i in 0..n { }\n    return 0;\n}\n";
    let dir = pinned::pinned_scratch("for_header_expr", pinned::SM_PINNED);
    std::fs::write(dir.join("p.ysu"), src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .args(["p.ysu", "-o", "prog"])
        .current_dir(&dir)
        .output()
        .expect("run Y");
    assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let ran = Command::new(dir.join("prog")).current_dir(&dir).output().expect("run the program");
    assert_eq!(String::from_utf8_lossy(&ran.stdout), "0 1 2 3 \n-2 0 \n-3 -1 1 \n1 2 \n");
}

#[test]
fn a_strict_index_is_still_proved_from_the_header() {
    let dir = pinned::pinned_scratch("for_header_strict", pinned::SM_PINNED);
    let src = |end: &str| {
        format!(
            "fn main() -> I32 {{\n    let mut a: [I32; 4] = {{}};\n    let mut s: I64 = 0;\n    @invariant(s >= 0)\n    for i in 0..{end} {{ a[i] = 1; }}\n    return 0;\n}}\n"
        )
    };
    for (end, fits) in [("2 + 2", true), ("2 + 3", false)] {
        std::fs::write(dir.join("p.ysu"), src(end)).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_Y"))
            .args(["p.ysu", "--emit-llvm"])
            .current_dir(&dir)
            .output()
            .expect("run Y");
        assert_eq!(out.status.success(), fits, "0..{end}: {}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    }
}

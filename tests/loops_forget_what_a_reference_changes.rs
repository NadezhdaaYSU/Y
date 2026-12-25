//! What a loop's body is checked under holds in every iteration.
//!
//! Before a body is checked, the ranges of the variables it assigns are
//! dropped. A write through a reference was not seen as one, so
//! `v[i] = 7; bump(&mut i);` was checked with the `i` from before the loop,
//! "proved" inside the array, and wrote past its end with no run-time check.
//!
//! A `let` with `@bounds` loses its range when the loop assigns it, and the
//! check of the assignment went with it: a strict program could put 100 in a
//! `@bounds(0, 3)` variable. A value whose range is not known in the loop
//! (`acc += 3`) still passes.
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

fn build(tag: &str, src: &str) -> (std::path::PathBuf, bool, String) {
    let dir = pinned::pinned_scratch(&format!("loop_alias_{tag}"), pinned::SM_PINNED);
    std::fs::write(dir.join("p.ysu"), src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .args(["p.ysu", "-o", "prog"])
        .current_dir(&dir)
        .output()
        .expect("run Y");
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (dir, out.status.success(), said)
}

fn run(tag: &str, src: &str) -> (Option<i32>, String) {
    let (dir, ok, said) = build(tag, src);
    assert!(ok, "{said}");
    let ran = Command::new(dir.join("prog")).current_dir(&dir).output().expect("run the program");
    (ran.status.code(), String::from_utf8_lossy(&ran.stdout).into_owned() + &String::from_utf8_lossy(&ran.stderr))
}

const BUMP: &str = "@unsafe\nfn bump(p: &mut I32) { *p = *p + 1; }\n\n";

#[test]
fn an_index_a_call_moves_through_a_reference_is_checked() {
    for (tag, head) in [("while", "while k < 60 {\n        k = k + 1;"), ("for", "for k in 0..60 {")] {
        let src = format!(
            "{BUMP}@unsafe\nfn main() -> I32 {{\n    let mut v: [I32; 4] = {{}};\n    let mut i: I32 = 0;\n    let mut k: I32 = 0;\n    {head}\n        v[i] = 7;\n        bump(&mut i);\n    }}\n    return 0;\n}}\n"
        );
        let (code, said) = run(tag, &src);
        assert_eq!(code, Some(1), "{tag}: {said}");
        assert!(said.contains("Index out of bounds panic: index 4, array size 4"), "{tag}: {said}");
    }
}

#[test]
fn an_index_moved_through_a_saved_reference_is_checked() {
    let src = "@unsafe\nfn main() -> I32 {\n    let mut v: [I32; 4] = {};\n    let mut i: I32 = 0;\n    let r: &mut I32 = &mut i;\n    let mut k: I32 = 0;\n    while k < 60 {\n        k = k + 1;\n        v[i] = 7;\n        *r = *r + 1;\n    }\n    return 0;\n}\n";
    let (code, said) = run("saved", src);
    assert_eq!(code, Some(1), "{said}");
    assert!(said.contains("Index out of bounds panic"), "{said}");
}

#[test]
fn a_bounded_variable_cannot_leave_its_range_in_a_loop() {
    for (tag, head) in [
        ("while", "@invariant(k >= 0)\n    while k < 10 {\n        k = k + 1;"),
        ("for", "@invariant(k >= 0)\n    for j in 0..10 {"),
    ] {
        let src = |value: &str| {
            format!(
                "fn main() -> I32 {{\n    @bounds(0, 3)\n    let mut i: I32 = 0;\n    let mut k: I32 = 0;\n    {head}\n        i = {value};\n    }}\n    print_int(i);\n    return 0;\n}}\n"
            )
        };
        let (_, ok, said) = build(&format!("{tag}_out"), &src("100"));
        assert!(!ok && said.contains("exceeds declared bounds [0, 3] of `i`"), "{tag}: {said}");
        for (k, value) in ["2", "i + 1"].into_iter().enumerate() {
            let (_, ok, said) = build(&format!("{tag}_in{k}"), &src(value));
            assert!(ok, "{tag}: {said}");
        }
    }
}

//! A struct literal's field takes its value as a `let` of the field's type
//! does: a narrower value widens by its OWN signedness (manual 20.1, rule 4).
//!
//! Before the fix `S { a: u }` with `u: U16 = 65535` and `a: I64` stored -1:
//! the LLVM backend widened every struct literal field as if it were signed,
//! where a `let`, an assignment, an argument, an array element, a vector's
//! `push` and an enum payload all widened the same value to 65535.
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

const PROGRAM: &str = r#"
struct Inner { n: I64, }
struct S { a: I64, b: U32, c: I32, d: U64, i: Inner, }

fn main() -> I32 {
    let u: U16 = 65535;
    let w: U32 = 4294967295;
    let b: U8 = 200;
    let s: S = S { a: u, b: b, c: b | 128, d: w, i: Inner { n: w } };
    print_int(s.a); println("");
    print_int(s.b); println("");
    print_int(s.c); println("");
    print_int(s.d as I64); println("");
    print_int(s.i.n); println("");
    let m: I8 = -1;
    let t: S = S { a: m, b: 0, c: m, d: 0, i: Inner { n: m } };
    print_int(t.a); println("");
    print_int(t.c); println("");
    print_int(t.i.n); println("");
    return 0;
}
"#;

#[test]
fn a_struct_literal_widens_by_the_values_own_signedness() {
    if !verification::clang_host() {
        return;
    }
    let dir = pinned::pinned_scratch("struct_widening", pinned::SM_PINNED);
    let path = dir.join("p.ysu");
    std::fs::write(&path, PROGRAM).unwrap();
    for opt in ["-O0", "-O2"] {
        let bin = dir.join(format!("p{opt}"));
        let out = Command::new(env!("CARGO_BIN_EXE_Y"))
            .args([opt, "p.ysu", "-o"])
            .arg(&bin)
            .current_dir(&dir)
            .output()
            .expect("run Y");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
        let run = Command::new(&bin).output().expect("run the program");
        let got: Vec<String> = String::from_utf8_lossy(&run.stdout).lines().map(str::to_string).collect();
        assert_eq!(got, ["65535", "200", "200", "4294967295", "4294967295", "-1", "-1", "-1"], "{opt}");
    }
}

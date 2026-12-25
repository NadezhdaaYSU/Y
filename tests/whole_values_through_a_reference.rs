//! `*p` where `p` is a reference to an array or a vector.
//!
//! The LLVM backend keeps no length for the array behind a reference, and it
//! read one element: `*p = *q` over `[I32; 2]` copied the first element and
//! left the second, and `(*v).len()` answered 0 for a vector of one. It is
//! refused by name now; what the message says to write works.
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

fn build(tag: &str, src: &str) -> (std::path::PathBuf, bool, String) {
    let dir = pinned::pinned_scratch(&format!("whole_ref_{tag}"), pinned::SM_PINNED);
    std::fs::write(dir.join("p.ysu"), src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .args(["p.ysu", "-o", "prog"])
        .current_dir(&dir)
        .output()
        .expect("run Y");
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (dir, out.status.success(), said)
}

#[test]
fn a_whole_array_or_vector_is_refused_by_name() {
    for (k, (sig, body, what)) in [
        ("p: &mut [I32; 2], q: &[I32; 2]", "*p = *q; return 0;", "array"),
        ("p: &mut [I32; 2], q: &[I32; 2]", "let t: [I32; 2] = *q; return t[1];", "array"),
        ("p: &mut [I32; 2], q: &[I32; 2]", "return (*q)[1];", "array"),
        ("p: &Vec<I32>, q: &Vec<I32>", "let w: Vec<I32> = *p; return w[0];", "vector"),
        ("p: &Vec<I32>, q: &Vec<I32>", "let n: I64 = (*p).len(); return n as I32;", "vector"),
    ]
    .into_iter()
    .enumerate()
    {
        let src = format!("@unsafe\nfn f({sig}) -> I32 {{ {body} }}\n\nfn main() -> I32 {{ return 0; }}\n");
        let (_, ok, said) = build(&format!("no{k}"), &src);
        assert!(!ok && said.contains(&format!("line 2: `*` reads a whole {what} through a reference")), "{body}:\n{said}");
    }
}

#[test]
fn elements_methods_scalars_and_structs_still_work() {
    let src = "struct S { a: I32, b: I64, }\n\n\
        @unsafe\nfn f(p: &mut [I32; 2], q: &[I32; 2], v: &Vec<I32>, s: &mut S, t: &S, x: &I32) -> I64 {\n\
        for i in 0..2 { p[i] = q[i]; }\n    *s = *t;\n    return v.len() * 1000 + (*x as I64);\n}\n\n\
        @unsafe\nfn main() -> I32 {\n    let mut a: [I32; 2] = {};\n    let mut b: [I32; 2] = {};\n    b[0] = 3; b[1] = 4;\n\
        let mut v: Vec<I32> = Vec::new();\n    v.push(1);\n\
        let mut s: S = S { a: 1, b: 2 };\n    let t: S = S { a: 5, b: 6 };\n    let x: I32 = 42;\n\
        print_int(f(&mut a, &b, &v, &mut s, &t, &x)); println(\"\");\n    print_int(a[0] * 10 + a[1]); println(\"\");\n    print_int(s.a * 10 + s.b); println(\"\");\n    return 0;\n}\n";
    let (dir, ok, said) = build("yes", src);
    assert!(ok, "{said}");
    let ran = Command::new(dir.join("prog")).current_dir(&dir).output().expect("run the program");
    assert_eq!(String::from_utf8_lossy(&ran.stdout), "1042\n34\n56\n");
}

//! A temporary's stack slot is taken once per call, not once per iteration.
//!
//! The LLVM backend put `let`s in the entry block but wrote the `alloca` of
//! every temporary - a struct copied by `t = s`, a struct-returning call's
//! result, an enum constructor, a `match` arm's binding - where the body used
//! it. An `alloca` in a loop takes new stack in every iteration and gives it
//! back when the function returns, so `t = s` on a 328-byte struct ended the
//! program with a SIGSEGV after about 25,000 iterations, at -O2 as well.
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

const PROGRAM: &str = r#"
struct S { a: I64, v: [I64; 40], }
enum E { A(I64), B(I32), }

@unsafe
fn bump(s: &mut S, k: I64) { s.a = s.a + k; s.v[3] = s.v[3] + s.a % 7; }

@unsafe
fn mk(k: I64) -> S { let r: S = S { a: k, v: {} }; bump(&mut r, k); return r; }

@unsafe
fn add(p: &mut I64, x: I64) { *p = *p + x; }

@unsafe
fn main() -> I32 {
    let c: I64 = 0;
    let i: I32 = 0;
    let s: S = S { a: 1, v: {} };
    let t: S = S { a: 1, v: {} };
    while i < 300000 {
        s.v[i % 40] = c;
        t = s;
        c = c + t.v[(i * 7) % 40] % 5 + 1;
        let m: S = mk(c);
        c = c + m.v[3] % 3;
        i = i + 1;
    }
    print_int(c); println("");
    let n: I64 = 0;
    let j: I32 = 0;
    while j < 2000000 {
        let e: E = E::A(j);
        match e {
            E::A(x) => add(&mut n, x % 3),
            E::B(y) => add(&mut n, 0),
        }
        j = j + 1;
    }
    print_int(n); println("");
    return 0;
}
"#;

/// The same arithmetic in Rust.
fn expected() -> Vec<String> {
    let mk = |k: i64| {
        let a = k + k;
        a % 7
    };
    let (mut c, mut v) = (0i64, [0i64; 40]);
    for i in 0..300000usize {
        v[i % 40] = c;
        c = c + v[(i * 7) % 40] % 5 + 1;
        c += mk(c) % 3;
    }
    let n: i64 = (0..2000000i64).map(|j| j % 3).sum();
    vec![c.to_string(), n.to_string()]
}

#[test]
fn struct_and_enum_temporaries_in_a_long_loop() {
    if !verification::clang_host() {
        return;
    }
    let dir = pinned::pinned_scratch("loop_temporaries", pinned::SM_PINNED);
    std::fs::write(dir.join("p.ysu"), PROGRAM).unwrap();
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
        assert_eq!(got, expected(), "{opt}: {:?}", run.status);
    }
}

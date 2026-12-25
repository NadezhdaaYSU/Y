//! Functions as values (manual §4.7): `fn apply(f: fn(I32) -> I32, x: I32)`,
//! `apply(double, 21)`, `let f: fn(I32) -> I32 = neg;`, a function that
//! returns one. A function value is the function's address; a call through
//! it is an indirect call.
//!
//! One program passes, stores, reassigns, returns and calls function values
//! of several types (two parameters, none, `U8`, `F32`, `F64`, `bool`, no
//! result, an `@unsafe` function), through generic functions too, and with
//! parameters named like functions (the parameter wins, with its own result
//! type too, which types a literal beside its call). It prints the same text
//! natively, in the JIT and as `--emit-cpu`'s Rust, the text Rust prints for
//! the same calls. Kernel code, `@reproducible` code, `--emit-native` and
//! `--target=r1cs` have no function values and refuse each by name; so do
//! the wrong uses below.
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

const PROGRAM: &str = "fn double(x: I32) -> I32 {
    return x * 2;
}
fn neg(x: I32) -> I32 {
    return 0 - x;
}
fn add(a: I64, b: I64) -> I64 {
    return a + b;
}
fn half(x: F64) -> F64 {
    return x / 2.0;
}
fn is_even(x: I32) -> bool {
    return x % 2 == 0;
}
fn shout(x: I32) {
    print_int(x);
    println(\"!\");
}
fn inc8(x: U8) -> U8 {
    return x + 1;
}
fn scale(x: F32) -> F32 {
    return x * 1.5;
}
fn apply(f: fn(I32) -> I32, x: I32) -> I32 {
    return f(x);
}
fn twice_apply(f: fn(I32) -> I32, x: I32) -> I32 {
    return f(f(x));
}
fn fold(f: fn(I64, I64) -> I64, n: I32) -> I64 {
    let mut acc: I64 = 0;
    @invariant(i >= 0)
    for i in 0..n {
        acc = f(acc, i as I64);
    }
    return acc;
}
fn pick(b: bool) -> fn(I32) -> I32 {
    if b {
        return double;
    }
    return neg;
}
fn run(g: fn(I32)) {
    g(7);
}
fn map_apply<T>(f: fn(T) -> T, x: T) -> T {
    return f(x);
}
fn hidden(double: fn(I32) -> I32, x: I32) -> I32 {
    return double(x);
}
fn halve(x: I32) -> F64 {
    return (x as F64) / 2.0;
}
fn hidden_f(double: fn(I32) -> F64, x: I32) -> F64 {
    return 0.25 + double(x);
}
@unsafe
fn tripled(x: I32) -> I32 {
    return x * 3;
}
fn seven() -> I32 {
    return 7;
}
fn call0<T>(f: fn() -> T) -> T {
    return f();
}
fn widen(x: F32) -> F64 {
    return x as F64;
}
fn hidden_g(scale: fn(F32) -> F64, x: F32) -> F64 {
    let v = 0.1 + scale(x);
    if 0.1 < scale(x) {
        return v;
    }
    return 0.0;
}
fn at_zero<T>(f: fn(T) -> bool) -> bool {
    let z: T = 0;
    return f(z);
}
fn main() -> I32 {
    print_int(apply(double, 21));
    println(\"\");
    print_int(twice_apply(double, 5));
    println(\"\");
    print_int(apply(neg, 5));
    println(\"\");
    let mut f: fn(I32) -> I32 = neg;
    print_int(f(3));
    println(\"\");
    f = double;
    print_int(f(3));
    println(\"\");
    let g = pick(true);
    print_int(g(10));
    println(\"\");
    let h = neg;
    print_int(h(10));
    println(\"\");
    print_int(fold(add, 5));
    println(\"\");
    print_f64(map_apply(half, 5.0));
    println(\"\");
    let four: I32 = 4;
    print_int(map_apply(double, four));
    println(\"\");
    let e: fn(I32) -> bool = is_even;
    if e(four) {
        println(\"even\");
    }
    run(shout);
    print_int(hidden(neg, 9));
    println(\"\");
    let k: fn(U8) -> U8 = inc8;
    let b: U8 = 254;
    print_int(k(b) as I32);
    println(\"\");
    let s: fn(F32) -> F32 = scale;
    let y: F32 = 3.0;
    print_f32(s(y));
    println(\"\");
    print_f64(hidden_f(halve, 3));
    println(\"\");
    let t: fn(I32) -> I32 = tripled;
    print_int(t(5));
    println(\"\");
    let hf: fn(F64) -> F64 = half;
    print_f64(hf(3));
    println(\"\");
    print_int(call0(seven));
    println(\"\");
    print_f64(hidden_g(widen, y));
    println(\"\");
    if at_zero(is_even) {
        println(\"0 even\");
    }
    return 0;
}
";

/// What Rust prints for the same calls.
fn wanted() -> String {
    fn double(x: i32) -> i32 {
        x * 2
    }
    fn neg(x: i32) -> i32 {
        -x
    }
    let apply = |f: fn(i32) -> i32, x: i32| f(x);
    let pick = |b: bool| -> fn(i32) -> i32 { if b { double } else { neg } };
    let fold = |f: fn(i64, i64) -> i64, n: i64| (0..n).fold(0, f);
    format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\neven\n7!\n{}\n{}\n{}\n{}\n15\n1.5\n7\n{}\n0 even\n",
        apply(double, 21),
        double(double(5)),
        apply(neg, 5),
        neg(3),
        double(3),
        pick(true)(10),
        neg(10),
        fold(|a, b| a + b, 5),
        5.0f64 / 2.0,
        double(4),
        neg(9),
        254u8 + 1,
        3.0f32 * 1.5,
        3.0f64 / 2.0 + 0.25,
        0.1f64 + 3.0f32 as f64
    )
}

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("function_values_{tag}"), pinned::SM_PINNED)
}

fn y(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).args(args).current_dir(dir).output().expect("run Y");
    (out.status.code(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

fn run(dir: &Path, bin: &str) -> String {
    let out = Command::new(dir.join(bin)).current_dir(dir).output().unwrap();
    assert!(out.status.success(), "{bin}: {:?}", out.status);
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn function_values_print_the_same_on_every_host_backend() {
    let dir = scratch("host");
    let want = wanted();
    std::fs::write(dir.join("p.ysu"), PROGRAM).unwrap();
    let (code, log) = y(&dir, &["p.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    let marker = "Running main...\n";
    let from = log.find(marker).expect("--jit ran main") + marker.len();
    let to = log.rfind("\n[CPU JIT]").map_or(log.len(), |i| i + 1);
    assert_eq!(&log[from..to.max(from)], want, "--jit");
    if verification::clang_host() {
        let (code, log) = y(&dir, &["p.ysu", "-o", "p"]);
        assert_eq!(code, Some(0), "{log}");
        assert_eq!(run(&dir, "p"), want, "natively");
        // A call through a value is an indirect call, not a call of a name.
        let (code, log) = y(&dir, &["p.ysu", "--emit-llvm", "-o", "p.ll"]);
        assert_eq!(code, Some(0), "{log}");
        let ir = std::fs::read_to_string(dir.join("p.ll")).unwrap();
        assert!(ir.contains("call i32 %"), "no indirect call in\n{ir}");
        // `run(shout)`: a function with no result is called as one. (Called
        // as returning an `i32`, it prints the same on x86-64.)
        assert!(ir.contains("call void %"), "{ir}");
        assert!(ir.contains("call i32 @apply(ptr @double, i32 21)"), "{ir}");
    }
    let (code, log) = y(&dir, &["p.ysu", "--emit-cpu", "-o", "p.rs"]);
    assert_eq!(code, Some(0), "{log}");
    let rust = std::fs::read_to_string(dir.join("p.rs")).unwrap();
    assert!(rust.contains("f: unsafe fn(i32) -> i32"), "{rust}");
    let have = Command::new("rustc").arg("--version").output().is_ok_and(|o| o.status.success());
    if verification::prerequisite_available(have, "rustc, which builds --emit-cpu's Rust") {
        let built = Command::new("rustc")
            .args(["--edition", "2021", "-O", "-A", "warnings", "-o", "prs", "p.rs"])
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(built.status.success(), "rustc: {}", String::from_utf8_lossy(&built.stderr));
        assert_eq!(run(&dir, "prs"), want, "--emit-cpu");
    }
}

const HEADER: &str = "fn double(x: I32) -> I32 { return x * 2; }
fn add(a: I64, b: I64) -> I64 { return a + b; }
fn apply(f: fn(I32) -> I32, x: I32) -> I32 { return f(x); }
fn pick(b: bool) -> fn(I32) -> I32 { return double; }
fn id<T>(x: T) -> T { return x; }
struct P { a: I32 }
kernel kk() { }
";

/// (statement in `main`, message); line 9 is the statement's.
const REFUSED: &[(&str, &str)] = &[
    ("print_int(apply(add, 3));", "function `apply` argument 1 mismatch: expected fn(I32) -> I32, got fn(I64, I64) -> I64"),
    ("let f: fn(I32) -> I32 = double; print_int(f(1, 2));", "`f` is a `fn(I32) -> I32`, which takes 1 argument(s), and 2 are given"),
    ("let f: fn(I32) -> I32 = double; let b: bool = true; print_int(f(b));", "`f` (a `fn(I32) -> I32`) argument 1 mismatch: expected I32, got bool"),
    ("let f: fn(P) -> I32 = double;", "`let f`: the parameters and result of a function type are numbers or `bool`, and `fn(P) -> I32` has `P`"),
    ("let h: fn(fn(I32) -> I32, I32) -> I32 = apply;", "and `fn(fn(I32) -> I32, I32) -> I32` has `fn(I32) -> I32`"),
    ("let fs: [fn(I32) -> I32; 2] = {};", "`let fs` is `[fn(I32) -> I32; 2]`, a function type inside another type"),
    ("let fs: Vec<fn(I32) -> I32> = Vec::new();", "`let fs` is `Vec<fn(I32) -> I32>`, a function type inside another type"),
    ("let r: &fn(I32) -> I32 = &double;", "`let r` is `&fn(I32) -> I32`, a function type inside another type"),
    ("print_int(apply(id, 3));", "`id` is a generic function, which has no one type, so it is not a value"),
    ("let s: fn(F64) -> F64 = sqrt;", "`sqrt` is a built-in, which is not a value; pass a function that calls it"),
    ("let p: fn(U32) -> U32 = popcount_u32;", "`popcount_u32` is a built-in, which is not a value"),
    ("let k = kk;", "`kk` is a kernel, which is launched, not passed as a value"),
    ("let f: fn(I32) -> I32 = double; if f == double { println(\"same\"); }", "function values cannot be compared: two functions may share one address"),
    ("let f: fn(I32) -> I32 = double; let n = f + 1;", "arithmetic/comparison operands must be numeric"),
    ("let f: fn(I32) -> I32 = double; print_int(f);", "`print_int` takes one integer"),
    ("let f: fn(I32) -> I32 = 5;", "`f` is declared `fn(I32) -> I32` and its value is `I32`"),
    ("let r: I32 = pick(true)(3);", "a function value is called through a name: write `let g = ...;` and then `g(...)`"),
    ("let m = P_a;", "Undefined variable `P_a`"),
];

#[test]
fn wrong_uses_are_refused_by_name() {
    let dir = scratch("refused");
    for (statement, message) in REFUSED {
        let program = format!("{HEADER}fn main() -> I32 {{\n    {statement}\n    return 0;\n}}\n");
        std::fs::write(dir.join("r.ysu"), &program).unwrap();
        for flags in [&["r.ysu", "--emit-llvm", "-o", "r.ll"][..], &["r.ysu", "--jit"]] {
            let (code, log) = y(&dir, flags);
            assert_ne!(code, Some(0), "{statement} {flags:?}\ncompiled");
            assert!(log.contains("Line 9: ") && log.contains(message), "{statement} {flags:?}\n{log}");
        }
    }
    // Places a function type may not be.
    for (program, line, message) in [
        ("struct S { f: fn(I32) -> I32 }\nfn main() -> I32 { return 0; }", 1, "field `f` of struct `S` cannot be a function value"),
        ("kernel k(f: fn(I32) -> I32) { }", 1, "parameter `f` of kernel `k` cannot be a function value"),
        (
            "struct P { a: I32 }\nfn bad(f: fn(P) -> I32) -> I32 { return 0; }\nfn main() -> I32 { return 0; }",
            2,
            "parameter `f` of `fn bad`: the parameters and result of a function type are numbers or `bool`, and `fn(P) -> I32` has `P`",
        ),
        (
            "fn g(s: String) -> I32 { return 0; }\nfn bad() -> fn(String) -> I32 { return g; }\nfn main() -> I32 { return 0; }",
            2,
            "the result of `fn bad`: the parameters and result of a function type are numbers or `bool`, and `fn(String) -> I32` has `String`",
        ),
        (
            "fn double(x: I32) -> I32 { return x * 2; }\nconst F: fn(I32) -> I32 = double;\nfn main() -> I32 { return 0; }",
            2,
            "constant `F` cannot be a function value",
        ),
    ] {
        std::fs::write(dir.join("r.ysu"), program).unwrap();
        let (code, log) = y(&dir, &["r.ysu", "--emit-llvm", "-o", "r.ll"]);
        assert_ne!(code, Some(0), "{program}");
        assert!(log.contains(&format!("Line {line}: ")) && log.contains(message), "{program}\n{log}");
    }
}

/// A kernel inlines each function it calls, by name; `@reproducible` code
/// accepts numbers and arrays of them; neither has function values.
#[test]
fn kernels_and_reproducible_code_refuse_function_values() {
    let dir = scratch("ptx");
    let double = "@reproducible\nfn double(x: I32) -> I32 { return x * 2; }\n";
    for (body, message) in [
        (
            "kernel k(Out: GlobalMemory<I32>) {\n    let f: fn(I32) -> I32 = double;\n    let a: I32 = 4;\n    Out[0] = f(a);\n}\n",
            "Line 4: `let f` in kernel code cannot be a function value",
        ),
        (
            "kernel k(Out: GlobalMemory<I32>) {\n    let f = double;\n    Out[0] = 1;\n}\n",
            "Line 4: kernel code cannot use `double` as a value: a kernel inlines each function it calls, by name",
        ),
        (
            "@reproducible\nfn apply(f: fn(I32) -> I32, x: I32) -> I32 { return f(x); }\nkernel k(Out: GlobalMemory<I32>) {\n    let a: I32 = 4;\n    Out[0] = double(a);\n}\n",
            "Line 4: in @reproducible function `apply`: parameter `f` has a type @reproducible does not accept",
        ),
    ] {
        std::fs::write(dir.join("k.ysu"), format!("{double}{body}")).unwrap();
        let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
        assert_ne!(code, Some(0), "{body}");
        assert!(log.contains(message), "{body}\n{log}");
        assert!(!dir.join("k.ptx").exists());
    }
    // The same function on the host, not `@reproducible`, runs.
    let src = "fn double(x: I32) -> I32 { return x * 2; }\nfn apply(f: fn(I32) -> I32, x: I32) -> I32 { return f(x); }\nfn main() -> I32 { print_int(apply(double, 4)); return 0; }\n";
    std::fs::write(dir.join("h.ysu"), src).unwrap();
    let (code, log) = y(&dir, &["h.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(log.contains("Running main...\n8"), "{log}");
}

#[test]
fn the_native_backend_refuses_function_values_by_name() {
    let dir = scratch("native");
    for (src, message) in [
        (
            "fn double(x: I32) -> I32 { return x * 2; }\nfn apply(f: fn(I32) -> I32, x: I32) -> I32 { return f(x); }\nfn main() -> I32 { let a: I32 = 4; return apply(double, a); }\n",
            "a parameter of function type `fn(I32) -> I32` (this backend has no function values)",
        ),
        (
            "fn double(x: I32) -> I32 { return x * 2; }\nfn main() -> I32 { let f = double; let a: I32 = 4; return f(a); }\n",
            "the function `double` read as a value (this backend has no function values)",
        ),
        (
            "fn double(x: I32) -> I32 { return x * 2; }\nfn main() -> I32 { let f = double; let a: I32 = 4; return f(a); }\n",
            "a call through `f`, a function value (this backend has no function values)",
        ),
    ] {
        std::fs::write(dir.join("n.ysu"), src).unwrap();
        let (code, log) = y(&dir, &["n.ysu", "--emit-native", "-o", "n"]);
        assert_ne!(code, Some(0), "{src}");
        assert!(log.contains("[Native x86-64 Backend]") && log.contains(message), "{src}\n{log}");
    }
}

/// The JIT's API calls a function through its address; a function value is
/// an address no caller of the API can give, so `call` refuses a function
/// that takes one, and a plain wrapper is called instead.
#[test]
fn the_jit_api_refuses_a_function_value_argument() {
    use y::cpu_jit::{CpuJit, JitValue};
    let src = "fn double(x: I32) -> I32 {\n    return x * 2;\n}\nfn apply(f: fn(I32) -> I32, x: I32) -> I32 {\n    return f(x);\n}\nfn wrapper(x: I32) -> I32 {\n    return apply(double, x);\n}\n";
    let jit = CpuJit::compile(src).expect("compile");
    assert_eq!(unsafe { jit.call("wrapper", &[JitValue::I32(21)]) }.expect("call"), JitValue::I32(42));
    let err = unsafe { jit.call("apply", &[JitValue::I32(0), JitValue::I32(21)]) }.err().expect("refused").to_string();
    assert!(err.contains("the signature of `apply`: argument 0 is `fn(I32) -> I32`"), "{err}");
}

/// A circuit has no function values.
#[cfg(feature = "zk")]
#[test]
fn the_circuit_target_refuses_function_values() {
    let dir = scratch("r1cs");
    for (src, message) in [
        (
            "fn apply(f: fn(I32) -> I32, x: I32) -> I32 { return f(x); }\nfn main(a: I32) -> I32 { return a; }\n",
            "Line 1: the parameter `f` of type `fn(I32) -> I32`: a circuit has no function values",
        ),
        (
            "fn double(x: I32) -> I32 { return x * 2; }\nfn main(a: I32) -> I32 { let f = double; return f(a); }\n",
            "Line 2: the function `double` read as a value: a circuit has no function values",
        ),
    ] {
        std::fs::write(dir.join("z.ysu"), src).unwrap();
        let (code, log) = y(&dir, &["z.ysu", "--target=r1cs"]);
        assert_ne!(code, Some(0), "{src}");
        assert!(log.contains(message), "{src}\n{log}");
        assert!(!dir.join("z.r1cs").exists());
    }
    // A local named like a function is the local's: the circuit is written,
    // as are plain calls. A function value under a name the function binds
    // elsewhere is refused as a name the circuit does not know.
    let shadow = "fn double(x: I32) -> I32 {\n    return x * 2;\n}\nfn twice(a: I32) -> I32 {\n    return double(a);\n}\nfn main(a: I32) -> I32 {\n    let double: I32 = a + 1;\n    return double + twice(a);\n}\n";
    std::fs::write(dir.join("s.ysu"), shadow).unwrap();
    let (code, log) = y(&dir, &["s.ysu", "--target=r1cs"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(dir.join("s.r1cs").exists());
    let mixed = "fn double(x: I32) -> I32 {\n    return x * 2;\n}\nfn main(a: I32) -> I32 {\n    if a > 0 {\n        let double: I32 = 1;\n    }\n    let f = double;\n    return f(a);\n}\n";
    std::fs::write(dir.join("m.ysu"), mixed).unwrap();
    let (code, log) = y(&dir, &["m.ysu", "--target=r1cs"]);
    assert_ne!(code, Some(0), "{log}");
    assert!(log.contains("Undefined variable double in circuit expression. Line 8"), "{log}");
    assert!(!dir.join("m.r1cs").exists());
}

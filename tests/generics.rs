//! Generic functions (manual §4): `fn id<T>(x: T) -> T`. Before anything
//! else sees the program, the compiler writes one copy of a generic function
//! for each list of types it is called with (`y::generics`, monomorphisation)
//! and every backend compiles the copies as plain functions.
//!
//! One program calls generic functions with signed and unsigned integers of
//! several widths, `F32`, `F64` and `bool`; a generic function that calls one;
//! one with two type parameters; types written out (`id<U16>(65535)`); and a
//! generic function that calls itself. It prints the same text natively, in
//! the JIT and as `--emit-cpu`'s Rust, and, its functions `@reproducible`,
//! in a kernel on the GPU; the text is what Rust prints for the same
//! arithmetic (the `F32` line shows that `a * b + c` is not fused).
//! Structs, enums, `Vec<T>`, arrays, `String` and `Interval` as `T` run natively and in the JIT
//! (`--emit-cpu` refuses those in any function). Each wrong use is refused by
//! name, with its line, and an entry point that did not expand the program
//! gets a refusal from the backend, never a guess.
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/one_thread_launch.rs"]
mod one_thread_launch;
#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

const FUNCTIONS: &str = "fn id<T>(x: T) -> T {
    return x;
}
fn pick<T>(c: bool, x: T, y: T) -> T {
    if c {
        return x;
    }
    return y;
}
fn twice<T>(x: T) -> T {
    let y: T = x + x;
    return y;
}
fn quad<T>(x: T) -> T {
    return twice<T>(twice(x));
}
fn second<T, U>(a: T, b: U) -> U {
    return b;
}
fn mul_add<T>(a: T, b: T, c: T) -> T {
    return a * b + c;
}
";

/// Calls itself: the copy for `I64` calls the copy for `I64`. A kernel's
/// functions are inlined, so it is not in the kernel.
const SUM_TO: &str = "fn sum_to<T>(n: T, acc: T) -> T {
    if n == 0 {
        return acc;
    }
    return sum_to(n - 1, acc + n);
}
";

/// A kernel holds no sub-word value, so there `U8`, `U16` and `I8` are 32
/// bits wide; the text is the same.
fn statements(host: bool) -> String {
    let (u8_, u16_, i8_) = if host { ("U8", "U16", "I8") } else { ("U32", "U32", "I32") };
    let mut s = String::from(
        "    let a: I64 = 40;
    let b: I32 = 2;
    let u: U8 = 100;
    let f: F64 = 1.25;
    let g: F32 = 0.1;
    let t: bool = true;
    print_int(id(a) + (pick(false, b, 7) as I64));
    println(\"\");
    print_int(twice(u));
    println(\"\");
    print_int(quad(b));
    println(\"\");
    print_f64(twice(f));
    println(\"\");
    print_f32(mul_add(g, g, g));
    println(\"\");
    print_f64(mul_add(f, f, f));
    println(\"\");
    print_int(second(f, b));
    println(\"\");
    print_int(id<I64>(5));
    println(\"\");
    print_int(id<U16>(65535));
    println(\"\");
    print_int(pick<I8>(t, -3, 4));
    println(\"\");
    if id(t) {
        println(\"yes\");
    }
",
    );
    if host {
        s.push_str("    print_int(sum_to(a, 0));\n    println(\"\");\n");
    }
    s.replace("U8 = 100", &format!("{u8_} = 100")).replace("id<U16>", &format!("id<{u16_}>")).replace("pick<I8>", &format!("pick<{i8_}>"))
}

/// What Rust prints for the same.
fn wanted(host: bool) -> String {
    let g = 0.1f32;
    let mut s = format!("47\n200\n8\n2.5\n{}\n{}\n2\n5\n65535\n-3\nyes\n", g * g + g, 1.25f64 * 1.25 + 1.25);
    if host {
        s.push_str(&format!("{}\n", (1..=40).sum::<i64>()));
    }
    s
}

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("generics_{tag}"), pinned::SM_PINNED)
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

/// What `--jit` printed when it ran `main`.
fn jit_output(log: &str) -> &str {
    let marker = "Running main...\n";
    let from = log.find(marker).expect("--jit ran main") + marker.len();
    let to = log.rfind("\n[CPU JIT]").map_or(log.len(), |i| i + 1);
    &log[from..to.max(from)]
}

fn rustc(dir: &Path, file: &str, bin: &str) -> bool {
    let have = Command::new("rustc").arg("--version").output().is_ok_and(|o| o.status.success());
    if !verification::prerequisite_available(have, "rustc, which builds --emit-cpu's Rust") {
        return false;
    }
    let built = Command::new("rustc")
        .args(["--edition", "2021", "-O", "-A", "warnings", "-o", bin, file])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(built.status.success(), "rustc: {}", String::from_utf8_lossy(&built.stderr));
    true
}

/// LLVM (natively and in the JIT) and `--emit-cpu`, with what each prints
/// for `program`; `cpu` false leaves `--emit-cpu` out.
fn on_the_host(tag: &str, program: &str, want: &str, cpu: bool) {
    let dir = scratch(tag);
    std::fs::write(dir.join("p.ysu"), program).unwrap();
    let (code, log) = y(&dir, &["p.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    assert_eq!(jit_output(&log), want, "--jit");
    if verification::clang_host() {
        let (code, log) = y(&dir, &["p.ysu", "-o", "p"]);
        assert_eq!(code, Some(0), "{log}");
        assert_eq!(run(&dir, "p"), want, "natively");
    }
    if cpu {
        let (code, log) = y(&dir, &["p.ysu", "--emit-cpu", "-o", "p.rs"]);
        assert_eq!(code, Some(0), "{log}");
        let rust = std::fs::read_to_string(dir.join("p.rs")).unwrap();
        // One Rust function a copy, by the copy's name.
        for copy in ["fn id__I64(", "fn id__U16(", "fn pick__I8(", "fn twice__F64(", "fn mul_add__F32(", "fn second__F64__I32("] {
            assert!(rust.contains(copy), "--emit-cpu has no `{copy}`");
        }
        if rustc(&dir, "p.rs", "prs") {
            assert_eq!(run(&dir, "prs"), want, "--emit-cpu");
        }
    }
}

#[test]
fn generic_functions_print_the_same_on_every_host_backend() {
    let program = format!("{FUNCTIONS}{SUM_TO}fn main() -> I32 {{\n{}    return 0;\n}}\n", statements(true));
    on_the_host("scalars", &program, &wanted(true), true);
}

/// Structs, an enum, vectors, arrays, references, `String` and `Interval`
/// as `T`; a generic
/// function that reads a field of whatever struct it is given; one called
/// from a method; and a plain function whose name a copy would have had.
const TYPES: &str = "struct Point {
    x: I32,
    y: I32,
}
struct Pair {
    x: I32,
    z: I64,
}
enum Color { Red, Blue }
fn pr(n: I32) -> I32 {
    print_int(n);
    return 0;
}
fn id<T>(x: T) -> T {
    return x;
}
fn first<T>(v: Vec<T>) -> T {
    return v[0];
}
fn third<T>(a: [T; 4]) -> T {
    return a[2];
}
fn x_of<T>(p: T) -> I32 {
    return p.x;
}
fn wrap<T>(x: T) -> T {
    return id(id(x));
}
fn len_of<T>(v: &Vec<T>) -> I64 {
    return v.len();
}
fn id__I32(x: I32) -> I32 {
    return x + 100;
}
impl Point {
    fn sum(p: Point) -> I32 {
        return id(p.x) + id(p.y);
    }
}
fn main() -> I32 {
    let p = Point { x: 3, y: 4 };
    let q: Point = id(p);
    print_int(q.x * 10 + q.y);
    println(\"\");
    let r = Pair { x: 8, z: 9 };
    print_int(x_of(p) + x_of(r));
    println(\"\");
    let v: Vec<I64> = Vec::new();
    v.push(77);
    v.push(78);
    print_int(first(v));
    println(\"\");
    print_int(len_of(&v));
    println(\"\");
    let a: [I32; 4] = {};
    a[2] = 7;
    print_int(third(a));
    println(\"\");
    let n: I32 = 9;
    print_int(wrap(n) + id__I32(n));
    println(\"\");
    let s: String = \"hi\";
    println(id(s));
    print_int(Point_sum(q));
    println(\"\");
    let blue: Color = Color::Blue;
    let c: Color = id(blue);
    match c { Color::Red => pr(1), Color::Blue => pr(2) }
    println(\"\");
    let iv = id(interval(1.0, 2.0));
    print_f64(hi(iv));
    println(\"\");
    return 0;
}
";

#[test]
fn structs_vectors_arrays_and_strings_as_type_arguments() {
    on_the_host("types", TYPES, "34\n11\n77\n2\n7\n118\nhi\n7\n2\n2\n", false);
}

/// The same functions, `@reproducible`, in a kernel: one thread prints the
/// lines `main` prints, except the one of the function that calls itself.
#[test]
fn generic_functions_print_the_same_in_a_kernel_on_the_gpu() {
    let gpu = one_thread_launch::launcher();
    if !verification::prerequisite_available(gpu.is_some(), "an NVIDIA GPU and clang, which run the kernel") {
        return;
    }
    let dir = scratch("gpu");
    let functions = FUNCTIONS.replace("fn ", "@reproducible\nfn ");
    std::fs::write(dir.join("k.ysu"), format!("{functions}kernel k() {{\n{}}}\n", statements(false))).unwrap();
    let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
    assert_eq!(code, Some(0), "{log}");
    let out = Command::new(gpu.unwrap()).args(["k.ptx", "k"]).current_dir(&dir).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8(out.stdout).unwrap(), wanted(false), "on the GPU");
    // The host's sub-word types: refused in a kernel, a copy as any function.
    std::fs::write(dir.join("k.ysu"), format!("{functions}kernel k() {{\n{}}}\n", statements(true).replace("    print_int(sum_to(a, 0));\n    println(\"\");\n", ""))).unwrap();
    let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k2.ptx"]);
    assert_ne!(code, Some(0), "{log}");
    assert!(log.contains("parameter `x` of `id__U16`, of a type a kernel does not hold"), "{log}");
}

/// A kernel inlines what it calls, so it may call only `@reproducible` and
/// `@error_bound` functions; a copy of any other generic function is refused
/// by the name its caller wrote.
#[test]
fn a_kernel_names_a_copy_it_cannot_call_as_written() {
    let dir = scratch("kernel_refused");
    let src = format!("{FUNCTIONS}kernel k() {{\n    let b: I32 = 2;\n    print_int(pick(false, b, 7));\n}}\n");
    std::fs::write(dir.join("k.ysu"), src).unwrap();
    let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
    assert_ne!(code, Some(0), "{log}");
    assert!(log.contains("Line 25: kernel `k` calls `pick<I32>`, a function of this program that is neither"), "{log}");
    assert!(!dir.join("k.ptx").exists());
}

/// `--emit-native` compiles its 32-bit subset; a copy is a function like
/// any other there, and an `I64` one is refused as any `I64` function is.
#[test]
fn the_native_backend_compiles_copies_of_its_subset() {
    if !verification::prerequisite_available(cfg!(all(target_arch = "x86_64", target_os = "linux")), "an x86-64 Linux host")
    {
        return;
    }
    let dir = scratch("native");
    let src = "fn id<T>(x: T) -> T {\n    return x;\n}\nfn twice<T>(x: T) -> T {\n    return x + x;\n}\nfn main() -> I32 {\n    let a: I32 = 20;\n    return twice(id(a)) + 2;\n}\n";
    std::fs::write(dir.join("n.ysu"), src).unwrap();
    let (code, log) = y(&dir, &["n.ysu", "--emit-native", "-o", "n"]);
    assert_eq!(code, Some(0), "{log}");
    let status = Command::new(dir.join("n")).status().unwrap();
    assert_eq!(status.code(), Some(42));
    std::fs::write(dir.join("n.ysu"), src.replace("I32 = 20", "I64 = 20").replace("+ 2;", "as I32;")).unwrap();
    let (code, log) = y(&dir, &["n.ysu", "--emit-native", "-o", "n"]);
    assert_ne!(code, Some(0), "{log}");
    assert!(log.contains("[Native x86-64 Backend]"), "{log}");
}

/// (program, line, message); every one is refused before any backend runs.
const REFUSED: &[(&str, usize, &str)] = &[
    (
        "fn id<T>(x: T) -> T { return x; }\nfn main() -> I32 { print_int(id(5)); return 0; }",
        2,
        "this call of `id<T>`: `T` is given only by a number, which could be of any width; write it, as in \
         `id<I64>(...)`, or pass a value with a type",
    ),
    (
        "fn second<T, U>(a: T, b: U) -> U { return b; }\nfn main() -> I32 { let n: I32 = 3; print_int(second(n, 11)); return 0; }",
        2,
        "`U` is given only by a number, which could be of any width; write it, as in `second<I32, I64>(...)`",
    ),
    (
        "fn pick<T>(x: T, y: T) -> T { return x; }\nfn main() -> I32 { let a: I64 = 1; let b: I32 = 2; print_int(pick(a, b)); return 0; }",
        2,
        "this call of `pick<T>`: argument `y`: `T` would be both I64 and I32",
    ),
    (
        "fn make<T>() -> I64 { return 3; }\nfn main() -> I32 { print_int(make()); return 0; }",
        2,
        "this call of `make<T>`: no argument says what `T` is; write it, as in `make<I64>(...)`",
    ),
    (
        "fn id<T>(x: T) -> T { return x; }\nfn main() -> I32 { print_int(id<I64, I32>(5)); return 0; }",
        2,
        "this call of `id<T>`: it gives 2 type(s) for 1 type parameter(s)",
    ),
    (
        "fn id<T>(x: T) -> T { return x; }\nfn main() -> I32 { let n: I32 = 3; print_int(id(n, n)); return 0; }",
        2,
        "this call of `id<T>`: `id` takes 1 argument(s), and 2 are given",
    ),
    (
        "fn id<T>(x: T) -> T { return x; }\nfn main() -> I32 { let n: I32 = 3; print_int(id<Nope>(n)); return 0; }",
        2,
        "this call of `id<T>`: `Nope` is not a type here",
    ),
    (
        "fn id<T>(x: T) -> T { return x; }\nkernel k(X: GlobalMemory<F32>) { let y = id(X); }",
        2,
        "this call of `id<T>`: argument `x`: the type of its argument for `T` is not known here",
    ),
    (
        "fn neg<T>(x: T) -> T { return x * 2; }\nstruct P { a: I32 }\nfn main() -> I32 { let p: P = P { a: 1 }; let q: P = neg(p); return 0; }",
        1,
        "binary operands mismatch: expected P, got I32. (in `neg<P>`, the copy of a generic function for these types)",
    ),
    (
        "struct Boxed<T> { v: T }\nfn main() -> I32 { return 0; }",
        1,
        "`struct Boxed<T>`: generic structs are not implemented (no monomorphization of types); only functions take \
         type parameters (manual §4).",
    ),
    (
        "enum Opt<T> { None, Some(T) }\nfn main() -> I32 { return 0; }",
        1,
        "`enum Opt<T>`: generic enums are not implemented",
    ),
    (
        "struct S { a: I32 }\nimpl S<T> { fn get(x: I32) -> I32 { return x; } }\nfn main() -> I32 { return 0; }",
        2,
        "`impl<...> S`: generic impl blocks are not implemented",
    ),
    (
        "struct S { a: I32 }\nimpl S { fn get<T>(x: T) -> T { return x; } }\nfn main() -> I32 { return 0; }",
        2,
        "`fn S::get<T>`: a method cannot take type parameters; write a generic function outside the impl block.",
    ),
    (
        "module m { fn id<T>(x: T) -> T { return x; } }\nfn main() -> I32 { return 0; }",
        1,
        "`fn id<T>` is in a module; a generic function must be at the top level.",
    ),
    ("fn f<T, T>(x: T) -> T { return x; }\nfn main() -> I32 { return 0; }", 1, "`fn f` names its type parameter `T` twice."),
    (
        "struct T { a: I32 }\nfn id<T>(x: T) -> T { return x; }\nfn main() -> I32 { return 0; }",
        2,
        "`fn id`'s type parameter `T` is the name of a type; give it a name of its own.",
    ),
    (
        "fn f<N>(a: [I32; N]) -> I32 { return 0; }\nfn main() -> I32 { return 0; }",
        1,
        "`fn f` uses its type parameter `N` as an array's length; a type parameter stands for a type.",
    ),
    (
        "@error_bound(abs = 1e-12)\nfn f<T>(x: T) -> T { return x; }\nfn main() -> I32 { return 0; }",
        2,
        "`fn f<T>` has an `@error_bound`, which is proved for one float type",
    ),
    (
        "fn deep<T>(v: &Vec<T>, n: I64) -> I64 { if n == 0 { return 0; } let w: Vec<Vec<T> > = Vec::new(); return deep(&w, n - 1); }\nfn main() -> I32 { let v: Vec<I32> = Vec::new(); print_int(deep(&v, 3)); return 0; }",
        1,
        "a call of `deep` binds a type parameter to a type 13 constructors deep, more than 12",
    ),
    (
        "fn id<T>(x: T) -> T { return x; }\nfn main() -> I32 {\n    let mut s: I64 = 0;\n    @invariant(id<I64>(s) >= 0)\n    for i in 0..3 { s = s + 1; }\n    return 0;\n}",
        4,
        "this call of the generic function `id` is in a place the type checker does not type (an `@invariant` \
         condition is one), so no copy of `id` was made for it; call a plain function there",
    ),
    (
        "struct Point { x: I32, y: I32 }\nfn id<T>(x: T) -> T { return x; }\nfn main() -> I32 {\n    let p = Point { x: 1, y: 2 };\n    type Point = I64;\n    let q = id(p);\n    return 0;\n}",
        6,
        "this call of `id<T>`: `T` would be the type of this argument, and here the name `Point` means another type \
         (a `type` alias of that name); rename one of them",
    ),
    ("fn f<I32>(x: I32) -> I32 { return x; }\nfn main() -> I32 { return 0; }", 1, "a type parameter of `fn f` must be a name, found `I32`, which is reserved"),
    ("fn f<>(x: I32) -> I32 { return x; }\nfn main() -> I32 { return 0; }", 1, "a type parameter of `fn f` must be a name, found `>`"),
];

#[test]
fn wrong_uses_are_refused_by_name() {
    let dir = scratch("refused");
    for (program, line, message) in REFUSED {
        let emit = if program.contains("kernel") { ["r.ysu", "--emit-ptx", "-o", "r.ptx"] } else { ["r.ysu", "--emit-llvm", "-o", "r.ll"] };
        std::fs::write(dir.join("r.ysu"), program).unwrap();
        let (code, log) = y(&dir, &emit);
        assert_ne!(code, Some(0), "{program}\ncompiled");
        assert!(log.contains(&format!("Line {line}: ")) && log.contains(message), "{program}\n{log}");
        let (code, log) = y(&dir, &["r.ysu", "--jit"]);
        assert_ne!(code, Some(0), "{program}\nran in the JIT");
        assert!(log.contains(message) || program.contains("kernel"), "--jit: {program}\n{log}");
    }
}

/// Positive controls beside the refusals: what is allowed near each.
#[test]
fn what_is_allowed_beside_each_refusal() {
    let dir = scratch("allowed");
    for program in [
        // A literal beside a value with a type: the value gives `T`.
        "fn pick<T>(x: T, y: T) -> T { return x; }\nfn main() -> I32 { let a: I64 = 1; print_int(pick(a, 2)); return 0; }",
        // `T` only in the return type, written out.
        "fn zero<T>() -> T { return 0; }\nfn main() -> I32 { let n: I64 = zero<I64>(); print_int(n); return 0; }",
        // A generic function nothing calls is not checked: no copy of it exists.
        "fn bad<T>(x: T) -> T { return nope; }\nfn main() -> I32 { return 0; }",
        // A struct whose name is not a type parameter's.
        "struct U { a: I32 }\nfn id<T>(x: T) -> T { return x; }\nfn main() -> I32 { let u = U { a: 1 }; let v: U = id(u); return 0; }",
        // An array type, written out.
        "fn four<T>(x: T) -> I32 { return 4; }\nfn main() -> I32 { let a: [I32; 4] = {}; print_int(four<[I32; 4]>(a)); return 0; }",
    ] {
        std::fs::write(dir.join("r.ysu"), program).unwrap();
        let (code, log) = y(&dir, &["r.ysu", "--emit-llvm", "-o", "r.ll"]);
        assert_eq!(code, Some(0), "{program}\n{log}");
    }
}

/// The library's own entry points expand generic functions too: the JIT's
/// source API and the C API's PTX compile.
#[test]
fn the_library_entry_points_expand_generic_functions() {
    use y::cpu_jit::{CpuJit, JitValue};
    let src = format!("{FUNCTIONS}fn f(x: I64) -> I64 {{\n    return quad(x) + id(x);\n}}\n");
    let jit = CpuJit::compile(&src).expect("compile");
    assert!(jit.functions().any(|f| f == "quad__I64"), "{:?}", jit.functions().collect::<Vec<_>>());
    assert!(!jit.functions().any(|f| f == "quad"));
    let got = unsafe { jit.call("f", &[JitValue::I64(5)]) }.expect("call");
    assert_eq!(got, JitValue::I64(25));
    let bad = format!("{FUNCTIONS}fn f() -> I64 {{\n    return id(5);\n}}\n");
    let err = CpuJit::compile(&bad).err().expect("refused").to_string();
    assert!(err.contains("`T` is given only by a number"), "{err}");

    use std::ffi::{CStr, CString};
    let compile = |src: &str| unsafe {
        let c = CString::new(src).unwrap();
        let sm = CString::new("sm_80").unwrap();
        let mut err: *mut std::os::raw::c_char = std::ptr::null_mut();
        let out = y::c_api::y_compile_to_ptx(c.as_ptr(), sm.as_ptr(), &mut err);
        let msg = if err.is_null() {
            String::new()
        } else {
            let m = CStr::from_ptr(err).to_string_lossy().into_owned();
            y::c_api::y_free_string(err);
            m
        };
        let ptx = if out.is_null() {
            None
        } else {
            let p = CStr::from_ptr(out).to_string_lossy().into_owned();
            y::c_api::y_free_string(out);
            Some(p)
        };
        (ptx, msg)
    };
    let functions = FUNCTIONS.replace("fn ", "@reproducible\nfn ");
    let (ptx, msg) = compile(&format!(
        "{functions}kernel k(Out: GlobalMemory<I64>) {{\n    let a: I64 = 5;\n    Out[0] = quad(a);\n}}\n"
    ));
    assert!(ptx.as_deref().is_some_and(|p| p.contains(".entry k")), "{msg}");
    let (ptx, msg) = compile(&format!("{functions}kernel k(Out: GlobalMemory<I64>) {{\n    Out[0] = quad(5);\n}}\n"));
    assert!(ptx.is_none() && msg.starts_with("Generics Error: ") && msg.contains("`T` is given only by a number"), "{msg}");
}

/// A program that still holds a generic function reaches a backend only
/// through an entry point that did not expand it: the checker and each
/// backend refuse it by name and emit nothing.
#[test]
fn backends_refuse_a_program_that_was_not_expanded() {
    let src = "fn id<T>(x: T) -> T {\n    return x;\n}\nfn main() -> I32 {\n    let a: I32 = 1;\n    return id(a);\n}\n";
    let ast = y::parser::Parser::new(y::lexer::Lexer::new(src).tokenize()).parse_program().unwrap();
    let says = |errors: &[String], who: &str| {
        assert!(
            errors.iter().any(|e| e.contains(who) && e.contains("Line 1: `fn id<T>` is generic, and this entry point")),
            "{who}: {errors:?}"
        );
    };
    let mut checker = y::type_checker::TypeChecker::new();
    checker.check_program(&ast);
    says(&checker.errors, "");
    let hw = y::sentinel::HardwareProfile { sm_version: "80".into(), ..Default::default() };
    let mut llvm = y::llvm_emitter::LlvmEmitter::new();
    assert!(llvm.emit_program(&ast, &hw).is_empty());
    says(&llvm.emit_errors, "[LLVM host backend]");
    let mut ptx = y::ptx_emitter::PtxEmitter::new();
    assert!(ptx.emit_program(&ast, &hw).is_empty());
    says(&ptx.emit_errors, "[PTX backend]");
    let mut cpu = y::cpu_emitter::CpuEmitter::new();
    assert!(cpu.emit_program(&ast).is_empty());
    says(&cpu.emit_errors, "[CPU backend]");
    let mut native = y::native_emitter::NativeEmitter::new();
    assert!(native.emit_program(&ast).is_empty());
    says(&native.emit_errors, "[Native x86-64 Backend]");
    #[cfg(feature = "zk")]
    {
        let mut zk = y::zk_emitter::ZkEmitter::new();
        let err = zk.emit_program(&ast).expect_err("the circuit backend refuses it");
        says(&[err], "Circuit target");
    }
    // Expanded, the same program passes the checker.
    let mut expanded = ast.clone();
    y::generics::monomorphize(&mut expanded).unwrap();
    let mut checker = y::type_checker::TypeChecker::new();
    checker.check_program(&expanded);
    assert!(checker.errors.is_empty(), "{:?}", checker.errors);
}

/// A circuit of a generic function is the circuit of its copy: the same
/// `.r1cs` bytes as the program written by hand for `I32`. A `Field`
/// argument has no type the checker knows, so no copy is made for it.
#[cfg(feature = "zk")]
#[test]
fn a_circuit_of_a_generic_function_is_the_circuit_of_its_copy() {
    let dir = scratch("r1cs");
    let generic = "fn sq<T>(x: T) -> T {\n    return x * x;\n}\nfn main(a: I32, b: I32) -> I32 {\n    return sq(a) + sq<I32>(b);\n}\n";
    let plain = "fn sq(x: I32) -> I32 {\n    return x * x;\n}\nfn main(a: I32, b: I32) -> I32 {\n    return sq(a) + sq(b);\n}\n";
    let cubed = plain.replace("x * x", "x * x * x");
    let mut circuits = Vec::new();
    for (name, src) in [("g", generic), ("p", plain), ("c", cubed.as_str())] {
        std::fs::write(dir.join(format!("{name}.ysu")), src).unwrap();
        let (code, log) = y(&dir, &[&format!("{name}.ysu"), "--target=r1cs"]);
        assert_eq!(code, Some(0), "{src}\n{log}");
        let bytes = std::fs::read(dir.join(format!("{name}.r1cs"))).expect("a circuit was written");
        assert!(!bytes.is_empty());
        circuits.push(bytes);
    }
    assert_eq!(circuits[0], circuits[1], "the generic program's circuit differs from the plain one's");
    // The control: another program gives other bytes.
    assert_ne!(circuits[1], circuits[2]);
    let field = "fn sq<T>(x: T) -> T {\n    return x * x;\n}\nfn main(a: Field) -> Field {\n    return sq(a);\n}\n";
    std::fs::write(dir.join("f.ysu"), field).unwrap();
    let (code, log) = y(&dir, &["f.ysu", "--target=r1cs"]);
    assert_ne!(code, Some(0), "{log}");
    assert!(log.contains("Line 5: ") && log.contains("the type of its argument for `T` is not known here"), "{log}");
    assert!(!dir.join("f.r1cs").exists());
}

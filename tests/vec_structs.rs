//! Vectors of structs (manual 8.3): `let mut v: Vec<P> = Vec::new();` with
//! `P` a struct whose fields are numbers, `bool` or such structs.
//! `v.push(p)`, `v.pop()`, `v[i]` (a copy of the element), `v[i] = p`,
//! `v[i].f = x` and `v[i].inner.f += x`, `&Vec<P>` and `&mut Vec<P>`
//! parameters, and generic functions over `&Vec<T>`.
//!
//! One program grows a vector of a 40-byte struct to 1,000 elements (so the
//! buffer moves several times), changes fields in place, sums them, pops,
//! stores whole elements, checks that a read is a copy, and prints the same
//! text natively and in the JIT: the text the same steps print in Rust.
//! Wrong uses are refused by name; so are kernel code, `--emit-cpu`,
//! `--emit-native` and `--target=r1cs`, none of which has a heap vector.
//! The prover reads a field of an element as any value of the field's type.
//! Nested generic types end in `>>`, which the parser splits.
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

const PROGRAM: &str = "struct In {
    a: U8,
    b: I64,
}
struct P {
    flag: bool,
    x: I32,
    w: F32,
    inner: In,
    y: I64,
}
struct Small {
    k: U16,
}
fn make(i: I32) -> P {
    let mut p: P = {};
    p.flag = i % 2 == 0;
    p.x = i;
    p.w = (i as F32) * 0.5;
    p.inner.a = 3;
    p.inner.b = (i as I64) * 1000;
    p.y = (i as I64) * (i as I64);
    return p;
}
fn total(v: &Vec<P>) -> I64 {
    let mut s: I64 = 0;
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < v.len() {
        s = s + v[i].y + v[i].inner.b + (v[i].inner.a as I64);
        if v[i].flag {
            s = s + 1;
        }
        i = i + 1;
    }
    return s;
}
fn wsum(v: &Vec<P>) -> F32 {
    let mut s: F32 = 0.0;
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < v.len() {
        s = s + v[i].w;
        i = i + 1;
    }
    return s;
}
fn bump_all(v: &mut Vec<P>) {
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < v.len() {
        v[i].x = v[i].x + 1;
        v[i].inner.b += 7;
        i = i + 1;
    }
}
fn first<T>(v: &Vec<T>) -> T {
    return v[0];
}
fn count<T>(v: &Vec<T>) -> I64 {
    return v.len();
}
fn idv<T>(x: T) -> T {
    return x;
}
fn main() -> I32 {
    let mut v: Vec<P> = Vec::new();
    let mut i: I32 = 0;
    @invariant(i >= 0)
    while i < 1000 {
        v.push(make(i));
        i = i + 1;
    }
    print_int(v.len());
    println(\"\");
    print_int(total(&v));
    println(\"\");
    print_f32(wsum(&v));
    println(\"\");
    bump_all(&mut v);
    print_int(v[999].x);
    println(\"\");
    print_int(v[999].inner.b);
    println(\"\");
    print_f32(v[3].w);
    println(\"\");
    let last: P = v.pop();
    print_int(last.y);
    println(\"\");
    print_int(v.len());
    println(\"\");
    v[0] = last;
    print_int(v[0].x);
    println(\"\");
    let q: P = v[0];
    v[0].x = 5;
    print_int(q.x);
    println(\"\");
    print_int(v[0].x);
    println(\"\");
    v.push(P { flag: true, x: 77, w: 1.25, inner: In { a: 9, b: 10 }, y: 11 });
    print_int(v[v.len() - 1].x);
    println(\"\");
    print_int(v[v.len() - 1].inner.b);
    println(\"\");
    v.clear();
    print_int(v.len());
    println(\"\");
    v.reserve(10);
    v.push(make(4));
    print_int(v[0].y);
    println(\"\");
    let p: P = first(&v);
    print_int(p.inner.b);
    println(\"\");
    print_int(count(&v));
    println(\"\");
    let mut sm: Vec<Small> = Vec::new();
    let mut k: U16 = 0;
    @invariant(k >= 0)
    while k < 300 {
        sm.push(Small { k: k });
        k = k + 1;
    }
    let s: Small = first(&sm);
    print_int(sm[299].k as I64 + s.k as I64);
    println(\"\");
    let mut w: Vec<I32> = Vec::new();
    w.push(8);
    let w2: Vec<I32> = idv<Vec<I32>>(w);
    print_int(first(&w2));
    println(\"\");
    let twelve: I32 = 12;
    if 1 < twelve >> 1 {
        println(\"shift\");
    }
    v.free();
    print_int(v.len());
    println(\"\");
    return 0;
}
";

/// What the same steps print in Rust.
fn wanted() -> String {
    #[derive(Clone, Copy)]
    struct In {
        a: u8,
        b: i64,
    }
    #[derive(Clone, Copy)]
    struct P {
        flag: bool,
        x: i32,
        w: f32,
        inner: In,
        y: i64,
    }
    let make = |i: i32| P {
        flag: i % 2 == 0,
        x: i,
        w: i as f32 * 0.5,
        inner: In { a: 3, b: i as i64 * 1000 },
        y: i as i64 * i as i64,
    };
    let mut out = String::new();
    let mut put = |s: String| {
        out.push_str(&s);
        out.push('\n');
    };
    let mut v: Vec<P> = (0..1000).map(make).collect();
    put(v.len().to_string());
    let total: i64 = v.iter().map(|p| p.y + p.inner.b + p.inner.a as i64 + p.flag as i64).sum();
    put(total.to_string());
    put(v.iter().fold(0.0f32, |s, p| s + p.w).to_string());
    for p in v.iter_mut() {
        p.x += 1;
        p.inner.b += 7;
    }
    put(v[999].x.to_string());
    put(v[999].inner.b.to_string());
    put(v[3].w.to_string());
    let last = v.pop().unwrap();
    put(last.y.to_string());
    put(v.len().to_string());
    v[0] = last;
    put(v[0].x.to_string());
    let q = v[0];
    v[0].x = 5;
    put(q.x.to_string());
    put(v[0].x.to_string());
    v.push(P { flag: true, x: 77, w: 1.25, inner: In { a: 9, b: 10 }, y: 11 });
    put(v[v.len() - 1].x.to_string());
    put(v[v.len() - 1].inner.b.to_string());
    v.clear();
    put(v.len().to_string());
    v.push(make(4));
    put(v[0].y.to_string());
    put(v[0].inner.b.to_string());
    put(v.len().to_string());
    put((299 + 0).to_string());
    put(8.to_string());
    put("shift".to_string());
    put(0.to_string());
    out
}

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("vec_structs_{tag}"), pinned::SM_PINNED)
}

fn y(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).args(args).current_dir(dir).output().expect("run Y");
    (out.status.code(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// What `--jit` printed while running `main`.
fn jit_text(log: &str) -> &str {
    let marker = "Running main...\n";
    let from = log.find(marker).expect("--jit ran main") + marker.len();
    let to = log.rfind("\n[CPU JIT]").map_or(log.len(), |i| i + 1);
    &log[from..to.max(from)]
}

#[test]
fn vectors_of_structs_print_the_same_natively_and_in_the_jit() {
    let dir = scratch("host");
    let want = wanted();
    std::fs::write(dir.join("p.ysu"), PROGRAM).unwrap();
    let (code, log) = y(&dir, &["p.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    assert_eq!(jit_text(&log), want, "--jit");
    if verification::clang_host() {
        let (code, log) = y(&dir, &["p.ysu", "-o", "p"]);
        assert_eq!(code, Some(0), "{log}");
        let out = Command::new(dir.join("p")).current_dir(&dir).output().unwrap();
        assert!(out.status.success(), "{:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
        assert_eq!(String::from_utf8(out.stdout).unwrap(), want, "natively");
        // An element is a whole struct, and its size is the struct's: the
        // vector grows by `getelementptr %P, ptr null, i32 1` bytes. The
        // vector's element access tag says "a scalar element": a struct
        // element is loaded and stored without one.
        let (code, log) = y(&dir, &["p.ysu", "--emit-llvm", "-o", "p.ll"]);
        assert_eq!(code, Some(0), "{log}");
        let ir = std::fs::read_to_string(dir.join("p.ll")).unwrap();
        assert!(ir.contains("store %P "), "{ir}");
        assert!(ir.contains("getelementptr %P, ptr null, i32 1"), "{ir}");
        for line in ir.lines().filter(|l| l.contains("load %P") || l.contains("store %P ")) {
            assert!(!line.contains("!tbaa"), "{line}");
        }
    }
}

/// A read past the end stops the program with the line, natively and in
/// the JIT; the same program with the last index in range runs.
#[test]
fn an_index_past_the_end_stops_the_program() {
    let dir = scratch("bounds");
    let src = |n: &str| {
        format!(
            "struct P {{\n    x: I32,\n    y: I64,\n}}\nfn main() -> I32 {{\n    let mut v: Vec<P> = Vec::new();\n    v.push(P {{ x: 1, y: 2 }});\n    v.push(P {{ x: 3, y: 4 }});\n    print_int(v[{n}].y);\n    println(\"\");\n    return 0;\n}}\n"
        )
    };
    for (n, ok) in [("1", true), ("2", false)] {
        std::fs::write(dir.join("b.ysu"), src(n)).unwrap();
        let (code, log) = y(&dir, &["b.ysu", "--jit"]);
        if ok {
            assert_eq!(code, Some(0), "{log}");
            assert_eq!(jit_text(&log), "4\n");
        } else {
            assert_ne!(code, Some(0), "{log}");
            assert!(log.contains("line 9: index 2 is outside a Vec of length 2"), "{log}");
        }
        if verification::clang_host() {
            let (code, log) = y(&dir, &["b.ysu", "-o", "b"]);
            assert_eq!(code, Some(0), "{log}");
            let out = Command::new(dir.join("b")).current_dir(&dir).output().unwrap();
            let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            if ok {
                assert!(out.status.success() && text == "4\n", "{text}");
            } else {
                assert!(!out.status.success(), "{text}");
                assert!(text.contains("line 9: index 2 is outside a Vec of length 2"), "{text}");
            }
        }
    }
}

const HEADER: &str = "struct In { a: U8, b: I64 }
struct P { x: I32, inner: In }
struct S { name: String, x: I32 }
struct Empty { }
struct Arr { xs: [I32; 2] }
struct Ch { c: Charr }
struct Nest { s: S }
enum Col { Red, Green }
";

/// (statement in `main`, message); line 12 is the statement's.
const REFUSED: &[(&str, &str)] = &[
    ("let w: Vec<S> = Vec::new();", "`S`'s field `name` has type `String`, which a `Vec` element may not hold (manual 8.3)."),
    ("let w: Vec<Empty> = Vec::new();", "`Empty` has no field (manual 8.3)."),
    ("let w: Vec<Arr> = Vec::new();", "`Arr`'s field `xs` has type `[I32; 2]`, which a `Vec` element may not hold"),
    ("let w: Vec<Ch> = Vec::new();", "`Ch`'s field `c` has a type this program does not define (manual 8.3)."),
    ("let w: Vec<Nest> = Vec::new();", "`Nest`'s field `s` has type `S`, which a `Vec` element may not hold"),
    ("let w: Vec<Col> = Vec::new();", "`Col` is an enum (manual 8.3)."),
    ("let w: Vec<Vec<I32>> = Vec::new();", "A `Vec` of vectors is refused: a vector owns heap memory"),
    (
        "let w: Vec<P> = Vec::filled(3, v[0]);",
        "`Vec::filled(n, x)` fills a vector with copies of a number or `bool`; a `Vec<P>` of structs gets its elements from `push` (manual 8.3).",
    ),
    ("v.push(3);", "`v.push` takes a `P`, not `I32`."),
    ("v[0] = 5;", "Invalid assignment, types do not match."),
    ("let r = &v[0];", "a reference to a `Vec` element is refused: the element moves when the vector grows"),
    ("v[0] += 1;", "binary operands mismatch: expected P, got I32."),
    ("print_int(v[0]);", "`print_int` takes one integer"),
    ("let q: In = v[0];", "`q` is declared `In` and its value is `P`."),
    ("v[0].inner = 4;", "Invalid assignment, types do not match."),
    ("v[0].z = 4;", "struct `P` has no field `z`."),
    ("v[0].inner.q = 4;", "struct `In` has no field `q`."),
    ("let mut p: P = {};\n    p.z = 4;", "struct `P` has no field `z`."),
    ("let n: I32 = v.sum();", "`Vec` has no method `sum` (it has push, pop, len, clear, reserve and free)."),
];

#[test]
fn wrong_uses_are_refused_by_name() {
    let dir = scratch("refused");
    for (statement, message) in REFUSED {
        let line = if statement.contains('\n') { 13 } else { 12 };
        let program = format!(
            "{HEADER}fn main() -> I32 {{\n    let mut v: Vec<P> = Vec::new();\n    v.push(P {{ x: 1, inner: In {{ a: 2, b: 3 }} }});\n    {statement}\n    return 0;\n}}\n"
        );
        std::fs::write(dir.join("r.ysu"), &program).unwrap();
        for flags in [&["r.ysu", "--emit-llvm", "-o", "r.ll"][..], &["r.ysu", "--jit"]] {
            let (code, log) = y(&dir, flags);
            assert_ne!(code, Some(0), "{statement} {flags:?}\ncompiled");
            assert!(log.contains(&format!("Line {line}: ")) && log.contains(message), "{statement} {flags:?}\n{log}");
        }
    }
    // A parameter or a result: refused where it is declared.
    for (program, message) in [
        (
            "struct S { name: String }\nfn f(v: &mut Vec<S>) -> I64 {\n    return v.len();\n}\nfn main() -> I32 {\n    return 0;\n}\n",
            "Line 2: parameter `v` of `fn f` has type `&mut Vec<S>`: a `Vec` holds",
        ),
        (
            "enum Col { Red, Green }\nfn g() -> Vec<Col> {\n    let v: Vec<Col> = Vec::new();\n    return v;\n}\nfn main() -> I32 {\n    return 0;\n}\n",
            "Line 2: the result of `fn g` has type `Vec<Col>`: a `Vec` holds",
        ),
    ] {
        std::fs::write(dir.join("r.ysu"), program).unwrap();
        let (code, log) = y(&dir, &["r.ysu", "--jit"]);
        assert_ne!(code, Some(0), "{program}");
        assert!(log.contains(message), "{program}\n{log}");
    }
    // The positive control: the first two lines run, with the header's one
    // undefined type defined.
    let header = HEADER.replace("Charr", "I32");
    let program = format!(
        "{header}fn main() -> I32 {{\n    let mut v: Vec<P> = Vec::new();\n    v.push(P {{ x: 1, inner: In {{ a: 2, b: 3 }} }});\n    print_int(v[0].inner.b);\n    println(\"\");\n    return 0;\n}}\n"
    );
    std::fs::write(dir.join("r.ysu"), &program).unwrap();
    let (code, log) = y(&dir, &["r.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    assert_eq!(jit_text(&log), "3\n");
}

const ON_HOST: &str = "struct P {
    x: I32,
    y: I64,
}
fn main() -> I32 {
    let mut v: Vec<P> = Vec::new();
    v.push(P { x: 1, y: 2 });
    print_int(v[0].y);
    return 0;
}
";

#[test]
fn backends_without_a_heap_vector_refuse_it_by_name() {
    let dir = scratch("backends");
    std::fs::write(dir.join("h.ysu"), ON_HOST).unwrap();
    for (flags, message) in [
        (&["h.ysu", "--emit-cpu", "-o", "h.rs"][..], "[CPU Backend] `Vec::new` (line 6, col 25) cannot be lowered to host code."),
        (
            &["h.ysu", "--emit-native", "-o", "hn"][..],
            "[Native x86-64 Backend] a `let` of generic type `Vec<..>` (this backend computes only `I32` and `bool` values) (line 6, col 5) cannot be encoded.",
        ),
    ] {
        let (code, log) = y(&dir, flags);
        assert_ne!(code, Some(0), "{flags:?}");
        assert!(log.contains(message), "{flags:?}\n{log}");
    }
    assert!(!dir.join("h.rs").exists() && !dir.join("hn").exists());
    // Kernel code: no heap, so no `Vec` of any element type.
    for (body, message) in [
        (
            "kernel k(Out: GlobalMemory<I32>) {\n    let mut v: Vec<P> = Vec::new();\n    Out[0] = 1;\n}\n",
            "`Vec::new(...)` cannot be lowered for target sm_80: a `Vec` is a host vector on the heap (manual 8.3), and a kernel has no heap, so kernel code has no `Vec` of any element type - use a `GlobalMemory` buffer.",
        ),
        (
            "kernel k(v: Vec<P>, Out: GlobalMemory<I32>) {\n    Out[0] = 1;\n}\n",
            "kernel `k`'s parameter `v` has type `Vec<...>`, which this backend cannot pass in a `.param` slot",
        ),
    ] {
        std::fs::write(dir.join("k.ysu"), format!("struct P {{\n    x: I32,\n    y: I64,\n}}\n{body}")).unwrap();
        let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
        assert_ne!(code, Some(0), "{body}");
        assert!(log.contains(message), "{body}\n{log}");
        assert!(!dir.join("k.ptx").exists());
    }
    // The control: the same kernel without the vector is written.
    std::fs::write(dir.join("k.ysu"), "kernel k(Out: GlobalMemory<I32>) {\n    Out[0] = 1;\n}\n").unwrap();
    let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(dir.join("k.ptx").exists());
}

/// The LLVM backend finds the structs a `Vec` holds in the program it
/// emits, not in what the type checker last saw: called alone, in a thread
/// where nothing was checked, it lowers `Vec<P>`.
#[test]
fn the_llvm_backend_alone_knows_the_element_structs() {
    std::thread::spawn(|| {
        let tokens = y::lexer::Lexer::new(ON_HOST).tokenize();
        let ast = y::parser::Parser::new(tokens).parse_program().expect("parse");
        let mut emitter = y::llvm_emitter::LlvmEmitter::new();
        let ir = emitter.emit_program(&ast, &y::sentinel::HardwareProfile::default());
        assert!(emitter.emit_errors.is_empty(), "{:?}", emitter.emit_errors);
        assert!(ir.contains("store %P "), "{ir}");
    })
    .join()
    .unwrap();
}

/// The prover knows nothing of an element but its field's type: a `U32`
/// field read is at least 0, an `I64` field read may be negative.
#[test]
fn the_prover_reads_an_element_field_as_any_value_of_its_type() {
    let dir = scratch("prover");
    let src = |ty: &str| {
        format!(
            "struct P {{\n    x: I32,\n    y: {ty},\n}}\nfn total(v: &Vec<P>) -> I64 {{\n    let mut s: I64 = 0;\n    let mut i: I64 = 0;\n    @invariant(s >= 0 && i >= 0)\n    while i < v.len() && s < 1000000000000 {{\n        s = s + (v[i].y as I64);\n        i = i + 1;\n    }}\n    return s;\n}}\nfn main() -> I32 {{\n    let mut v: Vec<P> = Vec::new();\n    v.push(P {{ x: 1, y: 5 }});\n    print_int(total(&v));\n    println(\"\");\n    return 0;\n}}\n"
        )
    };
    pinned::mirror_solver(&pinned::repo(), &dir);
    for (ty, proves) in [("U32", true), ("U16", true), ("I64", false), ("I32", false)] {
        std::fs::write(dir.join("i.ysu"), src(ty)).unwrap();
        let (code, log) = y(&dir, &["i.ysu", "--jit"]);
        if proves {
            assert_eq!(code, Some(0), "{ty}\n{log}");
            assert_eq!(jit_text(&log), "5\n", "{ty}");
        } else {
            assert_ne!(code, Some(0), "{ty}\n{log}");
            assert!(
                log.contains("Line 9: [SMT Safety Verification Failed] Loop invariant preservation check failed."),
                "{ty}\n{log}"
            );
        }
    }
}

/// A circuit has no heap vectors.
#[cfg(feature = "zk")]
#[test]
fn the_circuit_target_refuses_vectors_by_name() {
    let dir = scratch("r1cs");
    for (src, message) in [
        (
            "struct P {\n    x: I32,\n    y: I32,\n}\nfn main(a: I32) -> I32 {\n    let mut v: Vec<P> = Vec::new();\n    v.push(P { x: a, y: 2 });\n    return v[0].x;\n}\n",
            "Line 6: `let v` is a `Vec`: a circuit has no heap vectors, of numbers or of structs (manual 8.3).",
        ),
        (
            "fn main(a: I32) -> I32 {\n    let mut v: Vec<I32> = Vec::new();\n    v.push(a);\n    return v[0];\n}\n",
            "Line 2: `let v` is a `Vec`: a circuit has no heap vectors",
        ),
        (
            "fn first(v: Vec<I32>) -> I32 {\n    return v[0];\n}\nfn main(a: I32) -> I32 {\n    return first(Vec::filled(3, a));\n}\n",
            "Line 5: `Vec::filled`: a circuit has no heap vectors, of numbers or of structs (manual 8.3).",
        ),
    ] {
        std::fs::write(dir.join("z.ysu"), src).unwrap();
        let (code, log) = y(&dir, &["z.ysu", "--target=r1cs"]);
        assert_ne!(code, Some(0), "{src}");
        assert!(log.contains(message), "{src}\n{log}");
        assert!(!dir.join("z.r1cs").exists());
    }
    std::fs::write(dir.join("z.ysu"), "fn main(a: I32) -> I32 {\n    return a + 1;\n}\n").unwrap();
    let (code, log) = y(&dir, &["z.ysu", "--target=r1cs"]);
    assert_eq!(code, Some(0), "{log}");
    assert!(dir.join("z.r1cs").exists());
}

/// `Vec<Vec<I32>>` and `idv<Vec<I32>>(w)` end in one `>>` token, which the
/// parser splits in two where a type's arguments close; where it then
/// backtracks (`x < y >> 1` is not a generic call), the split is undone and
/// `>>` is a shift again.
#[test]
fn shift_right_still_shifts_where_nested_generics_close() {
    let dir = scratch("shift");
    let src = "fn id<T>(x: T) -> T {\n    return x;\n}\nfn main() -> I32 {\n    let x: I32 = 1;\n    let y: I32 = 12;\n    let a: bool = x < y >> 1;\n    let b: I32 = y >> 2;\n    let c: bool = x < id<I32>(y);\n    let d: bool = x < y >> 2 >> 0;\n    let e: bool = 4 < y >> 2;\n    let mut w: Vec<I32> = Vec::new();\n    w.push(b);\n    let w2: Vec<I32> = id<Vec<I32>>(w);\n    if a {\n        println(\"a\");\n    }\n    print_int(b);\n    println(\"\");\n    if c {\n        println(\"c\");\n    }\n    if d {\n        println(\"d\");\n    }\n    if e {\n        println(\"e\");\n    }\n    print_int(w2[0]);\n    println(\"\");\n    return 0;\n}\n";
    std::fs::write(dir.join("s.ysu"), src).unwrap();
    let (code, log) = y(&dir, &["s.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    // 12 >> 1 = 6, 12 >> 2 = 3: `e` (4 < 3) is false, the control.
    assert_eq!(jit_text(&log), "a\n3\nc\nd\n3\n");
    // `q < r < s >> 1`: `q<r<s>>` is tried as a generic call, which splits
    // the `>>` and then fails at `1`; the `>>` is put back, so the line
    // parses (as comparisons, which the checker refuses), not "Syntax Error".
    std::fs::write(
        dir.join("u.ysu"),
        "fn main() -> I32 {\n    let p: I32 = 1;\n    let q: I32 = 2;\n    let r: I32 = 3;\n    let s: I32 = 4;\n    let a: bool = p < q < r < s >> 1;\n    return 0;\n}\n",
    )
    .unwrap();
    let (code, log) = y(&dir, &["u.ysu", "--emit-llvm", "-o", "u.ll"]);
    assert_ne!(code, Some(0), "{log}");
    assert!(!log.contains("Syntax Error") && log.contains("Line 6: binary operands mismatch: expected bool, got I32."), "{log}");
    // A nested `Vec` parses, and the checker refuses it by name.
    std::fs::write(dir.join("n.ysu"), "fn f(v: &Vec<Vec<I32>>) -> I64 {\n    return v.len();\n}\nfn main() -> I32 {\n    return 0;\n}\n").unwrap();
    let (code, log) = y(&dir, &["n.ysu", "--jit"]);
    assert_ne!(code, Some(0), "{log}");
    assert!(
        log.contains("Line 1: parameter `v` of `fn f` has type `&Vec<Vec<I32>>`: a `Vec` holds")
            && log.contains("A `Vec` of vectors is refused"),
        "{log}"
    );
}

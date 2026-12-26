//! `HashMap<K, V>` (manual 8.3): K an integer type, V a number, `bool` or a
//! struct a `Vec` could hold. `insert`, `get`, `get_or`, `contains`,
//! `remove`, `len`, `keys`, `clear`, `free`.
//!
//! Random programs (inserts, removes, reads; growth, removed slots reused)
//! run natively and in the JIT and print what Rust's own `HashMap` gives for
//! the same steps: the number of keys, sums of what was read, how many
//! removes and lookups hit, and the keys and values left. `keys()` gives the
//! same order natively and in the JIT. Wrong uses are refused by name; so is
//! a map in kernel code, `--emit-cpu`, `--emit-native` and `--target=r1cs`.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("hash_map_{tag}"), pinned::SM_PINNED)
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

/// The program's output natively (when clang is here) and in the JIT, which
/// must be the same; and the exit code.
fn run_both(dir: &Path, name: &str, src: &str) -> (Option<i32>, String) {
    std::fs::write(dir.join(format!("{name}.ysu")), src).unwrap();
    let (jcode, log) = y(dir, &[&format!("{name}.ysu"), "--jit"]);
    let jit = if jcode == Some(0) { jit_text(&log).to_string() } else { log.clone() };
    if verification::clang_host() {
        let (code, log) = y(dir, &[&format!("{name}.ysu"), "-o", name]);
        assert_eq!(code, Some(0), "{log}");
        let out = Command::new(dir.join(name)).current_dir(dir).output().unwrap();
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        if out.status.success() {
            assert_eq!(text, jit, "natively and in the JIT\n{log}");
        } else {
            assert!(jcode != Some(0), "the JIT ran, natively it failed: {text}");
            assert!(jit.contains(text.trim_end()), "natively: {text}\nJIT: {jit}");
        }
        return (out.status.code(), text);
    }
    (jcode, jit)
}

/// One random program: its key and value types and how each is made.
struct Case {
    tag: &'static str,
    steps: i64,
    seed: i64,
    /// Y: the key's type, and its `let` from `r` (an `I64`, 0 to 2^27).
    key_ty: &'static str,
    key_let: &'static str,
    /// The same key in Rust, as an `i128` (so every key type fits).
    key: fn(i64) -> i128,
    /// Y: the value's type and its expression from `t`, the step's number.
    val_ty: &'static str,
    val: &'static str,
    /// Y: the default of `get_or`, and the statement that adds a value `w`
    /// read from the map to `sum` (an `I64`) or `fsum` (an `F64`).
    default: &'static str,
    add: &'static str,
    /// Rust: the value at step `t` (-1: `get_or`'s default).
    rust_val: fn(i64) -> Val,
    /// Y: what the fingerprint of the keys left adds for key `k`.
    key_print: &'static str,
    rust_key_print: fn(i128) -> i64,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Val {
    Int(i64),
    Pair(i32, i64),
    Bool(bool),
    Float(f64),
}

fn add(v: Val, sum: &mut i64, fsum: &mut f64) {
    match v {
        Val::Int(i) => *sum += i,
        Val::Pair(x, y) => *sum += x as i64 + y,
        Val::Bool(b) => *sum += b as i64,
        Val::Float(f) => *fsum += f,
    }
}

fn program(c: &Case) -> String {
    format!(
        "struct P {{
    x: I32,
    y: I64,
}}
fn next(x: I64) -> I64 {{
    return (x * 1103515245 + 12345) % 2147483648;
}}
fn main() -> I32 {{
    let mut m: HashMap<{kt}, {vt}> = HashMap::new();
    let mut x: I64 = {seed};
    let mut sum: I64 = 0;
    let mut fsum: F64 = 0.0;
    let mut removed: I64 = 0;
    let mut found: I64 = 0;
    let mut t: I64 = 0;
    @invariant(t >= 0)
    while t < {steps} {{
        x = next(x);
        let op: I64 = x % 10;
        let r: I64 = x / 16;
        {key_let}
        if op < 5 {{
            m.insert(k, {val});
        }} else if op < 7 {{
            if m.remove(k) {{
                removed = removed + 1;
            }}
        }} else if op == 7 {{
            if m.contains(k) {{
                found = found + 1;
            }}
        }} else if op == 8 {{
            let w: {vt} = m.get_or(k, {default});
            {add}
        }} else {{
            if m.contains(k) {{
                let w: {vt} = m.get(k);
                {add}
            }}
        }}
        t = t + 1;
    }}
    print_int(m.len());
    println(\"\");
    print_int(sum);
    println(\"\");
    print_f64(fsum);
    println(\"\");
    print_int(removed);
    println(\"\");
    print_int(found);
    println(\"\");
    let ks: Vec<{kt}> = m.keys();
    print_int(ks.len());
    println(\"\");
    let mut kp: I64 = 0;
    sum = 0;
    fsum = 0.0;
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < ks.len() {{
        let k: {kt} = ks[i];
        kp = kp + {key_print};
        let w: {vt} = m.get(k);
        {add}
        i = i + 1;
    }}
    print_int(kp);
    println(\"\");
    print_int(sum);
    println(\"\");
    print_f64(fsum);
    println(\"\");
    m.clear();
    print_int(m.len());
    println(\"\");
    m.free();
    return 0;
}}
",
        kt = c.key_ty,
        vt = c.val_ty,
        seed = c.seed,
        steps = c.steps,
        key_let = c.key_let,
        val = c.val,
        default = c.default,
        add = c.add,
        key_print = c.key_print,
    )
}

/// The same steps with Rust's `HashMap`.
fn expected(c: &Case) -> String {
    let next = |x: i64| (x * 1103515245 + 12345) % 2147483648;
    let mut m: HashMap<i128, Val> = HashMap::new();
    let (mut x, mut sum, mut fsum, mut removed, mut found) = (c.seed, 0i64, 0f64, 0i64, 0i64);
    let default = (c.rust_val)(-1);
    for step in 0..c.steps {
        x = next(x);
        let (op, r) = (x % 10, x / 16);
        let k = (c.key)(r);
        if op < 5 {
            m.insert(k, (c.rust_val)(step));
        } else if op < 7 {
            removed += m.remove(&k).is_some() as i64;
        } else if op == 7 {
            found += m.contains_key(&k) as i64;
        } else if op == 8 {
            add(*m.get(&k).unwrap_or(&default), &mut sum, &mut fsum);
        } else if let Some(v) = m.get(&k) {
            add(*v, &mut sum, &mut fsum);
        }
    }
    let (mut kp, mut sum2, mut fsum2) = (0i64, 0i64, 0f64);
    // Rust's own order differs; the sums of whole numbers do not, and a
    // float sum is compared only where every term is exact (see the cases).
    for (k, v) in &m {
        kp += (c.rust_key_print)(*k);
        add(*v, &mut sum2, &mut fsum2);
    }
    format!(
        "{}\n{}\n{:?}\n{}\n{}\n{}\n{}\n{}\n{:?}\n0\n",
        m.len(),
        sum,
        fsum,
        removed,
        found,
        m.len(),
        kp,
        sum2,
        fsum2
    )
}

fn cases() -> Vec<Case> {
    vec![
        // Signed keys, negative too, from 2,001 values: many replaced, many
        // removed slots reused.
        Case {
            tag: "i64_i32",
            steps: 200_000,
            seed: 1,
            key_ty: "I64",
            key_let: "let k: I64 = r % 2001 - 1000;",
            key: |r| (r % 2001 - 1000) as i128,
            val_ty: "I32",
            val: "t % 100000 - 50000",
            default: "-1",
            add: "sum = sum + (w as I64);",
            rust_val: |s| Val::Int(if s < 0 { -1 } else { s % 100000 - 50000 }),
            key_print: "k * k",
            rust_key_print: |k| (k * k) as i64,
        },
        // Narrow unsigned keys (all 256 of them) and a struct value.
        Case {
            tag: "u8_struct",
            steps: 50_000,
            seed: 7,
            key_ty: "U8",
            key_let: "let k: U8 = r % 256;",
            key: |r| (r % 256) as i128,
            val_ty: "P",
            val: "P { x: (t % 1000) as I32, y: t * 3 }",
            default: "P { x: -1, y: 0 }",
            add: "sum = sum + (w.x as I64) + w.y;",
            rust_val: |s| if s < 0 { Val::Pair(-1, 0) } else { Val::Pair((s % 1000) as i32, s * 3) },
            key_print: "(k as I64) * 3",
            rust_key_print: |k| (k * 3) as i64,
        },
        // Unsigned keys at and above 2^63, nearly all distinct: the table
        // grows to tens of thousands of slots. A `bool` value.
        Case {
            tag: "u64_bool",
            steps: 60_000,
            seed: 11,
            key_ty: "U64",
            key_let: "let k: U64 = (r as U64) * 137438953472;",
            key: |r| r as i128 * 137438953472,
            val_ty: "bool",
            val: "t % 3 == 0",
            default: "true",
            add: "if w {\n                sum = sum + 1;\n            }",
            rust_val: |s| Val::Bool(s < 0 || s % 3 == 0),
            key_print: "((k / 137438953472) as I64) % 1000",
            rust_key_print: |k| ((k / 137438953472) % 1000) as i64,
        },
        // `I16` keys and an `F64` value, each an exact multiple of 1/4 small
        // enough that every sum is exact, in any order.
        Case {
            tag: "i16_f64",
            steps: 50_000,
            seed: 5,
            key_ty: "I16",
            key_let: "let k: I16 = r % 30001 - 15000;",
            key: |r| (r % 30001 - 15000) as i128,
            val_ty: "F64",
            val: "(t as F64) * 0.25",
            default: "-1.0",
            add: "fsum = fsum + w;",
            rust_val: |s| Val::Float(if s < 0 { -1.0 } else { s as f64 * 0.25 }),
            key_print: "k as I64",
            rust_key_print: |k| k as i64,
        },
    ]
}

/// Rust prints an `f64` with `{:?}` as `1.0` where Y's `print_f64` prints
/// `{}`'s `1`; the expected text uses Y's form.
fn y_floats(text: &str) -> String {
    text.lines()
        .map(|l| match l.parse::<f64>() {
            Ok(f) if l.contains('.') || l.contains("inf") || l.contains("NaN") => format!("{}", f),
            _ => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

#[test]
fn random_programs_print_what_rusts_hash_map_gives() {
    let dir = scratch("random");
    for c in cases() {
        let (code, text) = run_both(&dir, c.tag, &program(&c));
        assert_eq!(code, Some(0), "{}: {text}", c.tag);
        assert_eq!(text, y_floats(&expected(&c)), "{}", c.tag);
    }
}

/// `keys()` lists the keys in the table's order, which depends only on the
/// keys and the order of the steps: the same natively and in the JIT (each
/// run of `run_both` compares the two), and the same in two runs.
#[test]
fn keys_come_in_the_same_order_every_run() {
    let dir = scratch("order");
    let src = "fn main() -> I32 {
    let mut m: HashMap<I32, I32> = HashMap::new();
    let mut i: I32 = 0;
    @invariant(i >= 0)
    while i < 40 {
        m.insert(i * 7919 % 1000, i);
        i = i + 1;
    }
    let removed: bool = m.remove(919);
    let ks: Vec<I32> = m.keys();
    let mut j: I64 = 0;
    @invariant(j >= 0)
    while j < ks.len() {
        print_int(ks[j]);
        println(\"\");
        j = j + 1;
    }
    return 0;
}
";
    let (code, first) = run_both(&dir, "order", src);
    assert_eq!(code, Some(0), "{first}");
    let (_, second) = run_both(&dir, "order", src);
    assert_eq!(first, second);
    let mut got: Vec<i64> = first.lines().map(|l| l.parse().unwrap()).collect();
    assert_eq!(got.len(), 39);
    // Not sorted (a hash order), and exactly the keys left.
    assert!(got.windows(2).any(|w| w[0] > w[1]), "{got:?}");
    got.sort();
    let mut want: Vec<i64> = (0..40).map(|i| i * 7919 % 1000).filter(|k| *k != 919).collect();
    want.sort();
    assert_eq!(got, want);
}

const EXAMPLE: &str = "struct P {
    x: I32,
    y: I64,
}
fn count(m: &HashMap<I64, I32>, k: I64) -> I32 {
    return m.get_or(k, 0);
}
fn bump(m: &mut HashMap<I64, I32>, k: I64) {
    m.insert(k, m.get_or(k, 0) + 1);
}
fn take<K, T>(m: &HashMap<K, T>, k: K) -> T {
    return m.get(k);
}
fn size<M>(m: &M) -> I64 {
    return m.len();
}
fn main() -> I32 {
    let mut m: HashMap<I64, I32> = HashMap::new();
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < 1000 {
        bump(&mut m, i % 37);
        i = i + 1;
    }
    print_int(m.len());
    println(\"\");
    print_int(count(&m, 0));
    println(\"\");
    print_int(count(&m, 36));
    println(\"\");
    print_int(count(&m, 99));
    println(\"\");
    if m.remove(5) {
        println(\"removed\");
    }
    if !m.remove(5) {
        println(\"not twice\");
    }
    print_int(m.len());
    println(\"\");
    let mut ps: HashMap<U8, P> = HashMap::new();
    ps.insert(200, P { x: 1, y: 2 });
    ps.insert(7, P { x: 3, y: 4 });
    ps.insert(200, P { x: 5, y: 6 });
    let q: P = take(&ps, 200);
    print_int(q.y);
    println(\"\");
    print_int(size(&ps));
    println(\"\");
    m.clear();
    if !m.contains(0) {
        println(\"cleared\");
    }
    m.insert(-3, 9);
    print_int(take(&m, -3));
    println(\"\");
    m.free();
    print_int(m.len());
    println(\"\");
    let z: P = ps.get(9);
    return 0;
}
";

/// Passing a map, generic functions over one, a struct value, replacing a
/// value, removing twice, `clear` and `free`; and `get` of a missing key
/// stops the program with the line and the key.
#[test]
fn the_manuals_operations_and_a_missing_key() {
    let dir = scratch("example");
    let (code, text) = run_both(&dir, "ex", EXAMPLE);
    assert_eq!(code, Some(1), "{text}");
    assert!(
        text.starts_with("37\n28\n27\n0\nremoved\nnot twice\n36\n6\n2\ncleared\n9\n0\n")
            && text.contains("Y: line 60: key 9 is not in the HashMap"),
        "{text}"
    );
    // An unsigned key prints as one.
    let src = "fn main() -> I32 {\n    let mut m: HashMap<U64, I32> = HashMap::new();\n    let half: U64 = 9223372036854775807;\n    let big: U64 = half * 2 + 1;\n    m.insert(1, 1);\n    print_int(m.get(big));\n    return 0;\n}\n";
    let (code, text) = run_both(&dir, "u", src);
    assert_eq!(code, Some(1), "{text}");
    assert!(text.contains("Y: line 6: key 18446744073709551615 is not in the HashMap"), "{text}");
    let src = "fn main() -> I32 {\n    let mut m: HashMap<U8, I32> = HashMap::new();\n    let k: U8 = 200;\n    m.insert(k, 1);\n    print_int(m.get(k));\n    println(\"\");\n    let j: U8 = 201;\n    print_int(m.get(j));\n    return 0;\n}\n";
    let (code, text) = run_both(&dir, "u8", src);
    assert_eq!(code, Some(1), "{text}");
    assert!(text.starts_with("1\n") && text.contains("Y: line 8: key 201 is not in the HashMap"), "{text}");
}

const HEADER: &str = "struct P { x: I32, y: I64 }
struct S { name: String }
";

/// (statement in `main`, message); line 6 is the statement's.
const REFUSED: &[(&str, &str)] = &[
    ("print_int(m[1]);", "a `HashMap` is read with `m.get(k)` (or `m.get_or(k, d)`) and written with `m.insert(k, v)`, not indexed (manual 8.3)."),
    ("m[1] = 5;", "a `HashMap` is read with `m.get(k)`"),
    ("let w: HashMap<F64, I32> = HashMap::new();", "A key is an integer type (I8 to I64, U8 to U64), not `F64` (manual 8.3)."),
    ("let w: HashMap<bool, I32> = HashMap::new();", "A key is an integer type (I8 to I64, U8 to U64), not `bool`"),
    ("let w: HashMap<I64, S> = HashMap::new();", "not `S`. `S`'s field `name` has type `String`, which a `Vec` element may not hold"),
    ("let w: HashMap<I64, String> = HashMap::new();", "A value is a type a `Vec` holds (a number, `bool` or a struct of these), not `String` (manual 8.3)."),
    ("let w: HashMap<I64, Vec<I32>> = HashMap::new();", "not `Vec<I32>`. A `Vec` of vectors is refused"),
    ("let w: HashMap<I64> = HashMap::new();", "`HashMap` takes two types, the key's and the value's: `HashMap<K, V>` (manual 8.3)."),
    ("let w = HashMap::new();", "`HashMap::new`: a map is made with `HashMap::new()` and takes its types from an annotation"),
    ("let w: HashMap<I64, I32> = HashMap::with_capacity(3);", "`HashMap::with_capacity`: a map is made with `HashMap::new()`"),
    ("m.insert(true, 2);", "the key of `m.insert` is `I64`, not `bool`."),
    ("m.insert(1, 2.5);", "the value of `m.insert` is `I32`, not `F32`."),
    ("let d: I32 = m.get_or(1, 2.5);", "the default of `m.get_or` is `I32`, not `F32`."),
    ("m.insert(1);", "`m.insert` takes 2 arguments, not 1."),
    ("let b: bool = m.get(1);", "`b` is declared `bool` and its value is `I32`."),
    ("m.sort();", "`HashMap` has no method `sort` (it has insert, get, get_or, contains, remove, len, keys, clear and free)."),
    ("let r: &HashMap<I64, I32> = &m;\n    r.insert(1, 2);", "`r.insert` changes the map, and `r` is a shared reference (`&`); pass `&mut`."),
];

#[test]
fn wrong_uses_are_refused_by_name() {
    let dir = scratch("refused");
    for (statement, message) in REFUSED {
        let line = if statement.contains('\n') { 7 } else { 6 };
        let program = format!(
            "{HEADER}fn main() -> I32 {{\n    let mut m: HashMap<I64, I32> = HashMap::new();\n    m.insert(1, 2);\n    {statement}\n    return 0;\n}}\n"
        );
        std::fs::write(dir.join("r.ysu"), &program).unwrap();
        for flags in [&["r.ysu", "--emit-llvm", "-o", "r.ll"][..], &["r.ysu", "--jit"]] {
            let (code, log) = y(&dir, flags);
            assert_ne!(code, Some(0), "{statement} {flags:?}\ncompiled");
            assert!(log.contains(&format!("Line {line}: ")) && log.contains(message), "{statement} {flags:?}\n{log}");
        }
    }
    // The positive control: the first lines run.
    let program = format!(
        "{HEADER}fn main() -> I32 {{\n    let mut m: HashMap<I64, I32> = HashMap::new();\n    m.insert(1, 2);\n    print_int(m.get(1));\n    println(\"\");\n    return 0;\n}}\n"
    );
    std::fs::write(dir.join("r.ysu"), &program).unwrap();
    let (code, log) = y(&dir, &["r.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    assert_eq!(jit_text(&log), "2\n");
    // Declarations: a parameter of a map Y does not have, and a struct field
    // that is a map or a vector, refused where they are written. (A `Vec`
    // field used to compile, and `h.v.push(3)` crashed on a null header.)
    for (program, message) in [
        (
            "fn bad(m: &HashMap<F64, I32>) -> I64 {\n    return 0;\n}\nfn main() -> I32 {\n    return 0;\n}\n",
            "Line 1: parameter `m` of `fn bad` has type `&HashMap<F64, I32>`, which is not a map Y has.",
        ),
        (
            "struct H {\n    v: Vec<I32>,\n}\nfn main() -> I32 {\n    let mut h: H = {};\n    h.v.push(3);\n    return 0;\n}\n",
            "Line 2: field `v` of struct `H` is a `Vec`: a struct cannot hold a vector or a map (manual 8.3)",
        ),
        (
            "struct H {\n    m: HashMap<I64, I32>,\n}\nfn main() -> I32 {\n    return 0;\n}\n",
            "Line 2: field `m` of struct `H` is a `HashMap`: a struct cannot hold a vector or a map",
        ),
    ] {
        std::fs::write(dir.join("d.ysu"), program).unwrap();
        let (code, log) = y(&dir, &["d.ysu", "--jit"]);
        assert_ne!(code, Some(0), "{program}");
        assert!(log.contains(message), "{program}\n{log}");
    }
}

#[test]
fn backends_without_a_heap_map_refuse_it_by_name() {
    let dir = scratch("backends");
    let src = "fn main() -> I32 {\n    let mut m: HashMap<I64, I32> = HashMap::new();\n    m.insert(1, 2);\n    print_int(m.get(1));\n    return 0;\n}\n";
    std::fs::write(dir.join("h.ysu"), src).unwrap();
    for (flags, message) in [
        (&["h.ysu", "--emit-cpu", "-o", "h.rs"][..], "[CPU Backend] `HashMap::new` (line 2, col 36) cannot be lowered to host code."),
        (&["h.ysu", "--emit-native", "-o", "hn"][..], "[Native x86-64 Backend] a `let` of generic type `HashMap<..>`"),
    ] {
        let (code, log) = y(&dir, flags);
        assert_ne!(code, Some(0), "{flags:?}");
        assert!(log.contains(message), "{flags:?}\n{log}");
    }
    assert!(!dir.join("h.rs").exists() && !dir.join("hn").exists());
    for (body, message) in [
        (
            "kernel k(Out: GlobalMemory<I32>) {\n    let mut m: HashMap<I64, I32> = HashMap::new();\n    Out[0] = 1;\n}\n",
            "`HashMap::new(...)` cannot be lowered for target sm_80: a `HashMap` is a host map on the heap (manual 8.3), and a kernel has no heap - use a `GlobalMemory` buffer",
        ),
        (
            "kernel k(m: HashMap<I64, I32>, Out: GlobalMemory<I32>) {\n    Out[0] = 1;\n}\n",
            "kernel `k`'s parameter `m` has type `HashMap<...>`, which this backend cannot pass in a `.param` slot",
        ),
    ] {
        std::fs::write(dir.join("k.ysu"), body).unwrap();
        let (code, log) = y(&dir, &["k.ysu", "--emit-ptx", "-o", "k.ptx"]);
        assert_ne!(code, Some(0), "{body}");
        assert!(log.contains(message), "{body}\n{log}");
        assert!(!dir.join("k.ptx").exists());
    }
}

/// The prover reads `m.get(k)` and `m.get_or(k, d)` as any value of the
/// map's value type, `m.contains(k)` as either answer, and a map's methods
/// and `&mut m` passed to a call as changing no variable it tracks.
#[test]
fn the_prover_reads_a_map_by_its_types() {
    let dir = scratch("prover");
    pinned::mirror_solver(&pinned::repo(), &dir);
    let sum = |vt: &str| {
        format!(
            "fn add_one(m: &mut HashMap<I64, {vt}>, k: I64) {{\n    m.insert(k, 1);\n}}\nfn main() -> I32 {{\n    let mut m: HashMap<I64, {vt}> = HashMap::new();\n    m.insert(3, 7);\n    let mut s: I64 = 0;\n    let mut i: I64 = 0;\n    @invariant(s >= 0 && i >= 0)\n    while i < 100 && s < 1000000000 {{\n        s = s + (m.get_or(i, 0) as I64);\n        add_one(&mut m, i + 1000);\n        i = i + 1;\n    }}\n    print_int(s);\n    println(\"\");\n    return 0;\n}}\n"
        )
    };
    for (vt, proves) in [("U32", true), ("U16", true), ("I32", false), ("I64", false)] {
        std::fs::write(dir.join("p.ysu"), sum(vt)).unwrap();
        let (code, log) = y(&dir, &["p.ysu", "--jit"]);
        if proves {
            assert_eq!(code, Some(0), "{vt}\n{log}");
            assert_eq!(jit_text(&log), "7\n", "{vt}");
        } else {
            assert_ne!(code, Some(0), "{vt}\n{log}");
            assert!(
                log.contains("Line 10: [SMT Safety Verification Failed] Loop invariant preservation check failed."),
                "{vt}\n{log}"
            );
        }
    }
    let len = "fn main() -> I32 {\n    let mut m: HashMap<I64, U32> = HashMap::new();\n    m.insert(50, 7);\n    m.insert(51, 7);\n    let mut i: I64 = 0;\n    @invariant(i >= 0)\n    while i < m.len() {\n        i = i + 1;\n    }\n    print_int(i);\n    println(\"\");\n    return 0;\n}\n";
    std::fs::write(dir.join("l.ysu"), len).unwrap();
    let (code, log) = y(&dir, &["l.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    assert_eq!(jit_text(&log), "2\n");
    let cond = "fn main() -> I32 {\n    let mut m: HashMap<I64, U32> = HashMap::new();\n    m.insert(50, 7);\n    let mut i: I64 = 0;\n    @invariant(i >= 0)\n    while i < 100 && !m.contains(i) {\n        i = i + 1;\n    }\n    print_int(i);\n    println(\"\");\n    return 0;\n}\n";
    std::fs::write(dir.join("c.ysu"), cond).unwrap();
    let (code, log) = y(&dir, &["c.ysu", "--jit"]);
    assert_eq!(code, Some(0), "{log}");
    assert_eq!(jit_text(&log), "50\n");
}

/// A circuit has no heap maps.
#[cfg(feature = "zk")]
#[test]
fn the_circuit_target_refuses_maps_by_name() {
    let dir = scratch("r1cs");
    for (src, message) in [
        (
            "fn main(a: I32) -> I32 {\n    let mut m: HashMap<I64, I32> = HashMap::new();\n    m.insert(1, a);\n    return m.get(1);\n}\n",
            "Line 2: `let m` is a `HashMap`: a circuit has no heap maps (manual 8.3).",
        ),
        (
            "fn size(m: HashMap<I64, I32>) -> I64 {\n    return m.len();\n}\nfn main(a: I32) -> I32 {\n    let n: I64 = size(HashMap::new());\n    return a;\n}\n",
            "Line 5: `HashMap::new`: a circuit has no heap maps (manual 8.3).",
        ),
    ] {
        std::fs::write(dir.join("z.ysu"), src).unwrap();
        let (code, log) = y(&dir, &["z.ysu", "--target=r1cs"]);
        assert_ne!(code, Some(0), "{src}");
        assert!(log.contains(message), "{src}\n{log}");
        assert!(!dir.join("z.r1cs").exists());
    }
}

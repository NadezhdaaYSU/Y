//! A program's command-line arguments and whole files, as typed byte
//! vectors (LLVM host backend, 2026-12-02): `args_len()`, `arg(i)` and
//! `read_file(&path)`. Before these, host code had no way to read input in
//! `@safe` (`File_read_to_string` returns the C runtime's untyped string,
//! `@unsafe` only), and a proof checker reads a formula and a proof.
//!
//! And three changes to the invariant prover that loops over input need:
//! a vector declared in the loop body is known to be one (the body is
//! verified after its scope has gone, so `f(&v)` counted as handing out a
//! reference to anything); a store to a vector's element no longer stops the
//! prover slicing the body down to what the invariant reads; and an integer
//! cast is modelled (the same number when it fits, and its fit an obligation
//! when the new type is narrower).
//!
//! These tests RUN the programs, and pair each refusal with an accepted form.
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

fn y(path: &Path, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .arg(path)
        .args(args)
        .current_dir(path.parent().unwrap())
        .output()
        .expect("run Y");
    (out.status.success(), format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

fn source(tag: &str, src: &str) -> PathBuf {
    let dir = pinned::pinned_scratch(&format!("io_{tag}"), pinned::SM_PINNED);
    let path = dir.join(format!("{tag}.ysu"));
    std::fs::write(&path, src).unwrap();
    path
}

fn build(tag: &str, src: &str) -> PathBuf {
    let path = source(tag, src);
    let bin = path.with_extension("bin");
    let (ok, out) = y(&path, &["-o", bin.to_str().unwrap()]);
    assert!(ok && bin.exists(), "{tag} did not build: {out}");
    bin
}

fn refused(tag: &str, src: &str) -> String {
    let path = source(tag, src);
    let bin = path.with_extension("bin");
    let (ok, out) = y(&path, &["-o", bin.to_str().unwrap()]);
    assert!(!ok && !bin.exists(), "{tag} built, and must not: {out}");
    out
}

/// (exit code, output) of `bin` run with `args` in its own directory.
fn exec(bin: &Path, args: &[&str]) -> (Option<i32>, String) {
    let r = Command::new(bin).args(args).current_dir(bin.parent().unwrap()).output().expect("run the program");
    (r.status.code(), format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr)))
}

/// Prints the argument count, then for each argument its length, its bytes'
/// sum, the file's length, its bytes' sum and its newlines, one per line.
/// Every loop is proved; the file vector is declared in the loop body and
/// passed by reference.
const CAT: &str = "fn sum(b: &Vec<U8>) -> I64 {
    let mut s: I64 = 0;
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < b.len() {
        s = s + (b[i] as I64);
        i = i + 1;
    }
    return s;
}

fn lines(b: &Vec<U8>) -> I64 {
    let mut n: I64 = 0;
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < b.len() && (b[i] as I64) >= 0 {
        if (b[i] as I64) == 10 {
            n = n + 1;
        }
        i = i + 1;
    }
    return n;
}

fn main() -> I32 {
    print_int(args_len());
    println(\"\");
    let mut k: I64 = 0;
    @invariant(k >= 0)
    while k < args_len() {
        let a: Vec<U8> = arg(k);
        print_int(a.len());
        println(\"\");
        print_int(sum(&a));
        println(\"\");
        let f: Vec<U8> = read_file(&a);
        print_int(f.len());
        println(\"\");
        print_int(sum(&f));
        println(\"\");
        print_int(lines(&f));
        println(\"\");
        k = k + 1;
    }
    return 0;
}
";

fn numbers(out: &str) -> Vec<i64> {
    out.lines().map(|l| l.trim().parse().unwrap_or_else(|_| panic!("not a number: {l:?} in\n{out}"))).collect()
}

#[test]
fn arguments_and_files_arrive_as_bytes() {
    let bin = build("cat", CAT);
    let dir = bin.parent().unwrap();
    std::fs::write(dir.join("three.txt"), "one\ntwo\nthree\n").unwrap();
    std::fs::write(dir.join("empty.txt"), "").unwrap();
    // Larger than the runtime's first 64 KiB buffer, every byte value.
    let big: Vec<u8> = (0..300_001u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    std::fs::write(dir.join("big.bin"), &big).unwrap();
    let (code, out) = exec(&bin, &["three.txt", "empty.txt", "big.bin"]);
    assert_eq!(code, Some(0), "{out}");
    let s = |b: &[u8]| b.iter().map(|&x| x as i64).sum::<i64>();
    let nl = |b: &[u8]| b.iter().filter(|&&x| x == 10).count() as i64;
    let text = b"one\ntwo\nthree\n";
    assert_eq!(
        numbers(&out),
        vec![
            3,
            9, s(b"three.txt"), 14, s(text), 3,
            9, s(b"empty.txt"), 0, 0, 0,
            7, s(b"big.bin"), big.len() as i64, s(&big), nl(&big),
        ],
        "{out}"
    );
    let (code, out) = exec(&bin, &[]);
    assert_eq!((code, numbers(&out)), (Some(0), vec![0]), "{out}");
    // A pipe cannot be measured before it is read: the bytes from stdin.
    let mut child = Command::new(&bin)
        .arg("/dev/stdin")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(&big[..100_000]).unwrap();
    }
    let r = child.wait_with_output().unwrap();
    let out = String::from_utf8_lossy(&r.stdout).to_string();
    let n = numbers(&out);
    assert_eq!((n[3], n[4]), (100_000, s(&big[..100_000])), "{out}");
}

#[test]
fn a_file_that_cannot_be_read_stops_the_program() {
    let bin = build("cat_missing", CAT);
    let (code, out) = exec(&bin, &["no_such_file.txt"]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("line 36: cannot read the file 'no_such_file.txt': No such file or directory"), "{out}");
    // A directory opens but does not read.
    let (code, out) = exec(&bin, &["."]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("'.'"), "{out}");
    // An empty name.
    let (code, out) = exec(&bin, &[""]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("the name is empty or holds a 0 byte"), "{out}");
}

#[test]
fn an_argument_past_the_last_stops_the_program() {
    let src = "fn main() -> I32 {
    let a: Vec<U8> = arg(2);
    print_int(a.len());
    return 0;
}
";
    let bin = build("arg_past", src);
    let (code, out) = exec(&bin, &["x", "y"]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("line 2: argument 2 asked for, and the program has 2"), "{out}");
    let (code, out) = exec(&bin, &["x", "y", "zzzz"]);
    assert_eq!((code, out.trim()), (Some(0), "4"), "{out}");
    let src = "fn main() -> I32 {
    let i: I64 = 0 - 1;
    let a: Vec<U8> = arg(i);
    return 0;
}
";
    let bin = build("arg_negative", src);
    let (code, out) = exec(&bin, &["x"]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("argument -1 asked for"), "{out}");
}

#[test]
fn what_the_built_ins_refuse() {
    let cases = [
        ("a vector of another element", "let v: Vec<I32> = Vec::new();\n    let f: Vec<U8> = read_file(&v);", "`read_file` takes a `&Vec<U8>`"),
        ("a vector by value", "let v: Vec<U8> = Vec::new();\n    let f: Vec<U8> = read_file(v);", "`read_file` takes a `&Vec<U8>`"),
        ("an integer name", "let f: Vec<U8> = read_file(3);", "`read_file` takes a `&Vec<U8>`"),
        ("a float index", "let a: Vec<U8> = arg(1.5);", "`arg` takes an integer"),
        ("arguments to args_len", "let n: I64 = args_len(1);", "`args_len` takes 0 arguments"),
        ("no argument to arg", "let a: Vec<U8> = arg();", "`arg` takes 1 argument"),
        ("the result as an integer", "let n: I64 = arg(0);", "Line 2"),
    ];
    for (what, body, want) in cases {
        let src = format!("fn main() -> I32 {{\n    {body}\n    return 0;\n}}\n");
        let out = refused(&format!("refuse_{}", what.replace(' ', "_")), &src);
        assert!(out.contains(want), "{what}: {out}");
    }
    // A program's own function of the same name is called instead.
    let src = "fn arg(x: I32) -> I32 {
    return x * 2;
}

fn main() -> I32 {
    print_int(arg(21));
    return 0;
}
";
    let bin = build("own_arg", src);
    let (code, out) = exec(&bin, &[]);
    assert_eq!((code, out.trim()), (Some(0), "42"), "{out}");
}

#[test]
fn the_runtime_is_declared_only_when_used() {
    let path = source("ir_none", "fn main() -> I32 {\n    print_int(1);\n    return 0;\n}\n");
    let ll = path.with_extension("ll");
    let (ok, out) = y(&path, &["--emit-llvm", "-o", ll.to_str().unwrap()]);
    assert!(ok, "{out}");
    let ir = std::fs::read_to_string(&ll).unwrap();
    assert!(!ir.contains("ysu_read_file") && !ir.contains("ysu_args_len"), "{ir}");
    let path = source("ir_some", CAT);
    let ll = path.with_extension("ll");
    let (ok, out) = y(&path, &["--emit-llvm", "-o", ll.to_str().unwrap()]);
    assert!(ok, "{out}");
    let ir = std::fs::read_to_string(&ll).unwrap();
    for f in ["declare ptr @ysu_read_file(", "declare i64 @ysu_args_len(", "define internal ptr @__y_read_file("] {
        assert!(ir.contains(f), "{f} missing");
    }
}

/// `f(&v)` with `v` declared in the proved loop's body: accepted. The same
/// with an integer declared there is still refused (a callee could change
/// it, and the invariant may track it), and so is a name the body declares
/// as a vector in one branch and as an integer in another.
#[test]
fn a_vector_declared_in_a_loop_body_hands_out_nothing() {
    let ok = "fn first(b: &Vec<I64>) -> I64 {
    return b[0];
}

fn main() -> I32 {
    let mut k: I64 = 0;
    let mut s: I64 = 0;
    @invariant(k >= 0 && k <= 10)
    while k < 10 {
        let mut v: Vec<I64> = Vec::new();
        v.push(k);
        s = s + first(&v);
        k = k + 1;
    }
    print_int(s);
    return 0;
}
";
    let bin = build("local_vec", ok);
    let (code, out) = exec(&bin, &[]);
    assert_eq!((code, out.trim()), (Some(0), "45"), "{out}");

    let int_ref = "@unsafe
fn bump(x: &mut I64) {
    *x = *x - 100;
}

fn main() -> I32 {
    let mut k: I64 = 0;
    @invariant(k >= 0)
    while k < 10 {
        let mut t: I64 = 0;
        bump(&mut t);
        k = k + 1;
    }
    return 0;
}
";
    let out = refused("local_int", int_ref);
    assert!(out.contains("passes a reference to a call"), "{out}");

    let siblings = "fn first(b: &Vec<I64>) -> I64 {
    return b[0];
}

@unsafe
fn bump(x: &mut I64) {
    *x = 0 - 5;
}

fn main() -> I32 {
    let mut k: I64 = 0;
    @invariant(k >= 0)
    while k < 10 {
        if k > 3 {
            let mut a: Vec<I64> = Vec::new();
            a.push(1);
            print_int(first(&a));
            k = k + 1;
        } else {
            let mut a: I64 = 0;
            bump(&mut a);
            k = k + 1;
        }
    }
    return 0;
}
";
    let out = refused("siblings", siblings);
    assert!(out.contains("passes a reference to a call"), "{out}");
}

/// A store to a vector's element changes no variable, so the prover still
/// slices the body down to what the invariant reads; before, it encoded
/// the whole body, and an overflow it could not rule out in a statement the
/// invariant never reads failed the proof.
#[test]
fn a_store_to_an_element_keeps_the_slice() {
    let src = "fn fill(v: &mut Vec<I64>, n: I64) {
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < n {
        v.push(0);
        i = i + 1;
    }
}

fn main() -> I32 {
    let mut v: Vec<I64> = Vec::new();
    fill(&mut v, 5);
    v[0] = 9223372036854775806;
    let mut i: I64 = 1;
    @invariant(i >= 1)
    while i < v.len() {
        let w: I64 = v[i - 1] + 1;
        v[i] = w;
        i = i + 1;
    }
    print_int(v[4]);
    return 0;
}
";
    let bin = build("elem_store", src);
    let (code, out) = exec(&bin, &[]);
    // The program's own arithmetic wraps where nothing proved it does not.
    assert_eq!(code, Some(0), "{out}");
    assert_eq!(out.trim(), i64::MIN.wrapping_add(2).to_string(), "{out}");

    // The same store, and the overflow now in what the invariant reads.
    let src = "fn main() -> I32 {
    let mut v: Vec<I64> = Vec::new();
    v.push(1);
    let mut i: I64 = 1;
    @invariant(i >= 1)
    while i < 100 {
        v[0] = i;
        i = i + v[0];
    }
    return 0;
}
";
    let out = refused("elem_relevant", src);
    assert!(out.contains("not preserved") || out.contains("Cannot verify"), "{out}");
}

/// `x as T`: the same number when it fits T. Widening always fits; a
/// narrowing cast's fit is an obligation, and a cast that can wrap fails it.
#[test]
fn integer_casts_are_modelled() {
    let ok = "fn count(b: &Vec<U8>) -> I64 {
    let mut p: I64 = 0;
    @invariant(p >= 0)
    while p < b.len() && (b[p] as I64) != 10 {
        p = p + 1;
    }
    return p;
}

fn main() -> I32 {
    let mut b: Vec<U8> = Vec::new();
    b.push(65);
    b.push(66);
    b.push(10);
    b.push(67);
    print_int(count(&b));
    let mut i: I64 = 0;
    @invariant(i >= 0 && i <= 200)
    while i < 200 {
        i = ((i as I32) as I64) + 1;
    }
    print_int(i);
    return 0;
}
";
    let bin = build("casts", ok);
    let (code, out) = exec(&bin, &[]);
    assert_eq!((code, out.trim()), (Some(0), "2200"), "{out}");

    // (j + 2147483647) as I32 wraps to -2^31 at j = 1: the invariant
    // j >= 0 is false after the first iteration, and the fit cannot be
    // proved. Modelled as the same number without the obligation, the
    // invariant would be "proved".
    let wraps = "fn main() -> I32 {
    let mut j: I64 = 1;
    @invariant(j >= 0)
    while j < 1000 {
        j = ((j + 2147483647) as I32) as I64;
    }
    return 0;
}
";
    let out = refused("cast_wraps", wraps);
    assert!(out.contains("not preserved"), "{out}");
}

#[test]
fn files_are_written_and_appended() {
    let src = "fn main() -> I32 {
    let name: Vec<U8> = arg(0);
    let mut b: Vec<U8> = Vec::new();
    b.push(65);
    b.push(10);
    write_file(&name, &b);
    append_file(&name, &b);
    b.push(66);
    append_file(&name, &b);
    let back: Vec<U8> = read_file(&name);
    print_int(back.len());
    let empty: Vec<U8> = Vec::new();
    write_file(&name, &empty);
    let none: Vec<U8> = read_file(&name);
    print_int(none.len());
    write_file(&name, &b);
    return 0;
}
";
    let bin = build("write_append", src);
    let dir = bin.parent().unwrap();
    let (code, out) = exec(&bin, &["out.txt"]);
    assert_eq!((code, out.trim()), (Some(0), "70"), "{out}");
    assert_eq!(std::fs::read(dir.join("out.txt")).unwrap(), b"A\nB");
    // A file that cannot be written stops the program.
    let (code, out) = exec(&bin, &["no_such_dir/out.txt"]);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("line 6: cannot write the file 'no_such_dir/out.txt': No such file or directory"), "{out}");
    for (what, body, want) in [
        ("one argument", "let n: Vec<U8> = arg(0);\n    write_file(&n);", "`write_file` takes 2 arguments"),
        (
            "a vector of another element",
            "let n: Vec<U8> = arg(0);\n    let v: Vec<I32> = Vec::new();\n    append_file(&n, &v);",
            "`append_file` takes two `&Vec<U8>`",
        ),
    ] {
        let src = format!("fn main() -> I32 {{\n    {body}\n    return 0;\n}}\n");
        let out = refused(&format!("refuse_write_{}", what.replace(' ', "_")), &src);
        assert!(out.contains(want), "{what}: {out}");
    }
}

/// `print("text")` made a runtime string object on every evaluation, never
/// freed and registered in a table of 1,048,576 slots: the 1,048,577th
/// print never returned. A literal printed is now handed to printf directly.
#[test]
fn a_literal_printed_a_million_times_is_printed() {
    let src = "fn main() -> I32 {
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < 1100000 {
        print(\"ab\");
        i = i + 1;
    }
    println(\"done\");
    return 0;
}
";
    let bin = build("print_many", src);
    let r = Command::new(&bin).output().unwrap();
    assert_eq!(r.status.code(), Some(0));
    assert_eq!(r.stdout.len(), 2 * 1_100_000 + 5);
    assert!(r.stdout.ends_with(b"ababdone\n"));
    // No runtime string is made for it.
    let path = source("print_ir", src);
    let ll = path.with_extension("ll");
    let (ok, out) = y(&path, &["--emit-llvm", "-o", ll.to_str().unwrap()]);
    assert!(ok, "{out}");
    let ir = std::fs::read_to_string(&ll).unwrap();
    let main = &ir[ir.find("@ysu_main").unwrap()..];
    let main = &main[..main.find("\n}").unwrap()];
    assert!(!main.contains("@ystr_new"), "{main}");
    assert!(main.contains("@printf") && main.contains("@fflush"), "{main}");
}

/// Strings the runtime makes are never freed; past 917,504 of them the
/// program stops with a message. It used to fill the table and then loop
/// forever.
#[test]
fn too_many_strings_stop_the_program() {
    let src = "@unsafe
fn main() -> I32 {
    let mut i: I64 = 0;
    while i < 1000000 {
        let s: String = \"x\";
        i = i + 1;
    }
    println(\"done\");
    return 0;
}
";
    let bin = build("many_strings", src);
    let r = Command::new(&bin).output().unwrap();
    let out = String::from_utf8_lossy(&r.stdout);
    assert_eq!(r.status.code(), Some(1), "{out}");
    assert!(out.contains("more than 917504 strings made"), "{out}");
    assert!(!out.contains("done"), "{out}");
}

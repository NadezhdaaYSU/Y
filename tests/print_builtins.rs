//! `print`, `println` and `print_int` take the types they print
//! (2026-12-06). Nothing checked their arguments before, and these wrong
//! calls built and ran:
//!
//! * `print_int("hi")` printed part of the string's address (1096810496);
//! * `print_int` of a `U64` at 2^63 or more printed it negative;
//! * `print_int(true)` and `print_int('A')` printed 1 and 65;
//! * `print_int()` printed whatever its register held (4194304), and
//!   `print_int(String_new("hi"))` an address (the checker cannot type
//!   `String_new`'s result, so a value of unknown type is refused there);
//! * `println("a", "b")` printed only `a`, and `println()` nothing.
//!
//! And `println(x)` or `print(x)` of a number reached clang as an integer
//! where a pointer goes, which clang refused with a message about IR. The
//! type checker now refuses all of these, for every backend, and each
//! refusal is paired here with forms that still build and print exactly.
//! A float still goes to `print_int`, which drops its fraction: programs
//! print exact whole-number floats that way (`@ZeroDrift` totals).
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

fn source(tag: &str, body: &str) -> PathBuf {
    let dir = pinned::pinned_scratch(&format!("print_{tag}"), pinned::SM_PINNED);
    let path = dir.join(format!("{tag}.ysu"));
    std::fs::write(&path, format!("fn main() {{\n{body}\n}}\n")).unwrap();
    path
}

#[test]
fn wrong_arguments_are_refused() {
    let string = "takes one string (a literal, a `String` or a `&String`; `print_int` prints an integer, `print_f32` and \
                  `print_f64` a float)";
    let integer = "takes one integer that a signed 64-bit print shows as it is";
    for (tag, body, name, takes, got) in [
        ("ln_i64", "    let x: I64 = 5;\n    println(x);", "println", string, ", not `I64`."),
        ("ln_i32", "    let x: I32 = 5;\n    println(x);", "println", string, ", not `I32`."),
        ("ln_lit", "    println(5);", "println", string, ", not `I32`."),
        ("ln_f32", "    let x: F32 = 1.5;\n    println(x);", "println", string, ", not `F32`."),
        ("ln_bool", "    let b: bool = true;\n    println(b);", "println", string, ", not `bool`."),
        ("pr_i64", "    let x: I64 = 5;\n    print(x);", "print", string, ", not `I64`."),
        ("ln_ref_i64", "    let x: I64 = 5;\n    println(&x);", "println", string, ", not `&I64`."),
        ("ln_none", "    println();", "println", string, ", got 0 arguments."),
        ("ln_two", "    println(\"a\", \"b\");", "println", string, ", got 2 arguments."),
        ("pi_str", "    print_int(\"hi\");", "print_int", integer, ", not `String`."),
        ("pi_ref", "    let s: String = \"hi\";\n    print_int(&s);", "print_int", integer, ", not `&String`."),
        ("pi_bool", "    let b: bool = true;\n    print_int(b);", "print_int", integer, ", not `bool`."),
        ("pi_char", "    let c: char = 'A';\n    print_int(c);", "print_int", integer, ", not `char`."),
        ("pi_u64", "    let a: U64 = 9223372036854775807;\n    let x: U64 = a + 10;\n    print_int(x);", "print_int", integer,
         ", not `U64`."),
        ("pi_none", "    print_int();", "print_int", integer, ", got 0 arguments."),
        ("pi_two", "    print_int(1, 2);", "print_int", integer, ", got 2 arguments."),
        // The checker cannot type `String_new`'s result; this printed an
        // address.
        ("pi_unknown", "    print_int(String_new(\"hi\"));", "print_int", integer,
         ", and this argument's type is not known here: give it one with a typed `let` first."),
        ("pi_ref_unknown", "    let s = String_new(\"hi\");\n    print_int(&s);", "print_int", integer, ", not `&Unknown`."),
    ] {
        let path = source(tag, body);
        let bin = path.with_extension("bin");
        let (ok, out) = y(&path, &["-o", bin.to_str().unwrap()]);
        assert!(!ok && !bin.exists(), "{tag} built, and must not:\n{body}\n{out}");
        let want = format!("`{name}` {takes}");
        assert!(out.contains(&want) && out.contains(got), "{tag}: no `{want}...{got}` in\n{out}");
        assert!(!out.contains("clang failed"), "{tag}: refused by clang, not by Y\n{out}");
    }
}

#[test]
fn the_types_they_print_still_print() {
    for (tag, body, want) in [
        ("lit", "    print(\"x\");\n    println(\"y\");", "xy\n"),
        ("string", "    let s: String = \"hello\";\n    println(s);", "hello\n"),
        ("reference", "    let s: String = \"hello\";\n    let p: &String = &s;\n    print(p);\n    println(&s);",
         "hellohello\n"),
        ("mut_reference", "    let mut s: String = \"hey\";\n    println(&mut s);", "hey\n"),
        // A string whose type the checker does not know still prints.
        ("string_new", "    println(String_new(\"hi\"));\n    let s = String_new(\"yo\");\n    println(&s);", "hi\nyo\n"),
        ("signed", "    let a: I8 = -5;\n    let b: I16 = -300;\n    let c: I32 = -7;\n    let d: I64 = -9000000000;\n    \
                    print_int(a);\n    print(\" \");\n    print_int(b);\n    print(\" \");\n    print_int(c);\n    print(\" \");\n    \
                    print_int(d);", "-5 -300 -7 -9000000000"),
        ("unsigned", "    let a: U8 = 200;\n    let b: U16 = 60000;\n    let c: U32 = 4000000000;\n    print_int(a);\n    \
                      print(\" \");\n    print_int(b);\n    print(\" \");\n    print_int(c);", "200 60000 4000000000"),
        ("literal", "    print_int(5000000000);\n    print(\" \");\n    print_int(-3);", "5000000000 -3"),
        ("floats", "    let a: F32 = 1.5;\n    let b: F64 = -2.75;\n    let c: F32 = 16777216.0;\n    print_int(a);\n    \
                    print(\" \");\n    print_int(b);\n    print(\" \");\n    print_int(c);", "1 -2 16777216"),
        ("results", "    println(greeting());\n    print_int(answer());\n    print(\" \");\n    let c: U8 = 7;\n    \
                     print_int((c as I64) * 6);", "hi\n42 42"),
    ] {
        let body = format!("{body}\n}}\n\nfn greeting() -> String {{\n    return \"hi\";\n}}\n\nfn answer() -> I64 {{\n    return 42;");
        let path = source(&format!("ok_{tag}"), &body);
        let bin = path.with_extension("bin");
        let (ok, out) = y(&path, &["-o", bin.to_str().unwrap()]);
        assert!(ok && bin.exists(), "{tag} did not build:\n{body}\n{out}");
        let r = Command::new(&bin).current_dir(bin.parent().unwrap()).output().expect("run the program");
        assert_eq!(String::from_utf8_lossy(&r.stdout), want, "{tag}: wrong output\n{body}");
    }
}

/// The check is in the type checker, so the CPU JIT refuses too.
#[test]
fn the_jit_refuses_them_too() {
    let path = source("jit_bad", "    let x: I64 = 5;\n    println(x);");
    let (ok, out) = y(&path, &["--jit"]);
    assert!(!ok, "the JIT ran println of an I64:\n{out}");
    assert!(out.contains("`println` takes one string") && out.contains(", not `I64`."), "{out}");
    let path = source("jit_ok", "    let s: String = \"hello\";\n    println(&s);");
    let (ok, out) = y(&path, &["--jit"]);
    assert!(ok && out.lines().any(|l| l == "hello"), "the JIT did not print hello:\n{out}");
}

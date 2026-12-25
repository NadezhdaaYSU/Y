//! What the checker proves about an expression of an imported file stays with
//! that expression.
//!
//! The type checker hands its facts to the backends by position, and the
//! position was a line and a column with no file. An expression of an
//! imported file at the line and column of one in the main file shared its
//! entry: an index that needs a run-time check was taken for a proved one, and
//! a `@bounds` check compared with the other file's range. The second case is
//! strict code writing outside its array.
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

/// Compile `main_src` beside `lib_src` (imported as `lib`) and run it.
fn run(tag: &str, lib_src: &str, main_src: &str) -> (Option<i32>, String) {
    let dir = pinned::pinned_scratch(&format!("import_pos_{tag}"), pinned::SM_PINNED);
    std::fs::write(dir.join("lib.ysu"), lib_src).unwrap();
    std::fs::write(dir.join("main.ysu"), main_src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .args(["main.ysu", "-o", "prog"])
        .current_dir(&dir)
        .output()
        .expect("run Y");
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{said}");
    let ran = Command::new(dir.join("prog")).current_dir(&dir).output().expect("run the program");
    (ran.status.code(), String::from_utf8_lossy(&ran.stdout).into_owned() + &String::from_utf8_lossy(&ran.stderr))
}

/// `v[i]` of the library and `w[k]` of the main file are both at line 4,
/// column 5. `w[k]` is proved; `v[i]` is not, and must keep its check.
#[test]
fn a_librarys_unproved_index_keeps_its_check() {
    let lib = "@unsafe\nfn poke(i: I32) -> I32 {\n    let mut v: [I32; 4] = {};\n    v[i] = 7;\n    return 0;\n}\n";
    let main = "import lib;\nfn main() -> I32 { let mut w: [I32; 4] = {};\n    let k: I32 = 1;\n    w[k] = 7;\n    print_int(w[k]);\n    return poke(100000);\n}\n";
    assert_eq!(lib.lines().nth(3), Some("    v[i] = 7;"));
    assert_eq!(main.lines().nth(3), Some("    w[k] = 7;"));
    let (code, said) = run("index", lib, main);
    assert_eq!(code, Some(1), "{said}");
    assert!(said.contains("Index out of bounds panic: index 100000, array size 4"), "{said}");
}

/// Two `let`s with `@bounds` of different ranges at one line and column.
#[test]
fn a_bound_is_checked_against_its_own_range() {
    let lib = "fn other(raw: I32) -> I32 {\n\n    @bounds(0, 1000000) let j: I32 = raw;\n    return j;\n}\n";
    let main = "import lib;\nfn put(raw: I32) -> I32 { let mut v: [I32; 4] = {};\n    @bounds(0, 3)       let i: I32 = raw;\n    v[i] = 7;\n    return v[i];\n}\nfn main() -> I32 {\n    print_int(other(5));\n    print_int(put(3));\n    print_int(put(5));\n    return 0;\n}\n";
    let at = |s: &str| s.lines().nth(2).unwrap().find("let");
    assert_eq!(at(lib), at(main));
    let (code, said) = run("bounds", lib, main);
    assert_eq!(code, Some(1), "put(5) must be stopped:\n{said}");
    assert!(said.contains('7'), "put(3) must run:\n{said}");
}

/// The columns a debugger shows are the file's own.
#[test]
fn debug_columns_of_an_import_are_the_files() {
    let dir = pinned::pinned_scratch("import_pos_dbg", pinned::SM_PINNED);
    std::fs::write(dir.join("lib.ysu"), "fn f(a: I32) -> I32 {\n    let b: I32 = a;\n    return b;\n}\n").unwrap();
    std::fs::write(dir.join("main.ysu"), "import lib;\nfn main() -> I32 { return f(1); }\n").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).args(["main.ysu", "-g", "--emit-llvm"]).current_dir(&dir).output().expect("run Y");
    assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let ir = std::fs::read_to_string(dir.join("main.ll")).unwrap();
    let columns: Vec<usize> = ir
        .split("column: ")
        .skip(1)
        .map(|s| s.chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap())
        .collect();
    assert!(columns.len() > 3 && columns.iter().all(|&c| c < 80), "{columns:?}");
}

//! An executable's functions are local, as C's `static` ones are (2026-12-02).
//!
//! Building an executable, the LLVM backend made every function external, so
//! LLVM kept an out-of-line copy of each and inlined one with a single caller
//! only on its general budget: a DPLL solver's `propagate`, called once from
//! `main`, stayed a call, where clang inlines C's `static` one (2001 ms against
//! 1877 with the functions `internal`, docs/benchmarks/y_vec_vs_c_2026-12-02).
//! The runtime calls `ysu_main` only, so every other function is `internal`
//! now in an executable; `--emit-llvm`, the JIT and the library keep their
//! functions external, as their callers find them by name.
//!
//! Also here: a typed vector's cold helpers (growth, the run-time stops) are
//! kept out of line. Inlined, growth's `realloc` and the stops' `printf` went
//! into every push and index of a hot loop (that solver: 1925 ms against 1780).
use std::path::Path;
use std::process::Command;

#[path = "common/verification.rs"]
mod verification;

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

const SRC: &str = "fn triple(x: I64) -> I64 {
    return x * 3;
}

fn walk(v: &Vec<I64>) -> I64 {
    let mut s: I64 = 0;
    let mut i: I64 = 0;
    @invariant(i >= 0)
    while i < v.len() {
        s = s + triple(v[i]);
        i = i + 1;
    }
    return s;
}

fn main() -> I32 {
    let mut v: Vec<I64> = Vec::new();
    v.push(4);
    v.push(5);
    print_int(walk(&v));
    println(\"\");
    return 0;
}
";

/// The symbols of `bin` named `name`, with their `nm` kind letters.
fn symbol_kinds(bin: &Path, name: &str) -> Vec<String> {
    let out = Command::new("nm").arg(bin).output().expect("run nm");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (f.len() == 3 && f[2] == name).then(|| f[1].to_string())
        })
        .collect()
}

#[test]
fn an_executables_functions_are_local_and_its_ir_keeps_them_external() {
    if !verification::clang_host() {
        return;
    }
    let dir = pinned::pinned_scratch("local_linkage", pinned::SM_PINNED);
    let path = dir.join("prog.ysu");
    std::fs::write(&path, SRC).unwrap();
    for (tag, extra) in [("opt", &[][..]), ("debug", &["-g"][..])] {
        let bin = dir.join(format!("prog_{tag}"));
        let mut args = vec!["-o", bin.to_str().unwrap()];
        args.extend_from_slice(extra);
        let (ok, out) = y(&path, &args);
        assert!(ok, "{tag}: {out}");
        let run = Command::new(&bin).output().expect("run the program");
        assert_eq!(String::from_utf8_lossy(&run.stdout), "27\n", "{tag}");
        assert_eq!(symbol_kinds(&bin, "ysu_main"), vec!["T".to_string()], "{tag}: the entry point is global");
        for f in ["triple", "walk"] {
            let kinds = symbol_kinds(&bin, f);
            // Optimized, a local function may be inlined away; under -g (-O0)
            // it stays, a local symbol a debugger finds by name.
            assert!(kinds.iter().all(|k| k == "t"), "{tag}: `{f}` is {kinds:?}, not local");
            if tag == "debug" {
                assert_eq!(kinds, vec!["t".to_string()], "{tag}: `{f}` is kept under -g");
            }
        }
    }
    let ll = dir.join("prog.ll");
    let (ok, out) = y(&path, &["--emit-llvm", "-o", ll.to_str().unwrap()]);
    assert!(ok, "{out}");
    let ir = std::fs::read_to_string(&ll).unwrap();
    assert!(ir.contains("define i64 @triple(") && ir.contains("define i64 @walk("), "--emit-llvm keeps them external");
    // The vector's cold helpers are kept out of line.
    for helper in ["@__y_vec_reserve(", "@__y_vec_oob(", "@__y_vec_empty("] {
        let line = ir.lines().find(|l| l.starts_with("define") && l.contains(helper)).unwrap();
        assert!(line.contains("noinline") && line.contains("cold"), "{line}");
    }
}

//! A parameter's `@bounds` (or `@min_len`, `@elems`) is a promise about every
//! call: the LLVM backend proves it at the call or checks it, at the call or
//! on entry, and the type checker's proofs inside the function rest on it.
//!
//! Until 2026-12-10 the other backends dropped it without a word: with
//! `fn g(@bounds(0, 9) m: I32)`, `g(40)` returned 40 under `--emit-native`,
//! and `--emit-cpu`'s Rust had no check. And the LLVM backend could not build
//! a program whose only facts were integer parameters': the check calls
//! `@__y_fact_fail`, which was defined only with the vector helpers, so clang
//! refused the module (`use of undefined value`).
//!
//! The census: every backend flag the CLI knows either checks the fact (the
//! program stops at `g(40)` and returns `g(3)`), refuses it by name next to
//! the same program without it, which it compiles, or never compiles the
//! function.
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/verification.rs"]
mod verification;
#[path = "common/pinned.rs"]
mod pinned;

/// Compile `src` with `flag` in a fresh pinned directory: (exit status
/// success, everything printed, the directory).
fn compile(tag: &str, src: &str, flag: &str) -> (bool, String, PathBuf) {
    let dir = pinned::pinned_scratch(&format!("pf_{tag}"), pinned::SM_PINNED);
    let path = dir.join(format!("{tag}.ysu"));
    std::fs::write(&path, src).expect("write source");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_Y"));
    cmd.arg(&path).current_dir(&dir);
    if !flag.is_empty() {
        cmd.arg(flag);
    }
    if !matches!(flag, "--jit" | "--target=jit") {
        cmd.arg("-o").arg(dir.join(format!("{tag}.out")));
    }
    let out = cmd.output().expect("run Y");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text, dir)
}

/// A host program: `main` passes `ARG` to `g`, whose parameter may carry
/// `@bounds(0, 9)`; its result is `main`'s exit status.
fn host(arg: i64, fact: bool) -> String {
    let f = if fact { "@bounds(0, 9) " } else { "" };
    format!("fn g({f}m: I32) -> I32 {{\n    return m;\n}}\nfn main() -> I32 {{\n    let n: I32 = {arg};\n    return g(n);\n}}\n")
}

/// A circuit: its inputs are `main`'s parameters.
fn circuit(fact: bool) -> String {
    let f = if fact { "@bounds(0, 9) " } else { "" };
    format!("fn g({f}m: I32) -> I32 {{\n    return m * m;\n}}\nfn main(a: I32) -> I32 {{\n    return g(a);\n}}\n")
}

/// The co-processor fixture with `g` beside it.
fn coprocessor(fact: bool) -> String {
    let src = std::fs::read_to_string(pinned::repo().join("tests/coprocessor_collision.ysu"))
        .expect("read tests/coprocessor_collision.ysu");
    let f = if fact { "@bounds(0, 9) " } else { "" };
    format!("{src}\nfn g({f}m: I32) -> I32 {{\n    return m;\n}}\n")
}

/// A kernel beside the bounded `g`, which no kernel can call.
const PTX: &str = "fn g(@bounds(0, 9) m: I32) -> I32 {\n    return m;\n}\nkernel k(Out: GlobalMemory<I32>, x: I32) {\n    Out[0] = x;\n}\nfn main() -> I32 {\n    return g(3);\n}\n";

fn names_the_refusal(text: &str) -> bool {
    text.contains("`@bounds` on parameter `m` of `g`") && text.contains("is not checked by this target")
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Class {
    /// Builds a program: it must return 3 for `g(3)` and stop at `g(40)`.
    Runs,
    /// The LLVM module as text: it must call the check and define it.
    LlvmText,
    /// Compiles and runs `main` in this process (`--jit`).
    Jit,
    /// Scalar host code with no check for the fact: refuse it by name.
    HostRefuses,
    /// A circuit target: refuse it by name.
    CircuitRefuses,
    /// Co-processor programs: refuse it by name.
    CoprocessorRefuses,
    /// Compiles kernels only, and a kernel cannot call `g`.
    KernelsOnly,
    /// A removed backend: refuses every program.
    Removed,
    /// Compiles no `.ysu` program.
    NoSource,
    /// Writes the front end's table and no code.
    NoCode,
    /// `--emit-gappa` selects no backend: it builds with the default backend
    /// and also writes the Gappa script of each proved `@error_bound`, and it
    /// refuses a program with none. Checked as `Runs` with an `@error_bound`
    /// function added, and the script must be written.
    AddsGappa,
}

/// A function with a proved `@error_bound`, for `--emit-gappa`, which refuses
/// a program without one. Written after `main`, so `g(40)` stays on line 6.
const ERROR_BOUND_FN: &str =
    "@error_bound(abs = 1e-12)\nfn ef(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\n";

fn classify(flag: &str) -> Option<Class> {
    match flag {
        "" => Some(Class::Runs),
        "--emit-llvm" | "--target=llvm" => Some(Class::LlvmText),
        "--jit" | "--target=jit" => Some(Class::Jit),
        "--emit-cpu" | "--target=cpu" | "--emit-native" | "--target=native" => Some(Class::HostRefuses),
        "--emit-r1cs" | "--target=r1cs" | "--emit-zk-ptx" | "--target=zk-ptx" => Some(Class::CircuitRefuses),
        "--emit-coprocessor" | "--target=coprocessor" => Some(Class::CoprocessorRefuses),
        "--emit-ptx" | "--target=ptx" => Some(Class::KernelsOnly),
        "--emit-c" | "--target=c" | "--c" => Some(Class::Removed),
        "--emit-attention-ptx" | "--emit-verifier" => Some(Class::NoSource),
        "--emit-guarantees" => Some(Class::NoCode),
        "--emit-gappa" => Some(Class::AddsGappa),
        _ => None,
    }
}

/// The backend-selecting flags, from the CLI's own `Known options:` line.
fn backend_flags() -> Vec<String> {
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .arg(pinned::repo().join("tests/hello.ysu"))
        .arg("--this-is-not-a-flag")
        .current_dir(pinned::repo())
        .output()
        .expect("run Y");
    let text = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    let line = text.lines().find(|l| l.contains("Known options:")).expect("the CLI lists its known options");
    let flags: Vec<String> = line
        .split_whitespace()
        .filter(|t| t.starts_with("--emit-") || t.starts_with("--target=") || *t == "--c" || *t == "--jit")
        .map(str::to_string)
        .collect();
    assert!(flags.len() >= 10, "the backend-flag list looks truncated: {line}");
    flags
}

fn run(bin: &Path) -> (Option<i32>, String) {
    let r = Command::new(bin).output().expect("run the program");
    (r.status.code(), format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr)))
}

const STOP: &str = "Y: line 6: 40 is outside [0, 9], the range its @elems or @bounds states";

#[test]
fn every_backend_checks_or_refuses_a_parameter_fact() {
    if !verification::clang_host() {
        return;
    }
    let mut flags = vec![String::new()];
    flags.extend(backend_flags());
    let unclassified: Vec<&String> = flags.iter().filter(|f| classify(f).is_none()).collect();
    assert!(
        unclassified.is_empty(),
        "the CLI knows backend flags this census does not classify: {unclassified:?}. Decide whether \
         each checks a parameter's `@bounds` or refuses it, and add it to `classify`."
    );
    let (mut checked, mut refused) = (0usize, 0usize);
    let mut skipped = Vec::new();
    for flag in &flags {
        let shown = if flag.is_empty() { "(default)" } else { flag.as_str() };
        let tag = flag.trim_start_matches('-').replace(['=', '-'], "_");
        let tag = if tag.is_empty() { "default".to_string() } else { tag };
        match classify(flag).unwrap() {
            Class::Runs => {
                let (ok, out, dir) = compile(&format!("{tag}_ok"), &host(3, true), flag);
                assert!(ok, "{shown} must build a program whose only fact is a parameter's:\n{out}");
                assert_eq!(run(&dir.join(format!("{tag}_ok.out"))), (Some(3), String::new()), "{shown}");
                let (ok, out, dir) = compile(&format!("{tag}_bad"), &host(40, true), flag);
                assert!(ok, "{shown}:\n{out}");
                let (code, text) = run(&dir.join(format!("{tag}_bad.out")));
                assert_eq!(code, Some(1), "{shown}: g(40) must stop the program, not return:\n{text}");
                assert!(text.contains(STOP), "{shown}: the stop names the call and the range:\n{text}");
                checked += 1;
            }
            Class::AddsGappa => {
                let with_bound = |arg: i64| format!("{}\n{ERROR_BOUND_FN}", host(arg, true));
                let (ok, out, dir) = compile(&format!("{tag}_ok"), &with_bound(3), flag);
                assert!(ok, "{shown} must build a program with a parameter fact and an @error_bound:\n{out}");
                assert!(dir.join(format!("{tag}_ok.ef.llvm.g")).is_file(), "{shown} wrote no Gappa script:\n{out}");
                assert_eq!(run(&dir.join(format!("{tag}_ok.out"))), (Some(3), String::new()), "{shown}");
                let (ok, out, dir) = compile(&format!("{tag}_bad"), &with_bound(40), flag);
                assert!(ok, "{shown}:\n{out}");
                let (code, text) = run(&dir.join(format!("{tag}_bad.out")));
                assert_eq!(code, Some(1), "{shown}: g(40) must stop the program, not return:\n{text}");
                assert!(text.contains(STOP), "{shown}: the stop names the call and the range:\n{text}");
                checked += 1;
            }
            Class::LlvmText => {
                let (ok, out, dir) = compile(&format!("{tag}_bad"), &host(40, true), flag);
                assert!(ok, "{shown}:\n{out}");
                let ir = std::fs::read_to_string(dir.join(format!("{tag}_bad.out")))
                    .or_else(|_| std::fs::read_to_string(dir.join(format!("{tag}_bad.ll"))))
                    .expect("read the emitted module");
                assert!(ir.contains("call void @__y_fact_fail(i32 6, "), "{shown}: the call is checked:\n{ir}");
                assert!(ir.contains("define internal void @__y_fact_fail("), "{shown}: and the check is defined:\n{ir}");
                checked += 1;
            }
            Class::Jit => {
                let (_, out, _) = compile(&format!("{tag}_ok"), &host(3, true), flag);
                if out.contains("not compiled into this binary") {
                    skipped.push(format!("{shown}: backend not in this build"));
                    continue;
                }
                let (_, bad, _) = compile(&format!("{tag}_bad"), &host(40, true), flag);
                assert!(bad.contains(STOP), "{shown}: g(40) must stop the program:\n{bad}");
                assert!(!out.contains("is outside"), "{shown}: g(3) passes:\n{out}");
                checked += 1;
            }
            Class::HostRefuses | Class::CircuitRefuses | Class::CoprocessorRefuses => {
                let class = classify(flag).unwrap();
                let program = |fact: bool| match class {
                    Class::HostRefuses => host(3, fact),
                    Class::CircuitRefuses => circuit(fact),
                    _ => coprocessor(fact),
                };
                let (ok, out, _) = compile(&format!("{tag}_ctl"), &program(false), flag);
                if !ok && out.contains("not compiled into this binary") {
                    skipped.push(format!("{shown}: backend not in this build"));
                    continue;
                }
                assert!(ok, "{shown} must compile the program without the fact, or a refusal says nothing:\n{out}");
                let (ok, out, _) = compile(&format!("{tag}_fact"), &program(true), flag);
                assert!(
                    !ok && names_the_refusal(&out),
                    "{shown} does not check a parameter's `@bounds`, so it must refuse it by name:\n{out}"
                );
                refused += 1;
            }
            Class::KernelsOnly => {
                let (ok, out, dir) = compile(&format!("{tag}_k"), PTX, flag);
                assert!(ok, "{shown}:\n{out}");
                let ptx = std::fs::read_to_string(dir.join(format!("{tag}_k.out"))).expect("read the PTX");
                assert!(ptx.contains(".entry k("), "{shown}:\n{ptx}");
                assert!(!ptx.contains(".func"), "{shown} compiled a function a kernel cannot call:\n{ptx}");
            }
            Class::Removed => {
                let (ok, _, _) = compile(&format!("{tag}_ctl"), &host(3, false), flag);
                assert!(!ok, "{shown} is a removed backend and must refuse every program");
            }
            Class::NoSource => skipped.push(format!("{shown}: compiles no source program")),
            Class::NoCode => {
                let (ok, out, dir) = compile(&format!("{tag}_t"), &host(40, true), flag);
                assert!(ok, "{shown}:\n{out}");
                let table = std::fs::read_to_string(dir.join(format!("{tag}_t.out"))).expect("read the table");
                assert!(table.starts_with("{\"version\": 1"), "{shown}:\n{table}");
            }
        }
    }
    eprintln!("census: {checked} checked, {refused} refused; skipped: {skipped:?}");
    // The default, the two LLVM-text and the two JIT spellings,
    // and the CPU, native and co-processor spellings are in every build.
    assert!(checked >= 5, "only {checked} backends were checked to stop g(40)");
    assert!(refused >= 6, "only {refused} backends were checked for a refusal");
}

/// The query every backend refuses through finds a fact on a method's
/// parameter and in a module, not only on a top-level function.
#[test]
fn a_parameter_fact_is_found_in_every_kind_of_item() {
    let src = "\
struct H { x: I32 }
impl H {
    fn get(@bounds(0, 3) k: I32) -> I32 {
        return k;
    }
}
module Inner {
    fn f(@min_len(2) v: &Vec<I64>, @elems(0, 5) w: &Vec<I64>) -> I64 {
        return 0;
    }
}
fn top(@bounds(1, 2) a: I32) -> I32 {
    return a;
}
";
    let tokens = y::lexer::Lexer::new(src).tokenize();
    let prog = y::parser::Parser::new(tokens).parse_program().expect("parse");
    let sites: Vec<(String, String, &str, usize)> = y::ast::param_fact_sites(&prog)
        .into_iter()
        .map(|s| (s.function, s.param, s.fact, s.line))
        .collect();
    assert_eq!(
        sites,
        vec![
            ("get".to_string(), "k".to_string(), "@bounds", 3),
            ("f".to_string(), "v".to_string(), "@min_len", 8),
            ("f".to_string(), "w".to_string(), "@elems", 8),
            ("top".to_string(), "a".to_string(), "@bounds", 12),
        ]
    );
}

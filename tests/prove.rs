//! `prove` blocks (src/prove.rs): statements about every point of a box,
//! proved at compile time by splitting the box until interval evaluation
//! decides each piece, with a certificate that `tools/ycert_check.py`
//! checks in exact rational arithmetic.
//!
//! The oracles here share nothing with the prover: the certificate checker is
//! separate Python code that reads the statement from the program itself, and
//! where a test says where a statement fails it computes that itself, from the
//! statement as written.

#[path = "common/pinned.rs"]
mod pinned;

use std::path::{Path, PathBuf};
use std::process::Command;

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("prove_{tag}"), pinned::SM_PINNED)
}

/// Compiles `file` in `dir` with `args`; (success, everything it printed).
fn y(dir: &Path, file: &str, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .arg(dir.join(file))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run Y");
    (
        out.status.success(),
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)),
    )
}

fn checker() -> PathBuf {
    pinned::repo().join("tools/ycert_check.py")
}

/// Runs the certificate checker; (accepted, its report).
fn check(program: &Path, certs: &[PathBuf]) -> (bool, String) {
    let out = Command::new("python3")
        .arg(checker())
        .arg(program)
        .args(certs)
        .output()
        .expect("python3 runs the certificate checker");
    (
        out.status.success(),
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)),
    )
}

fn cert(dir: &Path, stem: &str, name: &str) -> PathBuf {
    dir.join(format!("{stem}.{name}.ycert"))
}

fn has_gpu() -> bool {
    y::cuda_runtime::CudaContext::new().is_some()
}

/// One prove block per relation and operation; each true, each with room for
/// interval evaluation to decide it. The comments give the reason each holds.
const TRUE_STATEMENTS: &str = r#"
// (x - y/2)^2 + 1 - y^2/4 >= 3/4.
prove pos: forall x in [-1, 2], y in [0, 1] {
    let t = x * y;
    x * x - t + 1 > 0
}
// x(1 - x) is 0 at the ends and positive between.
prove ge: forall x in [0, 1] { x * (1 - x) >= 0 }
// x^2 - x = x(x - 1) < 0 on (0, 1); 0.1 is the decimal, not its nearest F64.
prove lt: forall x in [0.1, 0.9] { x * x - x < 0 }
// x^2 <= 4 on [-2, 2], with equality at both ends.
prove le: forall x in [-2, 2] { square(x) - 4 <= 0 }
// sqrt(x) <= (x + 1) / 2 < x / 2 + 0.6.
prove root: forall x in [1, 4] { sqrt(x) <= 0.5 * x + 0.6 }
// x/y + y/x >= 2.
prove ratio: forall x in [1, 2], y in [1, 2] { x / y + y / x > 1.9 }
// x^4 - |x| + 0.5 has its least value, about 0.027, at |x| = 4^(-1/3).
prove quartic: forall x in [-1, 1] { pow(x, 4) - abs(x) + 0.5 > 0 }
// min(x, 1 - x) <= 1/2.
prove mins: forall x in [0, 1] { min(x, 1 - x) < 0.6 }
// max(x, -x) is |x|.
prove maxs: forall x in [-3, 2] { max(x, -x) - abs(x) + 1 > 0 }
// xyz - x - y - z <= 0 on the unit cube.
prove cube: forall x in [0, 1], y in [0, 1], z in [0, 1] { x * y * z - x - y - z < 0.1 }
// sqrt(x^2 + y^2) <= x + y for x, y >= 0.
prove hyp: forall x in [0, 1], y in [0, 1] {
    let r = sqrt(x * x + y * y);
    let s = sqrt(r + 1);
    r - x - y + s < 1.2 + s
}
fn main() -> I32 {
    return 0;
}
"#;

const NAMES: [&str; 11] =
    ["pos", "ge", "lt", "le", "root", "ratio", "quartic", "mins", "maxs", "cube", "hyp"];

#[test]
fn true_statements_are_proved_and_their_certificates_pass() {
    let dir = scratch("true");
    std::fs::write(dir.join("t.ysu"), TRUE_STATEMENTS).unwrap();
    let (ok, log) = y(&dir, "t.ysu", &[]);
    assert!(ok, "the true statements were not all proved:\n{log}");
    let certs: Vec<PathBuf> = NAMES.iter().map(|n| cert(&dir, "t", n)).collect();
    for (n, c) in NAMES.iter().zip(&certs) {
        assert!(c.exists(), "no certificate for {n}:\n{log}");
        assert!(log.contains(&format!("prove {n}: proved")), "{n} not reported proved:\n{log}");
    }
    let (ok, report) = check(&dir.join("t.ysu"), &certs);
    assert!(ok, "the checker rejected a certificate:\n{report}");
    assert_eq!(report.matches("OK ").count(), NAMES.len(), "{report}");
    // Splitting happened: the hardest of them needs many pieces.
    let quartic = std::fs::read_to_string(&certs[6]).unwrap();
    assert!(quartic.lines().filter(|l| l.starts_with("L ")).count() > 10, "{quartic}");
    // The program itself still compiles and runs.
    assert!(dir.join("t").exists() || log.contains("Compilation Successful"), "{log}");
}

/// A false statement is never proved: one whose bound shows it fails on a
/// whole piece is reported false; one that fails at a single point is left
/// undecided at the piece holding it. Each next to the same statement where
/// it holds.
#[test]
fn false_statements_are_never_proved() {
    let dir = scratch("false");
    let cases: [(&str, &str, &str); 6] = [
        // x^2 - 2 < 0 for x < sqrt(2), so it fails on [0, sqrt(2)).
        ("forall x in [0, 2] { x * x - 2 > 0 }", "forall x in [1.5, 2] { x * x - 2 > 0 }", "false"),
        // x^2 > 0 fails at the one point x = 0.
        ("forall x in [-1, 1] { x * x > 0 }", "forall x in [-1, 1] { x * x >= 0 }", "point"),
        // The same with two variables: x^2 + y^2 - 1 = 0 on the unit circle.
        ("forall x in [-1, 1], y in [-1, 1] { x * x + y * y - 1 < 0 }",
         "forall x in [-0.5, 0.5], y in [-0.5, 0.5] { x * x + y * y - 1 < 0 }", "false"),
        // 1 / x for x in [-1, 1] is not defined at 0.
        ("forall x in [-1, 1] { 1 / (x * x + 0) > 0 }", "forall x in [-1, 1] { 1 / (x * x + 1) > 0 }", "point"),
        // 0 * x is exactly 0: `>=` and `<=` hold, `>` and `<` fail everywhere.
        ("forall x in [0, 1] { 0 * x > 0 }", "forall x in [0, 1] { 0 * x >= 0 }", "false"),
        ("forall x in [0, 1] { 0 * x < 0 }", "forall x in [0, 1] { 0 * x <= 0 }", "false"),
    ];
    for (i, (bad, good, kind)) in cases.iter().enumerate() {
        let src = |body: &str| format!("prove s: {body}\nfn main() -> I32 {{\n    return 0;\n}}\n");
        let (bf, gf) = (format!("bad{i}.ysu"), format!("good{i}.ysu"));
        std::fs::write(dir.join(&bf), src(bad)).unwrap();
        std::fs::write(dir.join(&gf), src(good)).unwrap();
        let (ok, log) = y(&dir, &bf, &[]);
        assert!(!ok, "a false statement compiled: {bad}\n{log}");
        assert!(log.contains("prove s: not proved"), "{log}");
        assert!(!cert(&dir, &format!("bad{i}"), "s").exists(), "a certificate for {bad}");
        if *kind == "false" {
            assert!(log.contains("the statement is false"), "{bad}\n{log}");
        } else {
            assert!(!log.contains("the statement is false"), "{bad}\n{log}");
        }
        let (ok, log) = y(&dir, &gf, &[]);
        assert!(ok, "the true twin was not proved: {good}\n{log}");
        let (ok, report) = check(&dir.join(&gf), &[cert(&dir, &format!("good{i}"), "s")]);
        assert!(ok, "{report}");
    }
}

/// The ends of the first `[a, b]` after `marker` in `log`.
fn first_piece(log: &str, marker: &str) -> Vec<(f64, f64)> {
    let at = log.find(marker).unwrap_or_else(|| panic!("no {marker:?} in:\n{log}"));
    let line = log[at..].lines().nth(1).expect("the piece's line");
    line.split(" in [")
        .skip(1)
        .map(|s| {
            let s = &s[..s.find(']').unwrap()];
            let (a, b) = s.split_once(", ").unwrap();
            (a.trim().parse().unwrap(), b.trim().parse().unwrap())
        })
        .collect()
}

/// In a file where one statement is not proved, the others are still
/// proved, reported and given their certificates; the compile stops.
#[test]
fn one_statement_not_proved_does_not_hide_the_others() {
    let dir = scratch("mixed");
    std::fs::write(
        dir.join("m.ysu"),
        "prove a: forall x in [1, 2] { x * x > 0 }\nprove b: forall x in [0, 2] { x * x - 2 > 0 }\nprove c: forall x in [-1, 1] { x * x + 1 > 0 }\nfn main() {}\n",
    )
    .unwrap();
    let (ok, log) = y(&dir, "m.ysu", &[]);
    assert!(!ok, "{log}");
    assert!(log.contains("1 prove block(s) not proved"), "{log}");
    assert!(log.contains("prove b: not proved: the statement is false"), "{log}");
    for n in ["a", "c"] {
        assert!(log.contains(&format!("prove {n}: proved: ")), "{n}:\n{log}");
    }
    assert!(!cert(&dir, "m", "b").exists());
    let (ok, report) = check(&dir.join("m.ysu"), &[cert(&dir, "m", "a"), cert(&dir, "m", "c")]);
    assert!(ok, "{report}");
}

/// The piece a "not proved" names is where the statement fails: it holds the
/// point where x^2 > 0 fails, and on the piece called false every point fails
/// (x^2 - 2 > 0 needs x > sqrt(2)).
#[test]
fn not_proved_names_the_piece_where_it_fails() {
    let dir = scratch("names");
    std::fs::write(dir.join("a.ysu"), "prove a: forall x in [-1, 3] { x * x > 0 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "a.ysu", &[]);
    assert!(!ok, "{log}");
    let piece = first_piece(&log, "on the piece");
    assert_eq!(piece.len(), 1, "{log}");
    assert!(piece[0].0 <= 0.0 && 0.0 <= piece[0].1, "the piece does not hold 0:\n{log}");
    std::fs::write(dir.join("b.ysu"), "prove b: forall x in [0, 2] { x * x - 2 > 0 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "b.ysu", &[]);
    assert!(!ok, "{log}");
    let piece = first_piece(&log, "the statement is false");
    // Every point of the piece fails: its high end squared is at most 2
    // (1.4142135 squared is below 2).
    assert!(piece[0].1 <= 1.4142135, "a piece with points where it holds:\n{log}");
    assert!(piece[0].0 >= 0.0, "{log}");
    // x - 1 > 0 fails at x = 1. On [1, 1 + 2^-52] no F64 lies between the
    // ends, so the piece cannot be split; from 1.5 the statement holds.
    std::fs::write(dir.join("c.ysu"), "prove c: forall x in [1, 1.0000000000000002] { x - 1 > 0 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "c.ysu", &[]);
    assert!(!ok, "{log}");
    assert!(log.contains("no F64 lies strictly inside any side of the piece, so it cannot be split"), "{log}");
    assert_eq!(first_piece(&log, "on the piece"), vec![(1.0, 1.0 + f64::EPSILON)], "{log}");
    std::fs::write(dir.join("d.ysu"), "prove c: forall x in [1.5, 2] { x - 1 > 0 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "d.ysu", &[]);
    assert!(ok, "{log}");
}

/// Each limit stops the proof with the piece it left undecided; the same
/// statement within the default limits is proved.
#[test]
fn each_limit_stops_with_an_undecided_piece() {
    let dir = scratch("limits");
    std::fs::write(
        dir.join("p.ysu"),
        "prove q: forall x in [-1, 1] { pow(x, 4) - abs(x) + 0.5 > 0 }\nfn main() {}\n",
    )
    .unwrap();
    let (ok, log) = y(&dir, "p.ysu", &[]);
    assert!(ok, "{log}");
    for (flag, says) in [
        ("--prove-boxes=3", "the limit of 3 pieces (--prove-boxes=)"),
        ("--prove-depth=2", "at depth 2, the limit (--prove-depth=)"),
        ("--prove-seconds=0.000001", "the time limit of 0.000001 s passed (--prove-seconds=)"),
    ] {
        let (ok, log) = y(&dir, "p.ysu", &[flag]);
        assert!(!ok, "{flag}: proved:\n{log}");
        // The root and its two halves are 3 pieces; the next round would be 4.
        if flag == "--prove-boxes=3" {
            assert!(log.contains("(3 pieces evaluated in"), "{log}");
        }
        assert!(log.contains(says), "{flag}:\n{log}");
        assert!(log.contains("x in ["), "{flag} names no piece:\n{log}");
    }
    let (ok, log) = y(&dir, "p.ysu", &["--prove-boxes=100000", "--prove-depth=60", "--prove-seconds=100"]);
    assert!(ok, "{log}");
}

/// A square root whose argument overflows has an infinite high end, which a
/// certificate cannot hold: such a piece is split, never certified, and if
/// no split removes the overflow the statement is not proved, saying why.
/// Below the overflow the same statement is proved and its certificate
/// passes.
#[test]
fn a_square_root_that_overflows_is_never_certified() {
    let dir = scratch("overflow");
    // x * x overflows F64 for x above about 1.34e154.
    let big = |digit: char| format!("{digit}{}.0", "0".repeat(154));
    let statement = |end: String| format!("prove r: forall x in [0, {end}] {{ sqrt(x * x) + 1 > 0 }}\nfn main() {{}}\n");
    std::fs::write(dir.join("over.ysu"), statement(big('2'))).unwrap();
    let (ok, log) = y(&dir, "over.ysu", &["--prove-boxes=2000"]);
    assert!(!ok, "{log}");
    assert!(log.contains("a square root's bound has an infinite end, which a certificate cannot hold"), "{log}");
    assert!(!cert(&dir, "over", "r").exists());
    // The piece named is one where x * x passes the largest F64.
    let piece = first_piece(&log, "the first is");
    assert!(piece[0].1 * piece[0].1 == f64::INFINITY, "{log}");
    std::fs::write(dir.join("under.ysu"), statement(big('1'))).unwrap();
    let (ok, log) = y(&dir, "under.ysu", &["--prove-boxes=2000"]);
    assert!(ok, "{log}");
    let (ok, report) = check(&dir.join("under.ysu"), &[cert(&dir, "under", "r")]);
    assert!(ok, "{report}");
}

/// The look-ahead split tries each side and keeps the one that helps: on a
/// statement that does not depend on x it takes fewer pieces than always
/// splitting the widest side. Both proofs are checked.
#[test]
fn the_split_rule_changes_the_pieces_not_the_answer() {
    let dir = scratch("split");
    std::fs::write(
        dir.join("s.ysu"),
        "prove s: forall x in [0, 1], y in [-1, 1] { pow(y, 4) - abs(y) + 0.5 + 0 * x > 0 }\nfn main() {}\n",
    )
    .unwrap();
    let mut counts = Vec::new();
    for rule in ["--prove-split=best", "--prove-split=widest"] {
        let (ok, log) = y(&dir, "s.ysu", &[rule]);
        assert!(ok, "{rule}:\n{log}");
        let (ok, report) = check(&dir.join("s.ysu"), &[cert(&dir, "s", "s")]);
        assert!(ok, "{rule}: {report}");
        let line = log.lines().find(|l| l.contains("prove s: proved: ")).unwrap();
        let n: u64 = line.split("proved: ").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
        counts.push(n);
    }
    assert!(counts[0] * 4 < counts[1], "best {} pieces, widest {}", counts[0], counts[1]);
    // The counts themselves: the same bits everywhere give the same tree, so
    // a change to how a split is chosen shows here (it changes no answer).
    assert_eq!(counts, vec![253, 4735], "the split rules chose differently");
    // Two statements where scoring a split by its better half instead of its
    // worse one changes the count (17 and 253 here, 21 and 301 so).
    for (body, want) in [
        ("forall x in [-1, 2], y in [0, 1] { let t = x * y; x * x - t + 1 > 0 }", 17),
        ("forall x in [-1, 1], y in [-1, 1] { pow(x, 4) - abs(x) + 0.5 + 0.1 * y * y > 0 }", 253),
    ] {
        std::fs::write(dir.join("p.ysu"), format!("prove p: {body}\nfn main() {{}}\n")).unwrap();
        let (ok, log) = y(&dir, "p.ysu", &[]);
        assert!(ok, "{log}");
        assert!(log.contains(&format!("prove p: proved: {want} pieces evaluated")), "{body}: expected {want}:\n{log}");
    }
    let (ok, log) = y(&dir, "s.ysu", &["--prove-split=other"]);
    assert!(!ok && log.contains("--prove-split=other"), "{log}");
}

/// What a prove block cannot hold is refused by name, next to the form that
/// is accepted.
#[test]
fn misuses_are_refused_by_name() {
    let dir = scratch("refuse");
    let ok_form = "forall x in [1, 2] { x * x > 0 }";
    let cases: [(&str, &str); 15] = [
        ("forall x in [1, 2] { x * x == 1 }", "`==` and `!=` cannot be proved"),
        ("forall x in [1, 2] { exp2(x) > 0 }", "exp2 is refused on an interval"),
        ("forall x in [1, 2] { exp(x) > 0 }", "exp is not yet accepted in a prove block"),
        ("forall x in [1, 2] { lo(x) > 0 }", "lo gives an F64"),
        ("forall x in [1, 2] { foo(x) > 0 }", "foo(...) cannot be used here"),
        ("forall x in [1, 2] { y > 0 }", "`y` is neither a variable"),
        ("forall x in [2, 1] { x > 0 }", "is empty: 2 is above 1"),
        ("forall x in [1, 2], x in [1, 2] { x > 0 }", "the variable `x` is named twice"),
        ("forall x in [1, 2] { let t: Interval = x; t > 0 }", "a let in a prove block takes no type"),
        ("forall x in [1, 2] { pow(x, x) > 0 }", "pow(x, n) needs a whole-number literal"),
        ("forall x in [1, 2] { 0 < x < 3 }", "one comparison per prove block"),
        ("forall x in [1, 2] { x % 2 > 0 }", "`%` is not available"),
        ("forall x in [a, 2] { x > 0 }", "a domain end must be a number"),
        ("forall x in [1, 2] { sqrt(x, x) > 0 }", "sqrt takes 1 argument, not 2"),
        ("forall x in [1, 2] { let x = 2; x > 0 }", "`let x` names a variable or let already defined"),
    ];
    std::fs::write(dir.join("ok.ysu"), format!("prove p: {ok_form}\nfn main() {{}}\n")).unwrap();
    let (ok, log) = y(&dir, "ok.ysu", &[]);
    assert!(ok, "{log}");
    for (i, (body, says)) in cases.iter().enumerate() {
        let f = format!("r{i}.ysu");
        std::fs::write(dir.join(&f), format!("prove p: {body}\nfn main() {{}}\n")).unwrap();
        let (ok, log) = y(&dir, &f, &[]);
        assert!(!ok, "accepted: {body}\n{log}");
        assert!(log.contains(says), "{body}: expected {says:?} in:\n{log}");
    }
    // An attribute before a prove block.
    for attr in ["@safe", "@zk_safe"] {
        std::fs::write(dir.join("attr.ysu"), format!("{attr}\nprove p: {ok_form}\nfn main() {{}}\n")).unwrap();
        let (ok, log) = y(&dir, "attr.ysu", &[]);
        assert!(!ok && log.contains("an attribute cannot precede a prove block"), "{attr}: {log}");
    }
    // Two blocks of one name.
    std::fs::write(dir.join("two.ysu"), format!("prove p: {ok_form}\nprove p: {ok_form}\nfn main() {{}}\n")).unwrap();
    let (ok, log) = y(&dir, "two.ysu", &[]);
    assert!(!ok && log.contains("the name is used by the prove block at line 1 too"), "{log}");
    // A prove block in a module, and in an imported file.
    std::fs::write(dir.join("m.ysu"), format!("module m {{\n    prove p: {ok_form}\n}}\nfn main() {{}}\n")).unwrap();
    let (ok, log) = y(&dir, "m.ysu", &[]);
    assert!(!ok && log.contains("is inside module m"), "{log}");
    std::fs::write(dir.join("lib.ysu"), format!("prove p: {ok_form}\n")).unwrap();
    std::fs::write(dir.join("imp.ysu"), "import lib;\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "imp.ysu", &[]);
    assert!(!ok && log.contains("is in an imported file"), "{log}");
    // A prove option on a program with no prove block, and an unknown one.
    std::fs::write(dir.join("none.ysu"), "fn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "none.ysu", &["--prove-depth=5"]);
    assert!(!ok && log.contains("applies to prove blocks, and this program has none"), "{log}");
    let (ok, log) = y(&dir, "ok.ysu", &["--prove-colour=red"]);
    assert!(!ok && log.contains("--prove-colour=red: unknown"), "{log}");
    let (ok, _) = y(&dir, "none.ysu", &[]);
    assert!(ok);
    // `prove` and `forall` are still names everywhere else.
    std::fs::write(
        dir.join("names.ysu"),
        "fn prove(forall: I32) -> I32 {\n    return forall + 1;\n}\nfn main() -> I32 {\n    let prove_it: I32 = prove(1);\n    return prove_it - 2;\n}\n",
    )
    .unwrap();
    let (ok, log) = y(&dir, "names.ysu", &["--jit"]);
    assert!(ok, "{log}");
}

/// The entry points that do not run prove blocks refuse a program that has
/// one, rather than drop the statement unproved.
#[test]
fn entry_points_that_do_not_prove_refuse_prove_blocks() {
    let src = "prove p: forall x in [1, 2] { x * x > 0 }\nfn main() -> I32 {\n    return 0;\n}\n";
    match y::cpu_jit::CpuJit::compile(src) {
        Ok(_) => panic!("the CPU JIT's source API compiled a program with a prove block"),
        Err(e) => assert!(e.to_string().contains("prove p"), "{e}"),
    }
    assert!(y::cpu_jit::CpuJit::compile("fn main() -> I32 {\n    return 0;\n}\n").is_ok());
    let tokens = y::lexer::Lexer::new(src).tokenize();
    let ast = y::parser::Parser::new(tokens).parse_program().unwrap();
    let mut tc = y::type_checker::TypeChecker::new();
    tc.check_program(&ast);
    assert!(tc.errors.iter().any(|e| e.contains("prove p") && e.contains("does not run prove blocks")), "{:?}", tc.errors);
    // The command line, which runs them, accepts it under --jit too.
    let dir = scratch("entry");
    std::fs::write(dir.join("j.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "j.ysu", &["--jit"]);
    assert!(ok, "{log}");
    assert!(cert(&dir, "j", "p").exists());
}

/// The CPU and the GPU give the same bits, so the certificate is the same
/// byte for byte whichever evaluated the pieces, and on one thread or many.
#[test]
fn the_certificate_does_not_depend_on_the_processor() {
    let dir = scratch("devices");
    // About 2,300,000 pieces; the largest round has about 570,000, more than
    // the 262,144 the GPU takes in one launch, and the CPU threads take 1,024
    // at a time.
    let src = "prove d: forall x in [-1, 1], y in [-1, 1] {\n    let r = square(x) + square(y);\n    r * r - r + 0.25 + 0.001 > 0\n}\nfn main() {}\n";
    std::fs::write(dir.join("d.ysu"), src).unwrap();
    let mut runs: Vec<(&str, Vec<u8>, String)> = Vec::new();
    let gpu = has_gpu();
    for flags in [
        &["--prove-on=cpu", "--prove-threads=1"][..],
        &["--prove-on=cpu"][..],
        &["--prove-on=gpu"][..],
        &["--prove-on=both"][..],
    ] {
        if !gpu && flags[0] != "--prove-on=cpu" {
            eprintln!("SKIP {flags:?}: no CUDA GPU");
            continue;
        }
        let mut args = flags.to_vec();
        args.push("--prove-boxes=5000000");
        let (ok, log) = y(&dir, "d.ysu", &args);
        assert!(ok, "{flags:?}:\n{log}");
        runs.push((flags[0], std::fs::read(cert(&dir, "d", "d")).unwrap(), log));
    }
    for (name, bytes, _) in &runs[1..] {
        assert!(bytes == &runs[0].1, "{name}'s certificate differs from one CPU thread's");
    }
    let (ok, report) = check(&dir.join("d.ysu"), &[cert(&dir, "d", "d")]);
    assert!(ok, "{report}");
    for (name, _, log) in &runs {
        let line = log.lines().find(|l| l.contains("prove d: proved")).unwrap();
        match *name {
            "--prove-on=cpu" => assert!(line.contains("on the GPU: 0)"), "{line}"),
            "--prove-on=gpu" => assert!(line.contains("on the CPU: 0,"), "{line}"),
            _ => assert!(!line.contains("on the CPU: 0,") && !line.contains("on the GPU: 0)"), "{line}"),
        }
    }
}

/// The checker rejects every tampered certificate, each for its own reason,
/// and accepts the untouched one: a bound changed, a leaf dropped, a split
/// point outside its piece, square root bounds too small, too high or
/// infinite, a leaf with a box written in, a changed expression, let,
/// relation or domain, a gap between the root box and the domain at either
/// end, a wrong node count, text after the end, and the certificate of a
/// statement checked against a changed program.
#[test]
fn tampered_certificates_are_rejected() {
    let dir = scratch("tamper");
    let src = "prove t: forall x in [0, 2], y in [1, 2] {\n    let s = sqrt(x + y);\n    s * y - x / y + 1 > 0\n}\nfn main() {}\n";
    std::fs::write(dir.join("t.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "t.ysu", &[]);
    assert!(ok, "{log}");
    let good = std::fs::read_to_string(cert(&dir, "t", "t")).unwrap();
    let (ok, report) = check(&dir.join("t.ysu"), &[cert(&dir, "t", "t")]);
    assert!(ok, "{report}");
    let lines: Vec<&str> = good.lines().collect();
    let leaf = lines.iter().position(|l| l.starts_with("L ")).unwrap();
    let split = lines.iter().position(|l| l.starts_with("S ")).expect("the proof split");
    let words = |i: usize| lines[i].split(' ').map(String::from).collect::<Vec<_>>();
    let with = |i: usize, w: Vec<String>| {
        let mut v: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        v[i] = w.join(" ");
        v.join("\n") + "\n"
    };
    let replace = |from: &str, to: &str| {
        assert!(good.contains(from), "{from:?} not in the certificate");
        good.replacen(from, to, 1)
    };
    // The leaf line: L lo hi slo shi (the bound of lhs - rhs, then the
    // square root's); its box is the one its splits give.
    let mut tampered: Vec<(&str, String, &[&str])> = Vec::new();
    let mut w = words(leaf);
    w[1] = w[2].clone(); // the low end of the bound raised to its high end
    tampered.push(("a bound changed", with(leaf, w), &["the leaf's bound does not hold"]));
    let mut v: Vec<&str> = lines.clone();
    v.remove(leaf);
    tampered.push((
        "a leaf dropped",
        v.join("\n") + "\n",
        // The pieces after it shift; whichever check fails first.
        &["the split tree ends early", "the leaf's bound does not hold", "does not decide", "is above the root of", "is below the root of"],
    ));
    let mut w = words(split);
    w[2] = "1p40".into(); // a split point far outside the piece
    tampered.push(("a split outside its piece", with(split, w), &["the split point is not strictly inside the piece"]));
    let mut w = words(leaf);
    w[4] = w[3].clone(); // the square root's high end lowered to its low end
    tampered.push(("a square root bound too small", with(leaf, w), &["is below the root of"]));
    let mut w = words(leaf);
    w[4] = "inf".into(); // the square root's high end made infinite
    tampered.push(("an infinite square root bound", with(leaf, w), &["an infinite end where a finite one is needed"]));
    let mut w = words(leaf);
    w[3] = w[4].clone(); // the square root's low end raised to its high end
    tampered.push(("a square root's low end too high", with(leaf, w), &["is above the root of"]));
    let mut w = words(leaf);
    w.insert(1, "x 0p0 1p1".into()); // a box written into the leaf line
    tampered.push(("a leaf with a box", with(leaf, w), &["a leaf has its bound and 1 square root bounds"]));
    tampered.push(("a changed expression", replace("lhs (+ (- (* s y) (/ x y)) 1)", "lhs (+ (- (* s y) (/ x y)) 2)"), &["the program's"]));
    tampered.push(("a changed let", replace("let s (sqrt (+ x y))", "let s (sqrt (+ y x))"), &["the program's"]));
    tampered.push(("a changed relation", replace("rel >", "rel >="), &["the program's"]));
    tampered.push(("a changed domain", replace("domain x 0 2", "domain x 0 1"), &["the program's"]));
    // A gap: with the pieces' boxes given by the splits, the leaves tile the
    // root box, so a gap can only be between the root box and the domain.
    let root = lines.iter().position(|l| l.starts_with("root ")).unwrap();
    let mut w = words(root);
    w[2] = "1p-1".into(); // x's root side [0.5, 2]: misses [0, 0.5)
    tampered.push(("a gap at the low end of the domain", with(root, w), &["the root box does not hold the domain of x"]));
    let mut w = words(root);
    w[6] = "3p-1".into(); // y's root side [1, 1.5]: misses (1.5, 2]
    tampered.push(("a gap at the high end of the domain", with(root, w), &["the root box does not hold the domain of y"]));
    tampered.push((
        "one node too many announced",
        {
            let n = lines.iter().find(|l| l.starts_with("nodes ")).unwrap();
            let k: usize = n[6..].parse().unwrap();
            replace(n, &format!("nodes {}", k + 1))
        },
        &["announced"],
    ));
    tampered.push(("text after the end", good.clone() + "L 1p0 1p0 1p0 1p0\n", &["text after `end`"]));
    for (i, (what, text, says)) in tampered.iter().enumerate() {
        let p = dir.join(format!("bad{i}.ycert"));
        std::fs::write(&p, text).unwrap();
        let (ok, report) = check(&dir.join("t.ysu"), &[p]);
        assert!(!ok, "{what}: the checker accepted it:\n{report}");
        assert!(report.contains("REJECTED"), "{what}:\n{report}");
        assert!(says.iter().any(|s| report.contains(s)), "{what}: rejected for another reason:\n{report}");
    }
    // The untouched certificate against a changed program.
    std::fs::write(dir.join("t2.ysu"), src.replace("+ 1 > 0", "+ 0.5 > 0")).unwrap();
    let (ok, report) = check(&dir.join("t2.ysu"), &[cert(&dir, "t", "t")]);
    assert!(!ok && report.contains("not the program's"), "{report}");
}

/// A certificate for a false statement, written by hand with bounds that
/// would decide it, is rejected: the checker computes each bound itself.
#[test]
fn the_checker_does_not_trust_the_bounds() {
    let dir = scratch("forged");
    std::fs::write(dir.join("f.ysu"), "prove f: forall x in [0, 2] { x * x - 2 > 0 }\nfn main() {}\n").unwrap();
    let forged = "ycert 1\nname f\nvars x\ndomain x 0 2\nlhs (- (* x x) 2)\nrel >\nrhs 0\nsqrts 0\nroot x 0p0 1p1\nnodes 3\nS x 1p0\nL 1p0 1p1\nL 1p0 1p1\nend\n";
    std::fs::write(dir.join("f.ycert"), forged).unwrap();
    let (ok, report) = check(&dir.join("f.ysu"), &[dir.join("f.ycert")]);
    assert!(!ok && report.contains("the leaf's bound does not hold"), "{report}");
    // The same tree for the true statement x * x + 1 > 0, with true bounds,
    // passes.
    std::fs::write(dir.join("g.ysu"), "prove f: forall x in [0, 2] { x * x + 1 > 0 }\nfn main() {}\n").unwrap();
    // On [0, 1] x * x + 1 lies in [1, 2], on [1, 2] in [2, 5].
    let honest = "ycert 1\nname f\nvars x\ndomain x 0 2\nlhs (+ (* x x) 1)\nrel >\nrhs 0\nsqrts 0\nroot x 0p0 1p1\nnodes 3\nS x 1p0\nL 1p0 1p1\nL 1p1 5p0\nend\n";
    std::fs::write(dir.join("g.ycert"), honest).unwrap();
    let (ok, report) = check(&dir.join("g.ysu"), &[dir.join("g.ycert")]);
    assert!(ok, "{report}");
    // A square root of values below 0, with bounds that would decide it: the
    // statement is not defined at x < 1. On [1, 2] it holds and is proved.
    std::fs::write(dir.join("s.ysu"), "prove f: forall x in [0, 2] { sqrt(x - 1) + 1 > 0 }\nfn main() {}\n").unwrap();
    let forged = "ycert 1\nname f\nvars x\ndomain x 0 2\nlhs (+ (sqrt (- x 1)) 1)\nrel >\nrhs 0\nsqrts 1\nroot x 0p0 1p1\nnodes 1\nL 1p0 1p1 0p0 1p0\nend\n";
    std::fs::write(dir.join("s.ycert"), forged).unwrap();
    let (ok, report) = check(&dir.join("s.ysu"), &[dir.join("s.ycert")]);
    assert!(!ok && report.contains("a square root of values below 0"), "{report}");
    let (ok, log) = y(&dir, "s.ysu", &[]);
    assert!(!ok, "{log}");
    std::fs::write(dir.join("s1.ysu"), "prove f: forall x in [1, 2] { sqrt(x - 1) + 1 > 0 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "s1.ysu", &[]);
    assert!(ok, "{log}");
    let (ok, report) = check(&dir.join("s1.ysu"), &[cert(&dir, "s1", "f")]);
    assert!(ok, "{report}");
    // A bound of exactly 0 decides `>=` and not `>`: the proved certificate
    // of 0 * x >= 0, relabelled `>`, against the program saying `>`.
    std::fs::write(dir.join("z.ysu"), "prove z: forall x in [0, 1] { 0 * x >= 0 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "z.ysu", &[]);
    assert!(ok, "{log}");
    let text = std::fs::read_to_string(cert(&dir, "z", "z")).unwrap();
    std::fs::write(dir.join("z2.ysu"), "prove z: forall x in [0, 1] { 0 * x > 0 }\nfn main() {}\n").unwrap();
    std::fs::write(dir.join("z2.ycert"), text.replace("rel >=", "rel >")).unwrap();
    let (ok, report) = check(&dir.join("z2.ysu"), &[dir.join("z2.ycert")]);
    assert!(!ok && report.contains("does not decide `> 0`"), "{report}");
}

/// `n * 2^e` written as the certificate writes it: `MpE` with M odd.
fn dy(mut n: i128, mut e: i32) -> String {
    if n == 0 {
        return "0p0".into();
    }
    while n % 2 == 0 {
        n /= 2;
        e += 1;
    }
    format!("{n}p{e}")
}

/// The checker computes each operation exactly: on one piece, a bound equal
/// to the exact range of interval arithmetic over the rationals passes, and
/// the same bound moved inward by 2^-40 at either end fails. The ranges are
/// worked out by hand here, for x in [-1, 2] and y in [2, 4]. Y proves each
/// statement too, and its certificate passes.
#[test]
fn the_checker_computes_each_operation_exactly() {
    let dir = scratch("exact_ops");
    // (expression, as the certificate writes it, 2 * low end, 2 * high end)
    let cases: [(&str, &str, i128, i128); 18] = [
        ("x + y", "(+ x y)", 2, 12),
        ("x - y", "(- x y)", -10, 0),
        ("x * y", "(* x y)", -8, 16),
        ("x * x", "(* x x)", -4, 8),
        ("x / y", "(/ x y)", -1, 2),
        ("-x", "(neg x)", -4, 2),
        ("abs(x)", "(abs x)", 0, 4),
        ("abs(x - 3)", "(abs (- x 3))", 2, 8),
        ("abs(x - 1)", "(abs (- x 1))", 0, 4),
        ("abs(y)", "(abs y)", 4, 8),
        ("square(x)", "(square x)", 0, 8),
        ("pow(x, 3)", "(pow x 3)", -2, 16),
        ("pow(x, 2)", "(pow x 2)", 0, 8),
        ("pow(x - 3, 2)", "(pow (- x 3) 2)", 2, 32),
        ("pow(x, 0)", "(pow x 0)", 2, 2),
        ("min(x, y)", "(min x y)", -2, 4),
        ("max(x, y)", "(max x y)", 4, 8),
        ("x + 0.5", "(+ x 0.5)", -1, 5),
    ];
    let cert_text = |lhs: &str, lo: String, hi: String, sqrt: &str| {
        let n = if sqrt.is_empty() { 0 } else { 1 };
        format!(
            "ycert 1\nname c\nvars x y\ndomain x -1 2\ndomain y 2 4\nlhs {lhs}\nrel >\nrhs (neg 1000)\nsqrts {n}\nroot x -1p0 1p1 y 1p1 1p2\nnodes 1\nL {lo} {hi}{sqrt}\nend\n"
        )
    };
    for (i, (expr, lhs, lo2, hi2)) in cases.iter().enumerate() {
        let prog = dir.join(format!("c{i}.ysu"));
        std::fs::write(&prog, format!("prove c: forall x in [-1, 2], y in [2, 4] {{ {expr} > -1000 }}\nfn main() {{}}\n")).unwrap();
        let (ok, log) = y(&dir, &format!("c{i}.ysu"), &[]);
        assert!(ok, "{expr}:\n{log}");
        let (ok, report) = check(&prog, &[cert(&dir, &format!("c{i}"), "c")]);
        assert!(ok, "{expr}: Y's certificate: {report}");
        // lhs - rhs = expr + 1000, in units of 2^-1 and of 2^-40.
        let (lo, hi) = (lo2 + 2000, hi2 + 2000);
        let exact = cert_text(lhs, dy(lo, -1), dy(hi, -1), "");
        let raised = cert_text(lhs, dy((lo << 39) + 1, -40), dy(hi, -1), "");
        let lowered = cert_text(lhs, dy(lo, -1), dy((hi << 39) - 1, -40), "");
        for (what, text, accepted) in [("exact", exact, true), ("low end raised", raised, false), ("high end lowered", lowered, false)] {
            let path = dir.join(format!("c{i}_{}.ycert", what.replace(' ', "_")));
            std::fs::write(&path, text).unwrap();
            let (ok, report) = check(&prog, &[path]);
            assert_eq!(ok, accepted, "{expr}, {what}: {report}");
            if !accepted {
                assert!(report.contains("the leaf's bound does not hold"), "{expr}, {what}: {report}");
            }
        }
    }
    // A square root with its bounds [1, 2] for sqrt(y), y in [2, 4]: 1 is at
    // most sqrt(2) and 2 at least sqrt(4). A low end of 3/2 is above sqrt(2),
    // a high end of 2 - 2^-40 below sqrt(4).
    let prog = dir.join("r.ysu");
    std::fs::write(&prog, "prove c: forall x in [-1, 2], y in [2, 4] { sqrt(y) > -1000 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "r.ysu", &[]);
    assert!(ok, "{log}");
    let (ok, report) = check(&prog, &[cert(&dir, "r", "c")]);
    assert!(ok, "{report}");
    let top = dy((2i128 << 40) - 1, -40);
    for (lo, hi, sq, says) in [
        ("1001p0", "501p1", " 1p0 1p1", None),
        ("2003p-1", "501p1", " 3p-1 1p1", Some("is above the root of")),
        ("1001p0", "501p1", &*format!(" 1p0 {top}"), Some("is below the root of")),
    ] {
        let path = dir.join("r_forged.ycert");
        std::fs::write(&path, cert_text("(sqrt y)", lo.into(), hi.into(), sq)).unwrap();
        let (ok, report) = check(&prog, &[path]);
        match says {
            None => assert!(ok, "{report}"),
            Some(s) => assert!(!ok && report.contains(s), "{sq}: {report}"),
        }
    }
    // A divisor holding 0 is refused by both.
    std::fs::write(dir.join("d.ysu"), "prove c: forall x in [-1, 2], y in [2, 4] { y / x > -1000 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "d.ysu", &[]);
    assert!(!ok, "{log}");
    let path = dir.join("d.ycert");
    std::fs::write(&path, cert_text("(/ y x)", "0p0".into(), "1p20".into(), "")).unwrap();
    let (ok, report) = check(&dir.join("d.ysu"), &[path]);
    assert!(!ok && report.contains("a divisor holds 0"), "{report}");
    // A divisor with an end at 0: x + 1 is [0, 3].
    std::fs::write(dir.join("e.ysu"), "prove c: forall x in [-1, 2], y in [2, 4] { y / (x + 1) > -1000 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "e.ysu", &[]);
    assert!(!ok, "{log}");
    let path = dir.join("e.ycert");
    std::fs::write(&path, cert_text("(/ y (+ x 1))", "0p0".into(), "1p20".into(), "")).unwrap();
    let (ok, report) = check(&dir.join("e.ysu"), &[path]);
    assert!(!ok && report.contains("a divisor holds 0"), "{report}");
}

/// The root box must hold the domain as written, a decimal: a proof over the
/// nearest F64 of 0.1, which lies above 0.1, does not cover [0.1, 0.9].
#[test]
fn the_root_box_holds_the_decimal_domain() {
    let dir = scratch("decimal");
    // 0.1's nearest F64, written out exactly.
    let near = "0.1000000000000000055511151231257827021181583404541015625";
    let body = |a: &str| format!("prove d: forall x in [{a}, 0.9] {{ x * x - x < 0 }}\nfn main() {{}}\n");
    std::fs::write(dir.join("near.ysu"), body(near)).unwrap();
    let (ok, log) = y(&dir, "near.ysu", &[]);
    assert!(ok, "{log}");
    let text = std::fs::read_to_string(cert(&dir, "near", "d")).unwrap();
    let (ok, report) = check(&dir.join("near.ysu"), &[cert(&dir, "near", "d")]);
    assert!(ok, "{report}");
    // The same certificate with the domain line saying 0.1.
    std::fs::write(dir.join("tenth.ysu"), body("0.1")).unwrap();
    std::fs::write(dir.join("tenth.ycert"), text.replace(&format!("domain x {near} 0.9"), "domain x 0.1 0.9")).unwrap();
    let (ok, report) = check(&dir.join("tenth.ysu"), &[dir.join("tenth.ycert")]);
    assert!(!ok && report.contains("the root box does not hold the domain of x"), "{report}");
    // Y proves the statement for 0.1 itself, from a root box below it.
    let (ok, log) = y(&dir, "tenth.ysu", &[]);
    assert!(ok, "{log}");
    let (ok, report) = check(&dir.join("tenth.ysu"), &[cert(&dir, "tenth", "d")]);
    assert!(ok, "{report}");
}

/// --emit-guarantees lists each proved statement as checked, with its
/// certificate.
#[test]
fn the_guarantees_table_lists_proved_statements() {
    let dir = scratch("guarantees");
    std::fs::write(dir.join("g.ysu"), "prove g: forall x in [1, 2] { x * x > 0 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "g.ysu", &["--emit-guarantees"]);
    assert!(ok, "{log}");
    let json = std::fs::read_to_string(dir.join("g.guarantees.json")).unwrap();
    assert!(json.contains("\"kind\": \"prove\""), "{json}");
    assert!(json.contains("\"status\": \"checked\""), "{json}");
    assert!(json.contains("g.g.ycert"), "{json}");
}

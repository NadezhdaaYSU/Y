//! `exp`, `log`, `sin`, `cos`, `tan` and `pi()` in `prove` blocks (stage
//! T2): proved with the interval functions of `src/interval/elementary.rs`,
//! with version 2 certificates that `tools/ycert_check.py` checks with its
//! own enclosures, and refused by name under `--prove-lean`.
//!
//! The oracles share nothing with the prover: the checker is separate Python
//! code; where a test says what a bound must be, the true value comes from
//! mpmath (`tests/prove_functions_oracle.py`) and which point gives the least
//! or greatest value is reasoned out here, in the comments.

#[path = "common/pinned.rs"]
mod pinned;

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("prove_fn_{tag}"), pinned::SM_PINNED)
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

/// Runs the certificate checker; (accepted, its report).
fn check(program: &Path, certs: &[PathBuf]) -> (bool, String) {
    let out = Command::new("python3")
        .arg(pinned::repo().join("tools/ycert_check.py"))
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

fn oracle() -> PathBuf {
    pinned::repo().join("tests/prove_functions_oracle.py")
}

/// For each `(func, x, k)`, floor(func(x) * 2^k) and one more, as decimal
/// text, from mpmath.
fn floors(queries: &[(&str, &str, u32)]) -> Vec<(String, String)> {
    let mut child = Command::new("python3")
        .arg(oracle())
        .arg("floors")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("python3 runs the oracle");
    let mut input = String::new();
    for (f, x, k) in queries {
        input.push_str(&format!("{f} {x} {k}\n"));
    }
    child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "the oracle failed");
    let lines: Vec<(String, String)> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|l| {
            let (a, b) = l.split_once(' ').expect("two numbers");
            (a.to_string(), b.to_string())
        })
        .collect();
    assert_eq!(lines.len(), queries.len());
    lines
}

// ───────────────────────────── proved statements ─────────────────────────────

/// Each true; the comments give the reason and the stored bounds each leaf
/// has (one per square root and function, in evaluation order).
const TRUE_STATEMENTS: &str = r#"
// sin^2 + cos^2 = 1. Bounds: sin, sin, cos, cos.
prove pyth: forall x in [-4, 4] { sin(x) * sin(x) + cos(x) * cos(x) < 1.001 }
// exp(x) >= 1 + x. Bounds: exp.
prove expb: forall x in [-1, 1] { exp(x) > 1 + x - 0.01 }
// log(x) <= x - 1. Bounds: log.
prove logb: forall x in [0.5, 4] { log(x) < x - 0.99 }
// tan(x) > x on (0, pi/2). Bounds: tan.
prove tanb: forall x in [0.2, 1.5] { tan(x) > x }
// pi = 3.14159265... Bounds: pi.
prove pib: forall x in [0, 1] { pi() + 0 * x > 3.14159 }
// sin(pi t) > 0 on (0, 1). Bounds: pi, then sin.
prove sinpi: forall t in [0.01, 0.99] { sin(pi() * t) > 0 }
// e^r - r grows for r > 0 and is e - 1 = 1.718... at r = 1. Bounds: sqrt,
// then exp.
prove root: forall x in [1, 4] {
    let r = sqrt(x);
    exp(r) - r > 1.5
}
// exp(-700) is about 1e-304. Bounds: exp.
prove wide: forall x in [-700, 700] { exp(x) > 0 }
// log(10^6) = 13.8155... Bounds: log.
prove logw: forall x in [0.000001, 1000000] { log(x) < 14 }
// No function: a version 1 certificate, as before T2.
prove plain: forall x in [1, 2] { sqrt(x) > 0.5 }
fn main() -> I32 {
    return 0;
}
"#;

const PROVED: [(&str, usize); 10] = [
    ("pyth", 4),
    ("expb", 1),
    ("logb", 1),
    ("tanb", 1),
    ("pib", 1),
    ("sinpi", 2),
    ("root", 2),
    ("wide", 1),
    ("logw", 1),
    ("plain", 1),
];

#[test]
fn statements_with_functions_are_proved_and_their_certificates_pass() {
    let dir = scratch("true");
    std::fs::write(dir.join("t.ysu"), TRUE_STATEMENTS).unwrap();
    let (ok, log) = y(&dir, "t.ysu", &["--prove-on=cpu"]);
    assert!(ok, "the true statements were not all proved:\n{log}");
    let certs: Vec<PathBuf> = PROVED.iter().map(|(n, _)| cert(&dir, "t", n)).collect();
    for ((name, bounds), c) in PROVED.iter().zip(&certs) {
        let text = std::fs::read_to_string(c).unwrap_or_else(|_| panic!("no certificate for {name}:\n{log}"));
        let (version, count) = if *name == "plain" { ("ycert 1", "sqrts") } else { ("ycert 2", "bounds") };
        assert!(text.starts_with(&format!("{version}\n")), "{name}: {text:.200}");
        assert!(text.contains(&format!("\n{count} {bounds}\n")), "{name}: {text:.400}");
        let leaf = text.lines().find(|l| l.starts_with("L ")).unwrap();
        assert_eq!(leaf.split(' ').count(), 3 + 2 * bounds, "{name}: {leaf}");
    }
    let (ok, report) = check(&dir.join("t.ysu"), &certs);
    assert!(ok, "the checker rejected a certificate:\n{report}");
    assert_eq!(report.matches("OK ").count(), PROVED.len(), "{report}");
    // Splitting happened where it had to.
    let pyth = std::fs::read_to_string(&certs[0]).unwrap();
    assert!(pyth.lines().filter(|l| l.starts_with("L ")).count() > 100, "{pyth:.300}");
    // The GPU gives the same certificates byte for byte.
    if has_gpu() {
        let gpu = dir.join("gpu");
        std::fs::create_dir_all(&gpu).unwrap();
        pinned::pin(&gpu, pinned::SM_PINNED);
        std::fs::write(gpu.join("t.ysu"), TRUE_STATEMENTS).unwrap();
        let (ok, log) = y(&gpu, "t.ysu", &["--prove-on=gpu"]);
        assert!(ok, "{log}");
        for (name, _) in PROVED {
            assert_eq!(
                std::fs::read(cert(&dir, "t", name)).unwrap(),
                std::fs::read(cert(&gpu, "t", name)).unwrap(),
                "{name}: the GPU's certificate differs"
            );
        }
    } else {
        eprintln!("SKIP: no GPU, so the GPU's certificates were not compared");
    }
}

/// The first piece a message names, as (low, high) per variable.
fn first_piece(log: &str) -> Vec<(f64, f64)> {
    let line = log.lines().skip_while(|l| !l.contains("At every point of the piece")).nth(1).unwrap_or("");
    line.match_indices(" in [")
        .filter_map(|(at, m)| {
            let rest = &line[at + m.len()..];
            let (a, b) = rest[..rest.find(']')?].split_once(", ")?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        })
        .collect()
}

/// exp of an argument above ln(MAX) = 709.78... has an infinite high end,
/// which a certificate cannot hold: such a piece is split, never certified,
/// and the statement is not proved, saying why and naming the functions.
/// Below the overflow the same statement is proved and its certificate
/// passes.
#[test]
fn an_exp_that_overflows_is_never_certified() {
    let dir = scratch("overflow");
    std::fs::write(dir.join("over.ysu"), "prove r: forall x in [700, 800] { exp(x) + 1 > 0 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "over.ysu", &["--prove-on=cpu", "--prove-boxes=2000"]);
    assert!(!ok, "{log}");
    assert!(
        log.contains("but the bound of a square root, exp, log, sin, cos, tan or pi() in it has an infinite end or is NaI, which a certificate cannot hold"),
        "{log}"
    );
    assert!(!cert(&dir, "over", "r").exists());
    // The piece named reaches past ln(MAX): exp of its high end overflows.
    let line = log.lines().skip_while(|l| !l.contains("the first is")).nth(1).unwrap_or("");
    let hi: f64 = line
        .split(" in [")
        .nth(1)
        .and_then(|r| r.split(']').next())
        .and_then(|r| r.split(", ").nth(1))
        .and_then(|t| t.trim().parse().ok())
        .unwrap_or_else(|| panic!("no piece in:\n{log}"));
    assert!(hi.exp() == f64::INFINITY, "{log}");
    std::fs::write(dir.join("under.ysu"), "prove r: forall x in [700, 709] { exp(x) + 1 > 0 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "under.ysu", &["--prove-on=cpu"]);
    assert!(ok, "{log}");
    let (ok, report) = check(&dir.join("under.ysu"), &[cert(&dir, "under", "r")]);
    assert!(ok, "{report}");
}

/// A false statement is never proved: where the bound shows it fails on a
/// whole piece, it is reported false, and the piece lies where it fails (the
/// region is worked out here, not by the prover). Each beside the same
/// statement where it holds.
#[test]
fn false_statements_with_functions_are_never_proved() {
    let dir = scratch("false");
    let src = |body: &str| format!("prove s: {body}\nfn main() -> I32 {{\n    return 0;\n}}\n");
    // (false, region where it fails as [lo, hi], true twin)
    let cases: [(&str, (f64, f64), &str); 3] = [
        // exp(x) < 2 fails for x >= ln 2 = 0.6931...
        ("forall x in [0, 1] { exp(x) < 2 }", (0.6931, 1.0), "forall x in [0, 1] { exp(x) < 2.72 }"),
        // tan is negative on (pi/2, 2]: pi/2 = 1.5707...
        ("forall x in [1, 2] { tan(x) > 0 }", (1.5707, 2.0), "forall x in [0.1, 1.5] { tan(x) > 0 }"),
        // cos(x) > -0.5 fails on [2 pi/3, 4 pi/3] = [2.0943..., 4.1887...].
        ("forall x in [0, 6] { cos(x) > -0.5 }", (2.0943, 4.1888), "forall x in [-2, 2] { cos(x) > -0.5 }"),
    ];
    for (i, (bad, (lo, hi), good)) in cases.iter().enumerate() {
        std::fs::write(dir.join(format!("f{i}.ysu")), src(bad)).unwrap();
        let (ok, log) = y(&dir, &format!("f{i}.ysu"), &["--prove-on=cpu"]);
        assert!(!ok && log.contains("the statement is false"), "{bad}:\n{log}");
        let piece = first_piece(&log);
        assert_eq!(piece.len(), 1, "{bad}: no piece in:\n{log}");
        assert!(*lo <= piece[0].0 && piece[0].1 <= *hi, "{bad}: the piece {piece:?} is not where it fails");
        assert!(!cert(&dir, &format!("f{i}"), "s").exists());
        std::fs::write(dir.join(format!("g{i}.ysu")), src(good)).unwrap();
        let (ok, log) = y(&dir, &format!("g{i}.ysu"), &["--prove-on=cpu"]);
        assert!(ok, "{good}:\n{log}");
        let (ok, report) = check(&dir.join(format!("g{i}.ysu")), &[cert(&dir, &format!("g{i}"), "s")]);
        assert!(ok, "{good}: {report}");
    }
    // log at 0 is not defined: the pieces at 0 stay NaI and the statement is
    // not proved, naming the log; from 0.001 on it is.
    std::fs::write(dir.join("l.ysu"), src("forall x in [0, 1] { log(x) < 1 }")).unwrap();
    let (ok, log) = y(&dir, "l.ysu", &["--prove-on=cpu"]);
    assert!(!ok && log.contains("a log of values at or below 0") && !log.contains("is false"), "{log}");
    std::fs::write(dir.join("l2.ysu"), src("forall x in [0.001, 1] { log(x) < 1 }")).unwrap();
    let (ok, log) = y(&dir, "l2.ysu", &["--prove-on=cpu"]);
    assert!(ok, "{log}");
    // A pole inside: tan near pi/2 is NaI, never proved.
    std::fs::write(dir.join("p.ysu"), src("forall x in [1, 2] { tan(x) * tan(x) > -1 }")).unwrap();
    let (ok, log) = y(&dir, "p.ysu", &["--prove-on=cpu", "--prove-depth=40"]);
    assert!(!ok && log.contains("a tan of a piece that may hold a pole"), "{log}");
}

/// Misuses are refused by name, each next to a form that is accepted; the
/// Lean bridge refuses each function by name, and the same statement is
/// proved without `--prove-lean`.
#[test]
fn misuses_and_the_lean_bridge_are_refused_by_name() {
    let dir = scratch("refuse");
    let src = |body: &str| format!("prove p: {body}\nfn main() {{}}\n");
    let cases: [(&str, &str, &str); 6] = [
        ("forall x in [1, 2] { exp(x, x) > 0 }", "exp takes 1 argument, not 2", "forall x in [1, 2] { exp(x) > 0 }"),
        ("forall x in [1, 2] { log() > -1 }", "log takes 1 argument, not 0", "forall x in [1, 2] { log(x) > -1 }"),
        ("forall x in [1, 2] { pi(x) > 0 }", "pi takes no argument, not 1", "forall x in [1, 2] { pi() > 0 }"),
        ("forall x in [1, 2] { pi > 0 }", "`pi` is neither a variable", "forall x in [1, 2] { pi() > 0 }"),
        ("forall x in [1, 2] { atan(x) > 0 }", "atan is refused on an interval", "forall x in [0.5, 1.5] { tan(x) > 0 }"),
        (
            "forall x in [1, 2] { series(k, 3, x, x) > 0 }",
            "series(...) cannot be used here",
            "forall x in [1, 2] { sin(x) > 0 }",
        ),
    ];
    for (i, (bad, says, good)) in cases.iter().enumerate() {
        std::fs::write(dir.join(format!("r{i}.ysu")), src(bad)).unwrap();
        let (ok, log) = y(&dir, &format!("r{i}.ysu"), &["--prove-on=cpu"]);
        assert!(!ok && log.contains(says), "{bad}: expected {says:?} in:\n{log}");
        std::fs::write(dir.join(format!("a{i}.ysu")), src(good)).unwrap();
        let (ok, log) = y(&dir, &format!("a{i}.ysu"), &["--prove-on=cpu"]);
        assert!(ok, "{good}:\n{log}");
    }
    // --prove-lean: each function, even one only in a let, is refused by
    // name before anything is proved; the statement without the option is
    // proved, and one without a function still gets its Lean file.
    for (f, call, named) in [
        ("exp", "exp(x)", "`exp`"),
        ("log", "log(x)", "`log`"),
        ("sin", "sin(x)", "`sin`"),
        ("cos", "cos(x)", "`cos`"),
        ("tan", "tan(x)", "`tan`"),
        ("pi", "pi()", "pi()"),
    ] {
        let file = format!("lean_{f}.ysu");
        std::fs::write(dir.join(&file), format!("prove p: forall x in [1, 1.5] {{\n    let t = {call};\n    t > -100\n}}\nfn main() {{}}\n")).unwrap();
        let (ok, log) = y(&dir, &file, &["--prove-on=cpu", "--prove-lean"]);
        assert!(!ok && log.contains(&format!("--prove-lean: {named} cannot be stated in Lean yet")), "{f}:\n{log}");
        assert!(!dir.join(format!("lean_{f}.p.lean")).exists() && !cert(&dir, &format!("lean_{f}"), "p").exists());
        let (ok, log) = y(&dir, &file, &["--prove-on=cpu"]);
        assert!(ok, "{f}:\n{log}");
    }
    // Inside another call, and as the right operand of an operation.
    for (i, (statement, named)) in [
        ("forall x in [1, 2] { sqrt(exp(x)) > 0 }", "`exp`"),
        ("forall x in [1, 2] { x + sin(x) > -100 }", "`sin`"),
    ]
    .iter()
    .enumerate()
    {
        let file = format!("lean_nested{i}.ysu");
        std::fs::write(dir.join(&file), src(statement)).unwrap();
        let (ok, log) = y(&dir, &file, &["--prove-on=cpu", "--prove-lean"]);
        assert!(!ok && log.contains(&format!("--prove-lean: {named} cannot be stated in Lean yet")), "{statement}:\n{log}");
        let (ok, log) = y(&dir, &file, &["--prove-on=cpu"]);
        assert!(ok, "{statement}:\n{log}");
    }
    std::fs::write(dir.join("lean_none.ysu"), src("forall x in [1, 2] { sqrt(x) > 0 }")).unwrap();
    let (ok, log) = y(&dir, "lean_none.ysu", &["--prove-on=cpu", "--prove-lean"]);
    assert!(ok && dir.join("lean_none.p.lean").exists(), "{log}");
}

// ───────────────────────────── the checker ─────────────────────────────

/// A real version 2 certificate with six functions of compound arguments,
/// changed one stored bound at a time, is rejected naming that function;
/// the certificate's version and count are checked too.
#[test]
fn tampered_function_bounds_are_rejected() {
    let dir = scratch("tamper");
    // At x = 0.5, y = 2 (the least of each term but sin and tan, which grow
    // with x) the sum is still above 3: every term is bounded below on the
    // box and pi() alone is 3.14.
    let src = "prove t: forall x in [0.5, 1], y in [1, 2] {\n    exp(x * y) + log(x + y) + sin(x / y) + cos(x - y) + tan(x * 0.5) + pi() > 3\n}\nfn main() {}\n";
    std::fs::write(dir.join("t.ysu"), src).unwrap();
    let (ok, log) = y(&dir, "t.ysu", &["--prove-on=cpu"]);
    assert!(ok, "{log}");
    let path = cert(&dir, "t", "t");
    let good = std::fs::read_to_string(&path).unwrap();
    let (ok, report) = check(&dir.join("t.ysu"), &[path.clone()]);
    assert!(ok, "{report}");
    assert!(good.starts_with("ycert 2\n") && good.contains("\nbounds 6\n"), "{good:.400}");
    let lines: Vec<&str> = good.lines().collect();
    let leaf = lines.iter().position(|l| l.starts_with("L ")).unwrap();
    let words: Vec<String> = lines[leaf].split(' ').map(String::from).collect();
    let with = |w: &[String]| {
        let mut v: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
        v[leaf] = w.join(" ");
        v.join("\n") + "\n"
    };
    let mut tampered: Vec<(String, String, String)> = Vec::new();
    // The stored bounds, in evaluation order: exp, log, sin, cos, tan, pi.
    for (i, f) in ["exp", "log", "sin", "cos", "tan", "pi"].iter().enumerate() {
        let (l, h) = (3 + 2 * i, 4 + 2 * i);
        let mut w = words.clone();
        w[l] = w[h].clone(); // the low end raised to the high end
        tampered.push((format!("{f}: low end raised"), with(&w), format!("{f}'s low end")));
        let mut w = words.clone();
        w[h] = w[l].clone(); // the high end lowered to the low end
        tampered.push((format!("{f}: high end lowered"), with(&w), format!("{f}'s high end")));
        let mut w = words.clone();
        w[h] = "inf".into();
        tampered.push((format!("{f}: infinite"), with(&w), "an infinite end where a finite one is needed".into()));
    }
    tampered.push(("version 1".into(), good.replacen("ycert 2", "ycert 1", 1).replacen("bounds 6", "sqrts 6", 1), "exp in a version 1 certificate".into()));
    tampered.push(("version 3".into(), good.replacen("ycert 2", "ycert 3", 1), "not a version 1 or 2 certificate".into()));
    tampered.push(("sqrts in version 2".into(), good.replacen("bounds 6", "sqrts 6", 1), "expected `bounds`".into()));
    tampered.push(("five bounds".into(), good.replacen("bounds 6", "bounds 5", 1), "a leaf has its bound and 5 stored bounds".into()));
    tampered.push(("another function".into(), good.replacen("(sin (/ x y))", "(cos (/ x y))", 1), "the program's".into()));
    for (i, (what, text, says)) in tampered.iter().enumerate() {
        let p = dir.join(format!("bad{i}.ycert"));
        std::fs::write(&p, text).unwrap();
        let (ok, report) = check(&dir.join("t.ysu"), &[p]);
        assert!(!ok && report.contains("REJECTED"), "{what}: accepted:\n{report}");
        assert!(report.contains(says.as_str()), "{what}: expected {says:?}:\n{report}");
    }
}

/// One function, one piece: a bound just outside the true range (by 2^-60
/// and by 2^-200) is accepted, and one just inside is rejected, naming the
/// end. The true values come from mpmath; where the least or greatest value
/// is reached is reasoned out in each case's comment. A value that is
/// rational (exp(0) = 1, log(1) = 0, sin(0) = tan(0) = 0, cos(0) = 1, and the
/// 1 and -1 of a peak or dip) is tested at 2^-60 with an exact tie.
#[test]
fn the_checker_decides_each_function_to_2_pow_minus_200() {
    let dir = scratch("decide");
    enum V {
        At(&'static str), // f at this decimal (mpmath)
        Exact(i64),       // exactly this integer
    }
    use V::*;
    // (function, domain low, domain high, least value, greatest value)
    let cases: Vec<(&str, &str, &str, V, V)> = vec![
        // exp increases.
        ("exp", "0.5", "1.25", At("0.5"), At("1.25")),
        ("exp", "-3", "-2", At("-3"), At("-2")),
        ("exp", "0", "0", Exact(1), Exact(1)),
        // log increases.
        ("log", "0.5", "1.25", At("0.5"), At("1.25")),
        ("log", "1", "1", Exact(0), Exact(0)),
        // sin rises to 1 at pi/2 = 1.5707... and falls after it; sin 2 =
        // sin(pi - 2) = sin 1.1415... is above sin 1.
        ("sin", "1", "2", At("1"), Exact(1)),
        // sin increases on [-pi/2, pi/2].
        ("sin", "-0.5", "0.25", At("-0.5"), At("0.25")),
        ("sin", "0", "0", Exact(0), Exact(0)),
        // 10^6 = 636,619.77 quarter turns: the reduction needs pi to about 20
        // more bits.
        ("sin", "1000000", "1000000", At("1000000"), At("1000000")),
        // cos peaks at 0; cos(-0.5) = cos(0.5) is below cos(0.25).
        ("cos", "-0.5", "0.25", At("-0.5"), Exact(1)),
        // cos dips to -1 at pi = 3.1415...; cos 3 = -0.98999... is above
        // cos 3.25 = -0.99413...
        ("cos", "3", "3.25", Exact(-1), At("3")),
        // cos decreases on [0, pi].
        ("cos", "1", "1.5", At("1.5"), At("1")),
        // [0, 7] holds a whole turn.
        ("cos", "0", "7", Exact(-1), Exact(1)),
        // tan increases between its poles at -pi/2 and pi/2.
        ("tan", "-0.5", "1.25", At("-0.5"), At("1.25")),
        ("tan", "0", "0", Exact(0), Exact(0)),
        // pi() takes no argument; the domain is not used.
        ("pi", "0", "1", At("0"), At("0")),
    ];
    // The mpmath floors this needs: f(x) * 2^60 and * 2^200 for each At.
    let mut queries: Vec<(&str, &str, u32)> = Vec::new();
    for (f, _, _, lo, hi) in &cases {
        for v in [lo, hi] {
            if let At(x) = v {
                queries.push((f, x, 60));
                queries.push((f, x, 200));
            }
        }
    }
    let got = floors(&queries);
    let mut floor_of = std::collections::HashMap::new();
    for (q, v) in queries.iter().zip(got) {
        floor_of.insert((q.0, q.1, q.2), v);
    }
    let dy = |n: &str, k: u32| format!("{n}p-{k}");
    // A single-leaf certificate for `f(x) > -1000`: the leaf's bound on
    // lhs - rhs is [1, 2^20], which holds f + 1000 for every bound used here;
    // the function's stored bound is checked first.
    let write_case = |i: usize, f: &str, a: &str, b: &str, l: &str, h: &str| -> PathBuf {
        let call = if f == "pi" { "pi()".to_string() } else { format!("{f}(x)") };
        let sexpr = if f == "pi" { "(pi)".to_string() } else { format!("({f} x)") };
        let prog = dir.join(format!("c{i}.ysu"));
        std::fs::write(&prog, format!("prove c: forall x in [{a}, {b}] {{ {call} > -1000 }}\nfn main() {{}}\n")).unwrap();
        let end = |t: &str| -> String {
            // A domain end as an exact dyadic (each is a multiple of 2^-2).
            let v: f64 = t.parse().unwrap();
            let m = (v * 4.0) as i64;
            format!("{m}p-2")
        };
        let text = format!(
            "ycert 2\nname c\nvars x\ndomain x {a} {b}\nlhs {sexpr}\nrel >\nrhs (neg 1000)\nbounds 1\nroot x {} {}\nnodes 1\nL 1p0 1p20 {l} {h}\nend\n",
            end(a),
            end(b)
        );
        let path = dir.join(format!("c{i}.ycert"));
        std::fs::write(&path, text).unwrap();
        prog
    };
    let mut n = 0;
    for (f, a, b, lo, hi) in &cases {
        // Each end at each precision: (accepted, rejected) dyadic texts.
        let mut ends: Vec<(u32, (String, String), (String, String))> = Vec::new();
        for k in [60u32, 200] {
            let low = match lo {
                At(x) => {
                    let (fl, up) = &floor_of[&(*f, *x, k)];
                    (dy(fl, k), dy(up, k))
                }
                Exact(c) if k == 60 => (dy(&((*c as i128) << 60).to_string(), 60), dy(&(((*c as i128) << 60) + 1).to_string(), 60)),
                Exact(_) => continue,
            };
            let high = match hi {
                At(x) => {
                    let (fl, up) = &floor_of[&(*f, *x, k)];
                    (dy(up, k), dy(fl, k))
                }
                Exact(c) if k == 60 => (dy(&((*c as i128) << 60).to_string(), 60), dy(&(((*c as i128) << 60) - 1).to_string(), 60)),
                Exact(_) => continue,
            };
            ends.push((k, low, high));
        }
        for (k, (low_ok, low_bad), (high_ok, high_bad)) in ends {
            for (what, l, h, accepted, says) in [
                ("both outside", &low_ok, &high_ok, true, String::new()),
                ("low end inside", &low_bad, &high_ok, false, format!("{f}'s low end")),
                ("high end inside", &low_ok, &high_bad, false, format!("{f}'s high end")),
            ] {
                let prog = write_case(n, f, a, b, l, h);
                let (ok, report) = check(&prog, &[dir.join(format!("c{n}.ycert"))]);
                assert_eq!(ok, accepted, "{f} on [{a}, {b}] at 2^-{k}, {what} ([{l}, {h}]):\n{report}");
                if !accepted {
                    assert!(report.contains(&says), "{f} on [{a}, {b}] at 2^-{k}, {what}: expected {says:?}:\n{report}");
                }
                n += 1;
            }
        }
    }
    // Outside the domain: log of a piece reaching 0, tan of a piece holding
    // a pole (pi/2 = 1.5707..., 3 pi/2 = 4.7123..., -pi/2), each with bounds
    // that would hold anything else.
    for (i, (f, a, b, says)) in [
        ("log", "0", "1", "a logarithm of values at or below 0"),
        ("tan", "1.5", "1.75", "a tangent over a pole"),
        ("tan", "-2", "2", "a tangent over a pole"),
        ("tan", "4.5", "4.75", "a tangent over a pole"),
        ("tan", "-1.75", "-1.5", "a tangent over a pole"),
    ]
    .iter()
    .enumerate()
    {
        let prog = write_case(1000 + i, f, a, b, "-1p100", "1p100");
        let (ok, report) = check(&prog, &[dir.join(format!("c{}.ycert", 1000 + i))]);
        assert!(!ok && report.contains(says), "{f} on [{a}, {b}]: {report}");
    }
}

/// An end within 2^-110 of pi/2: at 64 bits the checker cannot tell on which
/// side of pi/2 it lies, so it must raise the precision before deciding
/// whether sin's peak is inside. A = ceil(pi/2 * 2^110) * 2^-110 is just
/// above pi/2 (mpmath). On [A, 2] there is no peak and sin is greatest at A,
/// just below 1: a high end H with sin A <= H < 1 is accepted. On [1, A] the
/// peak is inside: the same H is rejected, and 1 accepted.
#[test]
fn the_checker_places_an_end_next_to_a_quarter_turn() {
    let dir = scratch("quarter");
    let out = Command::new("python3").arg(oracle()).args(["quarter", "110"]).output().expect("python3 runs the oracle");
    assert!(out.status.success(), "the oracle failed");
    let text = String::from_utf8(out.stdout).unwrap();
    let v: Vec<&str> = text.lines().collect();
    let (a_dyadic, a_decimal, h, sin2_low, sin1_low) = (v[0], v[1], v[2], v[3], v[4]);
    let case = |i: usize, lo_dec: &str, hi_dec: &str, lo_dy: &str, hi_dy: &str, l: &str, h: &str| -> (bool, String) {
        let prog = dir.join(format!("q{i}.ysu"));
        std::fs::write(&prog, format!("prove c: forall x in [{lo_dec}, {hi_dec}] {{ sin(x) > -1000 }}\nfn main() {{}}\n")).unwrap();
        let path = dir.join(format!("q{i}.ycert"));
        std::fs::write(
            &path,
            format!("ycert 2\nname c\nvars x\ndomain x {lo_dec} {hi_dec}\nlhs (sin x)\nrel >\nrhs (neg 1000)\nbounds 1\nroot x {lo_dy} {hi_dy}\nnodes 1\nL 1p0 1p20 {l} {h}\nend\n"),
        )
        .unwrap();
        check(&prog, &[path])
    };
    let (ok, report) = case(0, a_decimal, "2", a_dyadic, "2p0", sin2_low, h);
    assert!(ok, "sin on [A, 2] with the high end H:\n{report}");
    let (ok, report) = case(1, "1", a_decimal, "1p0", a_dyadic, sin1_low, h);
    assert!(!ok && report.contains("sin's high end") && report.contains("a peak inside"), "sin on [1, A] with the high end H:\n{report}");
    let (ok, report) = case(2, "1", a_decimal, "1p0", a_dyadic, sin1_low, "1p0");
    assert!(ok, "sin on [1, A] with the high end 1:\n{report}");
}

/// Exact arguments of thousands of digits. x^300 on [0.1, 0.2] is a fraction
/// of about 16,000 bits, more digits than Python prints: the checker built
/// each message before its check and rejected this true statement's
/// certificate. And the precision cap: on x = 0.5, sin(x^16000) is below
/// 2^-16000 by about 2^-48000; a low end of 2^-16000 (above the value) is
/// not settled by any precision up to 16,384 bits, so the certificate is
/// rejected, and a low end of 2^-16001 is accepted.
#[test]
fn long_arguments_and_the_precision_cap() {
    let dir = scratch("long");
    std::fs::write(dir.join("big.ysu"), "prove big: forall x in [0.1, 0.2] { sin(pow(x, 300)) < 1.0001 }\nfn main() {}\n").unwrap();
    let (ok, log) = y(&dir, "big.ysu", &["--prove-on=cpu"]);
    assert!(ok, "{log}");
    let (ok, report) = check(&dir.join("big.ysu"), &[cert(&dir, "big", "big")]);
    assert!(ok, "{report}");
    let prog = dir.join("cap.ysu");
    std::fs::write(&prog, "prove c: forall x in [0.5, 0.5] { sin(pow(x, 16000)) > -1000 }\nfn main() {}\n").unwrap();
    for (i, low, accepted) in [(0, "1p-16000", false), (1, "1p-16001", true)] {
        let path = dir.join(format!("cap{i}.ycert"));
        std::fs::write(
            &path,
            format!("ycert 2\nname c\nvars x\ndomain x 0.5 0.5\nlhs (sin (pow x 16000))\nrel >\nrhs (neg 1000)\nbounds 1\nroot x 1p-1 1p-1\nnodes 1\nL 1p0 1p20 {low} 1p0\nend\n"),
        )
        .unwrap();
        let (ok, report) = check(&prog, &[path]);
        assert_eq!(ok, accepted, "low end {low}:\n{report}");
        if !accepted {
            assert!(report.contains("sin's low end: not settled at 16384 bits"), "{report}");
        }
    }
    // An argument beyond 2^-16384 (x^17000 at x = 0.5) is refused by name,
    // whatever its bound: the checker does not evaluate sin or cos there.
    let prog = dir.join("far.ysu");
    std::fs::write(&prog, "prove c: forall x in [0.5, 0.5] { sin(pow(x, 17000)) > -1000 }\nfn main() {}\n").unwrap();
    let path = dir.join("far.ycert");
    std::fs::write(
        &path,
        "ycert 2\nname c\nvars x\ndomain x 0.5 0.5\nlhs (sin (pow x 17000))\nrel >\nrhs (neg 1000)\nbounds 1\nroot x 1p-1 1p-1\nnodes 1\nL 1p0 1p20 1p-17001 1p0\nend\n",
    )
    .unwrap();
    let (ok, report) = check(&prog, &[path]);
    assert!(!ok && report.contains("beyond what this checker evaluates"), "{report}");
}

/// The checker's own enclosures (log, sin, cos and pi) hold mpmath's values
/// on 2,000 random rationals of every size and are as narrow as asked, and
/// its constants hold theirs at every precision from 8 to 399 bits with an
/// empty cache.
#[test]
fn the_checker_s_enclosures_hold_against_mpmath() {
    let out = Command::new("python3")
        .arg(oracle())
        .args(["enclosures", pinned::repo().join("tools").to_str().unwrap(), "2000", "20261220"])
        .output()
        .expect("python3 runs the oracle");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success() && text.contains("failures 0"), "{text}");
}

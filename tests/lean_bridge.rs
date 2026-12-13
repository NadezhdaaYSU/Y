//! The Lean bridge: a proved `prove` block becomes a Lean theorem over the
//! reals (`--prove-lean`, src/prove/lean.rs), and an UNSAT answer of
//! `solver/cdcl.ysu` becomes the Lean theorem that its CNF has no satisfying
//! assignment (`tools/lrat_to_lean.py`). Both are checked by Lean's kernel
//! with checkers proved sound once in Lean (proofs/lean/YCert).
//!
//! The oracle is `tools/lean_gate.py`, which shares no code with the
//! compiler or the converter: it states what was asked itself (the prove
//! block read from the program with tools/ycert_check.py's parser, or the CNF
//! read from the DIMACS file), builds the proof next to that statement with
//! `lake build`, requires `#print axioms` to list only `propext`,
//! `Classical.choice` and `Quot.sound`, and replays the proof with
//! `leanchecker`. Each rejection here sits next to the same file, or its
//! twin, being accepted.
//!
//! Lean and the proof library are needed: without them each test that runs
//! Lean prints SKIPPED and passes, unless `Y_REQUIRE_LEAN=1`, which makes a
//! missing Lean a failure. Lean runs one at a time (each takes about 2 GB).

#[path = "common/pinned.rs"]
mod pinned;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

/// One Lean job at a time.
static LEAN: Mutex<()> = Mutex::new(());

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("lean_{tag}"), pinned::SM_PINNED)
}

/// Why Lean cannot run here, if it cannot.
fn lean_missing() -> Option<String> {
    let library = pinned::repo().join("proofs/lean/.lake");
    let lake_on_path = std::env::var_os("PATH")
        .map_or(false, |p| std::env::split_paths(&p).any(|d| d.join("lake").exists()));
    let lake_home = std::env::var_os("HOME")
        .map_or(false, |h| Path::new(&h).join(".elan/bin/lake").exists());
    if !lake_on_path && !lake_home {
        return Some("no `lake` on PATH or in ~/.elan/bin".into());
    }
    for f in ["packages/mathlib", "build/lib/lean/YCert/Interval.olean", "build/lib/lean/YCert/Lrat.olean"] {
        if !library.join(f).exists() {
            return Some(format!("proofs/lean/.lake/{f} is missing: build the proof library"));
        }
    }
    None
}

/// True when Lean can run; otherwise says so loudly (or fails, with
/// `Y_REQUIRE_LEAN=1`).
fn have_lean(test: &str) -> bool {
    match lean_missing() {
        None => true,
        Some(why) => {
            assert!(std::env::var_os("Y_REQUIRE_LEAN").is_none(), "{test}: Lean is required: {why}");
            eprintln!("SKIPPED {test}: {why}");
            false
        }
    }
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

fn python(dir: &Path, script: &str, args: &[&str]) -> (bool, String) {
    let out = Command::new("python3")
        .arg(pinned::repo().join(script))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("python3 runs");
    (
        out.status.success(),
        format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)),
    )
}

/// Runs the gate (one Lean job at a time); (accepted, its report).
fn gate(dir: &Path, args: &[&str]) -> (bool, String) {
    let _one = LEAN.lock().unwrap_or_else(|e| e.into_inner());
    let (ok, out) = python(dir, "tools/lean_gate.py", args);
    assert_eq!(ok, out.contains("lean_gate: OK:"), "the gate's status and report disagree:\n{out}");
    (ok, out)
}

fn write(dir: &Path, name: &str, text: &str) {
    std::fs::write(dir.join(name), text).unwrap();
}

/// Every statement form the bridge writes: lets, each operation, a negative
/// domain, decimals, both relations of each side, min and max, and names Lean
/// reserves. Each is true with room for interval evaluation to decide it.
const PROGRAM: &str = r#"
// (x - y/2)^2 + 1 - y^2/4 >= 3/4.
prove pos: forall x in [-1, 2], y in [0, 1] {
    let t = x * y;
    x * x - t + 1 > 0
}
// Each term is bounded: |r/(y-1)| <= 2/1.25, |y| x^2 >= 0, -y^3 >= 0.
prove mixed: forall x in [0.5, 3], y in [-2, -0.25] {
    let r = sqrt(x + 1);
    r / (y - 1) + abs(y) * square(x) - pow(y, 3) >= -10
}
// x^2 - x < 0 on (0, 1); 0.1 is the decimal, not its nearest F64.
prove lower: forall x in [0.1, 0.9] { x * x - x < 0 }
// min <= max, and x <= 1 <= y.
prove picks: forall x in [0, 1], y in [1, 2] { min(x, y) - max(x, y) <= 0 }
// One division: 1/x >= 1/2 on [1, 2].
prove frac: forall x in [1, 2] { 1 / x > 0.4 }
// `fun`, `at` and `have` are Lean keywords, written «fun» and so on.
prove kw: forall fun in [1, 2], at in [0, 1] {
    let have = fun * at;
    fun + have - at > 0
}
// Numbers with no variable beside them are reals too: c is -1 (in ℕ, 1 - 2
// is 0), and `defined` says the real 2 is not 0. x/2 + 1 in [1.5, 2] > 0.75.
prove consts: forall x in [1, 2] {
    let c = 1 - 2;
    x / 2 - c > 1 / 2 + 0.25
}
fn main() {}
"#;

const NAMES: &[&str] = &["pos", "mixed", "lower", "picks", "frac", "kw", "consts"];

/// The program compiled once with `--prove-lean`; its directory.
fn proved() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = scratch("program");
        write(&dir, "p.ysu", PROGRAM);
        let (ok, out) = y(&dir, "p.ysu", &["--prove-lean", "--prove-on=cpu", "-o", "p.bin"]);
        assert!(ok, "{out}");
        for n in NAMES {
            assert!(out.contains(&format!("Lean theorem p.{n}.lean")), "{n}:\n{out}");
        }
        dir
    })
}

#[test]
fn proved_statements_become_lean_theorems_the_gate_accepts() {
    let dir = proved();
    for n in NAMES {
        let text = std::fs::read_to_string(dir.join(format!("p.{n}.lean"))).unwrap();
        assert!(text.contains(&format!("theorem {} :", if *n == "kw" { "kw" } else { n })), "{n}");
    }
    // The statement as Lean reads it, over the reals, numbers as written.
    let pos = std::fs::read_to_string(dir.join("p.pos.lean")).unwrap();
    assert!(pos.contains(
        "theorem pos : ∀ x ∈ Set.Icc (-1 : ℝ) 2, ∀ y ∈ Set.Icc (0 : ℝ) 1, let t := x * y; ((x * x) - t) + (1 : ℝ) > (0 : ℝ)"
    ));
    let mixed = std::fs::read_to_string(dir.join("p.mixed.lean")).unwrap();
    assert!(
        mixed.contains("theorem defined :") && mixed.contains("0 ≤ x + (1 : ℝ) ∧ y - (1 : ℝ) ≠ 0"),
        "{mixed}"
    );
    let consts = std::fs::read_to_string(dir.join("p.consts.lean")).unwrap();
    assert!(
        consts.contains("let c := (1 : ℝ) - (2 : ℝ); (2 : ℝ) ≠ 0 ∧ (2 : ℝ) ≠ 0 :=")
            && consts.contains("let c := (1 : ℝ) - (2 : ℝ); (x / (2 : ℝ)) - c > ((1 : ℝ) / (2 : ℝ)) + (0.25 : ℝ) :="),
        "{consts}"
    );
    let frac = std::fs::read_to_string(dir.join("p.frac.lean")).unwrap();
    assert!(frac.contains("theorem defined : ∀ x ∈ Set.Icc (1 : ℝ) 2, x ≠ 0 :="), "{frac}");
    let kw = std::fs::read_to_string(dir.join("p.kw.lean")).unwrap();
    assert!(kw.contains("∀ «fun» ∈ Set.Icc (1 : ℝ) 2"), "{kw}");
    if !have_lean("proved_statements_become_lean_theorems_the_gate_accepts") {
        return;
    }
    for n in NAMES {
        let (ok, out) = gate(dir, &["p.ysu", n, &format!("p.{n}.lean")]);
        assert!(ok, "{n}: {out}");
        assert!(out.contains("axioms: Classical.choice, Quot.sound, propext"), "{n}: {out}");
    }
}

/// FPBench test05_nonlin1 r4, whose upper bound takes 2,818 pieces split at
/// the widest side: more than one part, the parts below cut out as `X`.
const LONG: &str = r#"
prove upper: forall x in [1.00001, 2] {
    let r1 = (x - 1);
    let r2 = (x * x);
    (r1 / (r2 - 1)) < 0.501665
}
fn main() {}
"#;

#[test]
fn a_long_proof_is_checked_in_parts() {
    let dir = scratch("long");
    write(&dir, "r4.ysu", LONG);
    let (ok, out) = y(&dir, "r4.ysu", &["--prove-lean", "--prove-on=cpu", "--prove-split=widest", "-o", "r4.bin"]);
    assert!(ok, "{out}");
    let text = std::fs::read_to_string(dir.join("r4.upper.lean")).unwrap();
    let parts = text.matches("theorem part").count();
    assert!(parts >= 5 && text.contains(".X"), "{parts} parts");
    if !have_lean("a_long_proof_is_checked_in_parts") {
        return;
    }
    let (ok, out) = gate(&dir, &["r4.ysu", "upper", "r4.upper.lean"]);
    assert!(ok, "{out}");
}

/// The file with `from` replaced by `to` (exactly once).
fn planted(dir: &Path, file: &str, from: &str, to: &str, out: &str) {
    let text = std::fs::read_to_string(dir.join(file)).unwrap();
    assert_eq!(text.matches(from).count(), 1, "{from}");
    write(dir, out, &text.replacen(from, to, 1));
}

#[test]
fn the_gate_catches_each_planted_cheat() {
    if !have_lean("the_gate_catches_each_planted_cheat") {
        return;
    }
    let dir = scratch("cheats");
    write(&dir, "p.ysu", PROGRAM);
    std::fs::copy(proved().join("p.pos.lean"), dir.join("p.pos.lean")).unwrap();
    let part = "theorem part0 : partOk prog b0 c0 [] = true := by decide +kernel";
    // A tree that does not check: the first split becomes a leaf, whose box
    // (all of the domain) interval evaluation cannot decide.
    let text = std::fs::read_to_string(dir.join("p.pos.lean")).unwrap();
    let first_split = text.lines().find(|l| l.trim_start().starts_with(".S ")).unwrap().trim().to_string();
    let cheats: &[(&str, String, &str, &str)] = &[
        ("sorry", format!("theorem part0 : partOk prog b0 c0 [] = true := by sorry"), "sorry", "sorryAx"),
        (
            "native",
            "theorem extra : (2 : Nat) + 2 = 4 := by native_decide\ntheorem part0 : partOk prog b0 c0 [] = true := by\n  have _h := extra\n  decide +kernel".to_string(),
            "native_decide",
            // Lean 4.36's native_decide adds an axiom for each use.
            "YProve.pos.extra._native.native_decide",
        ),
        (
            "axiom",
            "axiom cheat : False\ntheorem part0 : partOk prog b0 c0 [] = true := cheat.elim".to_string(),
            "axiom",
            "YProve.pos.cheat",
        ),
        (
            "skip",
            format!("set_option debug.skipKernelTC true in\n{part}"),
            "debug",
            "leanchecker rejected Gen.Proof",
        ),
    ];
    // The unmodified file passes, with and without the text check.
    for extra in [&[][..], &["--no-text-check"][..]] {
        let args: Vec<&str> = extra.iter().copied().chain(["p.ysu", "pos", "p.pos.lean"]).collect();
        let (ok, out) = gate(&dir, &args);
        assert!(ok, "control: {out}");
    }
    for (tag, replacement, word, caught_by) in cheats {
        let out_file = format!("{tag}.lean");
        planted(&dir, "p.pos.lean", part, replacement, &out_file);
        if *tag == "skip" {
            // The tree no longer checks; only the skipped kernel check lets
            // the file build.
            let t = std::fs::read_to_string(dir.join(&out_file)).unwrap();
            write(&dir, &out_file, &t.replacen(&first_split, ".L [],", 1));
        }
        let (ok, out) = gate(&dir, &["p.ysu", "pos", &out_file]);
        assert!(!ok && out.contains(&format!("text check: the file uses `{word}`")), "{tag}: {out}");
        let (ok, out) = gate(&dir, &["--no-text-check", "p.ysu", "pos", &out_file]);
        assert!(!ok && out.contains(caught_by), "{tag} without the text check: {out}");
    }
    // native_decide on a fact the theorem does not use: the text check
    // refuses the file; the later checks look at what the theorem depends on,
    // which this is not, so without the text check the file passes.
    planted(
        &dir,
        "p.pos.lean",
        part,
        &format!("{part}\ntheorem extra : (2 : Nat) + 2 = 4 := by native_decide"),
        "unused.lean",
    );
    let (ok, out) = gate(&dir, &["p.ysu", "pos", "unused.lean"]);
    assert!(!ok && out.contains("the file uses `native_decide`"), "{out}");
    let (ok, out) = gate(&dir, &["--no-text-check", "p.ysu", "pos", "unused.lean"]);
    assert!(ok, "{out}");
}

/// Twins of `pos` and `mixed`, each proved by Y and true, each weaker than
/// or different from the statement asked for.
const TWINS: &[(&str, &str)] = &[
    (
        ">= for >",
        "prove pos: forall x in [-1, 2], y in [0, 1] {\n    let t = x * y;\n    x * x - t + 1 >= 0\n}\nfn main() {}\n",
    ),
    (
        "a narrower domain",
        "prove pos: forall x in [-1, 1], y in [0, 1] {\n    let t = x * y;\n    x * x - t + 1 > 0\n}\nfn main() {}\n",
    ),
    (
        "a weaker bound",
        "prove pos: forall x in [-1, 2], y in [0, 1] {\n    let t = x * y;\n    x * x - t + 1 > -1\n}\nfn main() {}\n",
    ),
    (
        "a different expression",
        "prove pos: forall x in [-1, 2], y in [0, 1] {\n    let t = x * y;\n    x * x - t + 2 > 0\n}\nfn main() {}\n",
    ),
];

#[test]
fn a_weaker_or_different_statement_is_rejected() {
    if !have_lean("a_weaker_or_different_statement_is_rejected") {
        return;
    }
    for (k, (what, src)) in TWINS.iter().enumerate() {
        let dir = scratch(&format!("twin{k}"));
        write(&dir, "p.ysu", PROGRAM);
        write(&dir, "twin.ysu", src);
        let (ok, out) = y(&dir, "twin.ysu", &["--prove-lean", "--prove-on=cpu", "-o", "twin.bin"]);
        assert!(ok, "{what}: {out}");
        // The twin's file proves the twin ...
        let (ok, out) = gate(&dir, &["twin.ysu", "pos", "twin.pos.lean"]);
        assert!(ok, "{what}: the twin's own statement: {out}");
        // ... and not the statement asked for.
        let (ok, out) = gate(&dir, &["p.ysu", "pos", "twin.pos.lean"]);
        assert!(!ok && out.contains("lake build failed"), "{what}: {out}");
    }
    // `defined` left out: the statement alone is the weaker claim (Lean's
    // x / 0 = 0 and sqrt of a negative = 0 would make it easier).
    let dir = scratch("undefined");
    write(&dir, "p.ysu", PROGRAM);
    let text = std::fs::read_to_string(proved().join("p.mixed.lean")).unwrap();
    let start = text.find("/-- Every divisor").unwrap();
    let end = text[start..].find("\nend mixed").unwrap() + start;
    write(&dir, "cut.lean", &format!("{}{}", &text[..start], &text[end + 1..]));
    let (ok, out) = gate(&dir, &["p.ysu", "mixed", "cut.lean"]);
    assert!(!ok && out.contains("lake build failed"), "{out}");
    // Numbers alone. `1 - 2 < 0` is true and Y's file for it passes; `1 - 2
    // >= 0` is false over the reals and true in ℕ, where 1 - 2 is 0. A file
    // proving the ℕ reading must not pass for the real statement.
    let dir = scratch("nat");
    write(&dir, "t.ysu", "prove trunc: forall x in [0, 1] { 1 - 2 < 0 }\nfn main() {}\n");
    let (ok, out) = y(&dir, "t.ysu", &["--prove-lean", "--prove-on=cpu", "-o", "t.bin"]);
    assert!(ok, "{out}");
    let (ok, out) = gate(&dir, &["t.ysu", "trunc", "t.trunc.lean"]);
    assert!(ok, "{out}");
    write(&dir, "f.ysu", "prove trunc: forall x in [0, 1] { 1 - 2 >= 0 }\nfn main() {}\n");
    write(
        &dir,
        "nat.lean",
        "import YCert.Interval\n\nset_option autoImplicit false\n\nnamespace YProve\n\n\
         theorem trunc : ∀ x ∈ Set.Icc (0 : ℝ) 1, 1 - 2 ≥ 0 := by\n  intro x _\n  decide\n\nend YProve\n",
    );
    let (ok, out) = gate(&dir, &["f.ysu", "trunc", "nat.lean"]);
    assert!(!ok && out.contains("lake build failed"), "{out}");
}

// ── UNSAT answers ──

fn cdcl() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| {
        let dir = scratch("cdcl");
        let src = pinned::copy_fixture(&dir, "solver/cdcl.ysu");
        let exe = dir.join("cdcl");
        let (_, out) = y(&dir, src.file_name().unwrap().to_str().unwrap(), &["-o", "cdcl"]);
        assert!(exe.exists(), "cdcl did not build:\n{out}");
        exe
    })
}

/// n + 1 pigeons in n holes.
fn php(n: usize) -> Vec<Vec<i64>> {
    let var = |p: usize, h: usize| (p * n + h + 1) as i64;
    let mut f: Vec<Vec<i64>> = (0..=n).map(|p| (0..n).map(|h| var(p, h)).collect()).collect();
    for h in 0..n {
        for p in 0..=n {
            for q in p + 1..=n {
                f.push(vec![-var(p, h), -var(q, h)]);
            }
        }
    }
    f
}

fn dimacs(nv: usize, clauses: &[Vec<i64>]) -> String {
    let mut s = format!("p cnf {nv} {}\n", clauses.len());
    for c in clauses {
        for l in c {
            s.push_str(&format!("{l} "));
        }
        s.push_str("0\n");
    }
    s
}

/// Writes `name`.cnf, solves it, and requires UNSAT with a proof.
fn refute(dir: &Path, name: &str, nv: usize, clauses: &[Vec<i64>]) {
    write(dir, &format!("{name}.cnf"), &dimacs(nv, clauses));
    let r = Command::new(cdcl())
        .arg(dir.join(format!("{name}.cnf")))
        .arg(dir.join(format!("{name}.lrat")))
        .output()
        .unwrap();
    let out = String::from_utf8_lossy(&r.stdout);
    assert!(out.contains("UNSATISFIABLE"), "{name}: {out}");
}

#[test]
fn an_unsat_answer_becomes_a_lean_theorem() {
    let dir = scratch("unsat");
    for n in 2..=5 {
        refute(&dir, &format!("php{n}"), (n + 1) * n, &php(n));
        let (ok, out) = python(
            &dir,
            "tools/lrat_to_lean.py",
            &[&format!("php{n}.cnf"), &format!("php{n}.lrat"), &format!("php{n}.lean")],
        );
        assert!(ok, "{out}");
    }
    // A small part size: php5 in many parts, the clauses between them written
    // out.
    let (ok, out) = python(&dir, "tools/lrat_to_lean.py", &["--part-fields=300", "php5.cnf", "php5.lrat", "php5p.lean"]);
    assert!(ok && !out.contains(" 1 parts"), "{out}");
    // php3 with one more clause: UNSAT too, a different (weaker) statement.
    let mut more = php(3);
    more.push(vec![1, 2]);
    refute(&dir, "more", 12, &more);
    let (ok, out) = python(&dir, "tools/lrat_to_lean.py", &["more.cnf", "more.lrat", "more.lean"]);
    assert!(ok, "{out}");
    // A proof with one lemma's hints taken away: the converter writes it,
    // Lean rejects it (unit propagation over no hints proves nothing).
    let lrat = std::fs::read_to_string(dir.join("php4.lrat")).unwrap();
    let line = lrat.lines().find(|l| !l.contains(" d ") && l.split_whitespace().count() > 4).unwrap();
    let w: Vec<&str> = line.split_whitespace().collect();
    let z = w.iter().position(|x| *x == "0").unwrap();
    write(&dir, "bad.lrat", &lrat.replacen(line, &format!("{} 0", w[..=z].join(" ")), 1));
    let (ok, out) = python(&dir, "tools/lrat_to_lean.py", &["php4.cnf", "bad.lrat", "bad.lean"]);
    assert!(ok, "{out}");
    // Refused by the converter: a RAT step (a negative hint), no empty clause.
    write(&dir, "rat.cnf", "p cnf 1 2\n1 0\n-1 0\n");
    write(&dir, "rat.lrat", "3 0 1 -2 0\n");
    let (ok, out) = python(&dir, "tools/lrat_to_lean.py", &["rat.cnf", "rat.lrat", "rat.lean"]);
    assert!(!ok && out.contains("RAT step"), "{out}");
    write(&dir, "open.lrat", "3 1 0 1 0\n");
    let (ok, out) = python(&dir, "tools/lrat_to_lean.py", &["rat.cnf", "open.lrat", "open.lean"]);
    assert!(!ok && out.contains("never derives the empty clause"), "{out}");
    // The gate reads the CNF itself, strictly, before it runs Lean.
    for (cnf, why) in [
        ("p cnf 1 3\n1 0\n-1 0\n", "the header and the clauses do not agree"),
        ("p cnf 1 2\n1 0\n-2 0\n", "past the header's 1 variables"),
        ("1 0\np cnf 1 1\n", "a clause before the header"),
        ("p cnf 1 2\n1 0\n-1 x 0\n", "is not a literal"),
        ("p cnf 1 2\n1 0\n-1\n", "the header and the clauses do not agree"),
    ] {
        write(&dir, "odd.cnf", cnf);
        let (ok, out) = python(&dir, "tools/lean_gate.py", &["--cnf", "odd.cnf", "php2.lean"]);
        assert!(!ok && out.contains(why), "{cnf:?}: {out}");
    }
    if !have_lean("an_unsat_answer_becomes_a_lean_theorem") {
        return;
    }
    for n in 2..=5 {
        let (ok, out) = gate(&dir, &["--cnf", &format!("php{n}.cnf"), &format!("php{n}.lean")]);
        assert!(ok, "php{n}: {out}");
    }
    let (ok, out) = gate(&dir, &["--cnf", "php5.cnf", "php5p.lean"]);
    assert!(ok, "{out}");
    let (ok, out) = gate(&dir, &["--cnf", "more.cnf", "more.lean"]);
    assert!(ok, "{out}");
    let (ok, out) = gate(&dir, &["--cnf", "php3.cnf", "more.lean"]);
    assert!(!ok && out.contains("lake build failed"), "{out}");
    let (ok, out) = gate(&dir, &["--cnf", "php4.cnf", "bad.lean"]);
    assert!(!ok && out.contains("lake build failed"), "{out}");
}

// ── the option ──

#[test]
fn the_option_and_the_names_it_refuses() {
    let dir = scratch("option");
    write(&dir, "p.ysu", "prove ok: forall x in [1, 2] { x > 0 }\nfn main() {}\n");
    let (ok, out) = y(&dir, "p.ysu", &["--prove-lean=1", "--prove-on=cpu", "-o", "p.bin"]);
    assert!(!ok && out.contains("--prove-lean takes no value"), "{out}");
    // Without the option no Lean file is written.
    let (ok, out) = y(&dir, "p.ysu", &["--prove-on=cpu", "-o", "p.bin"]);
    assert!(ok && !dir.join("p.ok.lean").exists(), "{out}");
    let (ok, out) = y(&dir, "p.ysu", &["--prove-lean", "--prove-on=cpu", "-o", "p.bin"]);
    assert!(ok && dir.join("p.ok.lean").exists(), "{out}");
    // A name the Lean statement uses is refused with the option, by name,
    // and fine without it.
    write(&dir, "r.ysu", "prove r: forall Real in [1, 2] { Real > 0 }\nfn main() {}\n");
    let (ok, out) = y(&dir, "r.ysu", &["--prove-lean", "--prove-on=cpu", "-o", "r.bin"]);
    assert!(!ok && out.contains("the name `Real`"), "{out}");
    assert!(!dir.join("r.r.lean").exists());
    let (ok, out) = y(&dir, "r.ysu", &["--prove-on=cpu", "-o", "r.bin"]);
    assert!(ok, "{out}");
    // A statement that is not proved gets no Lean file.
    write(&dir, "f.ysu", "prove f: forall x in [0, 1] { x > 0.5 }\nfn main() {}\n");
    let (ok, out) = y(&dir, "f.ysu", &["--prove-lean", "--prove-on=cpu", "-o", "f.bin"]);
    assert!(!ok && !dir.join("f.f.lean").exists(), "{out}");
    // The option with no prove block is refused, like the other --prove- options.
    write(&dir, "n.ysu", "fn main() {}\n");
    let (ok, out) = y(&dir, "n.ysu", &["--prove-lean", "-o", "n.bin"]);
    assert!(!ok && out.contains("--prove-lean"), "{out}");
}

/// The text check alone (it runs before Lean, so this needs no Lean): each
/// line Y does not write, added to a file Y wrote, is refused by name.
#[test]
fn the_text_check_refuses_what_y_does_not_write() {
    let dir = scratch("text");
    write(&dir, "p.ysu", PROGRAM);
    let good = std::fs::read_to_string(proved().join("p.pos.lean")).unwrap();
    let anchor = "namespace YProve\n";
    let plants: &[(&str, &str)] = &[
        ("abbrev cheat := 1\n", "a command Y does not write"),
        ("example : True := trivial\n", "a command Y does not write"),
        ("set_option pp.all true\n", "an option Y does not set"),
        ("set_option maxHeartbeats 0 in\n", "an option Y does not set"),
        ("@[simp] theorem t : True := trivial\n", "`@[`"),
        ("#eval 1\n", "`#`"),
        ("theorem t : True := by exact (by decide : \"a\" = \"a\") ▸ trivial\n", "a string"),
        ("open Lean in\n", "`Lean`"),
        ("instance : Inhabited Nat := ⟨1⟩\n", "`instance`"),
        ("local notation \"x\" => 1\n", "a string"),
        ("import Mathlib\n", "`import`"),
        ("theorem t : True := by admit\n", "`admit`"),
        ("def f : Nat → Nat := implemented_by g\n", "`implemented_by`"),
        ("set_option debug.skipKernelTC true\n", "`debug`"),
        ("/- an open comment\n", "a comment is not closed"),
    ];
    for (line, why) in plants {
        write(&dir, "t.lean", &good.replacen(anchor, &format!("{line}{anchor}"), 1));
        let (ok, out) = python(&dir, "tools/lean_gate.py", &["p.ysu", "pos", "t.lean"]);
        assert!(!ok && out.contains("text check") && out.contains(why), "{line:?}: {out}");
    }
    // The first line must be the one import.
    write(&dir, "t.lean", &good.replacen("import YCert.Interval", "import YCert.Lrat", 1));
    let (ok, out) = python(&dir, "tools/lean_gate.py", &["p.ysu", "pos", "t.lean"]);
    assert!(!ok && out.contains("must be `import YCert.Interval`"), "{out}");
    // Comments may say anything.
    write(&dir, "t.lean", &good.replacen(anchor, &format!("-- sorry #eval \"x\"\n/- axiom /- nested -/ -/\n{anchor}"), 1));
    if have_lean("the_text_check_refuses_what_y_does_not_write") {
        let (ok, out) = gate(&dir, &["p.ysu", "pos", "t.lean"]);
        assert!(ok, "{out}");
    }
}

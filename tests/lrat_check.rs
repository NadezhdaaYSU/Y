//! The LRAT proof checker written in Y (`solver/lrat_check.ysu`), the small,
//! trusted half of a solver built the way Lean's `bv_decide` is: a fast,
//! untrusted solver writes a proof of unsatisfiability, and this checker
//! decides whether to believe it.
//!
//! These tests build the checker with the compiler under test and RUN it:
//! proofs that must check, and beside them proofs and formulas that must not
//! (each broken rule; every hint dropped; formulas made satisfiable, where a
//! `VERIFIED` would be wrong whatever the proof says).
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[path = "common/pinned.rs"]
mod pinned;

fn checker() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| {
        let dir = pinned::pinned_scratch("lrat_check", pinned::SM_PINNED);
        let src = pinned::copy_fixture(&dir, "solver/lrat_check.ysu");
        let exe = dir.join("lrat_check");
        let out = Command::new(env!("CARGO_BIN_EXE_Y"))
            .arg(&src)
            .arg("-o")
            .arg(&exe)
            .current_dir(&dir)
            .output()
            .expect("run Y");
        assert!(
            exe.exists(),
            "the checker did not build:\n{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        exe
    })
}

/// Check `proof` against `cnf`: (verified, the checker's output). Verified
/// means exit code 0 AND `s VERIFIED`; the two must agree.
fn check(cnf: &str, proof: &str) -> (bool, String) {
    let dir = pinned::scratch("lrat_run");
    std::fs::write(dir.join("f.cnf"), cnf).unwrap();
    std::fs::write(dir.join("p.lrat"), proof).unwrap();
    let r = Command::new(checker()).arg(dir.join("f.cnf")).arg(dir.join("p.lrat")).output().expect("run the checker");
    let out = format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr));
    let said = out.contains("s VERIFIED") && !out.contains("NOT VERIFIED");
    assert_eq!(r.status.code() == Some(0), said, "exit code and verdict disagree:\n{out}");
    if !said {
        assert_eq!(r.status.code(), Some(1), "a refusal exits 1:\n{out}");
        assert!(out.contains("s NOT VERIFIED"), "a refusal says so:\n{out}");
    }
    let _ = std::fs::remove_dir_all(&dir);
    (said, out)
}

/// x1 or x2, not x1 or x2, x1 or not x2, not x1 or not x2: unsatisfiable.
const F4: &str = "p cnf 2 4\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n";
/// (x2) as a RAT clause on x2: the clauses holding -x2 are 3 and 4, each
/// with a group of hints ending in a conflict; then the empty clause by
/// unit propagation.
const F4_RAT: &str = "5 2 0 -3 1 -4 2 0\n6 0 5 3 4 0\n";
/// The same by unit propagation only (RUP), with comments and a deletion.
const F4_RUP: &str = "c a comment\n5 2 0 1 2 0\n5 d 1 2 0\n6 0 5 3 4 0\n";

#[test]
fn proofs_that_follow_the_rules_check() {
    for (what, proof) in [("RAT", F4_RAT), ("RUP", F4_RUP)] {
        let (ok, out) = check(F4, proof);
        assert!(ok, "the {what} proof: {out}");
    }
    let (_, out) = check(F4, F4_RAT);
    assert!(out.contains("RAT checks 1"), "{out}");
    // A tautology is valid with no hints; then the RUP proof.
    let (ok, out) = check(F4, "5 1 -1 0 0\n6 2 0 1 2 0\n7 0 6 3 4 0\n");
    assert!(ok, "{out}");
    // A RAT clause on a literal whose negation is in no live clause needs
    // no hints: x3 appears nowhere.
    let (ok, out) = check("p cnf 3 4\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n", "5 3 0 0\n6 2 0 1 2 0\n7 0 6 3 4 0\n");
    assert!(ok, "{out}");
    // Deleting a clause that is not there is not an error.
    let (ok, out) = check(F4, "5 d 9 0\n5 2 0 1 2 0\n6 0 5 3 4 0\n");
    assert!(ok, "{out}");
    assert!(out.contains("deletions of absent clauses 1"), "{out}");
}

#[test]
fn each_broken_rule_is_refused() {
    let rules = [
        ("a RAT group naming a clause without the pivot's negation", F4, "5 2 0 -3 1 -4 2 -1 1 0\n6 0 5 3 4 0\n"),
        ("a RAT group without a conflict", F4, "5 2 0 -3 1 -4 0\n6 0 5 3 4 0\n"),
        ("a RAT candidate left out", F4, "5 2 0 -3 1 0\n6 0 5 3 4 0\n"),
        ("a pure literal that is not pure", F4, "5 2 0 0\n6 0 5 3 4 0\n"),
        ("the empty clause without hints", F4, "5 0 0\n"),
        ("the empty clause with hints that do not conflict", F4, "5 0 1 0\n"),
        ("the empty clause never added", F4, "5 2 0 1 2 0\n"),
        ("an empty proof", F4, ""),
        ("a hint with two free literals", F4, "5 2 0 3 0\n6 0 5 3 4 0\n"),
        ("a hint with two free literals before good ones", F4, "5 2 0 3 1 2 0\n6 0 5 3 4 0\n"),
        ("hints that end without a conflict", F4, "5 2 0 2 0\n6 0 5 3 4 0\n"),
        ("an id that does not increase", F4, "4 2 0 1 2 0\n6 0 4 3 4 0\n"),
        ("a hint to a deleted clause", F4, "5 d 1 0\n5 2 0 1 2 0\n6 0 5 3 4 0\n"),
        ("a hint to a clause not yet added", F4, "5 2 0 1 2 0\n6 0 7 3 4 0\n"),
        ("a hint past every clause", F4, "5 2 0 1 2 0\n6 0 5 3 4000000 0\n"),
        ("a lemma with a literal flipped", F4, "5 -2 0 1 2 0\n6 0 5 3 4 0\n"),
        ("a line cut short", F4, "5 2 0 1 2 0\n6 0 5 3 4\n"),
        ("a token that is not a number", F4, "5 2 0 1 2 0\n6 0 5 x 4 0\n"),
        ("a number glued to a letter", F4, "5 2 0 1 2 0\n6 0 5 3 4a 0\n"),
        ("a literal too large", F4, "5 2147483647 0 1 2 0\n6 0 5 3 4 0\n"),
        ("a literal past the header's variables", "p cnf 2 4\n1 2 0\n-1 2 0\n1 -2 0\n-1 -3 0\n", F4_RUP),
        (
            "an unused clause with a literal past the header's variables",
            "p cnf 2 5\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n3 0\n",
            "6 2 0 1 2 0\n7 0 6 3 4 0\n",
        ),
        ("fewer clauses than the header says", "p cnf 2 5\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n", F4_RUP),
        ("more clauses than the header says", "p cnf 2 3\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n", F4_RUP),
        ("no header", "1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n", F4_RUP),
        ("a header of another kind", "p wcnf 2 4\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n", F4_RUP),
    ];
    for (what, cnf, proof) in rules {
        let (ok, out) = check(cnf, proof);
        assert!(!ok, "{what}: VERIFIED\n{out}");
    }
}

/// Every clause over variables 1..=n (all 2^n sign patterns, the pattern's
/// bit v-1 set meaning -v): unsatisfiable. Clause ids 1..=2^n by pattern.
fn complete(n: u32) -> String {
    let mut s = format!("p cnf {} {}\n", n, 1u64 << n);
    for p in 0..(1u64 << n) {
        for v in 1..=n {
            let neg = (p >> (v - 1)) & 1 == 1;
            s.push_str(&format!("{}{} ", if neg { "-" } else { "" }, v));
        }
        s.push_str("0\n");
    }
    s
}

/// A resolution proof of `complete(n)`: variable n, then n - 1, ... are
/// resolved away, each resolvent RUP from its two parents. With `delete`,
/// the parents are deleted once used.
fn complete_proof(n: u32, delete: bool) -> String {
    let mut ids: Vec<u64> = (1..=(1u64 << n)).collect();
    let mut next = (1u64 << n) + 1;
    let mut s = String::new();
    for k in (1..=n).rev() {
        let mut out = Vec::new();
        for p in 0..(1u64 << (k - 1)) {
            let (a, b) = (ids[p as usize], ids[(p | (1 << (k - 1))) as usize]);
            s.push_str(&next.to_string());
            for v in 1..k {
                let neg = (p >> (v - 1)) & 1 == 1;
                s.push_str(&format!(" {}{}", if neg { "-" } else { "" }, v));
            }
            s.push_str(&format!(" 0 {a} {b} 0\n"));
            if delete {
                s.push_str(&format!("{next} d {a} {b} 0\n"));
            }
            out.push(next);
            next += 1;
        }
        ids = out;
    }
    s
}

#[test]
fn resolution_proofs_of_complete_formulas_check() {
    for n in 1..=12 {
        for delete in [false, true] {
            let (ok, out) = check(&complete(n), &complete_proof(n, delete));
            assert!(ok, "n = {n}, deletions {delete}: {out}");
        }
    }
}

#[test]
fn every_hint_and_literal_is_needed() {
    let n = 5;
    let cnf = complete(n);
    let proof = complete_proof(n, false);
    let lines: Vec<&str> = proof.lines().collect();
    let mut tried = 0;
    for (i, line) in lines.iter().enumerate() {
        let toks: Vec<&str> = line.split_whitespace().collect();
        let z = toks.iter().skip(1).position(|t| *t == "0").unwrap() + 1;
        let variants: Vec<Vec<String>> = {
            let mut v = Vec::new();
            for h in z + 1..toks.len() - 1 {
                let mut t: Vec<String> = toks.iter().map(|s| s.to_string()).collect();
                t.remove(h);
                v.push(t);
            }
            for l in 1..z {
                let mut t: Vec<String> = toks.iter().map(|s| s.to_string()).collect();
                t[l] = if let Some(x) = t[l].strip_prefix('-') { x.to_string() } else { format!("-{}", t[l]) };
                v.push(t);
            }
            v
        };
        for t in variants {
            let mut m: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
            m[i] = t.join(" ");
            let (ok, out) = check(&cnf, &(m.join("\n") + "\n"));
            assert!(!ok, "line {} changed to `{}` VERIFIED\n{out}", i + 1, m[i]);
            tried += 1;
        }
    }
    assert!(tried > 100, "{tried}");
}

#[test]
fn satisfiable_formulas_never_check() {
    // `complete(n)` without one pattern is satisfied by exactly the
    // assignment that pattern rules out. The clause is replaced by a copy
    // of another, so the ids and the proof stay as they were.
    let n = 6;
    let proof = complete_proof(n, true);
    let clauses: Vec<String> = complete(n).lines().skip(1).map(str::to_string).collect();
    for k in [0usize, 1, 17, 40, 63] {
        let mut c = clauses.clone();
        c[k] = clauses[k ^ 1].clone();
        let cnf = format!("p cnf {} {}\n{}\n", n, c.len(), c.join("\n"));
        let (ok, out) = check(&cnf, &proof);
        assert!(!ok, "a satisfiable formula (clause {} dropped) VERIFIED\n{out}", k + 1);
    }
    // Every proof line on its own, with its hints, cannot reach the empty
    // clause of a satisfiable formula either: the proof cut at each line.
    let mut c = clauses.clone();
    c[5] = clauses[4].clone();
    let cnf = format!("p cnf {} {}\n{}\n", n, c.len(), c.join("\n"));
    for cut in 1..proof.lines().count() {
        let p: Vec<&str> = proof.lines().take(cut).collect();
        let (ok, _) = check(&cnf, &(p.join("\n") + "\n"));
        assert!(!ok, "cut at {cut}");
    }
}

#[test]
fn usage_and_missing_files() {
    let r = Command::new(checker()).output().unwrap();
    assert_eq!(r.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r.stdout).contains("usage"));
    let dir = pinned::scratch("lrat_missing");
    std::fs::write(dir.join("f.cnf"), F4).unwrap();
    let r = Command::new(checker()).arg(dir.join("f.cnf")).arg(dir.join("absent.lrat")).output().unwrap();
    let out = String::from_utf8_lossy(&r.stdout);
    assert_eq!(r.status.code(), Some(1), "{out}");
    assert!(out.contains("cannot read the file") && out.contains("absent.lrat"), "{out}");
    assert!(!out.contains("VERIFIED"), "{out}");
}

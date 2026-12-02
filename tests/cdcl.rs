//! The CDCL SAT solver written in Y (`solver/cdcl.ysu`), the untrusted half
//! of the solver: every UNSAT answer comes with an LRAT proof, checked here
//! by the checker written in Y (`solver/lrat_check.ysu`), and every SAT
//! answer's model is checked here against the formula. Small formulas are
//! also decided by brute force, so a wrong answer is caught even where the
//! solver and the checker could agree with each other.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[path = "common/pinned.rs"]
mod pinned;

fn build(name: &str) -> PathBuf {
    let dir = pinned::pinned_scratch(&format!("solver_{name}"), pinned::SM_PINNED);
    let src = pinned::copy_fixture(&dir, &format!("solver/{name}.ysu"));
    let exe = dir.join(name);
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .current_dir(&dir)
        .output()
        .expect("run Y");
    assert!(
        exe.exists(),
        "{name} did not build:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    exe
}

fn solver() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| build("cdcl"))
}

fn checker() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| build("lrat_check"))
}

#[derive(Debug, PartialEq)]
enum Answer {
    Sat,
    Unsat,
}

/// Solve `clauses` over `nv` variables and check the answer: a model
/// against every clause, a proof with the checker. Panics on anything else.
fn solve(nv: usize, clauses: &[Vec<i64>]) -> Answer {
    let dir = pinned::scratch("cdcl_run");
    let mut cnf = format!("p cnf {} {}\n", nv, clauses.len());
    for c in clauses {
        for x in c {
            cnf.push_str(&format!("{x} "));
        }
        cnf.push_str("0\n");
    }
    let f = dir.join("f.cnf");
    let p = dir.join("p.lrat");
    std::fs::write(&f, &cnf).unwrap();
    let r = Command::new(solver()).arg(&f).arg(&p).output().unwrap();
    let out = String::from_utf8_lossy(&r.stdout).to_string();
    let answer = match r.status.code() {
        Some(10) => {
            assert!(out.contains("s SATISFIABLE"), "{out}");
            let model: Vec<i64> = out
                .lines()
                .filter(|l| l.starts_with('v'))
                .flat_map(|l| l.split_whitespace().skip(1).map(|t| t.parse::<i64>().unwrap()))
                .filter(|&x| x != 0)
                .collect();
            for v in 1..=nv as i64 {
                assert_eq!(
                    model.iter().filter(|&&x| x == v || x == -v).count(),
                    1,
                    "variable {v} once in the model: {out}\n{cnf}"
                );
            }
            for c in clauses {
                assert!(c.iter().any(|x| model.contains(x)), "clause {c:?} false in the model\n{cnf}");
            }
            Answer::Sat
        }
        Some(20) => {
            assert!(out.contains("s UNSATISFIABLE"), "{out}");
            let r = Command::new(checker()).arg(&f).arg(&p).output().unwrap();
            let check = String::from_utf8_lossy(&r.stdout);
            assert_eq!(r.status.code(), Some(0), "the proof did not check: {check}\n{cnf}");
            Answer::Unsat
        }
        other => panic!("exit {other:?}: {out}\n{cnf}"),
    };
    let _ = std::fs::remove_dir_all(&dir);
    answer
}

/// Whether some assignment satisfies `clauses`, by trying all of them.
fn brute(nv: usize, clauses: &[Vec<i64>]) -> Answer {
    for m in 0u32..(1 << nv) {
        let t = |x: i64| ((m >> (x.unsigned_abs() - 1)) & 1 == 1) == (x > 0);
        if clauses.iter().all(|c| c.iter().any(|&x| t(x))) {
            return Answer::Sat;
        }
    }
    Answer::Unsat
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn random_3sat(rng: &mut Rng, nv: usize, m: usize) -> Vec<Vec<i64>> {
    (0..m)
        .map(|_| {
            let mut c = Vec::new();
            while c.len() < 3 {
                let v = 1 + rng.below(nv as u64) as i64;
                if !c.iter().any(|&x: &i64| x.abs() == v) {
                    c.push(if rng.below(2) == 0 { v } else { -v });
                }
            }
            c
        })
        .collect()
}

#[test]
fn small_formulas_get_the_brute_force_answer() {
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let (mut sat, mut unsat) = (0, 0);
    for k in 0..300 {
        let nv = 3 + k % 12;
        let m = (nv as f64 * (4.0 + (k % 5) as f64 * 0.75)) as usize;
        let f = random_3sat(&mut rng, nv, m);
        let want = brute(nv, &f);
        let got = solve(nv, &f);
        assert_eq!(got, want, "formula {k}: {f:?}");
        if got == Answer::Sat { sat += 1 } else { unsat += 1 }
    }
    assert!(sat > 50 && unsat > 50, "{sat} sat, {unsat} unsat");
}

#[test]
fn larger_random_formulas_are_answered_and_checked() {
    let mut rng = Rng(12345);
    let (mut sat, mut unsat) = (0, 0);
    for _ in 0..40 {
        let nv = 60 + rng.below(60) as usize;
        let f = random_3sat(&mut rng, nv, (nv as f64 * 4.26) as usize);
        if solve(nv, &f) == Answer::Sat { sat += 1 } else { unsat += 1 }
    }
    assert!(sat > 5 && unsat > 5, "{sat} sat, {unsat} unsat");
}

/// n + 1 pigeons in n holes: unsatisfiable, and hard for resolution.
#[test]
fn pigeonhole_formulas_are_refuted() {
    for n in 2..=6 {
        let var = |p: usize, h: usize| (p * n + h + 1) as i64;
        let mut f: Vec<Vec<i64>> = (0..=n).map(|p| (0..n).map(|h| var(p, h)).collect()).collect();
        for h in 0..n {
            for p in 0..=n {
                for q in p + 1..=n {
                    f.push(vec![-var(p, h), -var(q, h)]);
                }
            }
        }
        assert_eq!(solve((n + 1) * n, &f), Answer::Unsat, "n = {n}");
    }
}

#[test]
fn edge_cases() {
    assert_eq!(solve(0, &[]), Answer::Sat);
    assert_eq!(solve(3, &[]), Answer::Sat);
    assert_eq!(solve(2, &[vec![1, 2], vec![]]), Answer::Unsat, "an empty clause");
    assert_eq!(solve(1, &[vec![1], vec![-1]]), Answer::Unsat, "clashing units");
    assert_eq!(solve(2, &[vec![1, 1, 2], vec![-1, -1], vec![2, -2]]), Answer::Sat, "repeats and a tautology");
    assert_eq!(
        solve(4, &[vec![1], vec![-1, 2], vec![-2, 3], vec![-3, 4], vec![-4, -1]]),
        Answer::Unsat,
        "a chain of units"
    );
    assert_eq!(solve(3, &[vec![1], vec![-1, 2], vec![-2, 3]]), Answer::Sat, "units that agree");
}

#[test]
fn malformed_formulas_are_refused() {
    let dir = pinned::scratch("cdcl_malformed");
    for (what, cnf) in [
        ("fewer clauses than the header", "p cnf 3 3\n1 2 0\n-1 3 0\n"),
        ("more clauses than the header", "p cnf 3 1\n1 2 0\n-1 3 0\n"),
        ("a literal past the header", "p cnf 2 1\n1 5 0\n"),
        ("no header", "1 2 0\n"),
        ("a clause without its 0", "p cnf 2 1\n1 2\n"),
        ("a stray character", "p cnf 2 1\n1 x 2 0\n"),
    ] {
        let f = dir.join("f.cnf");
        std::fs::write(&f, cnf).unwrap();
        let r = Command::new(solver()).arg(&f).arg(dir.join("p.lrat")).output().unwrap();
        let out = String::from_utf8_lossy(&r.stdout);
        assert_eq!(r.status.code(), Some(1), "{what}: {out}");
        assert!(!out.contains("s SATISFIABLE") && !out.contains("s UNSATISFIABLE"), "{what}: {out}");
    }
    // SATLIB's files end with `%` and `0`, which are not a clause.
    let f = dir.join("satlib.cnf");
    std::fs::write(&f, "p cnf 3 2\n1 2 0\n-1 3 0\n%\n0\n\n").unwrap();
    let r = Command::new(solver()).arg(&f).arg(dir.join("p.lrat")).output().unwrap();
    assert_eq!(r.status.code(), Some(10), "{}", String::from_utf8_lossy(&r.stdout));
    let r = Command::new(solver()).output().unwrap();
    assert_eq!(r.status.code(), Some(2));
}

/// Long enough runs to delete learnt clauses (every 2000 + 300k conflicts):
/// the deletions are in the proof, and it still checks. A deleted clause
/// that is still a reason would leave a hint the checker refuses.
#[test]
fn proofs_with_deleted_clauses_check() {
    let mut rng = Rng(777);
    let mut done = 0;
    for _ in 0..12 {
        let nv = 200;
        let f = random_3sat(&mut rng, nv, (nv as f64 * 4.26) as usize);
        let dir = pinned::scratch("cdcl_deletions");
        let mut cnf = format!("p cnf {} {}\n", nv, f.len());
        for c in &f {
            cnf.push_str(&format!("{} {} {} 0\n", c[0], c[1], c[2]));
        }
        let (fp, pp) = (dir.join("f.cnf"), dir.join("p.lrat"));
        std::fs::write(&fp, &cnf).unwrap();
        let r = Command::new(solver()).arg(&fp).arg(&pp).output().unwrap();
        if r.status.code() != Some(20) {
            assert_eq!(r.status.code(), Some(10), "{}", String::from_utf8_lossy(&r.stdout));
            continue;
        }
        let proof = std::fs::read_to_string(&pp).unwrap();
        let deletions = proof.lines().filter(|l| l.split_whitespace().nth(1) == Some("d")).count();
        assert!(deletions >= 1, "no deletion in a proof of {} lines", proof.lines().count());
        let c = Command::new(checker()).arg(&fp).arg(&pp).output().unwrap();
        assert_eq!(c.status.code(), Some(0), "{}", String::from_utf8_lossy(&c.stdout));
        done += 1;
        if done == 2 {
            return;
        }
    }
    panic!("fewer than two unsatisfiable formulas in twelve");
}

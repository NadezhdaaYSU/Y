//! The incremental SAT solver written in Y (`solver/incsat.ysu`): clauses added
//! between solve calls, solve calls under assumptions. Its answers come without a
//! proof, so each one is checked here another way: a model against every clause so
//! far and every assumption; on small scripts, the answer against trying every
//! assignment; on larger ones, `unsatisfiable` by `cdcl.ysu` refuting the clauses
//! with the failed assumptions, its proof checked by `lrat_check.ysu`.
//!
//! `solver/check/incsat_fuzz.py` does the same on many more scripts against
//! python-sat's CaDiCaL.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[path = "common/pinned.rs"]
mod pinned;

/// incsat, cdcl and lrat_check, built by the compiler under test.
fn bin() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = pinned::pinned_scratch("incsat_bin", pinned::SM_PINNED);
        let srcs: Vec<PathBuf> = ["cdcl", "lrat_check", "incsat"].iter().map(|n| pinned::copy_fixture(&dir, &format!("solver/{n}.ysu"))).collect();
        std::thread::scope(|s| {
            for src in &srcs {
                let exe = src.with_extension("");
                let dir = &dir;
                s.spawn(move || {
                    let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(src).arg("-o").arg(&exe).current_dir(dir).output().expect("run Y");
                    assert!(exe.exists(), "{src:?} did not build:\n{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
                });
            }
        });
        dir
    })
}

#[derive(Clone, Debug)]
enum Item {
    Clause(Vec<i64>),
    Solve(Vec<i64>),
}
use Item::{Clause, Solve};

#[derive(Debug, PartialEq, Clone)]
enum Answer {
    Sat(Vec<i64>),
    Unsat(Vec<i64>),
    Unknown,
}

fn script(nv: usize, items: &[Item]) -> String {
    let mut s = format!("p inccnf {nv}\n");
    for it in items {
        let (head, c) = match it {
            Clause(c) => ("", c),
            Solve(c) => ("a ", c),
        };
        s.push_str(head);
        for x in c {
            s.push_str(&format!("{x} "));
        }
        s.push_str("0\n");
    }
    s
}

/// Run a script's text: the exit code, what was printed, the answers.
fn run(text: &str, limit: Option<u32>) -> (Option<i32>, String, Vec<Answer>) {
    let dir = pinned::scratch("incsat_run");
    let (f, o) = (dir.join("s.icnf"), dir.join("out"));
    std::fs::write(&f, text).unwrap();
    let mut c = Command::new(bin().join("incsat"));
    c.arg(&f).arg(&o);
    if let Some(l) = limit {
        c.arg(l.to_string());
    }
    let r = c.output().unwrap();
    let said = std::fs::read_to_string(&o).unwrap_or_default();
    let mut answers = Vec::new();
    let mut ls = said.lines();
    while let Some(l) = ls.next() {
        let mut nums = |tag: &str| {
            let v = ls.next().unwrap().strip_prefix(tag).unwrap_or_else(|| panic!("no `{tag}` line: {said}"));
            let mut v: Vec<i64> = v.split_whitespace().map(|x| x.parse().unwrap()).collect();
            assert_eq!(v.pop(), Some(0), "{said}");
            v
        };
        answers.push(match l {
            "s SATISFIABLE" => Answer::Sat(nums("v ")),
            "s UNSATISFIABLE" => Answer::Unsat(nums("f ")),
            "s UNKNOWN" => Answer::Unknown,
            _ => panic!("{said}"),
        });
    }
    let _ = std::fs::remove_dir_all(&dir);
    (r.status.code(), String::from_utf8_lossy(&r.stdout).into_owned(), answers)
}

/// cdcl refutes `clauses` and lrat_check accepts its proof.
fn refuted(nv: usize, clauses: &[Vec<i64>]) -> bool {
    let dir = pinned::scratch("incsat_ref");
    let mut cnf = format!("p cnf {} {}\n", nv, clauses.len());
    for c in clauses {
        for x in c {
            cnf.push_str(&format!("{x} "));
        }
        cnf.push_str("0\n");
    }
    let (f, p) = (dir.join("f.cnf"), dir.join("p.lrat"));
    std::fs::write(&f, &cnf).unwrap();
    let code = Command::new(bin().join("cdcl")).arg(&f).arg(&p).output().unwrap().status.code();
    let ok = code == Some(20) && Command::new(bin().join("lrat_check")).arg(&f).arg(&p).output().unwrap().status.success();
    let _ = std::fs::remove_dir_all(&dir);
    ok
}

fn brute(nv: usize, clauses: &[Vec<i64>]) -> bool {
    (0u32..1 << nv).any(|m| clauses.iter().all(|c| c.iter().any(|&x| ((m >> (x.unsigned_abs() - 1)) & 1 == 1) == (x > 0))))
}

/// Run the script and check every answer. Returns (satisfiable, unsatisfiable, conflicts).
fn check(nv: usize, items: &[Item]) -> (usize, usize, u64) {
    let text = script(nv, items);
    let (code, said, answers) = run(&text, None);
    assert_eq!(code, Some(0), "{said}\n{text}");
    let conflicts = said.split(" conflicts ").nth(1).unwrap().split_whitespace().next().unwrap().parse().unwrap();
    let mut clauses: Vec<Vec<i64>> = Vec::new();
    let (mut n, mut sat) = (0, 0);
    for it in items {
        let asm = match it {
            Clause(c) => {
                clauses.push(c.clone());
                continue;
            }
            Solve(a) => a,
        };
        match &answers[n] {
            Answer::Sat(m) => {
                sat += 1;
                let mut vars: Vec<i64> = m.iter().map(|x| x.abs()).collect();
                vars.sort();
                assert_eq!(vars, (1..=nv as i64).collect::<Vec<_>>(), "one value for each variable\n{text}");
                assert!(asm.iter().all(|x| m.contains(x)), "answer {n}: an assumption is false\n{text}");
                for c in &clauses {
                    assert!(c.iter().any(|x| m.contains(x)), "answer {n}: clause {c:?} is false\n{text}");
                }
            }
            Answer::Unsat(f) => {
                assert!(f.iter().all(|x| asm.contains(x)), "answer {n}: failed literals {f:?} not all assumed\n{text}");
                let mut all = clauses.clone();
                all.extend(f.iter().map(|&x| vec![x]));
                let ok = if nv <= 12 { !brute(nv, &all) } else { refuted(nv, &all) };
                assert!(ok, "answer {n}: the clauses with {f:?} have a model\n{text}");
            }
            Answer::Unknown => panic!("answer {n}: unknown without a limit"),
        }
        n += 1;
    }
    assert_eq!(n, answers.len());
    (sat, n - sat, conflicts)
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 20) % n as u64) as usize
    }
    /// n literals of different variables.
    fn distinct(&mut self, nv: usize, n: usize) -> Vec<i64> {
        let mut c: Vec<i64> = Vec::new();
        while c.len() < n {
            let x = self.lits(nv, 1)[0];
            if !c.contains(&x) && !c.contains(&-x) {
                c.push(x);
            }
        }
        c
    }
    fn lits(&mut self, nv: usize, n: usize) -> Vec<i64> {
        (0..n).map(|_| (1 + self.below(nv)) as i64 * if self.below(2) == 0 { 1 } else { -1 }).collect()
    }
}

/// 300 random scripts over at most 10 variables: repeated literals, tautologies,
/// units, assumptions that contradict each other, calls before any clause and
/// after the clauses alone are refuted.
#[test]
fn small_scripts_agree_with_trying_every_assignment() {
    let mut r = Rng(0x9e3779b97f4a7c15);
    let (mut sat, mut unsat) = (0, 0);
    for _ in 0..300 {
        let nv = 1 + r.below(10);
        let items: Vec<Item> = (0..1 + r.below(50))
            .map(|_| {
                if r.below(3) == 0 {
                    let n = r.below(5);
                    Solve(r.lits(nv, n))
                } else {
                    let n = [1, 2, 2, 3, 3, 3, 4, 6][r.below(8)];
                    Clause(r.lits(nv, n))
                }
            })
            .collect();
        let (s, u, _) = check(nv, &items);
        sat += s;
        unsat += u;
    }
    assert!(sat > 500 && unsat > 500, "{sat} {unsat}");
}

/// Random 3-SAT over 90 variables growing through its threshold, with calls on
/// the way; and pigeonhole formulas whose last clauses come one by one: enough
/// conflicts that learnt clauses are deleted and the clause store is compacted.
#[test]
fn larger_scripts_are_checked_by_the_proof_writing_solver() {
    let mut r = Rng(0x2545f4914f6cdd1d);
    let (mut sat, mut unsat) = (0, 0);
    for _ in 0..6 {
        let nv = 90;
        let mut items = Vec::new();
        for i in 0..410 {
            items.push(Clause(r.lits(nv, 3)));
            if i % 40 == 39 || i > 400 {
                let n = [0, 0, 1, 2, 5][r.below(5)];
                items.push(Solve(r.lits(nv, n)));
            }
        }
        let (s, u, _) = check(nv, &items);
        sat += s;
        unsat += u;
    }
    assert!(sat > 20 && unsat > 10, "{sat} {unsat}");

    // 9 pigeons, 8 holes; the clauses of the last pigeon held back
    let (p, h) = (9i64, 8i64);
    let v = |i: i64, j: i64| i * h + j + 1;
    let mut items = Vec::new();
    for j in 0..h {
        for i in 0..p {
            for l in 0..i {
                items.push(Clause(vec![-v(i, j), -v(l, j)]));
            }
        }
    }
    for i in 0..p - 1 {
        items.push(Clause((0..h).map(|j| v(i, j)).collect()));
    }
    items.push(Solve(vec![]));
    items.push(Solve(vec![v(p - 1, 0)])); // 8 pigeons for 7 holes
    items.push(Clause((0..h).map(|j| v(p - 1, j)).collect()));
    items.push(Solve(vec![v(0, 0)]));
    items.push(Solve(vec![]));
    items.push(Solve(vec![1]));
    let (s, u, conflicts) = check((p * h) as usize, &items);
    assert_eq!((s, u), (1, 4));
    assert!(conflicts > 3000, "{conflicts} conflicts: no longer a test of clause deletion");
}

/// What the solver learnt must follow from the clauses, so no solution may be lost
/// to it: random clauses that eight planted assignments satisfy, calls that meet
/// thousands of conflicts, then each planted assignment assumed whole, which must
/// succeed. A learnt clause that says too much fails here long before it spoils
/// an ordinary answer.
#[test]
fn every_solution_survives_what_was_learnt() {
    let mut r = Rng(0x6a09e667f3bcc909);
    let mut conflicts = 0;
    for _ in 0..20 {
        let nv = 40;
        let planted: Vec<Vec<i64>> = (0..8).map(|_| (1..=nv as i64).map(|v| if r.below(2) == 0 { v } else { -v }).collect()).collect();
        let mut items = Vec::new();
        while items.len() < 400 {
            let c = r.distinct(nv, 4);
            if planted.iter().all(|h| c.iter().any(|x| h.contains(x))) {
                items.push(Clause(c));
            }
        }
        for _ in 0..40 {
            let n = 1 + r.below(4);
            items.push(Solve(r.distinct(nv, n)));
        }
        items.extend(planted.iter().cloned().map(Solve));
        let (code, said, answers) = run(&script(nv, &items), None);
        assert_eq!((code, answers.len()), (Some(0), 48));
        for a in &answers[40..] {
            assert!(matches!(a, Answer::Sat(_)), "a solution was lost\n{}", script(nv, &items));
        }
        conflicts += said.split(" conflicts ").nth(1).unwrap().split_whitespace().next().unwrap().parse::<u64>().unwrap();
    }
    assert!(conflicts > 10000, "{conflicts}");
}

/// Parity equations over five variables each with a planted solution: satisfiable
/// after thousands of conflicts, so a wrong learnt clause can show as a wrong
/// `unsatisfiable`, which the pigeonhole formulas would hide.
#[test]
fn satisfiable_scripts_with_many_conflicts() {
    let mut r = Rng(0x1d872b41c3f59e07);
    let mut conflicts = 0;
    for _ in 0..8 {
        let nv = 54;
        let hidden: Vec<bool> = (0..=nv).map(|_| r.below(2) == 1).collect();
        let mut items = Vec::new();
        for i in 0..nv {
            let t: Vec<usize> = r.distinct(nv, 5).iter().map(|x| x.unsigned_abs() as usize).collect();
            let odd = t.iter().filter(|&&v| hidden[v]).count() % 2;
            for m in 0..32u32 {
                if m.count_ones() as usize % 2 != odd {
                    items.push(Clause((0..5).map(|j| if m >> j & 1 == 1 { -(t[j] as i64) } else { t[j] as i64 }).collect()));
                }
            }
            if i + 5 >= nv {
                let v = 1 + r.below(nv);
                items.push(Solve(vec![if hidden[v] { v as i64 } else { -(v as i64) }]));
            }
        }
        let (sat, unsat, c) = check(nv, &items);
        assert_eq!((sat, unsat), (5, 0));
        conflicts += c;
    }
    assert!(conflicts > 10000, "{conflicts}");
}

/// What a call says about its assumptions: only those that matter fail, and the
/// clauses alone being refuted is said with none, from then on.
#[test]
fn failed_assumptions_and_the_end_of_a_script() {
    let (code, _, a) = run("p inccnf 4\nc a comment\n1 2 0\n-1 3 0\na 4 1 -3 0\na 4 0\n-2 0\na -3 4 0\n-3 0\na 0\na 4 0\n", None);
    assert_eq!(code, Some(0));
    let Answer::Unsat(mut f) = a[0].clone() else { panic!("{a:?}") };
    f.sort();
    assert_eq!(f, [-3, 1]);
    assert!(matches!(&a[1], Answer::Sat(m) if m.contains(&4)));
    assert_eq!(a[2], Answer::Unsat(vec![-3]));
    assert_eq!(a[3], Answer::Unsat(vec![]));
    assert_eq!(a[4], Answer::Unsat(vec![]));
    // an empty script; no variables at all; both signs assumed
    assert_eq!(run("p inccnf 2\n", None).2, []);
    assert_eq!(run("p inccnf 0\na 0\n0\na 0\n", None).2, [Answer::Sat(vec![]), Answer::Unsat(vec![])]);
    let both = run("p inccnf 1\na 1 -1 0\n", None).2;
    assert!(matches!(&both[0], Answer::Unsat(f) if f.len() == 2), "{both:?}");
}

/// A limit answers `unknown` for that call only, and malformed scripts are refused.
#[test]
fn limits_and_malformed_scripts() {
    let (p, h) = (8i64, 7i64);
    let v = |i: i64, j: i64| i * h + j + 1;
    let mut items: Vec<Item> = (0..p).map(|i| Clause((0..h).map(|j| v(i, j)).collect())).collect();
    for j in 0..h {
        for i in 0..p {
            for l in 0..i {
                items.push(Clause(vec![-v(i, j), -v(l, j)]));
            }
        }
    }
    items.push(Solve(vec![]));
    items.push(Clause(vec![1]));
    items.push(Clause(vec![-1]));
    items.push(Solve(vec![]));
    let (code, _, a) = run(&script((p * h) as usize, &items), Some(20));
    assert_eq!((code, a), (Some(0), vec![Answer::Unknown, Answer::Unsat(vec![])]));

    for bad in ["", "1 0\n", "p inccnf 2\n1 2\n", "p inccnf 2\n3 0\n", "p inccnf 2\n1-2 0\n", "p inccnf 2\n- 0\n", "p inccnf 2\n1 a 2 0\n",
                "p inccnf 2\nx 0\n", "p inccnf 99999999999\n1 0\n", "a 1 0\np inccnf 2\n"] {
        let (code, said, _) = run(bad, None);
        assert_eq!(code, Some(1), "{bad:?} was accepted: {said}");
    }
    assert_eq!(Command::new(bin().join("incsat")).output().unwrap().status.code(), Some(2));
}

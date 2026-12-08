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
    solve_counting(nv, clauses).0
}

/// `solve`, and the number of conflicts the solver reports.
fn solve_counting(nv: usize, clauses: &[Vec<i64>]) -> (Answer, u64) {
    let (answer, out) = solve_output(nv, clauses);
    let conflicts = out
        .lines()
        .find_map(|l| l.strip_prefix("c conflicts "))
        .and_then(|t| t.split_whitespace().next())
        .and_then(|t| t.parse().ok())
        .unwrap_or_else(|| panic!("no conflict count: {out}"));
    (answer, conflicts)
}

/// `solve`, and what the solver printed.
fn solve_output(nv: usize, clauses: &[Vec<i64>]) -> (Answer, String) {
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
    (answer, out)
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

/// A random 3-SAT formula over `nv` variables every clause of which the
/// assignment `planted` (variable v true when planted[v - 1]) satisfies.
fn planted_3sat(rng: &mut Rng, planted: &[bool], m: usize) -> Vec<Vec<i64>> {
    let nv = planted.len();
    let mut f = Vec::new();
    while f.len() < m {
        let c = random_3sat(rng, nv, 1).pop().unwrap();
        if c.iter().any(|&x| planted[x.unsigned_abs() as usize - 1] == (x > 0)) {
            f.push(c);
        }
    }
    f
}

/// Lucky phases: before any search the solver decides every variable true
/// in order (then false, then both in reverse), each decision propagated, a
/// decision that meets a conflict flipped. Formulas with a model these tries
/// find are answered with no conflict. The formulas here are made so that
/// each part is needed (checked against builds with it taken out, on these
/// same formulas): planted all-true formulas take the old solver, which
/// starts every variable false, thousands of conflicts; in the second kind
/// a try without the flip meets a conflict in either order, and the search
/// needs conflicts. The model is still checked against every clause.
#[test]
fn lucky_phases_find_simple_models_without_search() {
    let mut rng = Rng(0x5eed1ac5);
    let nv = 300;
    for k in 0..3 {
        let f = planted_3sat(&mut rng, &vec![true; nv], nv * 4);
        let (a, conflicts) = solve_counting(nv, &f);
        assert_eq!((a, conflicts), (Answer::Sat, 0), "all-true formula {k}");
    }
    for k in 0..3 {
        // All true but 25 variables v at 30, 34, .., 126, each with a later
        // helper a (150..174), and 25 variables w at 200, 204, .., 296, each
        // with an earlier helper b (1..25); (-v a) (-v -a) and (-w b) (-w -b)
        // force them false. In order 1..V, b is set first and propagates w
        // false, but v comes before its a, so deciding v true is a
        // conflict; from V down to 1 it is the other way round.
        let mut planted = vec![true; nv];
        let mut f = Vec::new();
        for j in 0..25 {
            let (v, a, w, b) = (30 + 4 * j, 150 + j, 200 + 4 * j, 1 + j);
            planted[v - 1] = false;
            planted[w - 1] = false;
            f.push(vec![-(v as i64), a as i64]);
            f.push(vec![-(v as i64), -(a as i64)]);
            f.push(vec![-(w as i64), b as i64]);
            f.push(vec![-(w as i64), -(b as i64)]);
        }
        f.extend(planted_3sat(&mut rng, &planted, nv * 4));
        let (a, conflicts) = solve_counting(nv, &f);
        assert_eq!((a, conflicts), (Answer::Sat, 0), "formula {k} with flips");
    }
}

/// Tseitin clauses of gates, as a bit-blaster writes them.
struct Circuit {
    nv: i64,
    clauses: Vec<Vec<i64>>,
}
impl Circuit {
    fn var(&mut self) -> i64 {
        self.nv += 1;
        self.nv
    }
    fn and(&mut self, x: i64, y: i64) -> i64 {
        let z = self.var();
        self.clauses.extend([vec![-z, x], vec![-z, y], vec![z, -x, -y]]);
        z
    }
    fn or(&mut self, x: i64, y: i64) -> i64 {
        let z = self.var();
        self.clauses.extend([vec![z, -x], vec![z, -y], vec![-z, x, y]]);
        z
    }
    fn xor(&mut self, x: i64, y: i64) -> i64 {
        let z = self.var();
        self.clauses.extend([vec![-z, x, y], vec![-z, -x, -y], vec![z, -x, y], vec![z, x, -y]]);
        z
    }
    /// Four variables whose first, `p`, must be `value`, though no clause
    /// of length one or two says so: setting `p` the other way leaves a
    /// conflict whichever way `q` is set next. The lucky phases decide
    /// variables in order, each one way and then the other, so the one
    /// that reaches `p` first with the wrong value fails; `p` comes first
    /// in the order of variable numbers, or last if `last` is set.
    fn must_be(&mut self, value: bool, last: bool) {
        let mut v: Vec<i64> = (0..4).map(|_| self.var()).collect();
        if last {
            v.reverse();
        }
        let (p, q, y, z) = (v[0], v[1], v[2], v[3]);
        let l = if value { p } else { -p };
        self.clauses.extend([vec![l, -q, y], vec![l, -q, -y], vec![l, q, z], vec![l, q, -z]]);
    }
    /// A ripple-carry adder: the sum's bits, bit 0 first.
    fn add(&mut self, a: &[i64], b: &[i64]) -> Vec<i64> {
        let mut carry = 0;
        let mut sum = Vec::new();
        for i in 0..a.len() {
            let p = self.xor(a[i], b[i]);
            if carry == 0 {
                sum.push(p);
                carry = self.and(a[i], b[i]);
            } else {
                sum.push(self.xor(p, carry));
                let g = self.and(a[i], b[i]);
                let t = self.and(p, carry);
                carry = self.or(g, t);
            }
        }
        sum
    }
}

fn eliminated(out: &str) -> u64 {
    out.lines()
        .find_map(|l| l.strip_prefix("c eliminated "))
        .and_then(|t| t.split_whitespace().next())
        .and_then(|t| t.parse().ok())
        .unwrap_or(0)
}

/// Bounded variable elimination on what a bit-blaster makes: adders of
/// AND, OR and XOR gates. a + b = b + a for every a and b, so the miter
/// (some bit of the two sums differs) is unsatisfiable, and its proof,
/// with a lemma for every resolvent, must check; a + b = K for a constant
/// K is satisfiable, and the model, in which the eliminated gates got
/// their values from the deleted clauses, must make every clause true
/// (`solve` checks both). Gates must actually be eliminated. The lucky
/// phases would find the sum's model before any elimination, so four
/// `must_be` gadgets, one against each of their orders, defeat them.
#[test]
fn eliminated_variables_keep_proofs_and_models() {
    let mut rng = Rng(0xb1a57ed);
    for w in [4, 8, 12, 16] {
        let mut c = Circuit { nv: 0, clauses: Vec::new() };
        let a: Vec<i64> = (0..w).map(|_| c.var()).collect();
        let b: Vec<i64> = (0..w).map(|_| c.var()).collect();
        let s1 = c.add(&a, &b);
        let s2 = c.add(&b, &a);
        let diffs: Vec<i64> = (0..w).map(|i| c.xor(s1[i], s2[i])).collect();
        c.clauses.push(diffs);
        let (answer, out) = solve_output(c.nv as usize, &c.clauses);
        assert_eq!(answer, Answer::Unsat, "width {w}: {out}");
        assert!(eliminated(&out) > 0, "width {w}: nothing eliminated: {out}");

        let mut c = Circuit { nv: 0, clauses: Vec::new() };
        c.must_be(false, false);
        c.must_be(true, false);
        let a: Vec<i64> = (0..w).map(|_| c.var()).collect();
        let b: Vec<i64> = (0..w).map(|_| c.var()).collect();
        let s = c.add(&a, &b);
        let k = rng.next();
        for (i, &x) in s.iter().enumerate() {
            c.clauses.push(vec![if (k >> i) & 1 == 1 { x } else { -x }]);
        }
        c.must_be(true, true);
        c.must_be(false, true);
        let (answer, out) = solve_output(c.nv as usize, &c.clauses);
        assert_eq!(answer, Answer::Sat, "width {w}: {out}");
        assert!(eliminated(&out) > 0, "width {w}: nothing eliminated: {out}");
    }
}

/// Elimination runs again during the search (every 2,000 more conflicts
/// than the last time, at level 0, with a larger bound), after learnt
/// clauses and units have changed the formula; learnt clauses with an
/// eliminated variable are deleted. Random 3-SAT near the threshold takes
/// enough conflicts for several passes; each answer's proof or model is
/// checked as always, and some formula must have had more than one pass.
#[test]
fn elimination_repeats_during_the_search() {
    let mut rng = Rng(0x5ea5c4);
    let mut most = 0;
    for _ in 0..8 {
        let nv = 200 + rng.below(40) as usize;
        let f = random_3sat(&mut rng, nv, nv * 426 / 100);
        let (_, out) = solve_output(nv, &f);
        most = most.max(out.lines().filter(|l| l.starts_with("c eliminated ")).count());
    }
    assert!(most > 1, "no formula had a second elimination pass");
}

/// Failed-literal probing: after elimination, each root of the graph of
/// two-literal clauses (a literal from which something follows and which
/// nothing implies) is set alone and propagated; a conflict learns a unit.
/// Here (-r a), (-r b) and (-a -b): r -> a -> -b and r -> b, so r alone
/// is a conflict, and r is otherwise only
/// in clauses (r x y z), one for each three of a pool of twelve variables:
/// r is in 222 clauses and each pool variable in 55, too many for any of
/// them to be eliminated, so r stays a root and probing must find the
/// conflict. With r false the rest is 220 random three-literal clauses
/// over the pool (almost surely unsatisfiable; the answer is not asserted),
/// or, when every clause agrees with a planted assignment, satisfiable.
/// Proofs and models are checked by `solve`.
#[test]
fn probing_finds_failed_literals() {
    let mut rng = Rng(0x9f0be);
    for planted in [false, true] {
        let mut c = Circuit { nv: 0, clauses: Vec::new() };
        c.must_be(false, false);
        c.must_be(true, false);
        let r = c.var();
        let a = c.var();
        let b = c.var();
        let pool: Vec<i64> = (0..12).map(|_| c.var()).collect();
        let want: Vec<bool> = (0..12).map(|_| rng.below(2) == 1).collect();
        c.clauses.extend([vec![-r, a], vec![-r, b], vec![-a, -b]]);
        for i in 0..12 {
            for j in i + 1..12 {
                for k in j + 1..12 {
                    let mut t: Vec<i64> = [i, j, k]
                        .iter()
                        .map(|&q| if rng.below(2) == 1 { pool[q] } else { -pool[q] })
                        .collect();
                    if planted && [i, j, k].iter().zip(&t).all(|(&q, &x)| (x > 0) != want[q]) {
                        t[0] = -t[0];
                    }
                    c.clauses.push(vec![r, t[0], t[1], t[2]]);
                }
            }
        }
        c.must_be(true, true);
        c.must_be(false, true);
        let (answer, out) = solve_output(c.nv as usize, &c.clauses);
        if planted {
            assert_eq!(answer, Answer::Sat, "{out}");
        }
        let conflicts: u64 = out
            .lines()
            .filter_map(|l| l.strip_prefix("c probed "))
            .filter_map(|t| t.split(", ").nth(1)?.split_whitespace().next()?.parse::<u64>().ok())
            .sum();
        assert!(conflicts > 0, "planted {planted}: probing found nothing: {out}");
    }
}

/// Memory stays bounded. Y frees a vector only when told to (`free`), so
/// each vector the solver makes for a simplification round (occurrence
/// lists, counts, marks, the elimination heap and scores, the counts of
/// two-literal clauses) must be freed when the round ends, or every round
/// adds to the solver's size: on one competition file the solver held
/// 8.4 GB after 60 s that way, 2.0 GB with them freed. So must the file's
/// bytes once read and the list of its numbers once the clauses are made.
///
/// The formula stresses each of these: a 50,000,000-byte comment (the
/// file's bytes), one clause naming one literal 4,000,000 times (the list
/// of numbers: one literal once stored), 2,000,000 variables each fixed by
/// a unit clause (each round's arrays have an entry for every variable
/// and every literal, yet units cost the search nothing), 1,000,000
/// two-literal clauses over 2,000 variables, each in 1,000 of them, too
/// many to be eliminated (the occurrence lists), and random 3-SAT over 265
/// variables that takes 326,593 conflicts and so 18 simplification rounds.
/// The solver must answer within 836,000 KB of address space (`ulimit -v`):
/// about 10% more than the 760,000 KB it needed when this test was written.
/// Leaving out any one of these frees except those below makes it run out
/// (the file's bytes at once, the round arrays after 3 to 14 rounds).
/// Not seen here: the marks used while reading (4 bytes a literal, once),
/// each candidate's clause and resolvent lists (at most a few thousand
/// entries), and the heap of candidates (this formula has few: each is a
/// variable the search must also decide).
#[test]
fn memory_stays_bounded_over_simplification_rounds() {
    let (n, m) = (265u64, 1139usize);
    let (pad, z, zb, rep, comment) = (2_000_000u64, 2000u64, 1_000_000u64, 4_000_000usize, 50_000_000usize);
    let mut rng = Rng(4);
    let mut cnf = String::with_capacity(110_000_000);
    cnf.push_str("c ");
    cnf.push_str(&"x".repeat(comment));
    cnf.push('\n');
    let clauses = m as u64 + pad + zb + 1;
    cnf.push_str(&format!("p cnf {} {}\n", n + pad + z, clauses));
    for _ in 0..m {
        let mut vs: Vec<u64> = Vec::new();
        while vs.len() < 3 {
            let v = rng.next() % n + 1;
            if !vs.contains(&v) {
                vs.push(v);
            }
        }
        vs.sort();
        for v in vs {
            let x = if rng.next() % 2 == 1 { v as i64 } else { -(v as i64) };
            cnf.push_str(&format!("{x} "));
        }
        cnf.push_str("0\n");
    }
    for v in n + 1..=n + pad {
        let x = if v % 2 == 1 { v as i64 } else { -(v as i64) };
        cnf.push_str(&format!("{x} 0\n"));
    }
    let z0 = n + pad;
    for k in 0..zb {
        let a = z0 + 1 + k % z;
        let mut b = z0 + 1 + (k * 7919 + k / z) % z;
        if a == b {
            b = z0 + 1 + (b - z0) % z;
        }
        cnf.push_str(&format!("{a} {b} 0\n"));
    }
    let u = if (n + 1) % 2 == 1 { (n + 1) as i64 } else { -((n + 1) as i64) };
    let us = format!("{u} ");
    cnf.push_str(&us.repeat(rep));
    cnf.push_str("0\n");
    let dir = pinned::scratch("cdcl_memory");
    let f = dir.join("f.cnf");
    let p = dir.join("p.lrat");
    std::fs::write(&f, &cnf).unwrap();
    drop(cnf);
    let r = Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 836000 && exec \"$0\" \"$@\"")
        .arg(solver())
        .arg(&f)
        .arg(&p)
        .output()
        .unwrap();
    let out = String::from_utf8_lossy(&r.stdout).to_string();
    assert_eq!(r.status.code(), Some(20), "not UNSAT within 836,000 KB: {out}");
    let rounds = out.lines().filter(|l| l.starts_with("c eliminated ")).count();
    assert!(rounds >= 15, "only {rounds} simplification rounds: {out}");
    let c = Command::new(checker()).arg(&f).arg(&p).output().unwrap();
    assert_eq!(c.status.code(), Some(0), "the proof did not check: {}", String::from_utf8_lossy(&c.stdout));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A problem shaped like SMT-COMP's Sage2 family: `words` 32-bit words, each
/// read little-endian from four 8-bit inputs, and `m` assertions about sums
/// of up to two words and products `(a - b) c` of three: `eq_pm` per mille
/// are equalities to the value at a random planted assignment, the rest
/// `bvule` comparisons ordered so that they hold there. So it is SAT.
fn sage_like(rng: &mut Rng, words: usize, m: usize, prod_pm: u64, eq_pm: u64) -> String {
    let bytes: Vec<u64> = (0..4 * words).map(|_| rng.below(256)).collect();
    let val = |j: usize| bytes[4 * j] | bytes[4 * j + 1] << 8 | bytes[4 * j + 2] << 16 | bytes[4 * j + 3] << 24;
    let word = |j: usize| {
        let zx = |i: usize| format!("((_ zero_extend 24) x{i})");
        format!(
            "(bvadd (bvadd (bvadd {} (bvshl {} (_ bv8 32))) (bvshl {} (_ bv16 32))) (bvshl {} (_ bv24 32)))",
            zx(4 * j),
            zx(4 * j + 1),
            zx(4 * j + 2),
            zx(4 * j + 3)
        )
    };
    let term = |rng: &mut Rng| -> (String, u64) {
        let w = words as u64;
        if rng.below(1000) < prod_pm {
            let (a, c, d) = (rng.below(w) as usize, rng.below(w) as usize, rng.below(w) as usize);
            let t = format!("(bvmul (bvadd {} (bvmul (_ bv4294967295 32) {})) {})", word(a), word(c), word(d));
            return (t, (val(a).wrapping_sub(val(c)).wrapping_mul(val(d))) & 0xffff_ffff);
        }
        let a = rng.below(w) as usize;
        if rng.below(2) == 0 {
            let b = rng.below(w) as usize;
            return (format!("(bvadd {} {})", word(a), word(b)), (val(a) + val(b)) & 0xffff_ffff);
        }
        (word(a), val(a))
    };
    let mut s = String::from("(set-logic QF_BV)\n");
    for i in 0..4 * words {
        s.push_str(&format!("(declare-fun x{i} () (_ BitVec 8))\n"));
    }
    for _ in 0..m {
        let (a, av) = term(rng);
        let (c, cv) = term(rng);
        if rng.below(1000) < eq_pm {
            s.push_str(&format!("(assert (= {a} (_ bv{av} 32)))\n"));
        } else if av <= cv {
            s.push_str(&format!("(assert (bvule {a} {c}))\n"));
        } else {
            s.push_str(&format!("(assert (bvule {c} {a}))\n"));
        }
    }
    s.push_str("(check-sat)\n");
    s
}

/// Of two variables with the same activity, a stable phase decides the one
/// with the smaller index first, as CaDiCaL does. Most variables are never
/// bumped and keep activity 0, and the bit-blaster numbers the problem's
/// inputs first, so this decides inputs before the gates computing from
/// them. With the heap breaking ties the other way (the last variable moved
/// to the top on a pop staying there), the solver took 2,016,466 conflicts
/// on SMT-COMP's Sage2/bench_2689 against 9,112, and 300 s did not suffice
/// for Sage2/bench_8817 (0.9 s with the rule).
///
/// The 16 problems here have that shape (`sage_like`), blasted by
/// `bvblast`: each must be SAT with its model true in every clause, and the
/// median of their conflict counts may be at most 4,000, about twice the
/// 2,054 when this test was written. The median, not the sum: a change of
/// decisions moves single problems up or down tenfold. With ties broken the
/// other way the median was 14,617; with only sifting up past an equal
/// parent, whatever its index, 7,908.
#[test]
fn stable_decisions_take_the_smaller_index_of_equal_activities() {
    let bvblast = build("bvblast");
    let mut counts: Vec<u64> = Vec::new();
    for seed in 1..=16u64 {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ seed);
        let smt = sage_like(&mut rng, 64, 120, 300, 400);
        let dir = pinned::scratch("cdcl_ties");
        let (f, cnf, map) = (dir.join("f.smt2"), dir.join("f.cnf"), dir.join("f.map"));
        std::fs::write(&f, &smt).unwrap();
        let r = Command::new(&bvblast).arg(&f).arg(&cnf).arg(&map).output().unwrap();
        assert!(r.status.success(), "bvblast: {}", String::from_utf8_lossy(&r.stdout));
        let text = std::fs::read_to_string(&cnf).unwrap();
        let mut nv = 0usize;
        let mut clauses: Vec<Vec<i64>> = Vec::new();
        let mut cur: Vec<i64> = Vec::new();
        for line in text.lines() {
            if let Some(h) = line.strip_prefix("p cnf ") {
                nv = h.split_whitespace().next().unwrap().parse().unwrap();
            } else if !line.starts_with('c') {
                for t in line.split_whitespace() {
                    let x: i64 = t.parse().unwrap();
                    if x == 0 {
                        clauses.push(std::mem::take(&mut cur));
                    } else {
                        cur.push(x);
                    }
                }
            }
        }
        // the model checked with an array: `solve`'s check is quadratic
        let r = Command::new(solver()).arg(&cnf).arg(dir.join("p.lrat")).output().unwrap();
        let out = String::from_utf8_lossy(&r.stdout).to_string();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(r.status.code(), Some(10), "seed {seed}: a planted problem, SAT: {out}");
        let mut value = vec![0i8; nv + 1];
        for t in out.lines().filter(|l| l.starts_with('v')).flat_map(|l| l.split_whitespace().skip(1)) {
            let x: i64 = t.parse().unwrap();
            if x != 0 {
                let v = x.unsigned_abs() as usize;
                assert_eq!(value[v], 0, "seed {seed}: variable {v} twice in the model");
                value[v] = if x > 0 { 1 } else { -1 };
            }
        }
        assert!(value[1..].iter().all(|&b| b != 0), "seed {seed}: a variable missing from the model");
        for c in &clauses {
            assert!(
                c.iter().any(|&x| value[x.unsigned_abs() as usize] == if x > 0 { 1 } else { -1 }),
                "seed {seed}: clause {c:?} false in the model"
            );
        }
        let conflicts: u64 = out
            .lines()
            .find_map(|l| l.strip_prefix("c conflicts "))
            .and_then(|t| t.split_whitespace().next())
            .and_then(|t| t.parse().ok())
            .unwrap_or_else(|| panic!("no conflict count: {out}"));
        counts.push(conflicts);
    }
    let mut sorted = counts.clone();
    sorted.sort();
    let median = (sorted[7] + sorted[8]) / 2;
    assert!(median <= 4_000, "median {median} conflicts, more than 4,000: {counts:?}");
}

/// minXOR(a, b, c, d) of Hacker's Delight (the least x ^ y over a <= x <= b
/// and c <= y <= d), unrolled at `w` bits, each step's a and c a constant of
/// its own, and x ^ y asserted below the result: unsatisfiable. Then `fixes`
/// random bits of a, b, c or d are given values, which keeps it so.
fn minxor_problem(rng: &mut Rng, w: u32, fixes: usize) -> String {
    let bv = |v: u64| format!("(_ bv{v} {w})");
    let mut s = String::from("(set-logic QF_BV)\n");
    for n in ["a", "b", "c", "d", "x", "y"] {
        s += &format!("(declare-fun {n} () (_ BitVec {w}))\n");
    }
    let (mut a, mut c) = ("a".to_string(), "c".to_string());
    for (k, i) in (0..w).rev().enumerate() {
        let m = bv(1u64 << i);
        let negm = bv((1u64 << w) - (1u64 << i));
        s += &format!("(declare-fun a{k} () (_ BitVec {w}))\n(declare-fun c{k} () (_ BitVec {w}))\n");
        let c1 = format!("(not (= (bvand (bvand (bvnot {a}) {c}) {m}) {}))", bv(0));
        let c2 = format!("(not (= (bvand (bvand {a} (bvnot {c})) {m}) {}))", bv(0));
        let ta = format!("(bvand (bvor {a} {m}) {negm})");
        let tc = format!("(bvand (bvor {c} {m}) {negm})");
        s += &format!("(assert (= a{k} (ite {c1} (ite (bvule {ta} b) {ta} {a}) {a})))\n");
        s += &format!("(assert (= c{k} (ite {c1} {c} (ite {c2} (ite (bvule {tc} d) {tc} {c}) {c}))))\n");
        a = format!("a{k}");
        c = format!("c{k}");
    }
    s += "(assert (bvule a x))\n(assert (bvule x b))\n(assert (bvule c y))\n(assert (bvule y d))\n";
    s += &format!("(assert (bvult (bvxor x y) (bvxor {a} {c})))\n");
    for _ in 0..fixes {
        let v = ["a", "b", "c", "d"][rng.below(4) as usize];
        let i = rng.below(w as u64);
        s += &format!("(assert (= ((_ extract {i} {i}) {v}) #b{}))\n", rng.below(2));
    }
    s + "(check-sat)\n"
}

/// A watch that moves goes to the end of its new list, as in CaDiCaL. Put
/// at the front, the learnt clauses grew long, and on SMT-COMP's
/// brummayerbiere3/minxor016 the solver found no answer in 600 s, while
/// CaDiCaL 3.1.0 cut down to about what this solver has answers in 23,290
/// conflicts (this solver now in 34,457). Here 16 minXOR problems (is the
/// xor of a word in [a, b] and one in [c, d] ever below the least such xor,
/// as Hacker's Delight computes it? widths 9 to 11, two random bits of a, b,
/// c, d fixed), blasted by `bvblast`: each must be UNSAT with its proof
/// checked, and the median of their conflict counts at most 16,000, about
/// twice the 8,132 when this test was written; with every watch put at the
/// front, as before, the median is 34,578. Where a new clause's watches go
/// matters little here, and this test does not decide it. The median, not
/// the sum: one problem moves several times either way when the search
/// changes.
#[test]
fn a_moved_watch_goes_to_the_end_of_its_list() {
    let bvblast = build("bvblast");
    let mut counts: Vec<u64> = Vec::new();
    for seed in 1..=16u64 {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ seed);
        let w = 9 + (seed % 3) as u32;
        let smt = minxor_problem(&mut rng, w, 2);
        let dir = pinned::scratch("cdcl_watch_order");
        let (f, cnf, proof) = (dir.join("f.smt2"), dir.join("f.cnf"), dir.join("p.lrat"));
        std::fs::write(&f, &smt).unwrap();
        let r = Command::new(&bvblast).arg(&f).arg(&cnf).output().unwrap();
        assert!(r.status.success(), "bvblast: {}", String::from_utf8_lossy(&r.stdout));
        let r = Command::new(solver()).arg(&cnf).arg(&proof).output().unwrap();
        let out = String::from_utf8_lossy(&r.stdout).to_string();
        assert_eq!(r.status.code(), Some(20), "seed {seed}: an unsatisfiable problem: {out}");
        assert!(out.contains("s UNSATISFIABLE"), "seed {seed}: {out}");
        let v = Command::new(checker()).arg(&cnf).arg(&proof).output().unwrap();
        let check = String::from_utf8_lossy(&v.stdout).to_string();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(v.status.code(), Some(0), "seed {seed}: the proof did not check: {check}");
        let conflicts: u64 = out
            .lines()
            .find_map(|l| l.strip_prefix("c conflicts "))
            .and_then(|t| t.split_whitespace().next())
            .and_then(|t| t.parse().ok())
            .unwrap_or_else(|| panic!("no conflict count: {out}"));
        counts.push(conflicts);
    }
    let mut sorted = counts.clone();
    sorted.sort();
    let median = (sorted[7] + sorted[8]) / 2;
    assert!(median <= 16_000, "median {median} conflicts, more than 16,000: {counts:?}");
}

//! Certified cube-and-conquer (`solver/cube.ysu`, `cdcl.ysu`, `lrat_check.ysu`,
//! `stitch.ysu`, `cnc.py`): a formula split into cubes, each piece refuted and
//! its proof checked, and the pieces' proofs made into one.
//!
//! What must hold: a satisfiable formula never comes out refuted, whatever is
//! left out, swapped or forged on the way; and an unsatisfiable one is refuted
//! by proofs that check, piece by piece and as one proof of the formula alone.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[path = "common/pinned.rs"]
mod pinned;

const TOOLS: [&str; 4] = ["cube", "cdcl", "lrat_check", "stitch"];

/// A folder with the four programs, built by the compiler under test.
fn bin() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = pinned::pinned_scratch("cnc_bin", pinned::SM_PINNED);
        std::thread::scope(|s| {
            for name in TOOLS {
                let src = pinned::copy_fixture(&dir, &format!("solver/{name}.ysu"));
                let dir = &dir;
                s.spawn(move || {
                    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
                        .arg(&src)
                        .arg("-o")
                        .arg(dir.join(name))
                        .current_dir(dir)
                        .output()
                        .expect("run Y");
                    assert!(
                        dir.join(name).exists(),
                        "{name} did not build:\n{}{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                });
            }
        });
        dir
    })
}

type Cnf = (usize, Vec<Vec<i64>>);

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }
}

/// Clauses of 1 to 4 literals over 4 to 10 variables, now and then with a
/// repeated literal or a tautology.
fn random_cnf(rng: &mut Rng) -> Cnf {
    let nv = 4 + rng.below(7) as usize;
    let m = nv * 2 + rng.below(4 * nv as u64) as usize;
    let f = (0..m)
        .map(|_| {
            let kinds = if rng.below(6) == 0 { 7 } else { 6 };
            let k = [2, 3, 3, 3, 3, 4, 1][rng.below(kinds) as usize];
            (0..k).map(|_| (1 + rng.below(nv as u64) as i64) * if rng.below(2) == 0 { 1 } else { -1 }).collect()
        })
        .collect();
    (nv, f)
}

/// h + 1 pigeons in h holes.
fn pigeonhole(h: i64) -> Cnf {
    let v = |p: i64, q: i64| p * h + q + 1;
    let mut f: Vec<Vec<i64>> = (0..=h).map(|p| (0..h).map(|q| v(p, q)).collect()).collect();
    for q in 0..h {
        for a in 0..=h {
            for b in 0..a {
                f.push(vec![-v(a, q), -v(b, q)]);
            }
        }
    }
    (((h + 1) * h) as usize, f)
}

fn holds(m: u64, l: i64) -> bool {
    (m >> (l.unsigned_abs() - 1) & 1 == 1) == (l > 0)
}

fn models((nv, f): &Cnf) -> Vec<u64> {
    (0..1u64 << nv).filter(|&m| f.iter().all(|c| c.iter().any(|&l| holds(m, l)))).collect()
}

fn dimacs((nv, f): &Cnf) -> String {
    let mut s = format!("p cnf {nv} {}\n", f.len());
    for c in f {
        for l in c {
            s += &format!("{l} ");
        }
        s += "0\n";
    }
    s
}

fn run(name: &str, args: &[&Path], more: &[&str]) -> (Option<i32>, String) {
    let r = Command::new(bin().join(name)).args(args).args(more).output().unwrap();
    (r.status.code(), String::from_utf8_lossy(&r.stdout).into_owned())
}

fn verified(out: &(Option<i32>, String)) -> bool {
    let yes = out.1.lines().any(|l| l == "s VERIFIED");
    assert_eq!(yes, out.0 == Some(0), "{out:?}");
    yes
}

fn read_cubes(p: &Path) -> Vec<Vec<i64>> {
    std::fs::read_to_string(p)
        .unwrap()
        .lines()
        .map(|l| {
            let mut t: Vec<i64> = l.strip_prefix('a').unwrap().split_whitespace().map(|x| x.parse().unwrap()).collect();
            assert_eq!(t.pop(), Some(0), "{l}");
            t
        })
        .collect()
}

fn write_cubes(p: &Path, cubes: &[Vec<i64>]) {
    let text: String = cubes.iter().map(|c| format!("a {}0\n", c.iter().map(|l| format!("{l} ")).collect::<String>())).collect();
    std::fs::write(p, text).unwrap();
}

/// A strict replay of an LRAT proof without RAT steps: every lemma has
/// hints, each hint is a live clause that is unit or a conflict where it
/// stands (never satisfied), the conflict is the last hint, no lemma is a
/// tautology. What Lean's checker (`YCert/Lrat.lean`) asks, and more than
/// `lrat_check` does.
fn strict((_, f): &Cnf, proof: &str) -> Result<(), String> {
    let mut db: std::collections::HashMap<i64, Vec<i64>> = f.iter().cloned().enumerate().map(|(i, c)| (i as i64 + 1, c)).collect();
    let mut last = f.len() as i64;
    for line in proof.lines() {
        let w: Vec<&str> = line.split_whitespace().collect();
        if w[1] == "d" {
            for x in &w[2..w.len() - 1] {
                let x: i64 = x.parse().unwrap();
                if x <= f.len() as i64 {
                    return Err(format!("deletes clause {x} of the formula"));
                }
                db.remove(&x).ok_or(format!("deletes {x}, which is not there"))?;
            }
            continue;
        }
        let n: Vec<i64> = w.iter().map(|x| x.parse().unwrap()).collect();
        let z = n.iter().position(|&x| x == 0).unwrap();
        let (id, lem, hints) = (n[0], &n[1..z], &n[z + 1..n.len() - 1]);
        if id <= last {
            return Err(format!("id {id} after {last}"));
        }
        last = id;
        let mut no: std::collections::HashSet<i64> = lem.iter().copied().collect();
        if lem.iter().any(|x| no.contains(&-x)) {
            return Err(format!("{id} is a tautology"));
        }
        for (i, h) in hints.iter().enumerate() {
            let c = db.get(h).ok_or(format!("{id}: no clause {h}"))?;
            if c.iter().any(|x| no.contains(&-x)) {
                return Err(format!("{id}: hint {h} is satisfied"));
            }
            let mut left: Vec<i64> = c.iter().copied().filter(|x| !no.contains(x)).collect();
            left.dedup();
            match (left.as_slice(), i + 1 == hints.len()) {
                ([], true) => {}
                ([u], false) => {
                    no.insert(-u);
                }
                _ => return Err(format!("{id}: hint {h} leaves {left:?}")),
            }
        }
        if hints.is_empty() {
            return Err(format!("{id} has no hints"));
        }
        db.insert(id, lem.to_vec());
        if lem.is_empty() {
            return Ok(());
        }
    }
    Err("no empty clause".into())
}

/// Splits, solves and checks every piece. The proofs are p.0 to p.N in
/// `dir`. Whether all pieces were refuted; if not, the models found.
fn conquer(dir: &Path, f: &Cnf, leaves: &str, setting: &str) -> (usize, Vec<u64>) {
    let (cnf, cubes) = (dir.join("f.cnf"), dir.join("cubes"));
    std::fs::write(&cnf, dimacs(f)).unwrap();
    let r = run("cube", &[&cnf, &cubes], &[leaves]);
    assert_eq!(r.0, Some(0), "{r:?}");
    let n = read_cubes(&cubes).len();
    let mut found = Vec::new();
    for k in 0..=n {
        let proof = dir.join(format!("p.{k}"));
        let r = run("cdcl", &[&cnf, &proof], &[setting, cubes.to_str().unwrap(), &k.to_string()]);
        match r.0 {
            Some(20) => {
                let c = run("lrat_check", &[&cnf, &proof, &cubes], &[&k.to_string()]);
                assert!(verified(&c) && c.1.contains(&format!("c piece {k} of {n}\n")), "piece {k}: {c:?}");
            }
            Some(10) => {
                let m = r.1.lines().filter_map(|l| l.strip_prefix('v')).flat_map(|l| l.split_whitespace());
                found.push(m.map(|x| x.parse::<i64>().unwrap()).filter(|&x| x > 0).fold(0u64, |m, x| m | 1 << (x - 1)));
            }
            _ => panic!("piece {k}: {r:?}"),
        }
    }
    (n, found)
}

#[test]
fn random_formulas_split_every_way() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut unsat, mut sat) = (0, 0);
    for i in 0..60 {
        let f = random_cnf(&mut rng);
        let want = models(&f);
        for leaves in ["1", "2", "7", "40"] {
            let dir = pinned::scratch("cnc_random");
            let (n, found) = conquer(&dir, &f, leaves, ["2", "0", "1"][i % 3]);
            // each assignment lies in exactly one cube
            let cubes = read_cubes(&dir.join("cubes"));
            for m in 0..1u64 << f.0 {
                assert_eq!(cubes.iter().filter(|c| c.iter().all(|&l| holds(m, l))).count(), 1, "{cubes:?}");
            }
            for m in &found {
                assert!(want.contains(m), "a wrong model of {}", dimacs(&f));
            }
            assert_eq!(found.is_empty(), want.is_empty(), "{n} cubes, {}", dimacs(&f));
            if want.is_empty() {
                let (cnf, one) = (dir.join("f.cnf"), dir.join("one"));
                let r = run("stitch", &[&cnf, &dir.join("cubes"), &dir.join("p"), &one], &[]);
                assert_eq!(r.0, Some(0), "{r:?} {}", dimacs(&f));
                assert!(verified(&run("lrat_check", &[&cnf, &one], &[])));
                strict(&f, &std::fs::read_to_string(&one).unwrap()).unwrap_or_else(|e| panic!("{e}\n{}", dimacs(&f)));
                unsat += 1;
            } else {
                sat += 1;
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
    assert!(unsat >= 60 && sat >= 60, "{unsat} refuted, {sat} satisfiable");
}

/// A cube left out: here the one that holds every model, so each piece that
/// is left can be refuted, and only piece 0 stands between that and a wrong
/// answer.
#[test]
fn a_missing_cube_is_noticed() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut tried = 0;
    while tried < 12 {
        let f = random_cnf(&mut rng);
        let want = models(&f);
        if want.is_empty() {
            continue;
        }
        let dir = pinned::scratch("cnc_missing");
        let (cnf, cubes) = (dir.join("f.cnf"), dir.join("cubes"));
        std::fs::write(&cnf, dimacs(&f)).unwrap();
        assert_eq!(run("cube", &[&cnf, &cubes], &["6"]).0, Some(0));
        let all = read_cubes(&cubes);
        let left: Vec<Vec<i64>> = all.iter().filter(|c| !want.iter().any(|&m| c.iter().all(|&l| holds(m, l)))).cloned().collect();
        if left.is_empty() || left.len() == all.len() {
            continue;
        }
        tried += 1;
        write_cubes(&cubes, &left);
        let at = cubes.to_str().unwrap();
        for k in 1..=left.len() {
            let p = dir.join(format!("p.{k}"));
            assert_eq!(run("cdcl", &[&cnf, &p], &["2", at, &k.to_string()]).0, Some(20));
            assert!(verified(&run("lrat_check", &[&cnf, &p, &cubes], &[&k.to_string()])));
        }
        // piece 0 has a model, one of the formula
        assert_eq!(run("cdcl", &[&cnf, &dir.join("p.0")], &["2", at, "0"]).0, Some(10));
        // and neither the full set's cover proof nor an empty one passes for it
        let resolved = {
            let (whole, p) = (dir.join("whole"), dir.join("c.lrat"));
            write_cubes(&whole, &all);
            let bare = (f.0, Vec::new());
            let c0 = dir.join("bare.cnf");
            std::fs::write(&c0, dimacs(&bare)).unwrap();
            assert_eq!(run("cdcl", &[&c0, &p], &["2", whole.to_str().unwrap(), "0"]).0, Some(20));
            assert!(verified(&run("lrat_check", &[&c0, &p, &whole], &["0"])));
            p
        };
        let c0 = dir.join("bare.cnf");
        assert!(!verified(&run("lrat_check", &[&c0, &resolved, &cubes], &["0"])));
        std::fs::write(dir.join("p.0"), "").unwrap();
        assert!(!verified(&run("lrat_check", &[&cnf, &dir.join("p.0"), &cubes], &["0"])));
        assert_eq!(run("stitch", &[&cnf, &cubes, &dir.join("p"), &dir.join("one")], &[]).0, Some(1));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Damage to a stitched proof, one kind at a time.
#[test]
fn planted_faults_are_refused() {
    let f = pigeonhole(4);
    let dir = pinned::scratch("cnc_faults");
    let (n, found) = conquer(&dir, &f, "8", "2");
    assert!(found.is_empty() && n >= 8);
    let (cnf, one) = (dir.join("f.cnf"), dir.join("one"));
    assert_eq!(run("stitch", &[&cnf, &dir.join("cubes"), &dir.join("p"), &one], &[]).0, Some(0));
    let good: Vec<String> = std::fs::read_to_string(&one).unwrap().lines().map(String::from).collect();
    let check = |lines: &[String]| {
        let p = dir.join("bad");
        std::fs::write(&p, lines.join("\n") + "\n").unwrap();
        verified(&run("lrat_check", &[&cnf, &p], &[]))
    };
    assert!(check(&good));

    let nums = |l: &str| -> Vec<i64> { l.split_whitespace().filter_map(|x| x.parse().ok()).collect() };
    let lits = |l: &str| -> Vec<i64> { nums(l)[1..].iter().copied().take_while(|&x| x != 0).collect() };
    // the clause that forbids each cube, by its line in the proof
    let cubes = read_cubes(&dir.join("cubes"));
    let closing: Vec<usize> = cubes
        .iter()
        .map(|c| {
            let mut want: Vec<i64> = c.iter().map(|l| -l).collect();
            want.sort();
            good.iter()
                .position(|l| {
                    let mut x = lits(l);
                    x.sort();
                    !l.contains(" d ") && x == want
                })
                .unwrap()
        })
        .collect();
    let empty = good.iter().position(|l| !l.contains(" d ") && lits(l).is_empty()).unwrap();

    let mut bad = good.clone();
    bad.truncate(empty);
    assert!(!check(&bad), "without the empty clause");
    for (k, &at) in closing.iter().enumerate() {
        let mut bad = good.clone();
        bad.remove(at);
        assert!(!check(&bad), "without the clause of cube {}", k + 1);
        // strengthened: one literal of the cube dropped
        let mut w: Vec<&str> = good[at].split(' ').collect();
        w.remove(1);
        let mut bad = good.clone();
        bad[at] = w.join(" ");
        assert!(!check(&bad), "cube {}'s clause without its first literal", k + 1);
    }
    // two cubes' ids swapped where they are used afterwards
    let id = |at: usize| nums(&good[at])[0];
    let (a, b) = (closing[0], closing[1]);
    let from = closing.iter().max().unwrap() + 1;
    let swap = |x: &str| match x.parse::<i64>() {
        Ok(v) if v == id(a) => id(b).to_string(),
        Ok(v) if v == id(b) => id(a).to_string(),
        _ => x.to_string(),
    };
    let mut bad = good.clone();
    for l in bad.iter_mut().skip(from) {
        *l = l.split(' ').map(swap).collect::<Vec<_>>().join(" ");
    }
    assert_ne!(bad, good);
    assert!(!check(&bad), "two cubes' ids swapped");
    // a hint of the last step dropped
    let mut w: Vec<&str> = good[empty].split(' ').collect();
    w.remove(2);
    let mut bad = good.clone();
    bad[empty] = w.join(" ");
    assert!(!check(&bad), "a hint of the empty clause dropped");
    // one piece's deletion of a clause of the formula passed on to the next:
    // the first clause of the formula that a later piece uses
    let used = good[closing[0] + 1..]
        .iter()
        .filter(|l| !l.contains(" d "))
        .flat_map(|l| {
            let v = nums(l);
            let z = v.iter().position(|&x| x == 0).unwrap();
            v[z + 1..].to_vec()
        })
        .find(|&h| h > 0 && h <= f.1.len() as i64)
        .unwrap();
    let mut bad = good.clone();
    bad.insert(closing[0] + 1, format!("{} d {used} 0", id(closing[0])));
    assert!(!check(&bad), "clause {used} of the formula deleted after the first piece");

    // the pieces' own proofs: another piece's, and one cut short
    let at = dir.join("cubes");
    for k in 1..n {
        let p = dir.join(format!("p.{k}"));
        let ok = verified(&run("lrat_check", &[&cnf, &p, &at], &[&(k + 1).to_string()]));
        assert!(!ok, "piece {k}'s proof taken for piece {}", k + 1);
        assert!(!verified(&run("lrat_check", &[&cnf, &p], &[])), "piece {k}'s proof taken for the formula's");
    }
    let whole = std::fs::read_to_string(dir.join("p.1")).unwrap();
    let lines: Vec<&str> = whole.lines().collect();
    std::fs::write(dir.join("p.1"), lines[..lines.len() - 1].join("\n")).unwrap();
    assert!(!verified(&run("lrat_check", &[&cnf, &dir.join("p.1"), &at], &["1"])));
    let r = run("stitch", &[&cnf, &at, &dir.join("p"), &one], &[]);
    assert!(r.0 == Some(1) && r.1.contains("piece 1") && r.1.contains("without the empty clause"), "{r:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A hint the cube satisfies, and a lemma that the cube makes a tautology:
/// `lrat_check` takes both, Lean's checker neither, so the stitcher leaves
/// them out.
#[test]
fn satisfied_hints_and_tautologies_are_left_out() {
    let dir = pinned::scratch("cnc_satisfied");
    let (cnf, cubes, one) = (dir.join("f.cnf"), dir.join("cubes"), dir.join("one"));
    // under the cube 1: clause 1 gives 1 again, and 7 (1 2) holds the cube's literal
    let f: Cnf = (3, vec![vec![1, 2], vec![1, -2], vec![-1, 3], vec![-1, -3]]);
    std::fs::write(&cnf, dimacs(&f)).unwrap();
    std::fs::write(&cubes, "a 1 0\na -1 0\n").unwrap();
    std::fs::write(dir.join("p.1"), "6 1 -3 0 5 0\n7 3 0 5 3 0\n8 0 5 7 4 0\n").unwrap();
    std::fs::write(dir.join("p.2"), "6 1 0 1 2 0\n7 0 6 5 0\n").unwrap();
    std::fs::write(dir.join("p.0"), "7 0 5 6 0\n").unwrap();
    for k in ["0", "1", "2"] {
        let r = run("lrat_check", &[&cnf, &dir.join(format!("p.{k}")), &cubes], &[k]);
        assert!(verified(&r), "piece {k}: {r:?}");
    }
    let r = run("stitch", &[&cnf, &cubes, &dir.join("p"), &one], &[]);
    assert_eq!(r.0, Some(0), "{r:?}");
    let text = std::fs::read_to_string(&one).unwrap();
    strict(&f, &text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    assert!(verified(&run("lrat_check", &[&cnf, &one], &[])));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn malformed_cubes_and_wrong_pieces_are_refused() {
    let dir = pinned::scratch("cnc_malformed");
    let (cnf, cubes, p) = (dir.join("f.cnf"), dir.join("cubes"), dir.join("p"));
    std::fs::write(&cnf, "p cnf 2 4\n1 2 0\n1 -2 0\n-1 2 0\n-1 -2 0\n").unwrap();
    // a proof that would do for any of them
    std::fs::write(&p, "90 1 0 1 2 0\n91 0 90 3 4 0\n").unwrap();
    assert!(verified(&run("lrat_check", &[&cnf, &p], &[])));
    for (text, k) in [
        ("a 1 0\na -1 0\n", "3"),
        ("a 1 0\na -1 0\n", "-1"),
        ("a 1 0\na -1 0\n", ""),
        ("a 1 0\na -1 0\n", "1x"),
        ("a 1 0\na -1 0\n", "1 1"),
        ("a 3 0\na -1 0\n", "2"),
        ("a 1 0\na -3 0\n", "0"),
        ("a 1 0\na -1\n", "1"),
        ("a 1 a -1 0\n", "1"),
        ("1 0\na -1 0\n", "1"),
        ("a 1 0\n-1 0\n", "1"),
        ("a 1 0\na - 1 0\n", "1"),
        ("a 1 0\nb -1 0\n", "1"),
        ("", "1"),
    ] {
        std::fs::write(&cubes, text).unwrap();
        let r = run("lrat_check", &[&cnf, &p, &cubes], &[k]);
        assert!(!verified(&r) && r.1.contains("c malformed cubes, or no such cube"), "{text:?} {k:?}: {r:?}");
        let r = run("cdcl", &[&cnf, &dir.join("q")], &["2", cubes.to_str().unwrap(), k]);
        assert!(r.0 == Some(1) && r.1.contains("c malformed cubes, or no such cube"), "{text:?} {k:?}: {r:?}");
    }
    std::fs::write(&cubes, "a 1 0\na -1 0\n").unwrap();
    for args in [vec![&*cnf, &*p, &*cubes], vec![&*cnf]] {
        assert_eq!(run("lrat_check", &args, &[]).0, Some(2));
        assert_eq!(run("stitch", &args, &[]).0, Some(2));
        assert_eq!(run("cube", &args[..1], &[]).0, Some(2));
    }
    for bad in [&["0"][..], &["x"], &["5", "0"], &["-3"], &["5", "5", "5"]] {
        assert_eq!(run("cube", &[&cnf, &cubes], bad).0, Some(2), "{bad:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn python() -> bool {
    Command::new("python3").arg("--version").output().is_ok_and(|r| r.status.success())
}

fn driver(bin: &Path, dir: &Path, f: &Cnf, more: &[&str]) -> (Option<i32>, String) {
    let cnf = dir.join("f.cnf");
    std::fs::write(&cnf, dimacs(f)).unwrap();
    let r = Command::new("python3")
        .arg(pinned::repo().join("solver/cnc.py"))
        .args([&cnf, &dir.join("w")])
        .args(["--jobs", "2", "--bin"])
        .arg(bin)
        .args(more)
        .output()
        .unwrap();
    (r.status.code(), String::from_utf8_lossy(&r.stdout).into_owned() + &String::from_utf8_lossy(&r.stderr))
}

/// Every k-term arithmetic progression of 1..n, folded by i -> n + 1 - i.
fn folded(n: i64, k: i64) -> std::collections::BTreeSet<Vec<i64>> {
    let mut s = std::collections::BTreeSet::new();
    for d in 1..n {
        for a in 1..=n - (k - 1) * d {
            let c: std::collections::BTreeSet<i64> = (0..k).map(|j| (a + j * d).min(n + 1 - a - j * d)).collect();
            s.insert(c.into_iter().collect());
        }
    }
    s
}

/// The palindromic van der Waerden numbers pdw(2; 3, t) = (p, q) of Ahmed,
/// Kullmann and Snevily (Discrete Applied Mathematics 174, 2014) for t up to
/// 10: a palindromic two-colouring of 1..n without a 3-term progression in
/// one colour and a t-term one in the other exists at n = p - 1 and q - 1
/// and not at p + 1 and q + 1.
#[test]
fn the_driver_agrees_with_the_published_table() {
    if !python() {
        return;
    }
    let table = [(3, 6, 9), (4, 15, 16), (5, 16, 21), (6, 30, 31), (7, 41, 44), (8, 52, 57), (9, 62, 77), (10, 93, 94)];
    for (t, p, q) in table {
        for (n, sat) in [(p - 1, true), (q - 1, true), (p + 1, false), (q + 1, false)] {
            let mut f: Vec<Vec<i64>> = folded(n, 3).into_iter().collect();
            f.extend(folded(n, t).into_iter().map(|c| c.into_iter().map(|v| -v).collect()));
            let dir = pinned::scratch("cnc_pdw");
            for more in [&["--cubes", "12"][..], &["--cubes", "12", "--one-proof"]] {
                let r = driver(bin(), &dir, &(((n + 1) / 2) as usize, f.clone()), more);
                assert_eq!(r.0, Some(if sat { 10 } else { 20 }), "t = {t}, n = {n}, {more:?}: {}", r.1);
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}

/// The driver believes only the checker. Each stand-in below replaces one
/// program by one that lies; the formula is satisfiable or its proof is
/// missing, and `s UNSATISFIABLE` must not come out.
#[test]
fn the_driver_does_not_believe_the_other_programs() {
    if !python() {
        return;
    }
    let sat: Cnf = (4, vec![vec![1, 2], vec![-1, 3], vec![2, -3, 4], vec![-2, -4], vec![1, -4]]);
    assert!(!models(&sat).is_empty());
    let real = bin().display().to_string();
    for (what, tool, script) in [
        ("cdcl says unsat, no proof", "cdcl", "echo 's UNSATISFIABLE'; : > \"$2\"; exit 20".to_string()),
        ("cdcl says unsat, a bare empty clause", "cdcl", "echo 's UNSATISFIABLE'; echo '99 0 0' > \"$2\"; exit 20".into()),
        ("cdcl gives a wrong model", "cdcl", "echo 's SATISFIABLE'; echo 'v -1 -2 -3 -4 0'; exit 10".into()),
        ("cdcl dies", "cdcl", "kill -9 $$".into()),
        ("the cubes with models left out", "cube", "printf 'a 1 2 -3 0\\na 1 2 3 4 0\\n' > \"$2\"".into()),
        ("no cubes", "cube", ": > \"$2\"".into()),
        ("the checker refuses", "lrat_check", "echo 's NOT VERIFIED'; exit 1".into()),
        ("the checker names another piece", "lrat_check", "echo 'c piece 1 of 1'; echo 's VERIFIED'".into()),
        ("the cubes change during the run", "lrat_check", format!("echo 'a 1 0' > \"$3\"; {real}/lrat_check \"$@\"")),
    ] {
        let dir = pinned::scratch("cnc_lies");
        let fake = dir.join("bin");
        std::fs::create_dir_all(&fake).unwrap();
        for t in TOOLS {
            std::fs::copy(bin().join(t), fake.join(t)).unwrap();
        }
        std::fs::remove_file(fake.join(tool)).unwrap();
        std::fs::write(fake.join(tool), format!("#!/bin/sh\n{script}\n")).unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(fake.join(tool), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let f = if tool == "lrat_check" { pigeonhole(3) } else { sat.clone() };
        for more in [&["--cubes", "4"][..], &["--cubes", "4", "--one-proof"]] {
            // with one proof the checker is asked once, about the formula itself
            if more.len() == 3 && (what.contains("another piece") || what.contains("cubes change")) {
                continue;
            }
            let r = driver(&fake, &dir, &f, more);
            assert!(!r.1.contains("s UNSATISFIABLE") && r.0 != Some(20), "{what}, {more:?}: {r:?}");
            if what != "no cubes" && !what.contains("left out") {
                assert!(r.0 == Some(1) && r.1.contains("s UNKNOWN"), "{what}, {more:?}: {r:?}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

fn journal_of(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("w/journal")).unwrap_or_default()
}

fn from_journal(dir: &Path) -> Option<u64> {
    let rec = std::fs::read_to_string(dir.join("w/result.json")).ok()?;
    let at = rec.find("\"from_journal\": ")? + "\"from_journal\": ".len();
    rec[at..].split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

/// pdw(2; 3, t) at n, as the table test writes it.
fn pdw(n: i64, t: i64) -> Cnf {
    let mut f: Vec<Vec<i64>> = folded(n, 3).into_iter().collect();
    f.extend(folded(n, t).into_iter().map(|c| c.into_iter().map(|v| -v).collect()));
    (((n + 1) / 2) as usize, f)
}

/// A run that stops (a signal, a crash part way through writing the journal)
/// goes on with --resume and skips the pieces already checked, and --resume
/// refuses a journal written for another formula, cube file or checker, or
/// one it cannot read.
#[test]
fn a_stopped_run_goes_on_where_it_stopped() {
    if !python() {
        return;
    }
    let f = pdw(114, 11);
    let dir = pinned::scratch("cnc_resume");
    let r = driver(bin(), &dir, &f, &["--cubes", "40", "--resume"]);
    assert_eq!(r.0, Some(20), "{}", r.1);
    assert_eq!(from_journal(&dir), Some(0));
    let full = journal_of(&dir);
    let lines: Vec<&str> = full.lines().collect();
    let n = lines.len() - 1;
    assert!(n > 20 && lines[0].starts_with("cnc-journal 1 "), "{full}");

    // ten pieces checked, the eleventh cut short while it was written
    let cut = lines[..11].join("\n") + "\n" + &lines[11][..lines[11].len() / 2];
    std::fs::write(dir.join("w/journal"), &cut).unwrap();
    let r = driver(bin(), &dir, &f, &["--cubes", "40", "--resume"]);
    assert_eq!(r.0, Some(20), "{}", r.1);
    assert_eq!(from_journal(&dir), Some(10));
    let again = journal_of(&dir);
    assert_eq!(again.lines().count(), n + 1, "{again}");
    let mut ks: Vec<u64> = again.lines().skip(1).map(|l| l.split(' ').next().unwrap().parse().unwrap()).collect();
    ks.sort();
    assert_eq!(ks, (0..n as u64).collect::<Vec<_>>(), "each piece once");

    // journals that are not for this run
    let head = lines[0].to_string();
    let some = lines[..6].join("\n") + "\n";
    for (what, journal, formula, cubes_extra, why) in [
        ("another formula", some.clone(), pdw(115, 11), "", "another formula"),
        ("another cube file", some.clone(), f.clone(), "a 1 0\n", "another cube file"),
        ("a line it cannot read", some.clone() + "7 x 0.1 12\n", f.clone(), "", "cannot read"),
        ("a piece past the last", some.clone() + &format!("{} 0.1 0.1 12\n", n + 5), f.clone(), "", "cannot read"),
        ("not a journal", "hello\n".to_string(), f.clone(), "", "does not start"),
        ("another count", head.rsplit_once(' ').unwrap().0.to_string() + " 7\n", f.clone(), "", "number of cubes"),
    ] {
        let cubes = std::fs::read_to_string(dir.join("w/cubes")).unwrap();
        std::fs::write(dir.join("w/journal"), &journal).unwrap();
        std::fs::write(dir.join("w/cubes"), cubes.clone() + cubes_extra).unwrap();
        let r = driver(bin(), &dir, &formula, &["--cubes", "40", "--resume"]);
        assert!(r.0 == Some(1) && r.1.contains(why) && !r.1.contains("s UNSATISFIABLE"), "{what}: {r:?}");
        std::fs::write(dir.join("w/cubes"), cubes).unwrap();
    }

    // a checker other than the one the journal names
    let other = dir.join("other");
    std::fs::create_dir_all(&other).unwrap();
    for t in TOOLS {
        std::fs::copy(bin().join(t), other.join(t)).unwrap();
    }
    std::fs::remove_file(other.join("lrat_check")).unwrap();
    std::fs::write(other.join("lrat_check"), format!("#!/bin/sh\nexec {}/lrat_check \"$@\"\n", bin().display())).unwrap();
    #[cfg(unix)]
    std::fs::set_permissions(other.join("lrat_check"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    std::fs::write(dir.join("w/journal"), &some).unwrap();
    let r = driver(&other, &dir, &f, &["--cubes", "40", "--resume"]);
    assert!(r.0 == Some(1) && r.1.contains("another lrat_check program"), "{r:?}");

    // without --resume the journal is not read: a fresh run
    std::fs::write(dir.join("w/journal"), "hello\n").unwrap();
    let r = driver(bin(), &dir, &f, &["--cubes", "40"]);
    assert_eq!(r.0, Some(20), "{}", r.1);
    assert!(journal_of(&dir).starts_with("cnc-journal 1 "));
    let r = driver(bin(), &dir, &f, &["--cubes", "40", "--resume", "--one-proof"]);
    assert!(r.0 == Some(2) && !r.1.contains("s UNSATISFIABLE"), "{r:?}");

    // stopped by SIGTERM part way, then resumed
    let g = pdw(156, 13);
    let cnf = dir.join("g.cnf");
    std::fs::write(&cnf, dimacs(&g)).unwrap();
    let _ = std::fs::remove_dir_all(dir.join("w"));
    let mut child = Command::new("python3")
        .arg(pinned::repo().join("solver/cnc.py"))
        .args([&cnf, &dir.join("w")])
        .args(["--jobs", "2", "--cubes", "300", "--quiet", "--bin"])
        .arg(bin())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let start = std::time::Instant::now();
    while journal_of(&dir).lines().count() < 4 && start.elapsed().as_secs() < 120 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let _ = Command::new("kill").args(["-TERM", &child.id().to_string()]).status();
    let out = child.wait_with_output().unwrap();
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    let stopped = out.status.code() == Some(1);
    if stopped {
        assert!(said.contains("stopped by") && said.contains("s UNKNOWN"), "{said}");
    } else {
        assert_eq!(out.status.code(), Some(20), "{said}");
    }
    let checked = journal_of(&dir).lines().count() - 1;
    let r = Command::new("python3")
        .arg(pinned::repo().join("solver/cnc.py"))
        .args([&cnf, &dir.join("w")])
        .args(["--jobs", "2", "--cubes", "300", "--resume", "--bin"])
        .arg(bin())
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&r.stdout).into_owned();
    assert_eq!(r.status.code(), Some(20), "{said}");
    assert_eq!(from_journal(&dir), Some(checked as u64), "{said}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// --sample solves piece 0 and a random sample of the others and writes an
/// estimate of the whole run's cost; it never says UNSAT, a model it finds is
/// still checked, and a piece stopped at --timeout makes the estimate a lower
/// bound.
#[test]
fn a_sample_estimates_and_never_refutes() {
    if !python() {
        return;
    }
    let dir = pinned::scratch("cnc_sample");
    let f = pdw(95, 10);
    let r = driver(bin(), &dir, &f, &["--cubes", "40", "--sample", "8"]);
    assert!(r.0 == Some(1) && r.1.contains("s UNKNOWN") && r.1.contains("c estimate of the solving time"), "{r:?}");
    let rec = std::fs::read_to_string(dir.join("w/result.json")).unwrap();
    assert!(rec.contains("\"estimate_solve_seconds\"") && rec.contains("\"sample\": 8") && rec.contains("\"checked\": \"a sample\""), "{rec}");
    assert!(!dir.join("w/journal").exists(), "a sample writes no journal");

    // a satisfiable formula: a model, checked, or no answer, never UNSAT
    for seed in ["1", "2", "3"] {
        let r = driver(bin(), &dir, &pdw(92, 10), &["--cubes", "40", "--sample", "4", "--seed", seed]);
        assert!(r.0 == Some(10) || r.0 == Some(1), "{r:?}");
        assert!(!r.1.contains("s UNSATISFIABLE"), "{r:?}");
    }

    // every piece stopped at once
    let r = driver(bin(), &dir, &f, &["--cubes", "40", "--sample", "4", "--timeout", "0.000001"]);
    assert!(r.0 == Some(1) && r.1.contains("lower bound"), "{r:?}");

    // a checker that refuses: no estimate
    let fake = dir.join("bin");
    std::fs::create_dir_all(&fake).unwrap();
    for t in TOOLS {
        std::fs::copy(bin().join(t), fake.join(t)).unwrap();
    }
    std::fs::remove_file(fake.join("lrat_check")).unwrap();
    std::fs::write(fake.join("lrat_check"), "#!/bin/sh\necho 's NOT VERIFIED'; exit 1\n").unwrap();
    #[cfg(unix)]
    std::fs::set_permissions(fake.join("lrat_check"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let r = driver(&fake, &dir, &f, &["--cubes", "40", "--sample", "4"]);
    assert!(r.0 == Some(1) && r.1.contains("does not check") && !r.1.contains("c estimate"), "{r:?}");
    // a solver that gives a wrong model: no answer
    std::fs::copy(bin().join("lrat_check"), fake.join("lrat_check")).unwrap();
    std::fs::remove_file(fake.join("cdcl")).unwrap();
    std::fs::write(fake.join("cdcl"), "#!/bin/sh\necho 's SATISFIABLE'; echo 'v -1 -2 -3 -4 0'; exit 10\n").unwrap();
    #[cfg(unix)]
    std::fs::set_permissions(fake.join("cdcl"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let r = driver(&fake, &dir, &f, &["--cubes", "40", "--sample", "4"]);
    assert!(r.0 == Some(1) && r.1.contains("does not satisfy") && !r.1.contains("s SATISFIABLE"), "{r:?}");

    for bad in [&["--timeout", "5"][..], &["--sample", "3", "--resume"], &["--sample", "3", "--one-proof"]] {
        let r = driver(bin(), &dir, &f, bad);
        assert!(r.0 == Some(2) && !r.1.contains("s UNSATISFIABLE"), "{bad:?}: {r:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

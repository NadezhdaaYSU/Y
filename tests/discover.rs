//! The discovery engine (`tools/discover/`): from a family of equations, or of
//! van der Waerden numbers, to values, a guessed pattern tested on held-out
//! cases, and checked proofs.
//!
//! What must hold: with no formula given it finds the three-colour Rado formula
//! U/g = k^2 + 3k + 3 again and proves it for every k it covers; every planted
//! fault, at every checking step, is refused; a stopped run resumes; and the van
//! der Waerden values it computes agree with the definition, the published table
//! and its own held-out test.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[path = "common/pinned.rs"]
mod pinned;

/// The programs in Y, built by the compiler under test: cdcl, lrat_check, cube and stitch (for solver/cnc.py), and the
/// engine's own rado_search and shrink, which import solver/incsat.ysu.
fn bin() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = pinned::pinned_scratch("discover_bin", pinned::SM_PINNED);
        pinned::copy_fixture(&dir, "solver/incsat.ysu");
        let srcs: Vec<PathBuf> = ["solver/cdcl", "solver/lrat_check", "solver/cube", "solver/stitch", "tools/discover/rado_search", "tools/discover/shrink"]
            .iter()
            .map(|n| pinned::copy_fixture(&dir, &format!("{n}.ysu")))
            .collect();
        std::thread::scope(|s| {
            for src in &srcs {
                let dir = &dir;
                s.spawn(move || {
                    let exe = src.with_extension("");
                    let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(src).arg("-o").arg(&exe).current_dir(dir).output().expect("run Y");
                    assert!(
                        exe.exists(),
                        "{src:?} did not build:\n{}{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                });
            }
        });
        dir
    })
}

/// python3; without it the tests say so and stop.
fn ready() -> bool {
    let ok = Command::new("python3").arg("--version").output().is_ok_and(|r| r.status.success());
    if !ok {
        eprintln!("skipped: needs python3");
    }
    ok
}

fn tool(name: &str, args: &[&str], out: &Path) -> (Option<i32>, String) {
    let r = Command::new("python3")
        .arg(pinned::repo().join("tools/discover").join(name))
        .args(args)
        .args(["--out"])
        .arg(out)
        .args(["--bin"])
        .arg(bin())
        .output()
        .unwrap();
    (r.status.code(), String::from_utf8_lossy(&r.stdout).into_owned() + &String::from_utf8_lossy(&r.stderr))
}

fn summary(out: &Path) -> String {
    std::fs::read_to_string(out.join("summary.json")).unwrap_or_default()
}

/// A Python expression about S, the parsed summary.json of out (or the file given), is true.
fn holds(file: &Path, expr: &str) -> bool {
    Command::new("python3")
        .args(["-c", &format!("import json,sys; S=json.load(open(sys.argv[1])); sys.exit(0 if ({expr}) else 1)")])
        .arg(file)
        .status()
        .is_ok_and(|s| s.success())
}

/// Edit a JSON file with a Python statement on D (the parsed file), then write it back.
fn edit_json(file: &Path, stmt: &str) {
    let ok = Command::new("python3")
        .args(["-c", &format!("import json,sys; D=json.load(open(sys.argv[1])); {stmt}; json.dump(D, open(sys.argv[1], 'w'), indent=1)")])
        .arg(file)
        .status()
        .unwrap();
    assert!(ok.success(), "{stmt}");
}

/// The family x1 + ... + xk + c = y with 3 colours, k = 2..7, given no formula:
/// every k proved, U/g = k^2 + 3k + 3 fitted on k = 2..6 and predicting k = 7,
/// certificates for the classes k = 0 and 3 mod 6; then every planted fault of
/// faults.py refused; and a run stopped after k = 4 resumes, takes k = 2..4 from
/// its files and ends with the same summary.
#[test]
fn rediscovers_the_three_colour_formula_refuses_faults_and_resumes() {
    if !ready() {
        return;
    }
    let dir = pinned::scratch("discover");
    let out = dir.join("a1b1r3");
    let r = tool("discover.py", &["1", "1", "3", "--k", "2", "7", "--cmax", "5", "--M", "6", "--classes", "0", "3"], &out);
    assert_eq!(r.0, Some(0), "{}", r.1);
    let s = summary(&out);
    let sj = out.join("summary.json");
    assert!(holds(&sj, "S['U_over_g'] == '1*k^2 + 3*k^1 + 3' and S['held_out_agrees'] and S['held_out_k'] == 7"), "{s}");
    assert!(holds(&sj, "sorted(map(int, S['per_k_proved'])) == list(range(2, 8)) and S['not_proved'] == [] and S['step4_failures'] == []"), "{s}");
    assert!(holds(&sj, "sorted(map(int, S['class_certificates'])) == [0, 3]"), "{s}");

    let f = Command::new("python3").arg(pinned::repo().join("tools/discover/faults.py")).arg(&out)
        .env("Y_SOLVER_BIN", bin()).output().unwrap();
    let said = String::from_utf8_lossy(&f.stdout).into_owned() + &String::from_utf8_lossy(&f.stderr);
    assert!(f.status.success() && said.contains("every fault refused"), "{said}");
    assert!(said.lines().filter(|l| l.contains("refused (")).count() >= 15, "{said}");

    // stopped after k = 4, then resumed with the whole range
    let part = dir.join("part");
    let r = tool("discover.py", &["1", "1", "3", "--k", "2", "4", "--cmax", "5", "--M", "6", "--no-allk"], &part);
    assert_eq!(r.0, Some(0), "{}", r.1);
    let r = tool("discover.py", &["1", "1", "3", "--k", "2", "7", "--cmax", "5", "--M", "6", "--no-allk", "--resume"], &part);
    assert_eq!(r.0, Some(0), "{}", r.1);
    assert!(r.1.contains("resumed: k = [2, 3, 4]") && !r.1.contains("  k=3:") && r.1.contains("  k=5:"), "{}", r.1);
    assert!(holds(&part.join("summary.json"), "S['U_over_g'] == '1*k^2 + 3*k^1 + 3' and S['held_out_agrees']"), "{}", summary(&part));
    // other parameters are refused; a record tampered with is caught by the final check
    let r = tool("discover.py", &["1", "1", "3", "--k", "2", "7", "--cmax", "4", "--M", "6", "--no-allk", "--resume"], &part);
    assert!(r.0 != Some(0) && r.1.contains("other parameters"), "{}", r.1);
    edit_json(&part.join("perk_results.json"), "[r for r in D if r['k'] == 4][0].update(U=94)");
    let r = tool("discover.py", &["1", "1", "3", "--k", "2", "7", "--cmax", "5", "--M", "6", "--no-allk", "--resume"], &part);
    assert!(r.0 == Some(1) && r.1.contains("FAILED for k = 4"), "{}", r.1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The whole three-colour theorem, every class of k mod 6 (several minutes):
/// `cargo test --release --test discover -- --ignored`.
#[test]
#[ignore]
fn proves_the_three_colour_formula_for_every_k() {
    if !ready() {
        return;
    }
    let dir = pinned::scratch("discover_all");
    let out = dir.join("a1b1r3");
    let r = tool("discover.py", &["1", "1", "3", "--k", "2", "7", "--cmax", "5", "--M", "6"], &out);
    assert_eq!(r.0, Some(0), "{}", r.1);
    assert!(holds(&out.join("summary.json"), "S['all_k'] and S['first_gap_below_10000'] is None"), "{}", summary(&out));
    let _ = std::fs::remove_dir_all(&dir);
}

/// van der Waerden numbers: w(2; 3, t) for t = 3..9, the palindromic
/// pdw(2; 3, t) for t = 3..11 against the published table, and pdw(2; 2, t), whose
/// pattern (p, q) = (t - 1, 2t - 2) for even t and (t, 2t) for odd t is found on
/// t = 2..7 and predicts t = 8, 9; then faults in a colouring, a CNF and a proof
/// are refused by the final check.
#[test]
fn van_der_waerden_values_patterns_and_faults() {
    let dir = pinned::scratch("discover_vdw");
    let w = dir.join("w3");
    let r = tool("vdw.py", &["--k", "3", "--t", "3", "9"], &w);
    assert_eq!(r.0, Some(0), "{}", r.1);
    let wj = w.join("summary.json");
    assert!(holds(&wj, "[S['values'][str(t)][0] for t in range(3, 10)] == [9, 18, 22, 32, 46, 58, 77]"), "{}", summary(&w));
    assert!(holds(&wj, "S['patterns']['w']['status'].startswith('EXPERIMENTALLY')"), "{}", summary(&w));
    assert!(r.1.contains("against the published values") && r.1.contains("agrees at every t"), "{}", r.1);

    let p = dir.join("p3");
    let r = tool("vdw.py", &["--k", "3", "--t", "3", "11", "--palindromic"], &p);
    assert_eq!(r.0, Some(0), "{}", r.1);
    assert!(r.1.contains("agrees at every t"), "{}", r.1);

    // the same values with every refutation from 20 variables on made by solver/cnc.py's checked cube and conquer
    let pc = dir.join("p3cnc");
    // (--search-limit 0: every search call on such a formula goes to cube and conquer too, colourings included)
    let r = tool("vdw.py", &["--k", "3", "--t", "8", "11", "--palindromic", "--cnc-from", "20", "--cubes", "8", "--search-limit", "0"], &pc);
    assert_eq!(r.0, Some(0), "{}", r.1);
    assert!(r.1.contains("agrees at every t"), "{}", r.1);
    assert!(holds(&pc.join("results.json"), "all('cnc' in pr for rc in S for n, pr in rc['proofs'].items() if int(n) >= 39)"), "{}", r.1);
    // a cube-and-conquer record changed by hand (one piece fewer checked) is caught by the final check
    let ok = Command::new("python3")
        .args(["-c", "import json,sys; S=json.load(open(sys.argv[1])); rc=[r for r in S if r['t']==11][0]; \
                     d=[p['cnc'] for p in rc['proofs'].values() if 'cnc' in p][-1]+'/result.json'; R=json.load(open(d)); \
                     R['pieces_done']-=1; json.dump(R, open(d,'w'))"])
        .arg(pc.join("results.json"))
        .status()
        .unwrap();
    assert!(ok.success());
    let r = tool("vdw.py", &["--k", "3", "--t", "8", "11", "--palindromic", "--cnc-from", "20", "--cubes", "8", "--resume"], &pc);
    assert_ne!(r.0, Some(0), "{}", r.1);
    assert!(r.1.contains("FAILED for t = 11"), "{}", r.1);

    let p2 = dir.join("p2");
    let r = tool("vdw.py", &["--k", "2", "--t", "2", "9", "--palindromic"], &p2);
    assert_eq!(r.0, Some(0), "{}", r.1);
    assert!(r.1.contains("p(t): t = 0 mod 2: 1*t^1 + -1; t = 1 mod 2: 1*t^1; held-out t = [8, 9]: agrees"), "{}", r.1);
    assert!(r.1.contains("q(t): t = 0 mod 2: 2*t^1 + -2; t = 1 mod 2: 2*t^1; held-out t = [8, 9]: agrees"), "{}", r.1);

    // faults, each in its own copy of p3, caught when the run is resumed (step 4 reads everything again)
    let rec = std::fs::read_to_string(p.join("results.json")).unwrap();
    for (what, edit) in [
        ("a colouring", 0),
        ("a clause of a CNF", 1),
        ("a hint of a proof", 2),
        ("a value", 3),
    ] {
        let q = dir.join(format!("fault{edit}"));
        let _ = std::fs::remove_dir_all(&q);
        copy_dir(&p, &q);
        std::fs::write(q.join("results.json"), rec.replace(p.to_str().unwrap(), q.to_str().unwrap())).unwrap();
        let rj = q.join("results.json");
        match edit {
            // the colouring of {1..92} for t = 10: its first position flipped
            0 => edit_json(&rj, "c = [r for r in D if r['t'] == 10][0]['colourings']; c['92'] = str(1 - int(c['92'][0])) + c['92'][1:]"),
            1 => {
                let cnf = q.join("inst/p3_10_n95.cnf");
                let mut ls: Vec<String> = std::fs::read_to_string(&cnf).unwrap().lines().map(String::from).collect();
                ls.remove(ls.len() / 2);
                std::fs::write(&cnf, ls.join("\n") + "\n").unwrap();
            }
            2 => {
                let lrat = q.join("inst/p3_10_n95.lrat");
                let mut ls: Vec<String> = std::fs::read_to_string(&lrat).unwrap().lines().map(String::from).collect();
                let i = ls.iter().rposition(|l| !l.contains(" d ") && l.split(' ').count() > 4).unwrap();
                let mut t: Vec<&str> = ls[i].split(' ').collect();
                let z = 1 + t[1..].iter().position(|x| *x == "0").unwrap();
                t.remove(z + 1);
                ls[i] = t.join(" ");
                std::fs::write(&lrat, ls.join("\n") + "\n").unwrap();
            }
            _ => edit_json(&rj, "[r for r in D if r['t'] == 10][0]['value'][1] = 96"),
        }
        let r = tool("vdw.py", &["--k", "3", "--t", "3", "11", "--palindromic", "--resume"], &q);
        assert!(r.0 == Some(1) && r.1.contains("FAILED for t = 10"), "{what}: {}", r.1);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let p = e.path();
        if p.is_dir() {
            copy_dir(&p, &to.join(e.file_name()));
        } else {
            std::fs::copy(&p, to.join(e.file_name())).unwrap();
        }
    }
}

/// The six certificates of the recorded three-colour run
/// (`solver/check/discover_2026-12-25/a1b1r3/certificates/`), and the nine of the b = 2 run (`a1b2r3/`): each accepted by
/// both certificate checkers, its CNF refuted by cdcl with a proof that
/// lrat_check verifies; together they cover k = 3..; and one broken certificate
/// is refused. No search is run.
#[test]
fn the_recorded_certificates_check() {
    if Command::new("python3").arg("--version").output().is_err() {
        return;
    }
    let dir = pinned::scratch("discover_certs");
    std::fs::create_dir_all(&dir).unwrap();
    let certs = pinned::repo().join("solver/check/discover_2026-12-25/a1b1r3/certificates");
    let param = pinned::repo().join("tools/param");
    let mut from = Vec::new();
    for i in 0..6 {
        let c = certs.join(format!("class{i}.json"));
        let cnf = dir.join(format!("class{i}.cnf"));
        let one = Command::new("python3").arg("-I").arg(param.join("check_cert.py")).arg(&c).arg(&cnf).output().unwrap();
        let said = String::from_utf8_lossy(&one.stdout).into_owned();
        assert!(one.status.success() && said.starts_with("IDENTITIES OK"), "class {i}: {said}");
        from.push(said.split("(k>=").nth(1).unwrap().split(')').next().unwrap().parse::<u64>().unwrap());
        let two = Command::new("python3").arg("-I").arg(param.join("check_cert_b.py")).arg(&c).arg(&cnf).output().unwrap();
        assert!(two.status.success(), "class {i}: {}", String::from_utf8_lossy(&two.stdout));
        let lrat = dir.join(format!("class{i}.lrat"));
        let r = Command::new(bin().join("cdcl")).arg(&cnf).arg(&lrat).output().unwrap();
        assert_eq!(r.status.code(), Some(20), "class {i}");
        let v = Command::new(bin().join("lrat_check")).arg(&cnf).arg(&lrat).output().unwrap();
        assert!(String::from_utf8_lossy(&v.stdout).contains("s VERIFIED"), "class {i}");
    }
    // classes 0..5 mod 6 from k = 6, 7, 8, 3, 4, 5: every k >= 3 is covered (k = 2 has its own per-k proof)
    assert_eq!(from, vec![6, 7, 8, 3, 4, 5]);
    // the second family's nine (b = 2, classes mod 12 but 5, 8 and 11)
    let certs2 = pinned::repo().join("solver/check/discover_2026-12-25/a1b2r3/certificates");
    for (i, k0) in [(0, 12), (1, 13), (2, 14), (3, 15), (4, 4), (6, 18), (7, 7), (9, 9), (10, 10)] {
        let c = certs2.join(format!("class{i}.json"));
        let cnf = dir.join(format!("b2class{i}.cnf"));
        let one = Command::new("python3").arg("-I").arg(param.join("check_cert.py")).arg(&c).arg(&cnf).output().unwrap();
        let said = String::from_utf8_lossy(&one.stdout).into_owned();
        assert!(one.status.success() && said.contains(&format!("(k>={k0})")), "b = 2 class {i}: {said}");
        let two = Command::new("python3").arg("-I").arg(param.join("check_cert_b.py")).arg(&c).arg(&cnf).output().unwrap();
        assert!(two.status.success(), "b = 2 class {i}");
        let lrat = dir.join(format!("b2class{i}.lrat"));
        let r = Command::new(bin().join("cdcl")).arg(&cnf).arg(&lrat).output().unwrap();
        assert_eq!(r.status.code(), Some(20), "b = 2 class {i}");
        let v = Command::new(bin().join("lrat_check")).arg(&cnf).arg(&lrat).output().unwrap();
        assert!(String::from_utf8_lossy(&v.stdout).contains("s VERIFIED"), "b = 2 class {i}");
    }
    // a broken one: the k^2 coefficient of an element raised
    let text = std::fs::read_to_string(certs.join("class3.json")).unwrap();
    let bad = dir.join("bad.json");
    let at = text.find("\"elements\": [[").unwrap() + "\"elements\": [[".len();
    let end = at + text[at..].find(']').unwrap();
    let mut e: Vec<i64> = text[at..end].split(',').map(|x| x.trim().parse().unwrap()).collect();
    while e.len() < 3 {
        e.push(0);
    }
    e[2] += 1;
    let fixed = format!("{}{}{}", &text[..at], e.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "), &text[end..]);
    std::fs::write(&bad, fixed).unwrap();
    for checker in ["check_cert.py", "check_cert_b.py"] {
        let r = Command::new("python3").arg("-I").arg(param.join(checker)).arg(&bad).arg(dir.join("class3.cnf")).output().unwrap();
        assert!(!r.status.success(), "{checker} accepted a broken certificate");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A second family, x1 + ... + xk + c = 2y (b = 2, U/g = (k^2 + 2k + 8)/8): step 8 for k = 0 mod 12 (g = 4), the pool,
/// the refutation core, the certificate and both checkers, with no per-k search first (this pool's top has a constant
/// equal to g, which once broke the meta file's first line); then the per-k steps and step 4 for k = 4..6; and a third,
/// with two colours and 3y, for k = 4 and 5.
#[test]
fn certifies_a_class_of_a_second_family() {
    if !ready() {
        return;
    }
    let Some(cxx) = ["clang++", "g++", "c++"]
        .into_iter()
        .find(|c| Command::new(c).arg("--version").output().is_ok_and(|r| r.status.success()))
    else {
        eprintln!("skipped: no C++ compiler for pool.cpp");
        return;
    };
    let dir = pinned::scratch("discover_b2");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let pool = dir.join("pool");
    let built = Command::new(cxx)
        .args(["-O2", "-std=c++17", "-o"])
        .arg(&pool)
        .arg(pinned::repo().join("tools/discover/pool.cpp"))
        .status()
        .unwrap();
    assert!(built.success());
    let out = dir.join("c0");
    let r = Command::new("python3")
        .arg(pinned::repo().join("tools/discover/allk.py"))
        .arg(&out)
        .args(["2", "12", "1,2,8", "8", "0:4:24"])
        .env("Y_SOLVER_BIN", bin())
        .env("Y_POOL", &pool)
        .env("SCHED", "0")
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&r.stdout).into_owned() + &String::from_utf8_lossy(&r.stderr);
    assert!(said.contains("IDENTITIES OK") && said.contains("second checker True | cdcl 20 | lrat_check True | rup True"), "{said}");
    assert!(said.contains("classes certified: k = 0 mod 12, k >= "), "{said}");
    let meta = std::fs::read_to_string(out.join("x0s0.core.meta")).unwrap();
    assert_eq!(meta.lines().next().unwrap().split_whitespace().count(), 10, "{}", meta.lines().next().unwrap());

    // the per-k steps on this family: k = 4 and 6 are proved with a finer g for the upper bound (4) than for the
    // lower bound (2), which step 4 once measured the lower bound's cells against
    let pk = dir.join("perk");
    let r = tool("discover.py", &["1", "2", "3", "--k", "4", "6", "--cmax", "8", "--M", "12", "--no-allk"], &pk);
    assert_eq!(r.0, Some(0), "{}", r.1);
    assert!(r.1.contains("per-k proved: [4, 6]") && r.1.contains("all checks pass"), "{}", r.1);

    // a third family, two colours, x1 + ... + xk + c = 3y: with c up to 80, k = 4 and 5 are found and proved (U/g = 7/9
    // with g = 9, and 8/9 with g = 18), which once failed: the period finder fitted a short period to the last points
    let p3 = dir.join("b3r2");
    let r = tool("discover.py", &["1", "3", "2", "--k", "4", "5", "--cmax", "20", "--M", "6", "--no-allk"], &p3);
    assert_eq!(r.0, Some(0), "{}", r.1);
    assert!(r.1.contains("per-k proved: [4, 5]") && r.1.contains("all checks pass"), "{}", r.1);
    assert!(holds(&p3.join("perk_results.json"), "[(x['g'], x['U']) for x in S] == [(9, 7), (18, 16)]"), "{}", r.1);
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------- the search in Y (tools/discover/rado_search.ysu, shrink.ysu), against trying every colouring ----------

/// What decides whether numbers of one colour hold a solution: a(x1 + ... + xk) + c = b y in whole numbers, or, for cells
/// of width 1/q, some reals in the cells with a(s1 + ... + sk) + 1 = b s0.
#[derive(Clone, Copy, Debug)]
enum Law {
    Whole { a: i64, b: i64, k: usize, c: i64 },
    Cells { a: i64, b: i64, k: usize, q: i64 },
}

impl Law {
    fn free(&self, class: &[i64]) -> bool {
        let k = match *self {
            Law::Whole { k, .. } | Law::Cells { k, .. } => k,
        };
        let mut sums = std::collections::BTreeSet::from([0i64]);
        for _ in 0..k {
            sums = sums.iter().flat_map(|s| class.iter().map(move |x| s + x)).collect();
        }
        !class.iter().any(|&y| {
            sums.iter().any(|&s| match *self {
                Law::Whole { a, b, c, .. } => a * s + c == b * y,
                Law::Cells { a, b, k, q } => a * s + q < b * (y + 1) && b * y < a * (s + k as i64) + q,
            })
        })
    }

    /// How many of lo, lo + 1, ..., hi can be coloured in order with every class free (depth first; a new colour is
    /// always the next one, which loses nothing).
    fn longest(&self, lo: i64, hi: i64, r: usize) -> usize {
        fn go(law: &Law, v: i64, hi: i64, r: usize, cls: &mut Vec<Vec<i64>>, best: &mut usize, n: usize) -> bool {
            *best = (*best).max(n);
            if v > hi {
                return true;
            }
            for c in 0..r {
                let fresh = cls[c].is_empty();
                cls[c].push(v);
                if law.free(&cls[c]) && go(law, v + 1, hi, r, cls, best, n + 1) {
                    return true;
                }
                cls[c].pop();
                if fresh {
                    break;
                }
            }
            false
        }
        let mut best = 0;
        go(self, lo, hi, r, &mut vec![Vec::new(); r], &mut best, 0);
        best
    }

    fn free_colouring(&self, lo: i64, digits: &str, r: usize) -> bool {
        (0..r).all(|q| {
            let class: Vec<i64> = digits.bytes().enumerate().filter(|(_, d)| (*d - b'0') as usize == q).map(|(i, _)| lo + i as i64).collect();
            self.free(&class)
        })
    }
}

/// Run a program of bin() with a last argument naming its output; the exit code and that output.
fn search(name: &str, args: &[String]) -> (Option<i32>, String) {
    let dir = pinned::scratch("discover_search");
    let o = dir.join("out");
    let r = Command::new(bin().join(name)).args(args).arg(&o).output().unwrap();
    let said = std::fs::read_to_string(&o).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);
    (r.status.code(), said)
}

fn nums(xs: &[i64]) -> Vec<String> {
    xs.iter().map(|x| x.to_string()).collect()
}

/// Whether some r-colouring of the numbers in `sets` leaves none of them in one colour, with the colours in `fixed`.
fn colourable(sets: &[Vec<i64>], r: usize, fixed: &[(i64, usize)]) -> bool {
    fn go(sets: &[Vec<i64>], vs: &[i64], r: usize, col: &mut std::collections::BTreeMap<i64, usize>, fixed: &[(i64, usize)]) -> bool {
        let Some((&v, rest)) = vs.split_first() else { return true };
        for q in 0..r {
            if fixed.iter().any(|&(x, p)| x == v && p != q) {
                continue;
            }
            col.insert(v, q);
            let ok = sets.iter().filter(|t| t.contains(&v)).all(|t| !t.iter().all(|x| col.get(x) == Some(&q)));
            if ok && go(sets, rest, r, col, fixed) {
                return true;
            }
            col.remove(&v);
        }
        false
    }
    let mut vs: Vec<i64> = sets.iter().flatten().copied().collect();
    vs.sort();
    vs.dedup();
    go(sets, &vs, r, &mut Default::default(), fixed)
}

/// rado_search's three commands against trying every colouring: the least N for 2 colours on 150 equations and for 3
/// colours on a few, every `inf` colouring checked mod m, every colouring it prints checked, every solution set it
/// uses a solution, and those sets alone leaving no colouring.
#[test]
fn the_search_in_y_agrees_with_trying_every_colouring() {
    let (mut finite, mut infinite, mut capped) = (0, 0, 0);
    let cap = 34;
    let mut families = vec![(1, 1, 2, 3, 0, 0, 14), (1, 2, 3, 3, 0, 2, 30)];
    for a in 1..=2 {
        for b in 1..=3 {
            for k in 2..=4 {
                families.push((a, b, k, 2, 0, 8, cap));
            }
        }
    }
    families.push((1, 4, 2, 2, -1, 3, cap));
    families.push((3, 4, 2, 2, 0, 8, cap));
    families.push((3, 5, 3, 2, 0, 8, cap));
    for (a, b, k, r, c0, c1, cap) in families {
        let (code, said) = search("rado_search", &[vec!["data".into()], nums(&[a, b, k, r, c0, c1, 6, cap, 0])].concat());
        assert_eq!(code, Some(0));
        let lines: Vec<&str> = said.lines().collect();
        assert_eq!(lines.len() as i64, c1 - c0 + 1, "{said}");
        for (i, l) in lines.iter().enumerate() {
            let c = c0 + i as i64;
            let w: Vec<&str> = l.split(' ').collect();
            assert_eq!(w[0], c.to_string());
            let what = format!("a = {a}, b = {b}, k = {k}, r = {r}, c = {c}: {l}");
            if w[1] == "inf" {
                // no solution mod m in one colour: then none in whole numbers
                infinite += 1;
                let m: i64 = w[2].parse().unwrap();
                assert_eq!(w[3].len() as i64, m, "{what}");
                for q in 0..r {
                    let cls: Vec<i64> = (0..m).filter(|&x| w[3].as_bytes()[x as usize] as i64 - 48 == q).collect();
                    let mut sums = std::collections::BTreeSet::from([0i64]);
                    for _ in 0..k {
                        sums = sums.iter().flat_map(|s| cls.iter().map(move |x| (s + x) % m)).collect();
                    }
                    assert!(!sums.iter().any(|s| cls.iter().any(|y| (a * s + c - b * y).rem_euclid(m) == 0)), "{what}");
                }
                continue;
            }
            let n = Law::Whole { a, b, k: k as usize, c }.longest(1, cap, r as usize) as i64;
            if n == cap {
                capped += 1;
                assert_eq!(w[1], "cap", "{what}");
            } else {
                finite += 1;
                assert_eq!(w[1], (n + 1).to_string(), "{what}");
            }
        }
    }
    assert!(finite > 60 && infinite > 30 && capped > 0, "{finite} {infinite} {capped}");

    // interval: Q(g, U) at the least U that has no colouring, one below it, and above it
    for (a, b, k, g, r) in [(1, 1, 2, 1, 3), (1, 2, 4, 4, 2), (1, 3, 3, 6, 2), (2, 1, 2, 1, 2), (1, 1, 5, 2, 2), (2, 3, 3, 3, 2)] {
        let law = Law::Whole { a, b, k: k as usize, c: g };
        let n = law.longest(0, 60, r as usize) as i64; // 0..n-1 has a colouring, 0..n none
        for u in [n - 1, n, n + 3] {
            let (code, said) = search("rado_search", &[vec!["interval".into()], nums(&[a, b, k, g, u, r, 0])].concat());
            assert_eq!(code, Some(0));
            let ls: Vec<&str> = said.lines().collect();
            let col = ls[1].strip_prefix("col ").unwrap();
            assert!(law.free_colouring(0, col, r as usize) && col.len() as i64 == n, "{a} {b} {k} {g} {u}: {said}");
            if u < n {
                assert_eq!((ls[0], ls.len()), ("sat", 2), "{said}");
                continue;
            }
            assert_eq!(ls[0], format!("unsat {}", n + 1), "{said}");
            let sets: Vec<Vec<i64>> = ls[2..].iter().map(|l| l.strip_prefix("set ").unwrap().split(' ').map(|x| x.parse().unwrap()).collect()).collect();
            for t in &sets {
                assert!(t.iter().all(|&x| 0 <= x && x <= n) && !law.free(t), "{t:?} holds no solution");
            }
            assert!(!colourable(&sets, r as usize, &[(0, 0)]), "the sets leave a colouring: {said}");
        }
    }

    // cells: a colouring of [0, n/q) exactly when there is one
    for (a, b, k, r, q) in [(1, 1, 2, 3, 1), (1, 2, 4, 2, 2), (1, 3, 3, 2, 3), (2, 3, 2, 2, 3), (1, 1, 3, 2, 2)] {
        let law = Law::Cells { a, b, k: k as usize, q };
        let n = law.longest(0, 60, r as usize) as i64;
        assert!(n < 60);
        let (_, said) = search("rado_search", &[vec!["cells".into()], nums(&[a, b, k, r, q, n, 0])].concat());
        let ls: Vec<&str> = said.lines().collect();
        assert_eq!(ls[0], "sat", "{a} {b} {k} {r} {q}: {said}");
        let col = ls[1].strip_prefix("col ").unwrap();
        assert!(col.len() as i64 == n && law.free_colouring(0, col, r as usize), "{said}");
        let (_, said) = search("rado_search", &[vec!["cells".into()], nums(&[a, b, k, r, q, n + 2, 0])].concat());
        assert_eq!(said.lines().next(), Some(format!("unsat {}", n + 1).as_str()), "{said}");
    }

    // a limit is said; wrong usage is refused
    let (_, said) = search("rado_search", &[vec!["data".into()], nums(&[1, 1, 2, 4, 0, 0, 6, 60, 50])].concat());
    assert_eq!(said, "0 limit\n");
    for bad in ["data 1 1 2 3 0 0 6 60", "data 0 1 2 3 0 0 6 60 0", "data 1 1 2 11 0 0 6 60 0", "data 1 1 2 x 0 0 6 60 0", "cells 1 1 2 3 1 0 0", "other 1 1 2 3 0 0 6 60 0"] {
        let (code, _) = search("rado_search", &bad.split(' ').map(String::from).collect::<Vec<_>>());
        assert_eq!(code, Some(2), "{bad}");
    }
}

/// shrink.ysu on the 49 or so solution sets of Q(1, 13) with three colours: what it keeps still leaves no colouring, and
/// leaving out any one set does; an input with a colouring and malformed ones are refused.
#[test]
fn shrink_keeps_a_minimal_set_of_solutions() {
    let (_, said) = search("rado_search", &[vec!["interval".into()], nums(&[1, 1, 2, 1, 13, 3, 0])].concat());
    let mut sets: Vec<Vec<i64>> = said.lines().skip(2).map(|l| l[4..].split(' ').map(|x| x.parse().unwrap()).collect()).collect();
    sets.iter_mut().for_each(|t| t.sort());
    sets.sort();
    sets.dedup();
    let dir = pinned::scratch("discover_shrink");
    let write = |sets: &[Vec<i64>]| {
        let mut t = format!("14 3 {} 0 1\n", sets.len());
        for s in sets {
            t.push_str(&format!("{} {}\n", s.len(), nums(s).join(" ")));
        }
        let f = dir.join("in");
        std::fs::write(&f, t).unwrap();
        f.to_str().unwrap().to_string()
    };
    let fixed = [(0, 0), (1, 1)];
    let (code, said) = search("shrink", &[write(&sets)]);
    assert_eq!(code, Some(0));
    let kept: Vec<Vec<i64>> = said.lines().map(|l| sets[l.parse::<usize>().unwrap()].clone()).collect();
    assert!(kept.len() < sets.len() && !colourable(&kept, 3, &fixed), "{kept:?}");
    for i in 0..kept.len() {
        let mut fewer = kept.clone();
        let t = fewer.remove(i);
        // {0, 1} says only what the two fixed colours already say, so it is never needed
        assert_ne!(t, [0, 1]);
        assert!(colourable(&fewer, 3, &fixed), "{t:?} is not needed");
    }
    // one set fewer leaves a colouring
    let mut fewer = kept.clone();
    fewer.pop();
    assert_eq!(search("shrink", &[write(&fewer)]).0, Some(1));
    for bad in ["", "2 3 1 0 1\n3 0 1\n", "2 3 1 0 1\n2 0 5\n", "2 3 2 0 1\n2 0 1\n", "2 3 1 0 1\n2 0 -1\n", "2 3 1 0 9\n2 0 1\n"] {
        let f = dir.join("bad");
        std::fs::write(&f, bad).unwrap();
        assert_eq!(search("shrink", &[f.to_str().unwrap().to_string()]).0, Some(1), "{bad:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The lower bound's colourings of the reals [0, V): the cells miss one whose cuts need another denominator, and
/// `long_pieces` finds it. Each colouring must also give one of whole numbers with no solution in one colour, a
/// different check; one cell of another colour must be refused; and where V is too long none may be found.
#[test]
fn colourings_of_the_reals_that_the_cells_miss() {
    if !ready() {
        return;
    }
    let script = r#"
import sys; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
import rado; rado.YBIN = sys.argv[2]
from fractions import Fraction as F
def sound(x, b, k, r, V):                               # colour 1 + t*u by u, t the first multiple of 2q above b - k
    q = x['q']; t = next(t for t in range(2 * q, 10**6, 2 * q) if t >= k - b); N = int(t * V)
    col = {n: x['cells'][(n - 1) * q // t] for n in range(1, N + 1)}
    return not rado.violations_all(col, 1, b, k, t - k + b, 1, N, r)
two = lambda b, k: F(k + b, b * b)
three = lambda b, k: F(k * k + b * k + 2 * b * b, b ** 3)
for r, b, k, V in [(3, 5, 29, three(5, 29))] + [(2, b, k, two(b, k)) for b, k in ((14, 35), (15, 10), (15, 35), (16, 48))]:
    assert not rado.cell_colouring(1, b, k, r, V, [q for q in range(1, 7) if (q * V).denominator == 1])['ok']
    x = rado.real_colouring(1, b, k, r, V); assert x['ok'] and 'pieces' in x and sound(x, b, k, r, V), (r, b, k)
    n = len(x['cells']); assert n == x['q'] * V and max(x['cells']) < r
    i = next(i for i in range(1, n) if x['cells'][i] != x['cells'][0]); bad = dict(enumerate(x['cells'])); bad[i] = x['cells'][0]
    assert not rado.check_cells(bad, 1, b, k, r, x['q'], n), ('spoiled', r, b, k)
    assert not rado.long_pieces(1, b, k, r, V + F(1, 1000)), ('too long', r, b, k)
for r, k, pieces in ((2, 4, 3), (3, 3, 7), (3, 5, 7), (4, 3, 15)):       # b = 1: V = ((k + 1)^r - 1)/k
    V = F((k + 1) ** r - 1, k); f = rado.long_pieces(1, 1, k, r, V); assert f and len(f[1]) == pieces, (r, k, f)
    assert not rado.long_pieces(1, 1, k, r, V + 1, tries=500)
print('ok')
"#;
    let r = Command::new("python3")
        .args(["-c", script])
        .arg(pinned::repo().join("tools/discover"))
        .arg(bin())
        .output()
        .unwrap();
    assert!(r.status.success(), "{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr));
}

/// The engine's own checks of what the search found (a clause is a solution, a
/// colouring of numbers or of cells has none in one colour), against trying every multiset.
#[test]
fn the_checks_of_the_search_agree_with_trying_every_multiset() {
    if !ready() {
        return;
    }
    let script = pinned::repo().join("solver/check/engine_search_2026-12-25/checks.py");
    let r = Command::new("python3").arg(script).output().unwrap();
    let said = String::from_utf8_lossy(&r.stdout).into_owned() + &String::from_utf8_lossy(&r.stderr);
    assert!(r.status.success() && said.matches("all as by trying every multiset").count() == 3, "{said}");
}

/// The search is not trusted: with a rado_search that gives consistent wrong numbers (U one too high, so every value of
/// one k fits a wrong law), the engine proves nothing for that k; and `--search both`, where python-sat is installed,
/// agrees on the true search and stops at the lying one.
#[test]
fn a_lying_search_proves_nothing() {
    if !ready() {
        return;
    }
    let dir = pinned::scratch("discover_liar");
    let liar = dir.join("bin");
    std::fs::create_dir_all(&liar).unwrap();
    for p in ["cdcl", "lrat_check", "shrink"] {
        std::os::unix::fs::symlink(bin().join(p), liar.join(p)).unwrap();
    }
    // R = 1 + t U / g with t = k - 1 + c and, for k = 2, U/g = 13: the liar says 14
    let text = format!(
        "#!/bin/sh\nfor o; do :; done\n{} \"$@\" || exit $?\nif [ \"$1 $4\" = \"data 2\" ]; then awk '{{ if ($2 ~ /^[0-9]+$/) $2 += 1 + $1; print }}' \"$o\" > \"$o.t\" && mv \"$o.t\" \"$o\"; fi\n",
        bin().join("rado_search").display()
    );
    let f = liar.join("rado_search");
    std::fs::write(&f, text).unwrap();
    std::fs::set_permissions(&f, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    let go = |bin: &Path, out: &str, more: &[&str]| {
        let r = Command::new("python3")
            .arg(pinned::repo().join("tools/discover/discover.py"))
            .args(["1", "1", "3", "--k", "2", "3", "--cmax", "4", "--no-allk", "--out"])
            .arg(dir.join(out))
            .arg("--bin")
            .arg(bin)
            .args(more)
            .output()
            .unwrap();
        (r.status.code(), String::from_utf8_lossy(&r.stdout).into_owned() + &String::from_utf8_lossy(&r.stderr))
    };
    let r = go(&liar, "lied", &[]);
    assert!(r.0 == Some(0) && r.1.contains("guess g=1 U=14") && r.1.contains("per-k proved: [3]; not proved: [2]"), "{}", r.1);
    let r = go(bin(), "true", &[]);
    assert!(r.0 == Some(0) && r.1.contains("guess g=1 U=13") && r.1.contains("per-k proved: [2, 3]"), "{}", r.1);

    let pysat = Command::new("python3").args(["-c", "import pysat"]).output().is_ok_and(|r| r.status.success());
    if !pysat {
        eprintln!("skipped: --search python and both need python-sat (pip install python-sat)");
        return;
    }
    for how in ["python", "both"] {
        let r = go(bin(), how, &["--search", how]);
        assert!(r.0 == Some(0) && r.1.contains("per-k proved: [2, 3]"), "{how}: {}", r.1);
    }
    let r = go(&liar, "caught", &["--search", "both"]);
    assert!(r.0 == Some(1) && r.1.contains("the two searches differ on R at k = 2, c = 0: rado_search says 15, rado_pysat.py says 14"), "{}", r.1);
    let _ = std::fs::remove_dir_all(&dir);
}

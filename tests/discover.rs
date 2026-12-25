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

/// cdcl, lrat_check, cube and stitch (for solver/cnc.py), built by the compiler under test.
fn bin() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = pinned::pinned_scratch("discover_bin", pinned::SM_PINNED);
        std::thread::scope(|s| {
            for name in ["cdcl", "lrat_check", "cube", "stitch"] {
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

/// python3 with python-sat, which the search needs; without it the tests say so and stop.
fn ready() -> bool {
    let ok = Command::new("python3").args(["-c", "import pysat"]).output().is_ok_and(|r| r.status.success());
    if !ok {
        eprintln!("skipped: needs python3 with python-sat (pip install python-sat)");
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
/// is refused. No search is run, so this needs no python-sat.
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

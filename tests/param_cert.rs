//! Parametric certificates (`tools/param/`): one small SAT refutation that
//! proves a statement for infinitely many values of a parameter.
//!
//! The statement:
//! for k = k0 + k1*j and every j >= j0, every 3-colouring of [0, g(k^2+3k+3)]
//! has a monochromatic solution of u1 + ... + uk + g = u0. Each certificate in
//! `tools/param/certs/` lists polynomials in j and polynomial solutions.
//! `tools/param/check_cert.py` checks, with exact integers, that every element
//! stays in range for all j >= j0 and that every solution is an identity with
//! nonnegative multiplicities summing to k, and writes the CNF "3-colour the
//! elements, no monochromatic listed solution". This test asks:
//!
//! - does every certificate pass, and does `cdcl` refute its CNF with an LRAT
//!   proof that `lrat_check` verifies?
//! - do the seven certificates cover every k >= 2?
//! - is each broken certificate refused, or does it leave a CNF that `cdcl`
//!   satisfies (so that no refutation exists)?
//!
//! Needs python3.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[path = "common/pinned.rs"]
mod pinned;

const CERTS: [&str; 7] = ["k02", "class0", "class1", "class2", "class3", "class4", "class5"];

fn build(name: &str) -> PathBuf {
    let dir = pinned::pinned_scratch(name, pinned::SM_PINNED);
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

fn cdcl() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| build("cdcl"))
}

fn lrat_check() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| build("lrat_check"))
}

fn cert_path(name: &str) -> PathBuf {
    pinned::repo().join(format!("tools/param/certs/{name}.json"))
}

/// Runs check_cert.py: Ok(CNF path) when the identities and ranges hold.
fn check_cert(cert: &Path, dir: &Path) -> Result<PathBuf, String> {
    let cnf = dir.join("f.cnf");
    let out = Command::new("python3")
        .arg("-I")
        .arg(pinned::repo().join("tools/param/check_cert.py"))
        .arg(cert)
        .arg(&cnf)
        .output()
        .expect("run python3");
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    if out.status.success() {
        assert!(text.starts_with("IDENTITIES OK"), "exit 0 without the verdict: {text}");
        Ok(cnf)
    } else {
        assert!(text.starts_with("REFUSED"), "a failure that is not a refusal: {text}");
        Err(text)
    }
}

/// cdcl's exit code (10 SAT, 20 UNSAT) and the proof path.
fn solve(cnf: &Path, dir: &Path) -> (i32, PathBuf) {
    let proof = dir.join("p.lrat");
    let st = Command::new(cdcl()).arg(cnf).arg(&proof).output().expect("run cdcl");
    (st.status.code().unwrap_or(-1), proof)
}

fn verified(cnf: &Path, proof: &Path) -> bool {
    let out = Command::new(lrat_check()).arg(cnf).arg(proof).output().expect("run lrat_check");
    let text = String::from_utf8_lossy(&out.stdout);
    let ok = text.lines().any(|l| l.trim() == "s VERIFIED");
    assert_eq!(ok, out.status.success(), "verdict and exit code disagree: {text}");
    ok
}

#[test]
fn every_certificate_checks() {
    for name in CERTS {
        let dir = pinned::scratch(&format!("param_{name}"));
        let cnf = check_cert(&cert_path(name), &dir).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (code, proof) = solve(&cnf, &dir);
        assert_eq!(code, 20, "{name}: cdcl did not refute the CNF");
        assert!(verified(&cnf, &proof), "{name}: lrat_check refused cdcl's proof");
    }
}

/// (k0, k1, j0) of a certificate, read without a JSON library: the header
/// fields are written as `"k": [k0, k1]` and `"j0": n`.
fn header(name: &str) -> (i64, i64, i64) {
    let text = std::fs::read_to_string(cert_path(name)).unwrap();
    let after = |key: &str| -> &str {
        let at = text.find(key).unwrap_or_else(|| panic!("{name}: no {key}"));
        &text[at + key.len()..]
    };
    let ks: String = after("\"k\": [").chars().take_while(|c| *c != ']').collect();
    let ks: Vec<i64> = ks.split(',').map(|s| s.trim().parse().unwrap()).collect();
    let j0: String = after("\"j0\": ").chars().take_while(|c| c.is_ascii_digit()).collect();
    (ks[0], ks[1], j0.parse().unwrap())
}

#[test]
fn the_certificates_cover_every_k() {
    let heads: Vec<_> = CERTS.iter().map(|n| header(n)).collect();
    for k in 2..2000i64 {
        let covered = heads.iter().any(|&(k0, k1, j0)| {
            if k1 == 0 {
                k == k0
            } else {
                k >= k0 + k1 * j0 && (k - k0) % k1 == 0
            }
        });
        assert!(covered, "no certificate covers k = {k}");
    }
}

/// Edits the certificate's JSON text and expects a refusal or a satisfiable CNF.
fn broken(name: &str, what: &str, edit: impl Fn(&str) -> String) {
    let dir = pinned::scratch(&format!("param_broken_{name}"));
    let text = std::fs::read_to_string(cert_path(name)).unwrap();
    let bad = edit(&text);
    assert_ne!(bad, text, "{what}: the edit changed nothing");
    let p = dir.join("bad.json");
    std::fs::write(&p, bad).unwrap();
    match check_cert(&p, &dir) {
        Err(_) => {}
        Ok(cnf) => {
            let (code, _) = solve(&cnf, &dir);
            assert_eq!(code, 10, "{what}: accepted and still refutable, so the edit was not a fault");
        }
    }
}

#[test]
fn broken_certificates_are_refused() {
    // the range is claimed from j = 0, where k = 0
    broken("class0", "j0 = 0", |t| t.replacen("\"j0\": 1", "\"j0\": 0", 1));
    // g changed: no solution is an identity any more
    broken("class0", "g changed", |t| t.replacen("\"g\": 1", "\"g\": 2", 1));
    // the k = 2 certificate claimed for k = 3
    broken("k02", "k changed", |t| t.replacen("\"k\": [2, 0]", "\"k\": [3, 0]", 1));
    // one element moved by 1 in its constant term
    broken("class3", "element moved", |t| {
        let at = t.find("\"elements\": [[").unwrap() + 14;
        let end = at + t[at..].find(',').unwrap();
        let v: i64 = t[at..end].trim().parse().unwrap();
        format!("{}{}{}", &t[..at], v + 1, &t[end..])
    });
    // one solution dropped (the first one listed)
    broken("class0", "solution dropped", |t| {
        let at = t.find("\"solutions\": [").unwrap() + 14;
        let end = at + t[at..].find("}, ").unwrap() + 3;
        format!("{}{}", &t[..at], &t[end..])
    });
}

#[test]
fn the_formula_gives_the_known_values() {
    // R(k,c) = 1 + (k-1+c)(k^2+3k+3)
    let r = |k: i64, c: i64| 1 + (k - 1 + c) * (k * k + 3 * k + 3);
    for c in 0..50 {
        assert_eq!(r(2, c), 13 * c + 14, "Schaal 1995, k = 2");
    }
    for k in 2..50 {
        assert_eq!(r(k, 0), k * k * k + 2 * k * k - 2, "c = 0");
    }
    assert_eq!(r(5, 2), 259, "Adhikari et al., Discrete Math. 2017");
}

//! The Rado numbers of `docs/rado_numbers.md`: the files in `solver/check/rado_2026-12-25/` still check, and a changed
//! one does not.
//!
//! Every tenth class certificate, the one-k cases of one family, and the four-colour lower bounds; the scripts there run
//! all of it, and `tools/rado_lean/build.py` the Lean theorems (Lean and several GB of memory, so not here). Trusted, and
//! so what the faults are aimed at: `tools/param/check_cert.py` and `check_cert_b.py` with two colours, and the engine's
//! check that a clause is a solution.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[path = "common/pinned.rs"]
mod pinned;

/// `cdcl`, `lrat_check` and `rado_search`, built once by the compiler under test.
fn bin() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = pinned::pinned_scratch("rado_results_bin", pinned::SM_PINNED);
        pinned::copy_fixture(&dir, "solver/incsat.ysu");
        for n in ["solver/cdcl", "solver/lrat_check", "tools/discover/rado_search"] {
            let src = pinned::copy_fixture(&dir, &format!("{n}.ysu"));
            let exe = src.with_extension("");
            let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(&src).arg("-o").arg(&exe).current_dir(&dir).output().expect("run Y");
            assert!(exe.exists(), "{n} did not build:\n{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        }
        dir
    })
}

fn here() -> PathBuf {
    pinned::repo().join("solver/check/rado_2026-12-25")
}

fn python3() -> bool {
    let ok = Command::new("python3").arg("--version").output().is_ok_and(|r| r.status.success());
    if !ok {
        eprintln!("skipped: needs python3");
    }
    ok
}

fn recheck(args: &[&str]) -> (bool, String) {
    let r = Command::new("python3").arg(here().join("recheck.py")).args(args).arg("--bin").arg(bin()).output().unwrap();
    (r.status.success(), String::from_utf8_lossy(&r.stdout).into_owned() + &String::from_utf8_lossy(&r.stderr))
}

#[test]
fn class_certificates_with_two_colours_check_and_changed_ones_do_not() {
    if !python3() {
        return;
    }
    let (ok, said) = recheck(&["certificates", "--every", "10"]);
    assert!(ok && said.contains("20 of 20 pass"), "{said}");
    let line = std::fs::read_to_string(here().join("two_colour_certificates.jsonl")).unwrap().lines().next().unwrap().to_string();
    let f = pinned::scratch("rado_results_faults").join("one.jsonl");
    // b = 2, even k: U/g = (k + 2)/4, five elements, five solutions
    for (what, from, to) in [
        ("a smaller bound", "\"top\": [2, 1]", "\"top\": [1, 1]"),
        ("another g", "\"g\": 4", "\"g\": 2"),
        ("a class from an earlier k", "\"j0\": 1", "\"j0\": -1"),
        ("three colours", "\"colours\": 2", "\"colours\": 3"),
    ] {
        assert!(line.contains(from), "{what}: {line}");
        std::fs::write(&f, line.replacen(from, to, 1)).unwrap();
        let (ok, said) = recheck(&["certificates", "--file", f.to_str().unwrap()]);
        assert!(!ok && said.contains("0 of 1 pass"), "{what}: {said}");
    }
}

#[test]
fn one_k_at_a_time_and_no_smaller_g() {
    if !python3() {
        return;
    }
    let (ok, said) = recheck(&["pairs", "--only", "2", "4"]);
    assert!(ok && said.contains("39 of 39 pass"), "{said}");
    let (ok, said) = recheck(&["pairs", "--only", "3", "6"]);
    assert!(ok && said.contains("5 of 5 pass"), "{said}");
    // the formula with a g that is too small, and at a pair below k = b^2 where it fails
    let f = pinned::scratch("rado_results_pairs").join("pairs.txt");
    std::fs::write(&f, "3 3 11 27\n3 3 8 27\n2 4 28 4\n").unwrap();
    let (ok, said) = recheck(&["pairs", "--file", f.to_str().unwrap()]);
    assert!(!ok && said.contains("0 of 3 pass"), "{said}");
}

/// The lower bound alone: the unit cells of the four-colour colouring, and that one more cell cannot be added.
#[test]
fn four_colour_lower_bounds() {
    if !python3() {
        return;
    }
    let script = "
import sys; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1])
import rado
for k in (3, 4, 5, 6, 8):
    cells = [0]
    for colour in (1, 2, 3): cells = cells + [colour] * ((k - 1) * len(cells) + 1) + cells
    U = ((k + 1) ** 4 - 1) // k; assert len(cells) == U and rado.check_cells(dict(enumerate(cells)), 1, 1, k, 4, 1, U), k
    for q in range(4): assert not rado.check_cells(dict(enumerate(cells + [q])), 1, 1, k, 4, 1, U + 1), (k, q)
print('ok')
";
    let r = Command::new("python3").args(["-c", script]).arg(pinned::repo().join("tools/discover")).output().unwrap();
    assert!(r.status.success(), "{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr));
}

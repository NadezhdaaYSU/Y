//! `--emit-ptx` writes a certificate beside `exact_pv`'s PTX, and it cannot be
//! forged past `tools/ptx_coq/check_certificate.py`.
//!
//! `proofs/ExactPvPtxLaunch.v` proves that the PTX in `proofs/ExactPvPtx.v`
//! gives the source's sums on every launch that meets its contract. What a
//! user has is a `.ptx` file. These tests are about the step between:
//!
//! 1. A compile of the proved kernel writes the certificate, for sm_89 and for
//!    another target, and the checker accepts it for the file written.
//! 2. A kernel named `exact_pv` that is not the proved one gets no certificate
//!    and a line saying why: two source changes that give wrong sums, and a
//!    compile with debug info, whose text the proof's reader refuses. Other
//!    kernels get neither.
//! 3. The checker refuses a certificate that does not fit the PTX file, and
//!    certificates forged for a wrong kernel in the ways Coq alone would let
//!    through: a weaker theorem under the same name, an admitted step, a
//!    contract of its own that nothing meets, and the right body under a header
//!    that declares `P` and `V` the other way round.
//! 4. The hash the checked launchers compare a PTX with
//!    (`tools/ptxas_tval/exact_pv_subject.sha256`) is the proved text's. That
//!    is what makes the launchers run the kernel the theorem is about.
//! 5. The proof does not go through for a kernel that does something else, nor
//!    with a condition of the contract dropped: a few of the breaks
//!    `tools/ptx_coq/proof_breaks.py` makes, with two harmless changes that it
//!    must still prove. All of them are in the record,
//!    `docs/verification/exact_pv_all_inputs_2026-12-22/`.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

fn repo() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn source() -> String {
    std::fs::read_to_string(repo().join("tests/exact_pv.ysu")).expect("tests/exact_pv.ysu")
}

struct Compile {
    dir: PathBuf,
    out: String,
}

impl Compile {
    fn ptx(&self) -> String {
        std::fs::read_to_string(self.dir.join("exact_pv.ptx")).expect("the .ptx")
    }
    fn certificate(&self) -> Option<String> {
        std::fs::read_to_string(self.dir.join("exact_pv_certificate.v")).ok()
    }
}

impl Drop for Compile {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Compile `text` as `exact_pv.ysu` in its own directory.
fn compile(tag: &str, sm: &str, text: &str, args: &[&str], quiet: bool) -> Compile {
    let dir = pinned::pinned_scratch(&format!("pv_cert_{tag}"), sm);
    std::fs::write(dir.join("exact_pv.ysu"), text).expect("write the source");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_Y"));
    cmd.args(["exact_pv.ysu", "--emit-ptx"]).args(args).current_dir(&dir);
    if quiet {
        cmd.env("Y_NO_CERTIFICATE", "1");
    } else {
        cmd.env_remove("Y_NO_CERTIFICATE");
    }
    let out = cmd.output().expect("run Y");
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "{tag} did not compile:\n{said}");
    // The PTX itself is printed too; keep what the compiler says about it.
    let out = said.split("======= GENERATED PTX BLOB").next().unwrap_or("").to_string();
    Compile { dir, out }
}

fn have_coqc() -> bool {
    let found = Command::new("coqc").arg("--version").output().is_ok_and(|o| o.status.success());
    verification::prerequisite_available(found, "coqc on PATH")
}

/// The proofs, compiled once for this test binary by the checker's own code.
fn compiled() -> &'static PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = pinned::scratch("pv_cert_proofs");
        let out = Command::new("python3")
            .args(["-c", "import shutil, sys\nfrom pathlib import Path\n\
                sys.path.insert(0, sys.argv[1])\nimport check_certificate as c\n\
                proofs, out = Path(sys.argv[2]), Path(sys.argv[3])\n\
                needs = c.closure(proofs, c.ROOT)\n\
                [shutil.copy(proofs / f'{n}.v', out) for n in needs]\n\
                c.compile_all(out, needs)\nprint(len(needs))"])
            .arg(repo().join("tools/ptx_coq"))
            .arg(repo().join("proofs"))
            .arg(&dir)
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output()
            .expect("run python3");
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        let n: usize = String::from_utf8_lossy(&out.stdout).trim().parse().expect("a count");
        assert!(n >= 8, "the capstone requires only {n} proofs; the scan of `Require` lost some");
        dir
    })
}

/// The checker's verdict on `cert` for `ptx`: `Ok` or what it refused with.
fn verdict(tag: &str, name: &str, cert: &str, ptx: &str) -> Result<(), String> {
    let dir = pinned::scratch(&format!("pv_cert_check_{tag}"));
    std::fs::write(dir.join(format!("{name}.v")), cert).expect("write the certificate");
    std::fs::write(dir.join("k.ptx"), ptx).expect("write the PTX");
    let out = Command::new("python3")
        .arg(repo().join("tools/ptx_coq/check_certificate.py"))
        .arg(dir.join(format!("{name}.v")))
        .arg(dir.join("k.ptx"))
        .arg("--compiled")
        .arg(compiled())
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("run the checker");
    let _ = std::fs::remove_dir_all(&dir);
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    let why = String::from_utf8_lossy(&out.stderr).into_owned();
    match out.status.code() {
        Some(0) if said.starts_with("ACCEPTED: ") => Ok(()),
        Some(1) if why.starts_with("REFUSED: ") => Err(why),
        _ => panic!("{tag}: the checker neither accepted nor refused:\n{said}{why}"),
    }
}

fn change(text: &str, find: &str, with: &str) -> String {
    assert!(text.contains(find), "`{find}` is not in the text this test changes");
    text.replacen(find, with, 1)
}

#[test]
fn a_compile_of_the_proved_kernel_writes_a_certificate_the_checker_accepts() {
    let sm89 = compile("sm89", pinned::SM_FP8, &source(), &[], false);
    let sm80 = compile("sm80", pinned::SM_PINNED, &source(), &[], false);
    assert!(sm89.ptx().contains(".target sm_89") && sm80.ptx().contains(".target sm_80"));
    for (tag, c) in [("sm89", &sm89), ("sm80", &sm80)] {
        let cert = c.certificate().unwrap_or_else(|| panic!("{tag}: no certificate:\n{}", c.out));
        assert!(c.out.contains("-> Certificate: exact_pv_certificate.v"), "{}", c.out);
        assert_eq!(
            y::ptx_coq::text_literal(&cert, "emitted").as_deref(),
            Some(c.ptx().as_str()),
            "{tag}: the certificate does not hold the PTX that was written"
        );
        for needle in [
            "Theorem emitted_params_are_the_proved_ones : k_params emitted = k_params exact_pv.",
            "Theorem emitted_body_is_the_proved_one : k_body emitted = k_body exact_pv.",
            "Theorem this_ptx_computes_the_source_sums : forall L, contract L ->",
            "Print Assumptions this_ptx_computes_the_source_sums.",
        ] {
            assert!(cert.contains(needle), "{tag}: the certificate has no `{needle}`");
        }
    }
    if !have_coqc() {
        return;
    }
    std::thread::scope(|s| {
        for (tag, c) in [("sm89", &sm89), ("sm80", &sm80)] {
            s.spawn(move || {
                verdict(tag, "exact_pv_certificate", &c.certificate().unwrap(), &c.ptx())
                    .unwrap_or_else(|why| panic!("{tag}: {why}"))
            });
        }
    });
}

#[test]
fn a_kernel_that_is_not_the_proved_one_gets_no_certificate_and_a_reason() {
    let src = source();
    // Two bugs that give wrong sums, and one line that changes no answer but
    // is not the proved text either.
    let late = change(&src, "for t in 0..T", "for t in 1..T");
    let column = change(&src, "(vrow + t) * D + d,", "(vrow + t) * D,");
    let swapped = change(&src, "acc + pv * vv", "acc + vv * pv");
    for (tag, text) in [("late", &late), ("column", &column), ("swapped", &swapped)] {
        let c = compile(tag, pinned::SM_FP8, text, &[], false);
        assert!(c.certificate().is_none(), "{tag}: a certificate for a kernel that is not proved");
        assert!(
            c.out.contains("-> No certificate for `exact_pv`: its body is not the one"),
            "{tag}: no reason given:\n{}",
            c.out
        );
    }
    // Debug information: the same instructions, in text the reader refuses.
    let g = compile("debug", pinned::SM_FP8, &src, &["-g"], false);
    assert!(g.certificate().is_none());
    assert!(g.out.contains("-> No certificate for `exact_pv`: the PTX is outside"), "{}", g.out);
    // Asked not to: nothing written, and it says so.
    let q = compile("quiet", pinned::SM_FP8, &src, &[], true);
    assert!(q.certificate().is_none());
    assert!(q.out.contains("exact_pv certificate suppressed by Y_NO_CERTIFICATE"), "{}", q.out);
    // Another kernel: no certificate, and no line about one.
    let other = compile("other", pinned::SM_FP8, &change(&late, "kernel exact_pv(", "kernel pv("), &[], false);
    assert!(other.certificate().is_none());
    assert!(!other.out.contains("ertificate"), "{}", other.out);
}

#[test]
fn the_checker_refuses_a_certificate_that_does_not_fit_and_forged_ones() {
    if !have_coqc() {
        return;
    }
    let good = compile("forge", pinned::SM_FP8, &source(), &[], false);
    let (ptx, cert) = (good.ptx(), good.certificate().expect("a certificate"));

    // A wrong kernel: the V index loses `+ d`, so every column is column 0.
    // `term` and `text` make a certificate that says so consistently.
    let bad_line = ("add.s32 %r25, %r24, %r8;", "add.s32 %r25, %r24, %r13;");
    let bad_term = ("(Add32 S32 25 (Reg32 24) (Reg32 8))", "(Add32 S32 25 (Reg32 24) (Reg32 13))");
    let bad_ptx = change(&ptx, bad_line.0, bad_line.1);
    let forged = change(&change(&cert, bad_line.0, bad_line.1), bad_term.0, bad_term.1);
    let theorem = {
        let a = cert.find("Theorem this_ptx_computes_the_source_sums").unwrap();
        let b = cert[a..].find("\n\nPrint Assumptions").unwrap();
        &cert[a..a + b]
    };
    let body_proof = "Theorem emitted_body_is_the_proved_one : k_body emitted = k_body exact_pv.\nProof. reflexivity. Qed.";
    let admitted = change(&forged, body_proof, &body_proof.replace("Proof. reflexivity. Qed.", "Admitted."));

    // `P` and `V` declared the other way round: the same body, and a driver,
    // which fills parameters by position, would hand it each for the other.
    let exchange = |text: &str, a: &str, b: &str| {
        change(&change(&change(text, a, "@@"), b, a), "@@", b)
    };
    let (p, v) = (".param .u64 P_0,", ".param .u64 V_1,");
    let swapped_ptx = exchange(&ptx, p, v);
    let swapped = exchange(&exchange(&cert, p, v), "(PU64, \"P_0\")", "(PU64, \"V_1\")");
    let params_proof = "Theorem emitted_params_are_the_proved_ones : k_params emitted = k_params exact_pv.\nProof. reflexivity. Qed.";
    let swapped_admitted = change(&swapped, params_proof, &params_proof.replace("Proof. reflexivity. Qed.", "Admitted."));

    let name = "exact_pv_certificate";
    let cases: Vec<(&str, &str, String, String, &str)> = vec![
        // The PTX file is not the certificate's.
        ("one_register", name, cert.clone(), bad_ptx.clone(), "the_check.v"),
        ("one_comment", name, cert.clone(), change(&ptx, "// for t in", "// For t in"), "the_check.v"),
        ("one_line_feed", name, cert.clone(), format!("{ptx}\n"), "the_check.v"),
        // The certificate is not consistent.
        ("term_only", name, change(&cert, bad_term.0, bad_term.1), ptx.clone(), "exact_pv_certificate.v"),
        ("text_only", name, change(&cert, bad_line.0, bad_line.1), bad_ptx.clone(), "exact_pv_certificate.v"),
        // Consistent, about the wrong kernel.
        ("wrong_kernel", name, forged.clone(), bad_ptx.clone(), "exact_pv_certificate.v"),
        ("parameters_swapped", name, swapped.clone(), swapped_ptx.clone(), "exact_pv_certificate.v"),
        // Forged so that `coqc` accepts the certificate alone.
        ("admitted", name, admitted, bad_ptx.clone(), "are closed"),
        ("swapped_admitted", name, swapped_admitted, swapped_ptx.clone(), "are closed"),
        ("weaker_theorem", name,
            change(&change(&forged, body_proof, ""), theorem,
                "Theorem this_ptx_computes_the_source_sums : True.\nProof. exact I. Qed.")
                .replace("Print Assumptions emitted_body_is_the_proved_one.\n", ""),
            bad_ptx.clone(), "the_check.v"),
        ("own_contract", name,
            change(&change(&forged, body_proof, "Definition contract (L : launch) := False."), theorem,
                &format!("{}\nProof. intros L []. Qed.", theorem.split("\nProof.").next().unwrap()))
                .replace("Print Assumptions emitted_body_is_the_proved_one.\n", ""),
            bad_ptx.clone(), "the_check.v"),
        // A certificate that would replace one of the proofs.
        ("proof_name", "ExactPvPtxLaunch", cert.clone(), ptx.clone(), "has the name of a proof"),
        // Bytes the reader never accepts.
        ("not_ascii", name, cert.clone(), change(&ptx, "// for t", "// für t"), "holds byte"),
    ];
    let compiled_once = compiled();
    assert!(compiled_once.is_dir());
    let refused: usize = std::thread::scope(|s| {
        let jobs: Vec<_> = cases
            .iter()
            .map(|(tag, name, cert, ptx, why)| {
                s.spawn(move || match verdict(tag, name, cert, ptx) {
                    Ok(()) => panic!("{tag}: the checker accepted it"),
                    Err(e) => assert!(e.contains(why), "{tag}: refused, but not for `{why}`:\n{e}"),
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().map(|_| 1).unwrap_or_else(|p| std::panic::resume_unwind(p))).sum()
    });
    assert_eq!(refused, cases.len());
    // The control: what each case starts from is accepted.
    verdict("control", name, &cert, &ptx).expect("the untouched certificate");
}

/// The checked launchers refuse a PTX whose hash, comments and spacing aside,
/// is not the pinned one. Here: the pin is the hash of the text the theorem's
/// kernel prints back to, so what passes the launchers is what is proved.
#[test]
fn the_launchers_pin_is_the_hash_of_the_proved_text() {
    let proof = std::fs::read_to_string(repo().join("proofs/ExactPvPtx.v")).expect("the proof");
    let text = y::ptx_coq::text_literal(&proof, "exact_pv").expect("the proved text");
    // The subset has whole-line comments only, so this needs no PTX reader.
    let digest = |text: &str| {
        let words: Vec<&str> = text
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .flat_map(str::split_whitespace)
            .collect();
        assert!(words.len() > 200, "only {} words of PTX were hashed", words.len());
        format!("{:x}", Sha256::digest(words.join(" ").as_bytes()))
    };
    let pin = std::fs::read_to_string(repo().join("tools/ptxas_tval/exact_pv_subject.sha256")).expect("the pin");
    assert_eq!(digest(&text), pin.trim(), "the launchers accept a PTX that is not the proved one");
    let bent = change(&text, "add.s32 %r25, %r24, %r8;", "add.s32 %r25, %r24, %r13;");
    assert_ne!(digest(&bent), pin.trim(), "the hash does not see one register");
}

/// What the proof says would be worth nothing if it also went through for a
/// wrong kernel. The script judges each broken kernel twice, by the proof and
/// by running it beside the real one, and this test reads its rows, so it does
/// not rest on the script's own verdict alone.
#[test]
fn broken_kernels_and_dropped_conditions_are_not_proved() {
    if !have_coqc() {
        return;
    }
    let dir = pinned::scratch("pv_proof_breaks");
    // (name, does the proof still go through, what the runs or the row say)
    let want = [
        ("K.none", "PROVED", "same"),             // the kernel as it is
        ("K26.1", "PROVED", "same"),              // `0 < 1` made `0 < 2`: dead
        ("K23.1", "not proved", "differs"),       // the loop's exit test flipped
        ("K34.1", "not proved", "differs"),       // P's mask compares another way
        ("K42.4", "not proved", "differs"),       // V's index adds `b`, not `d`
        ("C.apart_P", "not proved", "must fail"), // the output may overlap P
        ("C.shape", "not proved", "must fail"),   // the index licences gone
        ("R.store_load", "not proved", "must fail"), // threads may race
        ("Kp0.swap", "not proved", "differs"),    // P and V declared swapped
        ("S.args", "not proved", "must fail"),    // T and D swapped at launch
        ("H.comment", "PROVED", "must pass"),
    ];
    let out = Command::new("python3")
        .arg(repo().join("tools/ptx_coq/proof_breaks.py"))
        .arg(&dir)
        .args(["--jobs", "5", "--only"])
        .args(want.map(|w| w.0))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("run the breaks");
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "{said}");
    let tsv = std::fs::read_to_string(dir.join("breaks.tsv")).expect("breaks.tsv");
    let rows: Vec<Vec<&str>> = tsv.lines().skip(1).map(|l| l.split('\t').collect()).collect();
    assert_eq!(rows.len(), want.len(), "{tsv}");
    for (name, proof, what) in want {
        let row = rows.iter().find(|r| r[0] == name).unwrap_or_else(|| panic!("no row {name}:\n{tsv}"));
        assert_eq!(row[2], proof, "{name}: {row:?}");
        assert!(row[4].starts_with(what), "{name}: {row:?}");
        // Stopped by a limit is not the same as refused by Coq.
        assert!(!row[3].starts_with("over "), "{name}: {row:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

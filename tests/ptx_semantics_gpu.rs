//! `proofs/PtxSubset.v`'s semantics, checked against the GPU.
//!
//! In the PTX chain the semantics is the part that is trusted rather than
//! proved: it is the PTX ISA's definition of each instruction, written down.
//! So it is the part that has to meet the hardware. This test runs
//! `tools/ptx_coq/run.sh` on its quick case set: Coq's printer and semantics,
//! extracted to OCaml, write test kernels (each instruction form, then
//! `exact_pv` itself), the GPU runs them compiled three ways (the driver's
//! JIT, `ptxas -O3`, `ptxas -O0`), and every output byte must equal what the
//! semantics says.
//!
//! A check that cannot fail checks nothing, so two deliberate breaks run too
//! (`tools/ptx_coq/breaks.py`): `ld.global.s8` zero-extending (S3) must make
//! the GPU comparison differ, and a reader that misreads one type (C2) must
//! make `coqc` refuse the print-back theorem.
//!
//! Needs coqc, ocamlfind with zarith, python3, ptxas and a CUDA device; each
//! missing one is a reported skip, and a failure under
//! `Y_VERIFICATION_STRICT=1`. The full run (379 cases, all breaks) is in
//! `docs/verification/ptx_semantics_2026-12-21/README.md`.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/verification.rs"]
mod verification;

fn repo() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn runs(cmd: &str, args: &[&str]) -> bool {
    Command::new(cmd).args(args).output().is_ok_and(|o| o.status.success())
}

fn cuda_device() -> bool {
    runs(
        "python3",
        &[
            "-I",
            "-c",
            "import ctypes\nc=ctypes.CDLL('libcuda.so.1')\nassert c.cuInit(0)==0\n\
             n=ctypes.c_int()\nassert c.cuDeviceGetCount(ctypes.byref(n))==0 and n.value>0",
        ],
    )
}

fn prerequisites() -> bool {
    verification::prerequisite_available(runs("coqc", &["--version"]), "coqc on PATH")
        && verification::prerequisite_available(
            runs("ocamlfind", &["query", "zarith"]),
            "ocamlfind with zarith, to run the extracted semantics",
        )
        && verification::prerequisite_available(runs("ptxas", &["--version"]), "ptxas on PATH")
        && verification::prerequisite_available(cuda_device(), "a CUDA device")
}

fn scratch() -> PathBuf {
    let d = std::env::temp_dir().join(format!("y_ptx_semantics_gpu_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("temp dir");
    d
}

/// `mode M: N cases, A agree, D differ, R refused, X missing; T threads ...`
fn summary(out: &str, mode: &str) -> (usize, usize, usize) {
    let line = out
        .lines()
        .find(|l| l.starts_with(&format!("mode {mode}: ")))
        .unwrap_or_else(|| panic!("no summary for mode {mode}:\n{out}"));
    // After the colon: the mode's own name ("O3") holds a digit.
    let counts = &line[format!("mode {mode}: ").len()..];
    let nums: Vec<usize> = counts
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    // cases, agree, differ, refused, missing, threads
    assert_eq!(nums.len(), 6, "unexpected summary: {line}");
    assert_eq!(nums[2] + nums[3] + nums[4], 0, "the GPU and the semantics disagree: {line}\n{out}");
    (nums[0], nums[1], nums[5])
}

#[test]
fn the_ptx_semantics_agrees_with_the_gpu_and_the_check_can_fail() {
    if !prerequisites() {
        return;
    }
    let dir = scratch();
    let out = Command::new("sh")
        .arg(repo().join("tools/ptx_coq/run.sh"))
        .arg(&dir)
        .arg("quick")
        .current_dir(repo())
        .output()
        .expect("run tools/ptx_coq/run.sh");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "tools/ptx_coq/run.sh failed:\n{text}");
    for mode in ["jit", "O3", "O0"] {
        let (cases, agree, threads) = summary(&text, mode);
        // Floors: a run that generated or compared little agrees perfectly.
        assert!(cases >= 100, "only {cases} cases in mode {mode}");
        assert_eq!(agree, cases);
        assert!(threads >= 100_000, "only {threads} threads compared in mode {mode}");
    }

    // The extracted term prints the committed PTX: the same fact as
    // ExactPvPtx.v's theorem, checked once more through the extraction.
    let printed = Command::new(dir.join("build/driver")).arg("print-exact-pv").output().expect("driver");
    let committed = std::fs::read(repo().join("tests/exact_pv.ptx")).expect("tests/exact_pv.ptx");
    assert!(printed.stdout == committed, "the extracted exact_pv does not print tests/exact_pv.ptx");

    // Two breaks, both must be caught.
    let work = dir.join("breaks");
    let b = Command::new("python3")
        .arg(repo().join("tools/ptx_coq/breaks.py"))
        .arg(repo())
        .arg(dir.join("cases"))
        .arg(&work)
        .args(["--quick", "S3", "C2"])
        .output()
        .expect("run breaks.py");
    assert!(b.status.success(), "breaks.py failed:\n{}", String::from_utf8_lossy(&b.stderr));
    let tsv = std::fs::read_to_string(work.join("breaks.tsv")).expect("breaks.tsv");
    for id in ["S3", "C2"] {
        let row = tsv
            .lines()
            .find(|l| l.starts_with(&format!("{id}\t")))
            .unwrap_or_else(|| panic!("break {id} did not run:\n{tsv}"));
        assert!(row.split('\t').nth(3) == Some("CAUGHT"), "break {id} was not caught: {row}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

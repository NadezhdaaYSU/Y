//! Does the theorem about every launch of an int8 GEMM say what it seems to?
//!
//! `proofs/PtxBlockLaunch.v` proves that a kernel which `PtxBlockSym.v`'s
//! `check` accepts gives the matrix product on every launch that meets a
//! contract. `tests/proofs_are_checked.rs` has Coq check that. This test asks
//! from outside (`tools/ptx_coq/launch_checks.py`, on a part of its cases):
//!
//! - the check accepts what the compiler emits today, in five shapes and tiles;
//! - of the one-step changes of two of those kernels (a line gone, a register,
//!   a constant, a guard, ... changed), none that gives a wrong product or
//!   that the machine refuses is accepted. Whether it is wrong is found by
//!   running it and comparing with plain loops, not by the check;
//! - nor is any kernel accepted under another shape and then wrong;
//! - the proof stops when a condition of the contract is dropped, when the
//!   theorem's words change, and when a rule of the check is weakened, and does
//!   not stop when only a comment changes.
//!
//! Needs coqc, ocamlfind with zarith and python3; each missing one is a
//! reported skip, and a failure under `Y_VERIFICATION_STRICT=1`. The full run is
//! in `docs/verification/int8_gemm_every_launch_2026-12-23/README.md`.

use std::path::Path;
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;
#[path = "common/verification.rs"]
mod verification;

fn runs(cmd: &str, args: &[&str]) -> bool {
    Command::new(cmd).args(args).output().is_ok_and(|o| o.status.success())
}

fn prerequisites() -> bool {
    verification::prerequisite_available(runs("coqc", &["--version"]), "coqc on PATH")
        && verification::prerequisite_available(
            runs("ocamlfind", &["query", "zarith"]),
            "ocamlfind with zarith, to run the extracted check",
        )
        && verification::prerequisite_available(runs("python3", &["--version"]), "python3 on PATH")
}

/// Emits the int8 GEMM `name` of `m` x `n` x `k` for sm_89 and reads it into a
/// Coq file. The shapes and tiles are those `launch_checks.py` names.
fn write_kernel(dir: &Path, name: &str, (m, n, k): (u32, u32, u32), tile: Option<&str>) {
    let d = dir.join(format!("emit_{name}"));
    std::fs::create_dir_all(&d).expect("temp dir");
    pinned::pin(&d, "8.9");
    let source = format!(
        "@tile({m}, {n}, {k})\nkernel {name}(A: GlobalMemory<I8>, B: GlobalMemory<I8>, C: GlobalMemory<I32>) {{\n}}\n\nfn main() {{}}\n"
    );
    std::fs::write(d.join("g.ysu"), source).expect("write source");
    let mut c = Command::new(env!("CARGO_BIN_EXE_Y"));
    c.arg("g.ysu").arg("--emit-ptx").current_dir(&d).env_remove("Y_INT8_TILE").env_remove("Y_CTA_OVERRIDE");
    if let Some(t) = tile {
        c.env("Y_INT8_TILE", t);
    }
    let out = c.output().expect("run Y");
    assert!(out.status.success(), "{name} did not compile:\n{}", String::from_utf8_lossy(&out.stderr));
    let ptx = std::fs::read_to_string(d.join("g.ptx")).expect("g.ptx");
    let v = y::ptx_coq_block::proof_file(name, &ptx, "* An emitted int8 GEMM, read into Coq").unwrap_or_else(|e| panic!("{name}: {e}"));
    std::fs::write(dir.join(format!("{name}.v")), v).expect("write the Coq file");
}

/// The rows of one part, without the head.
fn table(out: &Path, part: &str) -> Vec<Vec<String>> {
    let text = std::fs::read_to_string(out.join(format!("{part}.tsv"))).unwrap_or_else(|e| panic!("{part}.tsv: {e}"));
    text.lines().skip(1).map(|l| l.split('\t').map(str::to_string).collect()).collect()
}

#[test]
fn a_kernel_the_check_accepts_is_right_and_the_theorem_needs_its_conditions() {
    if !prerequisites() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("y_int8_every_launch_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let kernels = dir.join("kernels");
    std::fs::create_dir_all(&kernels).expect("temp dir");
    write_kernel(&kernels, "g3", (48, 24, 96), None);
    write_kernel(&kernels, "c1", (80, 72, 96), Some("64,64,32,2,2,4,4,16"));
    write_kernel(&kernels, "g5", (128, 128, 160), Some("128,128,64,2,2,3,2,32"));
    write_kernel(&kernels, "g8", (64, 128, 128), Some("64,128,64,2,2,3,3,16"));
    write_kernel(&kernels, "h4", (80, 1000, 4864), None);

    let out = dir.join("out");
    let breaks = ["C.c_apartA", "C.c_A16", "W.signed", "W.C_kept", "R.wait", "R.guard", "H.comment"];
    let r = Command::new("python3")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/ptx_coq/launch_checks.py"))
        .arg(&out)
        .arg("--kernels")
        .arg(&kernels)
        .args(["--every", "120", "--jobs", "16", "--only"])
        .args(breaks)
        .output()
        .expect("run launch_checks.py");
    let text = format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr));
    assert!(r.status.success(), "launch_checks.py failed:\n{text}");

    // Its exit status says every answer was as it should be. These are floors
    // on how much it asked, and that the answers were not all the same.
    let shapes = table(&out, "shapes");
    assert_eq!(shapes.len(), 5, "{text}");
    assert!(shapes.iter().all(|r| r[2] == "accepted"), "{shapes:?}");
    let changes = table(&out, "changes");
    let count = |check: &str, right: bool| changes.iter().filter(|r| r[2] == check && (r[3] == "right") == right).count();
    assert_eq!(count("accepted", false), 0, "a wrong kernel was accepted:\n{changes:?}");
    assert!(count("refused", false) >= 20, "few changed kernels were wrong:\n{text}");
    assert!(count("accepted", true) >= 1, "the check accepted no changed kernel at all:\n{text}");
    let wrong = table(&out, "wrong");
    assert!(wrong.len() >= 30 && wrong.iter().all(|r| r[2] == "refused" || r[3] == "right"), "{wrong:?}");
    let broken: Vec<Vec<String>> = [table(&out, "contract"), table(&out, "rules")].concat();
    assert_eq!(broken.len(), breaks.len(), "{broken:?}");
    for row in &broken {
        let want = if row[0].starts_with("H.") { "proved" } else { "not proved" };
        assert_eq!(row[2], want, "{row:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

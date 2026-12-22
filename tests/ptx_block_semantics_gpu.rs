//! `proofs/PtxBlock.v`'s semantics, checked against the GPU.
//!
//! `PtxBlock.v` says what a launch of cooperating threads does: shared memory,
//! `cp.async` and its waits, `bar.sync`, `ldmatrix`, `mma`, atomic adds. That
//! is written down from the PTX ISA and trusted, not proved, so it has to meet
//! the hardware. This test runs `tools/ptx_coq/run_block.sh` on its quick set:
//! Coq's printer and semantics, extracted to OCaml, write test kernels and four
//! emitted int8 GEMMs, the GPU runs them compiled three ways (the driver's JIT,
//! `ptxas -O3`, `ptxas -O0`), and every output byte must equal what the
//! semantics says. For the GEMMs that must also be the matrix product, computed
//! once more by plain loops.
//!
//! The rules that refuse a launch (a race, a missing wait, a warp whose lanes
//! are not together) cannot be compared with a GPU, which just answers
//! something. The run therefore includes one launch for each rule and requires
//! Coq to refuse it for the reason named.
//!
//! A check that cannot fail checks nothing, so four deliberate breaks run too
//! (`tools/ptx_coq/breaks_block.py`): `ldmatrix` with its lanes counted the
//! other way (S35) and `mma` with two of its registers exchanged (S38) must
//! differ from the GPU, reading another thread's byte without a barrier (R3)
//! must be noticed by the refusals, and a reader that drops a barrier (C2) must
//! make `coqc` refuse the print-back theorem.
//!
//! Last, the emitted GEMMs are launched thousands of times with many launches on
//! the GPU at once (`tools/ptx_coq/gpu_repeat.py`): Coq accepts them, so none may
//! ever be wrong. Beside them run copies with one barrier, wait or commit gone.
//! Coq refuses those that race, and some of them must be seen giving wrong
//! answers, or the launches could not show a race at all.
//!
//! Needs coqc, ocamlfind with zarith, python3 with numpy, ptxas and a CUDA device; each
//! missing one is a reported skip, and a failure under
//! `Y_VERIFICATION_STRICT=1`. The full run (398 cases, all breaks) is in
//! `docs/verification/ptx_block_semantics_2026-12-22/README.md`, and the same
//! checks on ten rented GPUs in
//! `docs/verification/ptx_semantics_on_other_gpus_2026-12-22/README.md`.

use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;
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
        && verification::prerequisite_available(runs("python3", &["-c", "import numpy"]), "numpy for python3")
        && verification::prerequisite_available(cuda_device(), "a CUDA device")
}

fn scratch() -> PathBuf {
    let d = std::env::temp_dir().join(format!("y_ptx_block_semantics_gpu_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("temp dir");
    d
}

/// Emits the unscaled int8 GEMM `name` of `m` x `n` x `k` for sm_89 and reads
/// it into a Coq file: the shapes `run_block.sh OUT quick` emits.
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

/// `mode M: N cases, A agree, D differ, R without an answer, X missing; T threads ...`
fn summary(out: &str, mode: &str) -> (usize, usize) {
    let head = format!("mode {mode}: ");
    let line =
        out.lines().find(|l| l.starts_with(&head)).unwrap_or_else(|| panic!("no summary for mode {mode}:\n{out}"));
    // After the colon: the mode's own name ("O3") holds a digit.
    let nums: Vec<usize> = line[head.len()..]
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().unwrap())
        .collect();
    // cases, agree, differ, without an answer, missing, threads, bytes
    assert_eq!(nums.len(), 7, "unexpected summary: {line}");
    assert_eq!(nums[2] + nums[3] + nums[4], 0, "the GPU and the semantics disagree: {line}\n{out}");
    assert_eq!(nums[0], nums[1], "{line}");
    (nums[0], nums[5])
}

/// The emitted GEMMs, and copies with one line changed, launched again and
/// again: never wrong where Coq accepts, and seen wrong where it refuses.
fn launched_many_times(dir: &Path, run: &Path) {
    let races = dir.join("races");
    std::fs::create_dir_all(&races).expect("temp dir");
    let parts: Vec<_> = (0..8)
        .map(|i| {
            Command::new(run.join("build/driver_block"))
                .arg("races")
                .arg(&races)
                .args([i.to_string(), "8".to_string()])
                .spawn()
                .expect("run driver_block races")
        })
        .collect();
    for mut p in parts {
        assert!(p.wait().expect("driver_block races").success(), "driver_block races failed");
    }
    let r = Command::new("python3")
        .arg(repo().join("tools/ptx_coq/gpu_repeat.py"))
        .arg(&races)
        .args(["0.1", "0.05"])
        .output()
        .expect("run gpu_repeat.py");
    let text = format!("{}{}", String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr));
    assert!(r.status.success(), "a kernel Coq accepts gave a wrong answer, or the run failed:\n{text}");
    let tsv = std::fs::read_to_string(races.join("repeat.tsv")).expect("repeat.tsv");
    let rows: Vec<Vec<&str>> = tsv.lines().skip(2).map(|l| l.split('\t').collect()).collect();
    let number = |r: &Vec<&str>, i: usize| r[i].parse::<u64>().unwrap_or_else(|_| panic!("{r:?}"));
    let (accepted, refused): (Vec<_>, Vec<_>) = rows.iter().partition(|r| r[1] == "accepted");
    assert!(accepted.iter().filter(|r| r[0].contains("_emitted_")).count() == 12, "{tsv}");
    assert!(accepted.iter().map(|r| number(r, 2)).sum::<u64>() >= 12 * 1024, "{tsv}");
    assert!(refused.len() >= 20 && refused.iter().all(|r| r[1].starts_with("refused: ")), "{tsv}");
    assert!(
        refused.iter().any(|r| number(r, 3) * 2 > number(r, 2)),
        "no racing kernel was wrong in half its launches, so these launches show nothing:\n{tsv}"
    );
}

#[test]
fn the_block_semantics_agrees_with_the_gpu_and_the_check_can_fail() {
    if !prerequisites() {
        return;
    }
    let dir = scratch();
    let kernels = dir.join("emitted");
    std::fs::create_dir_all(&kernels).expect("temp dir");
    write_kernel(&kernels, "g1", (64, 32, 128), None);
    write_kernel(&kernels, "g2", (16, 8, 32), None);
    write_kernel(&kernels, "g3", (48, 24, 96), None);
    write_kernel(&kernels, "g6", (64, 64, 96), Some("64,64,32,2,2,4,4,16"));

    let run = dir.join("run");
    let out = Command::new("sh")
        .arg(repo().join("tools/ptx_coq/run_block.sh"))
        .arg(&run)
        .arg("quick")
        .env("KERNELS", &kernels)
        .current_dir(repo())
        .output()
        .expect("run tools/ptx_coq/run_block.sh");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "tools/ptx_coq/run_block.sh failed:\n{text}");
    for mode in ["jit", "O3", "O0"] {
        let (cases, threads) = summary(&text, mode);
        // Floors: a run that generated or compared little agrees perfectly.
        assert!(cases >= 110, "only {cases} cases in mode {mode}");
        assert!(threads >= 400_000, "only {threads} threads compared in mode {mode}");
    }
    let gemms = std::fs::read_to_string(run.join("cases/cases.txt")).expect("cases.txt");
    let gemms = gemms.lines().filter(|l| l.starts_with("gemm_")).count();
    assert_eq!(gemms, 8, "each of the four GEMMs runs whole and with K split");
    assert!(text.contains("refusals: 58 launches, 58 refused for the reason named"), "{text}");

    let work = dir.join("breaks");
    let ids = ["S35", "S38", "R3", "C2"];
    let b = Command::new("python3")
        .arg(repo().join("tools/ptx_coq/breaks_block.py"))
        .arg(repo())
        .arg(&run)
        .arg(&work)
        .args(ids)
        .env("JOBS", "4")
        .output()
        .expect("run breaks_block.py");
    assert!(b.status.success(), "breaks_block.py failed:\n{}", String::from_utf8_lossy(&b.stderr));
    let tsv = std::fs::read_to_string(work.join("breaks.tsv")).expect("breaks.tsv");
    for id in ids {
        let row = tsv
            .lines()
            .find(|l| l.starts_with(&format!("{id}\t")))
            .unwrap_or_else(|| panic!("break {id} did not run:\n{tsv}"));
        assert!(row.split('\t').nth(3) == Some("CAUGHT"), "break {id} was not caught: {row}");
    }

    launched_many_times(&dir, &run);
    let _ = std::fs::remove_dir_all(&dir);
}

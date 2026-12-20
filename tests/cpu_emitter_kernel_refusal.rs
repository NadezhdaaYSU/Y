//! `--emit-cpu` emits host functions, not GPU kernels.
//!
//! The previous kernel path printed an unsafe Rust function with
//! `GlobalMemory<T>` parameters rendered as `*mut f32` and indexed stores as
//! assignments to `.add(...)` pointers. A minimal `GlobalMemory<I32>` kernel
//! exited successfully with that invalid, semantically wrong blob. The CPU
//! emitter now refuses kernels before printing or writing any artifact.
use std::path::Path;
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

fn compile(dir: &Path, source: &str, output: &str) -> (bool, String) {
    std::fs::write(dir.join("case.ysu"), source).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .current_dir(dir)
        .args(["case.ysu", "--emit-cpu", "-o", output])
        .output()
        .expect("run Y");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), text)
}

#[test]
fn gpu_kernel_is_refused_without_writing_a_host_blob() {
    let dir = pinned::pinned_scratch("cpu_kernel_refusal", pinned::SM_PINNED);
    let (ok, text) = compile(
        &dir,
        "kernel add_one(Out: GlobalMemory<I32>) {\n    Out[0] = Out[0] + 1;\n}\nfn main() {}\n",
        "case.rs",
    );

    assert!(!ok, "`--emit-cpu` accepted a GPU kernel:\n{text}");
    assert!(
        text.contains("GPU kernel `add_one` cannot be emitted by `--emit-cpu`"),
        "refusal did not name the kernel or limitation:\n{text}"
    );
    assert!(!text.contains("GENERATED RUST BLOB"), "printed a partial blob:\n{text}");
    assert!(!dir.join("case.rs").exists(), "wrote a partial Rust artifact");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn host_functions_still_emit_compilable_rust() {
    let dir = pinned::pinned_scratch("cpu_kernel_host_control", pinned::SM_PINNED);
    let (ok, text) = compile(
        &dir,
        "fn add(a: I32, b: I32) -> I32 { return a + b; }\nfn main() {}\n",
        "case.rs",
    );
    assert!(ok, "host-only program was refused:\n{text}");
    let rust = std::fs::read_to_string(dir.join("case.rs")).expect("read emitted Rust");
    assert!(rust.contains("fn add"), "host function is missing:\n{rust}");

    let out = Command::new("rustc")
        .current_dir(&dir)
        .args(["--edition", "2021", "--crate-type", "lib", "case.rs", "-o", "case.rlib"])
        .output()
        .expect("run rustc");
    assert!(
        out.status.success(),
        "host-only output is not valid Rust:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(dir);
}

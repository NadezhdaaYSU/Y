//! Puts the git commit this compiler is built from, and whether its sources
//! differ from that commit, into the binary, for `--record`'s run records
//! (`src/run_record.rs`). With no git, both are left empty and the record
//! says the commit is unknown; the binary's own SHA-256 is recorded anyway.

use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn main() {
    let commit = git(&["rev-parse", "HEAD"]).unwrap_or_default();
    // The sources a build reads; untracked files count, since a new source
    // file is a change.
    let dirty = match git(&["status", "--porcelain", "--", "src", "crates", "c_src", "Cargo.toml", "Cargo.lock", "build.rs"]) {
        Some(_) if commit.is_empty() => "",
        Some(s) => if s.is_empty() { "no" } else { "yes" },
        None => "",
    };
    println!("cargo:rustc-env=Y_GIT_COMMIT={commit}");
    println!("cargo:rustc-env=Y_GIT_DIRTY={dirty}");
    if let Some(dir) = git(&["rev-parse", "--git-dir"]) {
        println!("cargo:rerun-if-changed={dir}/HEAD");
        println!("cargo:rerun-if-changed={dir}/index");
        if let Some(head) = git(&["symbolic-ref", "-q", "HEAD"]) {
            println!("cargo:rerun-if-changed={dir}/{head}");
        }
    }
    for p in ["src", "crates", "c_src", "Cargo.toml", "Cargo.lock", "build.rs"] {
        println!("cargo:rerun-if-changed={p}");
    }
}

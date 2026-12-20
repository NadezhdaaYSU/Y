//! Executables that start on another machine: `--static`, `--portable`, and
//! libX11 only for a program that calls the GUI surface.
//!
//! The SMT-COMP solver (`solver/`) was built the way its README said,
//! `target/release/Y solver/cdcl.ysu -o cdcl`, and that binary could not have
//! run in the competition for three separate reasons, each found by looking at
//! the binary rather than by running it here:
//!
//! - it needed `libX11.so.6` to start, though it draws nothing: every Y
//!   program was linked `-lX11` when this machine had it;
//! - it needed `GLIBC_2.34` (`__libc_start_main`), so it did not start in a
//!   clean AlmaLinux 8 container;
//! - its own code held AVX-512 (`target-cpu=znver5`, from this machine's
//!   CPUID), which faults on the competition's Xeon E3-1230 v5.
//!
//! And `--portable`, which exists to take the third away, did not: the exact
//! `@ZeroDrift` GEMM asked this machine for AVX-512 VNNI and emitted 26
//! `vpdpwssd` into a `--portable` module.
//!
//! A static link has one more trap, which no test here can see: it copies the
//! C library into the program, so a C library built for newer CPUs puts their
//! instructions in. CachyOS's glibc (x86_64_v4) writes `zmm` registers in
//! `_IO_init`. `solver/package.sh` therefore builds the upload in the
//! competition's own image and scans its instructions; see
//! `solver/check/portable_2026-12-20/`.
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

const PLAIN: &str = "fn main() -> I32 {\n    print_int(41 + 1);\n    println(\"\");\n    return 7;\n}\n";

/// Calls one GUI function and returns what it gives (0: the state flag of a
/// program that opened no window). Linking it is the question, not drawing.
const DRAWS: &str = "@unsafe\nfn main() -> I32 {\n    let s: I32 = get_recording_state();\n    return s;\n}\n";

fn compile(dir: &Path, name: &str, src: &str, flags: &[&str]) -> (bool, String) {
    std::fs::write(dir.join(format!("{name}.ysu")), src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_Y"))
        .arg(format!("{name}.ysu"))
        .args(flags)
        .current_dir(dir)
        .output()
        .expect("run Y");
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

fn run(bin: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(bin).args(args).output().expect("run the program");
    (out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned())
}

/// What an x86-64 ELF executable asks of the machine that starts it.
struct Elf {
    /// A program interpreter (`PT_INTERP`, the dynamic loader).
    interp: bool,
    /// A dynamic section (`PT_DYNAMIC`).
    dynamic: bool,
    /// The shared libraries it names (`DT_NEEDED`).
    needed: Vec<String>,
}

/// Read the program headers and the dynamic section by hand, so the test needs
/// no readelf.
fn read_elf(path: &Path) -> Elf {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(b.len() > 64 && &b[0..4] == b"\x7fELF" && b[4] == 2 && b[5] == 1, "{} is not a 64-bit little-endian ELF", path.display());
    let u16_at = |o: usize| u16::from_le_bytes(b[o..o + 2].try_into().unwrap()) as usize;
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) as usize;
    let (phoff, phentsize, phnum) = (u64_at(0x20), u16_at(0x36), u16_at(0x38));
    let mut loads = Vec::new();
    let mut dynamic = None;
    let mut interp = false;
    for i in 0..phnum {
        let p = phoff + i * phentsize;
        let (off, vaddr, filesz) = (u64_at(p + 8), u64_at(p + 16), u64_at(p + 32));
        match u32_at(p) {
            1 => loads.push((vaddr, off, filesz)),
            2 => dynamic = Some((off, filesz)),
            3 => interp = true,
            _ => {}
        }
    }
    let mut needed = Vec::new();
    if let Some((off, size)) = dynamic {
        let (mut strtab, mut names) = (0usize, Vec::new());
        for k in 0..size / 16 {
            let (tag, val) = (u64_at(off + 16 * k), u64_at(off + 16 * k + 8));
            match tag {
                0 => break,
                1 => names.push(val),
                5 => strtab = val,
                _ => {}
            }
        }
        if !names.is_empty() {
            let (va, fo, _) = loads
                .iter()
                .find(|(va, _, sz)| strtab >= *va && strtab < va + sz)
                .expect("DT_STRTAB lies in a loaded segment");
            let base = strtab - va + fo;
            for o in names {
                let s = base + o;
                let end = b[s..].iter().position(|&c| c == 0).expect("a terminated name");
                needed.push(String::from_utf8_lossy(&b[s..s + end]).into_owned());
            }
        }
    }
    Elf { interp, dynamic: dynamic.is_some(), needed }
}

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(tag, pinned::SM_PINNED)
}

/// `GUI_SYMBOLS` decides which programs link libX11, so it must be exactly the
/// functions of the header's GUI surface: one missing from the list would be
/// linked against the refusing stubs, and the program that called it would
/// get -1 where it drew before. Read from the header's stub branch, which
/// defines every entry point of the surface.
#[test]
fn the_gui_list_is_the_headers_gui_surface() {
    let header = std::fs::read_to_string(pinned::repo().join("c_src/shadowplay_gui.h")).unwrap();
    let stubs = header
        .split("#if defined(Y_NO_X11)")
        .nth(1)
        .and_then(|rest| rest.split("\n#else").next())
        .expect("the header's Y_NO_X11 branch");
    let mut defined: Vec<&str> = stubs
        .lines()
        .filter(|l| !l.trim_start().starts_with("static") && !l.trim_start().starts_with("//"))
        .filter_map(|l| {
            let l = l.trim_start();
            let rest = l.strip_prefix("int32_t ").or_else(|| l.strip_prefix("void "))?;
            let name = rest.trim_start().split('(').next()?.trim();
            (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')).then_some(name)
        })
        .collect();
    defined.sort();
    let mut listed: Vec<&str> = y::llvm_emitter::GUI_SYMBOLS.to_vec();
    listed.sort();
    assert!(defined.len() >= 18, "read only {} GUI functions from the header: {defined:?}", defined.len());
    assert_eq!(defined, listed, "GUI_SYMBOLS and the header's GUI surface differ");
    for s in y::llvm_emitter::GUI_SYMBOLS {
        assert!(y::llvm_emitter::RUNTIME_SYMBOLS.contains(s), "`{s}` is a GUI symbol the backend does not allow");
    }
}

/// A program that draws nothing names no libX11, and runs; one that calls the
/// GUI surface still links it (where this machine has it), and runs.
#[test]
fn only_a_program_that_draws_links_libx11() {
    let dir = scratch("portable_x11");
    let (ok, text) = compile(&dir, "plain", PLAIN, &["-o", "plain"]);
    assert!(ok, "{text}");
    let elf = read_elf(&dir.join("plain"));
    assert!(elf.dynamic, "a default build is linked dynamically");
    assert!(
        !elf.needed.iter().any(|n| n.starts_with("libX11")),
        "a program that draws nothing still needs libX11: {:?}",
        elf.needed
    );
    assert_eq!(run(&dir.join("plain"), &[]), (Some(7), "42\n".to_string()));

    let (ok, text) = compile(&dir, "draws", DRAWS, &["-o", "draws"]);
    assert!(ok, "{text}");
    let elf = read_elf(&dir.join("draws"));
    if text.contains("libX11 not present") {
        eprintln!("NOTE: this machine has no libX11, so the GUI program was linked against the stubs");
    } else {
        assert!(
            elf.needed.iter().any(|n| n.starts_with("libX11")),
            "a program calling the GUI surface no longer links libX11: {:?}",
            elf.needed
        );
    }
    assert_eq!(run(&dir.join("draws"), &[]).0, Some(0));
}

/// `--static`: no program interpreter, no dynamic section, no library named,
/// and the same output and exit status as the default build. The solver's own
/// CDCL core is built both ways and run on a satisfiable and an unsatisfiable
/// CNF (exit 10 and 20), since it is what the flag is for.
#[test]
fn static_executables_need_no_shared_library() {
    let dir = scratch("portable_static");
    let (ok, text) = compile(&dir, "plain", PLAIN, &["--static", "-o", "plain_static"]);
    assert!(ok, "{text}");
    let elf = read_elf(&dir.join("plain_static"));
    assert!(!elf.interp && !elf.dynamic && elf.needed.is_empty(), "--static left a dynamic executable: interp {} dynamic {} needed {:?}", elf.interp, elf.dynamic, elf.needed);
    assert_eq!(run(&dir.join("plain_static"), &[]), (Some(7), "42\n".to_string()));

    let cdcl = std::fs::read_to_string(pinned::repo().join("solver/cdcl.ysu")).unwrap();
    std::fs::write(dir.join("sat.cnf"), "p cnf 2 2\n1 2 0\n-1 0\n").unwrap();
    std::fs::write(dir.join("unsat.cnf"), "p cnf 1 2\n1 0\n-1 0\n").unwrap();
    let mut answers = Vec::new();
    for (name, flags) in [("cdcl_default", &[][..]), ("cdcl_static", &["--static", "--portable"][..])] {
        let mut f = flags.to_vec();
        f.extend(["-o", name]);
        let (ok, text) = compile(&dir, name, &cdcl, &f);
        assert!(ok, "{name}: {text}");
        let bin = dir.join(name);
        let codes: Vec<Option<i32>> = ["sat", "unsat"]
            .iter()
            .map(|c| run(&bin, &[&format!("{}/{c}.cnf", dir.display()), &format!("{}/{name}_{c}.lrat", dir.display())]).0)
            .collect();
        answers.push(codes);
        if name == "cdcl_static" {
            let elf = read_elf(&bin);
            assert!(!elf.interp && !elf.dynamic, "the static CDCL core is dynamic");
        }
    }
    assert_eq!(answers[0], vec![Some(10), Some(20)], "the default build's answers");
    assert_eq!(answers[1], answers[0], "the static build answers differently");
    let _ = std::fs::remove_dir_all(dir);
}

/// `--static` links no shared library, so it refuses what needs one and where
/// nothing is linked, by name, and leaves no file behind.
#[test]
fn static_refuses_what_it_cannot_link() {
    let dir = scratch("portable_static_refusals");
    let (ok, text) = compile(&dir, "draws", DRAWS, &["--static", "-o", "draws"]);
    assert!(!ok, "--static linked the GUI surface:\n{text}");
    assert!(
        text.contains("--static cannot link the ShadowPlay GUI surface (get_recording_state)"),
        "the refusal does not name the GUI call:\n{text}"
    );
    assert!(!dir.join("draws").exists() && !dir.join("draws.tmp.ll").exists(), "a refused build left files");
    for other in ["--emit-llvm", "--emit-ptx", "--emit-cpu", "--emit-native"] {
        let (ok, text) = compile(&dir, "plain", PLAIN, &["--static", other]);
        assert!(!ok, "--static {other} was accepted:\n{text}");
        assert!(text.contains(&format!("--static cannot be combined with {other}")), "{other}:\n{text}");
    }
    let (ok, text) = compile(&dir, "plain", PLAIN, &["--static", "--jit"]);
    assert!(!ok && text.contains("--jit cannot be combined with --static"), "--jit --static:\n{text}");
    let _ = std::fs::remove_dir_all(dir);
}

/// The exact GEMM of `tests/exact_gemm_requires_its_hardware.rs`.
const GEMM: &str = r#"
kernel exact_matmul(A: GlobalMemory<I16>, B: GlobalMemory<I16>, C: GlobalMemory<I64>, M: I32, N: I32, K: I32) {
    @invariant(i >= 0)
    for i in 0..M step 1 {
        @invariant(j >= 0)
        for j in 0..N step 1 {
            @ZeroDrift
            let mut sum: I64 = 0;
            @invariant(k >= 0)
            for k in 0..K step 1 {
                @bounds(min=-1024, max=1024)
                let a_val: I64 = block_ptr2d_load(A, i, k, K, M, K);
                @bounds(min=-1024, max=1024)
                let b_val: I64 = block_ptr2d_load(B, k, j, N, K, N);
                sum = sum + a_val * b_val;
            }
            block_ptr2d_store(C, i, j, N, M, N, sum);
        }
    }
}

fn main() {
}
"#;

/// Every `target-cpu` of a module, and whether any function asks for an
/// x86 feature or an AVX-512 instruction.
fn cpu_facts(ir: &str) -> (Vec<String>, bool) {
    let mut cpus: Vec<String> = ir
        .split("\"target-cpu\"=\"")
        .skip(1)
        .filter_map(|s| s.split('"').next().map(str::to_string))
        .collect();
    cpus.sort();
    cpus.dedup();
    (cpus, ir.contains("target-features") || ir.contains("avx512") || ir.contains("vpdpwssd"))
}

/// `--portable` builds for any x86-64 CPU: the exact GEMM takes its exact
/// scalar lowering instead of `vpdpwssd`, and says why; the solver's CDCL core
/// asks for no CPU feature. The control: without `--portable`, on a machine
/// with AVX-512 VNNI, the GEMM still gets `vpdpwssd`.
#[test]
fn portable_modules_ask_for_no_cpu_feature() {
    let dir = scratch("portable_cpu");
    let (ok, text) = compile(&dir, "gemm", GEMM, &["--portable", "--emit-llvm", "-o", "gemm_portable.ll"]);
    assert!(ok, "{text}");
    let ir = std::fs::read_to_string(dir.join("gemm_portable.ll")).unwrap();
    let (cpus, features) = cpu_facts(&ir);
    assert_eq!(cpus, vec!["x86-64".to_string()], "--portable module's CPUs");
    assert!(!features, "a --portable module asks for an x86 feature or AVX-512");
    assert!(
        text.contains("the target CPU has no AVX-512 (this machine lacks it, or --portable was given)"),
        "the GEMM's report does not say why the fast path is off:\n{text}"
    );

    let cdcl = std::fs::read_to_string(pinned::repo().join("solver/cdcl.ysu")).unwrap();
    let (ok, text) = compile(&dir, "cdcl", &cdcl, &["--portable", "--emit-llvm", "-o", "cdcl_portable.ll"]);
    assert!(ok, "{text}");
    let (cpus, features) = cpu_facts(&std::fs::read_to_string(dir.join("cdcl_portable.ll")).unwrap());
    assert_eq!(cpus, vec!["x86-64".to_string()]);
    assert!(!features, "the --portable CDCL core asks for an x86 feature");

    #[cfg(target_arch = "x86_64")]
    let vnni = std::arch::is_x86_feature_detected!("avx512vnni") && std::env::var_os("Y_NO_AVX512_VNNI").is_none();
    #[cfg(not(target_arch = "x86_64"))]
    let vnni = false;
    if vnni {
        let (ok, text) = compile(&dir, "gemm", GEMM, &["--emit-llvm", "-o", "gemm_native.ll"]);
        assert!(ok, "{text}");
        let ir = std::fs::read_to_string(dir.join("gemm_native.ll")).unwrap();
        assert!(ir.contains("vpdpwssd"), "without --portable the GEMM lost its fast path on a VNNI machine:\n{text}");
    } else {
        eprintln!("NOTE: no AVX-512 VNNI here, so the fast-path control did not run");
    }
    let _ = std::fs::remove_dir_all(dir);
}

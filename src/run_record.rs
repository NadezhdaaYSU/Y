//! Run records (manual 20.12).
//!
//! `Y prog.ysu --record=FILE` runs a program whose `main` is `@reproducible`
//! (natively, or under `--jit`), or one `@reproducible` kernel on the GPU
//! (`--kernel=NAME --grid=G --block=B --arg=...`), and writes FILE: the
//! SHA-256 of every source file and input, the compiler's commit and binary,
//! the backend and its options, the machine (CPU, OS, C library, clang or
//! LLVM, GPU, compute capability, driver), and the SHA-256 of what the run
//! gave (its standard output and exit status, or each buffer the kernel
//! writes). `Y --rerun FILE` checks that the sources and inputs are the ones
//! recorded, runs the program again (on another backend with `--jit` or
//! `--native`, another `-O`, another launch shape with `--grid`/`--block`),
//! and compares the bits: exit 0 when they are the same, 2 when they differ,
//! 1 when it could not run.
//!
//! Every path in a record is relative to the record's folder, and it holds no
//! host name and no GPU serial number or UUID.
//!
//! The program runs in child processes of this same compiler binary: a Y stop
//! ends its process, a GPU stop poisons the CUDA context of its process, and
//! the compiler's own messages must not mix with the program's output.

use crate::ast::{Item, KernelDecl, Program};
use crate::mini_json::{Json, P};
use crate::reproducible::{self, Fw, MinLen, Ty};
use sha2::{Digest, Sha256};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

/// The first line of a record names its format.
pub const FORMAT: &str = "yrun 1";

/// The environment variable that makes a `--jit` compile print nothing on
/// standard output until the program runs (set by `--record`'s child).
pub const CHILD_ENV: &str = "Y_RECORD_CHILD";
/// What a `--jit` child prints on standard error just before the program
/// runs: everything before it is the compiler's.
pub const CHILD_RUNNING: &str = "[Y record] the program runs now";
/// The hidden first argument of the GPU launch child.
pub const LAUNCH_CHILD: &str = "--y-launch-child";

const NO_GPU_EXIT: i32 = 5;
const STOPPED_EXIT: i32 = 3;

fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

// ── standard output held back during a `--jit` compile ──────────────────

extern "C" {
    fn dup(fd: i32) -> i32;
    fn dup2(old: i32, new: i32) -> i32;
    fn close(fd: i32) -> i32;
    fn gnu_get_libc_version() -> *const std::os::raw::c_char;
}

/// Standard output sent to /dev/null until `end`.
pub struct QuietStdout {
    saved: i32,
}

impl QuietStdout {
    pub fn begin() -> Option<Self> {
        use std::io::Write;
        use std::os::fd::AsRawFd;
        let _ = std::io::stdout().flush();
        let null = std::fs::OpenOptions::new().write(true).open("/dev/null").ok()?;
        let saved = unsafe { dup(1) };
        if saved < 0 {
            return None;
        }
        if unsafe { dup2(null.as_raw_fd(), 1) } < 0 {
            unsafe { close(saved) };
            return None;
        }
        Some(Self { saved })
    }

    /// Standard output back where it was. Returns false if it could not be.
    pub fn end(self) -> bool {
        use std::io::Write;
        let _ = std::io::stdout().flush();
        let ok = unsafe { dup2(self.saved, 1) } >= 0;
        unsafe { close(self.saved) };
        ok
    }
}

// ── the command line ─────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    Native,
    Jit,
    Gpu,
}

impl Backend {
    fn name(self) -> &'static str {
        match self {
            Backend::Native => "native",
            Backend::Jit => "jit",
            Backend::Gpu => "gpu",
        }
    }
    fn parse(s: &str) -> Option<Self> {
        match s {
            "native" => Some(Backend::Native),
            "jit" => Some(Backend::Jit),
            "gpu" => Some(Backend::Gpu),
            _ => None,
        }
    }
}

#[derive(Default, Debug)]
struct Options {
    program: Option<String>,
    record: Option<String>,
    rerun: Option<String>,
    backend: Option<Backend>,
    opt: Option<u8>,
    lib_paths: Vec<String>,
    kernel: Option<String>,
    grid: Option<u32>,
    block: Option<u32>,
    args: Vec<String>,
}

const USAGE: &str = "    Y program.ysu --record=FILE [--jit] [-O0|-O1|-O2|-O3] [-I DIR]\n    \
                     Y program.ysu --record=FILE --kernel=NAME --grid=G --block=B --arg=... [-I DIR]\n    \
                     Y --rerun FILE [--jit|--native] [-O0|-O1|-O2|-O3] [--grid=G] [--block=B]";

fn parse_options(args: &[String]) -> Result<Options, String> {
    let mut o = Options::default();
    let num = |flag: &str, v: &str| -> Result<u32, String> {
        v.parse::<u32>().map_err(|_| format!("{flag} takes a whole number, and was given `{v}`"))
    };
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if let Some(v) = a.strip_prefix("--record=") {
            o.record = Some(v.to_string());
        } else if a == "--rerun" {
            i += 1;
            o.rerun = Some(args.get(i).ok_or("--rerun takes the record's file")?.clone());
        } else if let Some(v) = a.strip_prefix("--rerun=") {
            o.rerun = Some(v.to_string());
        } else if a == "--jit" {
            o.backend = Some(Backend::Jit);
        } else if a == "--native" {
            o.backend = Some(Backend::Native);
        } else if let Some(l) = a.strip_prefix("-O").filter(|l| matches!(*l, "0" | "1" | "2" | "3")) {
            o.opt = Some(l.parse().unwrap());
        } else if a == "-I" {
            i += 1;
            o.lib_paths.push(args.get(i).ok_or("-I takes a folder")?.clone());
        } else if let Some(v) = a.strip_prefix("--lib-path=") {
            o.lib_paths.push(v.to_string());
        } else if let Some(v) = a.strip_prefix("-I") {
            o.lib_paths.push(v.to_string());
        } else if let Some(v) = a.strip_prefix("--kernel=") {
            o.kernel = Some(v.to_string());
        } else if let Some(v) = a.strip_prefix("--grid=") {
            o.grid = Some(num("--grid", v)?);
        } else if let Some(v) = a.strip_prefix("--block=") {
            o.block = Some(num("--block", v)?);
        } else if let Some(v) = a.strip_prefix("--arg=") {
            o.args.push(v.to_string());
        } else if a.starts_with('-') {
            return Err(format!("`{a}` is not an option of --record or --rerun; they take:\n{USAGE}"));
        } else if o.program.is_none() {
            o.program = Some(a.to_string());
        } else {
            return Err(format!("two programs given: `{}` and `{a}`", o.program.as_deref().unwrap_or("")));
        }
        i += 1;
    }
    Ok(o)
}

/// `--record` and `--rerun`: the exit status of the compiler.
pub fn main(args: &[String]) -> i32 {
    let o = match parse_options(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("Y: {e}");
            return 1;
        }
    };
    let r = match (&o.record, &o.rerun) {
        (Some(_), Some(_)) => Err("--record and --rerun are two commands; give one".to_string()),
        (Some(_), None) => record(&o),
        (None, Some(_)) => rerun(&o),
        (None, None) => Err(format!("give --record=FILE or --rerun FILE:\n{USAGE}")),
    };
    match r {
        Ok(code) => code,
        Err(e) => {
            eprintln!("Y: {e}");
            1
        }
    }
}

// ── paths ────────────────────────────────────────────────────────────────

/// `path` relative to the folder `base` (both made absolute first), with `/`
/// between parts.
fn relative(base: &Path, path: &Path) -> Result<String, String> {
    let b = std::fs::canonicalize(base).map_err(|e| format!("{}: {e}", base.display()))?;
    let p = std::fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bc: Vec<Component> = b.components().collect();
    let pc: Vec<Component> = p.components().collect();
    let common = bc.iter().zip(&pc).take_while(|(x, y)| x == y).count();
    let mut parts: Vec<String> = vec!["..".to_string(); bc.len() - common];
    for c in &pc[common..] {
        let s = c.as_os_str().to_str().ok_or_else(|| format!("{} is not UTF-8", path.display()))?;
        parts.push(s.to_string());
    }
    if parts.is_empty() {
        return Ok(".".into());
    }
    Ok(parts.join("/"))
}

/// The folder a record is in.
fn record_dir(record: &Path) -> PathBuf {
    match record.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

// ── the program ──────────────────────────────────────────────────────────

fn parse_file(path: &Path) -> Result<Program, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let tokens = crate::lexer::Lexer::new(&text).tokenize();
    crate::parser::Parser::new(tokens).parse_program().map_err(|e| format!("{}: {e}", path.display()))
}

/// The program's source files, the main one first, then each file it
/// imports, found as the compiler finds them: beside the main file, then in
/// each library folder.
fn source_files(main: &Path, lib_paths: &[String]) -> Result<(Program, Vec<PathBuf>), String> {
    let prog = parse_file(main)?;
    let parent = main.parent().unwrap_or(Path::new("")).to_path_buf();
    let mut files = vec![main.to_path_buf()];
    let mut seen = vec![std::fs::canonicalize(main).map_err(|e| format!("{}: {e}", main.display()))?];
    let mut queue: Vec<Item> = prog.items.clone();
    let mut i = 0;
    while i < queue.len() {
        if let Item::Import(imp) = &queue[i] {
            let mut rel = PathBuf::new();
            for s in &imp.path {
                rel.push(s);
            }
            rel.set_extension("ysu");
            let mut target = parent.join(&rel);
            if !target.exists() {
                if let Some(t) = lib_paths.iter().map(|l| Path::new(l).join(&rel)).find(|c| c.exists()) {
                    target = t;
                }
            }
            if target.exists() {
                let c = std::fs::canonicalize(&target).map_err(|e| format!("{}: {e}", target.display()))?;
                if !seen.contains(&c) {
                    seen.push(c);
                    let sub = parse_file(&target)?;
                    queue.extend(sub.items);
                    files.push(target);
                }
            }
        }
        i += 1;
    }
    Ok((prog, files))
}

// ── what a GPU run is given ──────────────────────────────────────────────

#[derive(Clone, Debug)]
enum Arg {
    /// A buffer read from a file: its bytes, and the file's path as given.
    File { param: String, path: String, bytes: Vec<u8> },
    /// A buffer of zeros, `count` elements.
    Zeros { param: String, count: u64 },
    /// A scalar: its text and the bits passed to the kernel.
    Scalar { param: String, text: String, bits: u64 },
}

impl Arg {
    fn param(&self) -> &str {
        match self {
            Arg::File { param, .. } | Arg::Zeros { param, .. } | Arg::Scalar { param, .. } => param,
        }
    }
}

fn elem_bytes(t: Ty) -> u64 {
    match t {
        Ty::Int(i) => i.bits as u64 / 8,
        Ty::Float(Fw::F32) => 4,
        Ty::Float(Fw::F64) => 8,
        Ty::Bool => 1,
    }
}

/// A scalar argument's bits, read as its parameter's type.
fn scalar_bits(t: Ty, text: &str) -> Result<u64, String> {
    match t {
        Ty::Int(i) => {
            let v: i128 = text.parse().map_err(|_| format!("`{text}` is not an integer"))?;
            let (lo, hi): (i128, i128) = if i.signed {
                (-(1i128 << (i.bits - 1)), (1i128 << (i.bits - 1)) - 1)
            } else {
                (0, (1i128 << i.bits) - 1)
            };
            if v < lo || v > hi {
                return Err(format!("{v} does not fit {}", i.name()));
            }
            let mask: u128 = if i.bits == 64 { u64::MAX as u128 } else { (1u128 << i.bits) - 1 };
            Ok((v as u128 & mask) as u64)
        }
        Ty::Float(Fw::F32) => text.parse::<f32>().map(|f| f.to_bits() as u64).map_err(|_| format!("`{text}` is not a number")),
        Ty::Float(Fw::F64) => text.parse::<f64>().map(f64::to_bits).map_err(|_| format!("`{text}` is not a number")),
        Ty::Bool => Err("a Bool parameter".into()),
    }
}

/// A scalar's value as a signed number, for a `@min_len`.
fn scalar_value(t: Ty, bits: u64) -> i128 {
    match t {
        Ty::Int(i) if i.signed && i.bits == 32 => bits as u32 as i32 as i128,
        Ty::Int(i) if i.signed => bits as i64 as i128,
        _ => bits as i128,
    }
}

/// The kernel's arguments, read and checked against its parameters before
/// anything runs: one per parameter, each buffer at least its `@min_len`
/// long, the accumulator of `drift_add_to` given as zeros.
fn gpu_args(kernel: &KernelDecl, given: &[String], base: Option<&Path>) -> Result<Vec<Arg>, String> {
    let facts = reproducible::kernel_facts(kernel)
        .ok_or_else(|| format!("kernel `{}` has a buffer without a @min_len", kernel.name))?;
    if given.len() != kernel.params.len() {
        let names: Vec<&str> = kernel.params.iter().map(|p| p.name.as_str()).collect();
        return Err(format!(
            "kernel `{}` takes {} arguments ({}), and {} --arg were given",
            kernel.name,
            names.len(),
            names.join(", "),
            given.len()
        ));
    }
    let mut out = Vec::new();
    for (p, g) in kernel.params.iter().zip(given) {
        if let Some(elem) = reproducible::buffer_elem(&p.ty) {
            let size = elem_bytes(elem);
            if let Some(n) = g.strip_prefix("zeros:") {
                let count: u64 = n.parse().map_err(|_| format!("`--arg={g}` for `{}`: zeros:N takes a count", p.name))?;
                out.push(Arg::Zeros { param: p.name.clone(), count });
            } else {
                let path = match base {
                    Some(b) => b.join(g),
                    None => PathBuf::from(g),
                };
                let bytes = std::fs::read(&path).map_err(|e| format!("`--arg={g}` for buffer `{}`: {e}", p.name))?;
                if bytes.len() as u64 % size != 0 {
                    return Err(format!(
                        "`{g}` holds {} bytes, which is not a whole number of {} elements of `{}`",
                        bytes.len(),
                        elem.name(),
                        p.name
                    ));
                }
                out.push(Arg::File { param: p.name.clone(), path: g.clone(), bytes });
            }
        } else {
            let t = Ty::of(&p.ty).ok_or_else(|| format!("parameter `{}` has a type --record does not pass", p.name))?;
            let bits = scalar_bits(t, g).map_err(|e| format!("`--arg={g}` for `{}`: {e}", p.name))?;
            out.push(Arg::Scalar { param: p.name.clone(), text: g.clone(), bits });
        }
    }
    // Lengths.
    for (name, elem, ml) in &facts.buffers {
        let a = out.iter().find(|a| a.param() == name).expect("one argument per parameter");
        let count = match a {
            Arg::File { bytes, .. } => bytes.len() as u64 / elem_bytes(*elem),
            Arg::Zeros { count, .. } => *count,
            Arg::Scalar { .. } => unreachable!("a buffer"),
        };
        let (need, how): (i128, String) = match ml {
            MinLen::Literal(v) => (*v as i128, v.to_string()),
            MinLen::Param(n) => {
                let p = kernel.params.iter().find(|p| &p.name == n).expect("checked");
                let t = Ty::of(&p.ty).expect("checked");
                let Some(Arg::Scalar { bits, .. }) = out.iter().find(|a| a.param() == n) else {
                    return Err(format!("the @min_len of `{name}` is `{n}`, which is not given a number"));
                };
                (scalar_value(t, *bits), n.clone())
            }
        };
        if need < 0 || need > reproducible::MAX_MIN_LEN as i128 {
            return Err(format!("the @min_len of `{name}` ({how}) is {need}, outside 0 to 2^48"));
        }
        if (count as i128) < need {
            return Err(format!("buffer `{name}` holds {count} elements, and its @min_len({how}) is {need}"));
        }
        if facts.drift.contains(name) && facts.written.contains(name) {
            return Err(format!("`{name}` is drift_add_to's and is stored to"));
        }
    }
    // The accumulator of `drift_add_to` starts at zero, or the total is
    // wrong; its first argument is the accumulator.
    let mut acc = None;
    crate::ast::for_each_stmt_in(&kernel.body.stmts, &mut |s| {
        if let crate::ast::Stmt::Expr(crate::ast::Expr::Call { func, args, .. }) = s {
            if matches!(&**func, crate::ast::Expr::Ident(f, _) if f == "drift_add_to") {
                if let Some(crate::ast::Expr::Ident(n, _)) = args.first() {
                    acc = Some(n.clone());
                }
            }
        }
    });
    if let Some(acc) = acc {
        match out.iter().find(|a| a.param() == acc) {
            Some(Arg::Zeros { .. }) => {}
            _ => return Err(format!("`{acc}` is drift_add_to's accumulator, which starts at zero: give it as --arg=zeros:3")),
        }
    }
    Ok(out)
}

/// The buffers a run's result is read from: those the kernel stores to and
/// those `drift_add_to` writes, in parameter order.
fn output_params(kernel: &KernelDecl) -> Vec<String> {
    let facts = reproducible::kernel_facts(kernel).unwrap_or_default();
    kernel
        .params
        .iter()
        .filter(|p| facts.written.contains(&p.name) || facts.drift.contains(&p.name))
        .map(|p| p.name.clone())
        .collect()
}

// ── what runs, and what it gives ─────────────────────────────────────────

#[derive(Clone, Debug)]
struct RunSpec {
    backend: Backend,
    opt: u8,
    kernel: String,
    grid: u32,
    block: u32,
}

#[derive(Clone, Debug, Default)]
struct Outcome {
    /// Host runs: standard output and the exit status (`0`, `1`, `signal 8`).
    stdout_sha256: String,
    stdout_bytes: usize,
    exit: String,
    /// GPU runs: each output buffer, and the CUDA status if the kernel
    /// stopped, with the first line it printed.
    outputs: Vec<(String, String, usize)>,
    stopped: String,
    message: String,
    /// The machine, in order.
    machine: Vec<(String, String)>,
    /// The compiled program's SHA-256 and what it is.
    artifact: (String, String),
}

/// A fresh folder for one run's files.
struct Scratch {
    dir: PathBuf,
    files: Vec<PathBuf>,
}

impl Scratch {
    fn new() -> Result<Self, String> {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("y-run-{}-{nanos}", std::process::id()));
        std::fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(Self { dir, files: Vec::new() })
    }
    fn file(&mut self, name: &str) -> PathBuf {
        let p = self.dir.join(name);
        self.files.push(p.clone());
        p
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for f in &self.files {
            let _ = std::fs::remove_file(f);
        }
        let _ = std::fs::remove_dir(&self.dir);
    }
}

/// The kernel driver's version from `/proc/driver/nvidia/version` (its
/// first number with dots, and whether it is the open module), and nothing
/// else: the line also names the user and host that built the module.
fn driver_version(build: &str) -> String {
    let line = first_line(build);
    let v = line
        .split_whitespace()
        .find(|w| w.contains('.') && w.chars().all(|c| c.is_ascii_digit() || c == '.'))
        .unwrap_or("unknown");
    if line.contains("Open Kernel Module") {
        format!("{v} (open kernel module)")
    } else {
        v.to_string()
    }
}

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").trim().to_string()
}

fn host_machine() -> Vec<(String, String)> {
    let mut m = Vec::new();
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| t.lines().find(|l| l.starts_with("model name")).and_then(|l| l.split_once(':')).map(|(_, v)| v.trim().to_string()))
        .unwrap_or_default();
    m.push(("cpu".into(), cpu));
    let os = format!(
        "{} {}",
        std::fs::read_to_string("/proc/sys/kernel/ostype").unwrap_or_default().trim(),
        std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default().trim()
    );
    m.push(("os".into(), os.trim().to_string()));
    let glibc = unsafe {
        let p = gnu_get_libc_version();
        if p.is_null() { String::new() } else { std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned() }
    };
    m.push(("glibc".into(), glibc));
    m
}

fn compiler_identity(exe: &Path) -> Vec<(String, String)> {
    let commit = env!("Y_GIT_COMMIT");
    let dirty = match env!("Y_GIT_DIRTY") {
        "yes" => "yes",
        "no" => "no",
        _ => "unknown",
    };
    vec![
        ("version".into(), env!("CARGO_PKG_VERSION").into()),
        ("commit".into(), if commit.is_empty() { "unknown".into() } else { commit.into() }),
        ("sources_differ_from_commit".into(), dirty.into()),
        ("binary_sha256".into(), std::fs::read(exe).map(|b| sha256_hex(&b)).unwrap_or_default()),
    ]
}

fn lib_args(lib_paths: &[String]) -> Vec<String> {
    lib_paths.iter().flat_map(|l| ["-I".to_string(), l.clone()]).collect()
}

/// The compiler's output when a step fails, shortened.
fn tail(out: &std::process::Output) -> String {
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let lines: Vec<&str> = text.lines().collect();
    let from = lines.len().saturating_sub(30);
    lines[from..].join("\n")
}

fn exit_text(status: &std::process::ExitStatus) -> String {
    use std::os::unix::process::ExitStatusExt;
    match (status.code(), status.signal()) {
        (Some(c), _) => c.to_string(),
        (None, Some(s)) => format!("signal {s}"),
        _ => "unknown".into(),
    }
}

fn run_host(exe: &Path, program: &Path, lib_paths: &[String], spec: &RunSpec) -> Result<Outcome, String> {
    let mut out = Outcome { machine: host_machine(), ..Outcome::default() };
    let opt = format!("-O{}", spec.opt);
    let result = match spec.backend {
        Backend::Native => {
            let mut scratch = Scratch::new()?;
            let bin = scratch.file("program");
            let built = Command::new(exe)
                .arg(program)
                .arg(&opt)
                .args(lib_args(lib_paths))
                .arg("-o")
                .arg(&bin)
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("cannot run the compiler: {e}"))?;
            if !built.status.success() || !bin.exists() {
                return Err(format!("the program did not compile:\n{}", tail(&built)));
            }
            let clang = Command::new("clang").arg("--version").output().map(|o| first_line(&String::from_utf8_lossy(&o.stdout))).unwrap_or_default();
            out.machine.push(("clang".into(), clang));
            out.artifact = ("native binary".into(), std::fs::read(&bin).map(|b| sha256_hex(&b)).unwrap_or_default());
            Command::new(&bin).stdin(Stdio::null()).output().map_err(|e| format!("cannot run the program: {e}"))?
        }
        Backend::Jit => {
            let run = Command::new(exe)
                .arg(program)
                .arg("--jit")
                .arg(&opt)
                .args(lib_args(lib_paths))
                .env(CHILD_ENV, "jit")
                .stdin(Stdio::null())
                .output()
                .map_err(|e| format!("cannot run the compiler: {e}"))?;
            let err = String::from_utf8_lossy(&run.stderr);
            if !err.contains(CHILD_RUNNING) {
                return Err(format!("the program did not compile:\n{}", tail(&run)));
            }
            let llvm = err
                .lines()
                .find_map(|l| l.strip_prefix("[CPU JIT] LLVM "))
                .and_then(|l| l.split(',').next())
                .unwrap_or("")
                .to_string();
            out.machine.push(("llvm".into(), llvm));
            out.artifact = ("none (the JIT compiles in memory)".into(), String::new());
            run
        }
        Backend::Gpu => unreachable!("a host run"),
    };
    out.stdout_sha256 = sha256_hex(&result.stdout);
    out.stdout_bytes = result.stdout.len();
    out.exit = exit_text(&result.status);
    Ok(out)
}

fn run_gpu(exe: &Path, program: &Path, lib_paths: &[String], spec: &RunSpec, kernel: &KernelDecl, args: &[Arg]) -> Result<Outcome, String> {
    let mut out = Outcome { machine: host_machine(), ..Outcome::default() };
    let mut scratch = Scratch::new()?;
    let ptx = scratch.file("kernel.ptx");
    let built = Command::new(exe)
        .arg(program)
        .arg("--emit-ptx")
        .args(lib_args(lib_paths))
        .arg("-o")
        .arg(&ptx)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run the compiler: {e}"))?;
    if !built.status.success() || !ptx.exists() {
        return Err(format!("the program did not compile:\n{}", tail(&built)));
    }
    out.artifact = ("ptx".into(), std::fs::read(&ptx).map(|b| sha256_hex(&b)).unwrap_or_default());
    let identity = scratch.file("identity");
    // The launch file names the scratch folder once; each buffer line holds
    // only names of files in it, so a folder with spaces in its path (a
    // TMPDIR) cannot split a line wrongly.
    let mut text = format!(
        "dir {}\nptx kernel.ptx\nkernel {}\ngrid {}\nblock {}\nidentity identity\n",
        scratch.dir.display(),
        spec.kernel,
        spec.grid,
        spec.block,
    );
    let outputs = output_params(kernel);
    let mut out_files = Vec::new();
    for (i, a) in args.iter().enumerate() {
        let p = kernel.params.iter().find(|p| p.name == a.param()).expect("one argument per parameter");
        let wanted = outputs.contains(&p.name);
        let out_name = if wanted {
            let f = scratch.file(&format!("out{i}"));
            out_files.push((p.name.clone(), f));
            format!("out{i}")
        } else {
            "-".into()
        };
        match a {
            Arg::File { bytes, .. } => {
                let f = scratch.file(&format!("in{i}"));
                std::fs::write(&f, bytes).map_err(|e| format!("{}: {e}", f.display()))?;
                text.push_str(&format!("buffer {} in{i} {out_name}\n", bytes.len()));
            }
            Arg::Zeros { count, .. } => {
                let size = elem_bytes(reproducible::buffer_elem(&p.ty).expect("a buffer"));
                text.push_str(&format!("buffer {} zeros {out_name}\n", count * size));
            }
            Arg::Scalar { bits, .. } => text.push_str(&format!("scalar {bits}\n")),
        }
    }
    let spec_file = scratch.file("launch");
    std::fs::write(&spec_file, text).map_err(|e| format!("{}: {e}", spec_file.display()))?;
    let run = Command::new(exe)
        .arg(LAUNCH_CHILD)
        .arg(&spec_file)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run the launcher: {e}"))?;
    if let Ok(id) = std::fs::read_to_string(&identity) {
        for l in id.lines() {
            if let Some((k, v)) = l.split_once(' ') {
                out.machine.push((k.to_string(), v.to_string()));
            }
        }
    }
    let code = run.status.code();
    if code == Some(NO_GPU_EXIT) {
        return Err("no GPU: CUDA found no device".into());
    }
    if code == Some(STOPPED_EXIT) {
        let err = String::from_utf8_lossy(&run.stderr);
        out.stopped = err.lines().find_map(|l| l.strip_prefix("stopped: ")).unwrap_or("").to_string();
        out.message = first_line(&String::from_utf8_lossy(&run.stdout));
        return Ok(out);
    }
    if code != Some(0) {
        return Err(format!("the launch failed:\n{}", tail(&run)));
    }
    for (name, f) in out_files {
        let bytes = std::fs::read(&f).map_err(|e| format!("{}: {e}", f.display()))?;
        out.outputs.push((name, sha256_hex(&bytes), bytes.len()));
    }
    out.stdout_sha256 = sha256_hex(&run.stdout);
    out.stdout_bytes = run.stdout.len();
    Ok(out)
}

/// The GPU launch child: reads the launch file `--record` wrote, launches
/// the kernel once, and writes the output buffers. Prints nothing on
/// standard output itself, so that holds only what the kernel printed.
/// Exit 0 when the launch ended, 3 when the kernel stopped (the CUDA status
/// on standard error), 5 with no GPU, 4 on any other failure.
pub fn launch_child_main(spec: &str) -> i32 {
    match launch_child(spec) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("{e}");
            4
        }
    }
}

fn launch_child(spec: &str) -> Result<i32, String> {
    use crate::cuda_runtime::CudaContext;
    let text = std::fs::read_to_string(spec).map_err(|e| format!("{spec}: {e}"))?;
    let (mut dir, mut ptx, mut kernel, mut grid, mut block, mut identity) = (None, None, None, 0u32, 0u32, None);
    enum Param {
        Buffer(usize, Option<String>, Option<String>),
        Scalar(u64),
    }
    let mut params = Vec::new();
    for l in text.lines() {
        // The folder may hold spaces; it is the rest of its line.
        if let Some(d) = l.strip_prefix("dir ") {
            dir = Some(PathBuf::from(d));
            continue;
        }
        let w: Vec<&str> = l.split(' ').collect();
        match w.as_slice() {
            ["ptx", p] => ptx = Some(p.to_string()),
            ["kernel", k] => kernel = Some(k.to_string()),
            ["grid", g] => grid = g.parse().map_err(|_| "bad grid")?,
            ["block", b] => block = b.parse().map_err(|_| "bad block")?,
            ["identity", p] => identity = Some(p.to_string()),
            // `buffer BYTES IN OUT`: IN a file of the folder or `zeros`, OUT
            // a file of the folder or `-`.
            ["buffer", n, input, output] => {
                let n: usize = n.parse().map_err(|_| "bad buffer size")?;
                let input = (*input != "zeros").then(|| input.to_string());
                let output = (*output != "-").then(|| output.to_string());
                params.push(Param::Buffer(n, input, output));
            }
            ["scalar", v] => params.push(Param::Scalar(v.parse().map_err(|_| "bad scalar")?)),
            [""] => {}
            _ => return Err(format!("bad launch line `{l}`")),
        }
    }
    let (Some(dir), Some(ptx), Some(kernel), Some(identity)) = (dir, ptx, kernel, identity) else {
        return Err("an incomplete launch file".into());
    };
    let in_dir = |name: &str| dir.join(name);
    let (ptx, identity) = (in_dir(&ptx), in_dir(&identity));
    let Some(ctx) = CudaContext::new() else {
        eprintln!("no GPU");
        return Ok(NO_GPU_EXIT);
    };
    let major = ctx.device_attribute(75).unwrap_or(0);
    let minor = ctx.device_attribute(76).unwrap_or(0);
    let mut id = format!("gpu {}\ncompute_capability {major}.{minor}\n", ctx.device_name());
    if let Ok(d) = ctx.cache_identity() {
        id.push_str(&format!(
            "cuda_driver {}.{}\nnvidia_driver {}\n",
            d.driver_version / 1000,
            (d.driver_version % 1000) / 10,
            driver_version(&d.driver_build)
        ));
    }
    std::fs::write(&identity, id).map_err(|e| format!("{}: {e}", identity.display()))?;
    let code = std::fs::read_to_string(&ptx).map_err(|e| format!("{}: {e}", ptx.display()))?;
    let module = ctx.load_ptx(&code, &kernel)?;
    let mut buffers = Vec::new();
    let mut values = Vec::new();
    for p in &params {
        match p {
            Param::Buffer(n, input, _) => {
                let b = ctx.alloc((*n).max(1))?;
                match input {
                    Some(f) => {
                        let bytes = std::fs::read(in_dir(f)).map_err(|e| format!("{f}: {e}"))?;
                        if bytes.len() != *n {
                            return Err(format!("{f} holds {} bytes, not {n}", bytes.len()));
                        }
                        if !bytes.is_empty() {
                            ctx.memcpy_htod_at(&b, 0, &bytes)?;
                        }
                    }
                    None => ctx.memset_u8(&b, 0)?,
                }
                values.push(b.device_ptr());
                buffers.push(Some(b));
            }
            Param::Scalar(v) => {
                values.push(*v);
                buffers.push(None);
            }
        }
    }
    ctx.launch(&module, (grid, 1, 1), (block, 1, 1), 0, &values)?;
    if let Err(e) = ctx.synchronize() {
        use std::io::Write;
        let _ = std::io::stdout().flush();
        // A Y stop ends the launch with CUDA_ERROR_ASSERT (710). Any other
        // failure (a timeout, a fault of the machine) is not a result of the
        // program, and is not recorded as one.
        if e.ends_with("(CUresult 710)") {
            eprintln!("stopped: CUresult 710");
            return Ok(STOPPED_EXIT);
        }
        return Err(format!("the launch failed: {e}"));
    }
    for (p, b) in params.iter().zip(&buffers) {
        if let (Param::Buffer(n, _, Some(out)), Some(b)) = (p, b) {
            let mut bytes = vec![0u8; *n];
            if *n > 0 {
                ctx.memcpy_dtoh_at(&mut bytes, b, 0)?;
            }
            std::fs::write(in_dir(out), &bytes).map_err(|e| format!("{out}: {e}"))?;
        }
    }
    Ok(0)
}

// ── writing and reading a record ─────────────────────────────────────────

fn q(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn obj(fields: &[(String, String)], indent: &str) -> String {
    let inner: Vec<String> = fields.iter().map(|(k, v)| format!("{indent}  {}: {}", q(k), v)).collect();
    format!("{{\n{}\n{indent}}}", inner.join(",\n"))
}

fn strings(fields: &[(String, String)]) -> Vec<(String, String)> {
    fields.iter().map(|(k, v)| (k.clone(), q(v))).collect()
}

/// UTC now, as `2026-12-16T21:40:05Z`.
fn utc_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // Howard Hinnant's civil-from-days.
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

struct Record {
    sources: Vec<(String, String)>,
    lib_paths: Vec<String>,
    spec: RunSpec,
    args: Vec<Arg>,
    compiler: Vec<(String, String)>,
    outcome: Outcome,
    recorded: String,
}

fn write_record(r: &Record) -> String {
    let mut top: Vec<(String, String)> = vec![
        ("format".into(), q(FORMAT)),
        ("recorded".into(), q(&r.recorded)),
    ];
    let sources: Vec<String> = r
        .sources
        .iter()
        .map(|(p, h)| obj(&[("path".into(), q(p)), ("sha256".into(), q(h))], "    "))
        .collect();
    top.push(("sources".into(), format!("[\n    {}\n  ]", sources.join(",\n    "))));
    let libs: Vec<String> = r.lib_paths.iter().map(|l| q(l)).collect();
    top.push(("lib_paths".into(), format!("[{}]", libs.join(", "))));
    let mut run = vec![("backend".to_string(), q(r.spec.backend.name()))];
    if r.spec.backend == Backend::Gpu {
        run.push(("kernel".into(), q(&r.spec.kernel)));
        run.push(("grid".into(), r.spec.grid.to_string()));
        run.push(("block".into(), r.spec.block.to_string()));
        let args: Vec<String> = r
            .args
            .iter()
            .map(|a| match a {
                Arg::File { param, path, bytes } => obj(
                    &[
                        ("param".into(), q(param)),
                        ("file".into(), q(path)),
                        ("sha256".into(), q(&sha256_hex(bytes))),
                        ("bytes".into(), bytes.len().to_string()),
                    ],
                    "      ",
                ),
                Arg::Zeros { param, count } => obj(&[("param".into(), q(param)), ("zeros".into(), count.to_string())], "      "),
                Arg::Scalar { param, text, .. } => obj(&[("param".into(), q(param)), ("value".into(), q(text))], "      "),
            })
            .collect();
        run.push(("args".into(), format!("[\n      {}\n    ]", args.join(",\n      "))));
    } else {
        run.push(("opt".into(), q(&format!("-O{}", r.spec.opt))));
    }
    top.push(("run".into(), obj(&run, "  ")));
    top.push(("compiler".into(), obj(&strings(&r.compiler), "  ")));
    top.push(("machine".into(), obj(&strings(&r.outcome.machine), "  ")));
    top.push((
        "artifact".into(),
        obj(&[("kind".into(), q(&r.outcome.artifact.0)), ("sha256".into(), q(&r.outcome.artifact.1))], "  "),
    ));
    top.push(("result".into(), result_json(&r.spec, &r.outcome)));
    format!("{}\n", obj(&top, ""))
}

fn result_json(spec: &RunSpec, o: &Outcome) -> String {
    let mut f = Vec::new();
    if spec.backend == Backend::Gpu {
        f.push(("stopped".to_string(), q(&o.stopped)));
        if !o.stopped.is_empty() {
            f.push(("first_message".into(), q(&o.message)));
        } else {
            let outs: Vec<String> = o
                .outputs
                .iter()
                .map(|(p, h, n)| obj(&[("param".into(), q(p)), ("sha256".into(), q(h)), ("bytes".into(), n.to_string())], "      "))
                .collect();
            f.push(("outputs".into(), format!("[\n      {}\n    ]", outs.join(",\n      "))));
        }
    } else {
        f.push(("stdout_sha256".into(), q(&o.stdout_sha256)));
        f.push(("stdout_bytes".into(), o.stdout_bytes.to_string()));
        f.push(("exit".into(), q(&o.exit)));
    }
    obj(&f, "  ")
}

fn s(j: &Json, key: &str) -> Result<String, String> {
    j.get(key).and_then(Json::scalar).ok_or_else(|| format!("the record has no `{key}`"))
}

fn pairs(j: Option<&Json>) -> Vec<(String, String)> {
    match j {
        Some(Json::Obj(f)) => f.iter().filter_map(|(k, v)| v.scalar().map(|v| (k.clone(), v))).collect(),
        _ => Vec::new(),
    }
}

// ── --record ─────────────────────────────────────────────────────────────

fn current_exe() -> Result<PathBuf, String> {
    std::env::current_exe().map_err(|e| format!("cannot find this compiler's own binary: {e}"))
}

fn record(o: &Options) -> Result<i32, String> {
    let record_path = PathBuf::from(o.record.as_deref().expect("checked"));
    let Some(program) = &o.program else {
        return Err(format!("--record needs a program:\n{USAGE}"));
    };
    let mut program = PathBuf::from(program);
    if program.extension().is_none() {
        program.set_extension("ysu");
    }
    let exe = current_exe()?;
    let (prog, files) = source_files(&program, &o.lib_paths)?;
    let base = record_dir(&record_path);
    if !base.is_dir() {
        return Err(format!("the record's folder {} does not exist", base.display()));
    }
    let mut sources = Vec::new();
    for f in &files {
        let bytes = std::fs::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
        sources.push((relative(&base, f)?, sha256_hex(&bytes)));
    }
    let mut libs = Vec::new();
    for l in &o.lib_paths {
        libs.push(relative(&base, Path::new(l))?);
    }
    let (spec, args, outcome) = if let Some(kname) = &o.kernel {
        if o.backend.is_some() || o.opt.is_some() {
            return Err("a kernel runs on the GPU: --jit, --native and -O are for a program's `main`".into());
        }
        let kernel = find_kernel(&prog, kname)?;
        let (Some(grid), Some(block)) = (o.grid, o.block) else {
            return Err("a kernel's run needs --grid=G and --block=B (one-dimensional)".into());
        };
        check_shape(grid, block)?;
        let args = gpu_args(&kernel, &o.args, None)?;
        let spec = RunSpec { backend: Backend::Gpu, opt: 0, kernel: kname.clone(), grid, block };
        let outcome = run_gpu(&exe, &program, &o.lib_paths, &spec, &kernel, &args)?;
        (spec, args, outcome)
    } else {
        if o.grid.is_some() || o.block.is_some() || !o.args.is_empty() {
            return Err("--grid, --block and --arg are for a kernel: name it with --kernel=NAME".into());
        }
        let main_ok = prog.items.iter().any(|i| matches!(i, Item::Func(f) if f.name == "main" && f.reproducible.is_some()));
        if !main_ok {
            return Err(format!(
                "{}'s `main` is not @reproducible; --record runs a program whose result is the same on every machine",
                program.display()
            ));
        }
        let backend = o.backend.unwrap_or(Backend::Native);
        let opt = o.opt.unwrap_or(if backend == Backend::Jit { 3 } else { 2 });
        let spec = RunSpec { backend, opt, kernel: String::new(), grid: 0, block: 0 };
        let outcome = run_host(&exe, &program, &o.lib_paths, &spec)?;
        (spec, Vec::new(), outcome)
    };
    // A file's path in the record is relative to the record's folder.
    let args = args
        .into_iter()
        .map(|a| match a {
            Arg::File { param, path, bytes } => relative(&base, Path::new(&path)).map(|path| Arg::File { param, path, bytes }),
            other => Ok(other),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let r = Record {
        sources,
        lib_paths: libs,
        spec,
        args,
        compiler: compiler_identity(&exe),
        outcome,
        recorded: utc_now(),
    };
    let text = write_record(&r);
    let tmp = record_path.with_extension("yrun.part");
    std::fs::write(&tmp, &text).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &record_path).map_err(|e| format!("{}: {e}", record_path.display()))?;
    println!("Y: recorded {} in {}", describe(&r.spec, &r.outcome), record_path.display());
    println!("   result: {}", result_text(&r.spec, &r.outcome));
    Ok(0)
}

fn find_kernel(prog: &Program, name: &str) -> Result<KernelDecl, String> {
    let k = prog
        .items
        .iter()
        .find_map(|i| match i {
            Item::Kernel(k) if k.name == name => Some(k.clone()),
            _ => None,
        })
        .ok_or_else(|| format!("the program has no kernel `{name}`"))?;
    if k.reproducible.is_none() {
        return Err(format!("kernel `{name}` is not @reproducible; --record runs a kernel whose result is the same on every GPU"));
    }
    Ok(k)
}

fn check_shape(grid: u32, block: u32) -> Result<(), String> {
    if !(1..=1024).contains(&block) {
        return Err(format!("--block={block}: a block holds 1 to 1024 threads"));
    }
    if grid == 0 || grid as u64 * block as u64 > 1 << 31 {
        return Err(format!("--grid={grid} --block={block}: a @reproducible kernel takes 1 to 2147483648 threads"));
    }
    Ok(())
}

fn describe(spec: &RunSpec, o: &Outcome) -> String {
    let m = |k: &str| o.machine.iter().find(|(x, _)| x == k).map(|(_, v)| v.clone()).unwrap_or_default();
    match spec.backend {
        Backend::Gpu => format!(
            "kernel `{}` with grid {} and block {} on {} (compute capability {})",
            spec.kernel,
            spec.grid,
            spec.block,
            m("gpu"),
            m("compute_capability")
        ),
        b => format!("`main` {} at -O{} on {}", if b == Backend::Jit { "under the JIT" } else { "natively" }, spec.opt, m("cpu")),
    }
}

fn result_text(spec: &RunSpec, o: &Outcome) -> String {
    if spec.backend == Backend::Gpu {
        if !o.stopped.is_empty() {
            return format!("the kernel stopped ({}): {}", o.stopped, o.message);
        }
        let outs: Vec<String> = o.outputs.iter().map(|(p, h, n)| format!("{p} {n} bytes sha256 {}", &h[..16])).collect();
        outs.join("; ")
    } else {
        format!("exit {}, {} bytes of output, sha256 {}", o.exit, o.stdout_bytes, &o.stdout_sha256[..16])
    }
}

// ── --rerun ──────────────────────────────────────────────────────────────

fn rerun(o: &Options) -> Result<i32, String> {
    if o.program.is_some() {
        return Err("--rerun reads the program from the record; give no program".into());
    }
    if o.kernel.is_some() || !o.args.is_empty() || !o.lib_paths.is_empty() {
        return Err("--rerun takes the kernel, its arguments and the library folders from the record".into());
    }
    let record_path = PathBuf::from(o.rerun.as_deref().expect("checked"));
    let text = std::fs::read(&record_path).map_err(|e| format!("{}: {e}", record_path.display()))?;
    let j = P { b: &text, i: 0 }.value().map_err(|e| format!("{}: not a record: {e}", record_path.display()))?;
    if s(&j, "format")? != FORMAT {
        return Err(format!("{}: the record's format is not `{FORMAT}`", record_path.display()));
    }
    let base = record_dir(&record_path);
    // The sources and the inputs must be the ones recorded.
    let sources = j.get("sources").and_then(Json::arr).ok_or("the record has no `sources`")?;
    let mut files = Vec::new();
    for src in sources {
        let rel = s(src, "path")?;
        let want = s(src, "sha256")?;
        let path = base.join(&rel);
        let bytes = std::fs::read(&path).map_err(|e| format!("cannot rerun: {rel}: {e}"))?;
        let have = sha256_hex(&bytes);
        if have != want {
            return Err(format!("cannot rerun: {rel} is not the file recorded (sha256 {} recorded, {} now)", &want[..16], &have[..16]));
        }
        files.push(path);
    }
    let program = files.first().cloned().ok_or("the record names no source")?;
    let lib_paths: Vec<String> = j
        .get("lib_paths")
        .and_then(Json::arr)
        .unwrap_or(&[])
        .iter()
        .filter_map(Json::scalar)
        .map(|l| base.join(l).display().to_string())
        .collect();
    let (prog, now_files) = source_files(&program, &lib_paths)?;
    if now_files.len() != files.len() {
        return Err(format!(
            "cannot rerun: the program now reads {} source files, and the record lists {}",
            now_files.len(),
            files.len()
        ));
    }
    let run = j.get("run").ok_or("the record has no `run`")?;
    let backend = Backend::parse(&s(run, "backend")?).ok_or("the record's backend is unknown")?;
    let exe = current_exe()?;
    let recorded_result = j.get("result").ok_or("the record has no `result`")?;
    let recorded_machine = pairs(j.get("machine"));
    let recorded_compiler = pairs(j.get("compiler"));
    let compiler = compiler_identity(&exe);

    let (old_spec, new_spec, outcome) = if backend == Backend::Gpu {
        if o.backend.is_some() || o.opt.is_some() {
            return Err("a kernel's record reruns on the GPU: --jit, --native and -O are for a program's `main`".into());
        }
        let kname = s(run, "kernel")?;
        let grid: u32 = s(run, "grid")?.parse().map_err(|_| "the record's grid is not a number")?;
        let block: u32 = s(run, "block")?.parse().map_err(|_| "the record's block is not a number")?;
        let kernel = find_kernel(&prog, &kname)?;
        let mut given = Vec::new();
        for a in run.get("args").and_then(Json::arr).ok_or("the record has no `args`")? {
            let param = s(a, "param")?;
            if let Ok(f) = s(a, "file") {
                let want = s(a, "sha256")?;
                let bytes = std::fs::read(base.join(&f)).map_err(|e| format!("cannot rerun: {f}: {e}"))?;
                let have = sha256_hex(&bytes);
                if have != want {
                    return Err(format!("cannot rerun: {f}, the input of `{param}`, is not the file recorded (sha256 {} recorded, {} now)", &want[..16], &have[..16]));
                }
                given.push(f);
            } else if let Ok(n) = s(a, "zeros") {
                given.push(format!("zeros:{n}"));
            } else {
                given.push(s(a, "value")?);
            }
        }
        let args = gpu_args(&kernel, &given, Some(&base))?;
        // A new block alone keeps the threads: the grid covers at least as
        // many as were recorded.
        let new_block = o.block.unwrap_or(block);
        let new_grid = o.grid.unwrap_or_else(|| {
            let threads = grid as u64 * block as u64;
            threads.div_ceil(new_block as u64) as u32
        });
        check_shape(new_grid, new_block)?;
        let old = RunSpec { backend, opt: 0, kernel: kname.clone(), grid, block };
        let new = RunSpec { backend, opt: 0, kernel: kname, grid: new_grid, block: new_block };
        let outcome = run_gpu(&exe, &program, &lib_paths, &new, &kernel, &args)?;
        (old, new, outcome)
    } else {
        if o.grid.is_some() || o.block.is_some() {
            return Err("--grid and --block are for a kernel's record".into());
        }
        let opt: u8 = s(run, "opt")?.trim_start_matches("-O").parse().map_err(|_| "the record's -O is not a level")?;
        let new_backend = o.backend.unwrap_or(backend);
        let new_opt = o.opt.unwrap_or(if new_backend == backend { opt } else if new_backend == Backend::Jit { 3 } else { 2 });
        let old = RunSpec { backend, opt, kernel: String::new(), grid: 0, block: 0 };
        let new = RunSpec { backend: new_backend, opt: new_opt, kernel: String::new(), grid: 0, block: 0 };
        let outcome = run_host(&exe, &program, &lib_paths, &new)?;
        (old, new, outcome)
    };

    // What changed between the two runs, besides the result.
    let mut changed = Vec::new();
    if old_spec.backend != new_spec.backend {
        changed.push(format!("backend {} -> {}", old_spec.backend.name(), new_spec.backend.name()));
    }
    if old_spec.backend != Backend::Gpu && old_spec.opt != new_spec.opt {
        changed.push(format!("-O{} -> -O{}", old_spec.opt, new_spec.opt));
    }
    if old_spec.grid != new_spec.grid || old_spec.block != new_spec.block {
        changed.push(format!("grid {} block {} -> grid {} block {}", old_spec.grid, old_spec.block, new_spec.grid, new_spec.block));
    }
    for (k, v) in compiler.iter().chain(outcome.machine.iter()) {
        let old = recorded_compiler.iter().chain(recorded_machine.iter()).find(|(x, _)| x == k).map(|(_, v)| v.as_str());
        if old != Some(v.as_str()) {
            changed.push(format!("{k}: {} -> {v}", old.unwrap_or("(not recorded)")));
        }
    }
    // A fact recorded then and not now (a JIT run has no clang; a sandbox
    // may hide the GPU driver) is named too, not left out.
    for (k, v) in recorded_compiler.iter().chain(recorded_machine.iter()) {
        if !compiler.iter().chain(outcome.machine.iter()).any(|(x, _)| x == k) {
            changed.push(format!("{k}: {v} -> (not recorded)"));
        }
    }
    println!("Y: rerun of {}", record_path.display());
    println!("   recorded {}: {}", s(&j, "recorded").unwrap_or_default(), describe_recorded(&old_spec, &recorded_machine));
    println!("   now: {}", describe(&new_spec, &outcome));
    if changed.is_empty() {
        println!("   nothing differs in what ran it");
    } else {
        println!("   what differs in what ran it:");
        for c in &changed {
            println!("     {c}");
        }
    }
    let differences = compare(&new_spec, recorded_result, &outcome);
    if differences.is_empty() {
        println!("   result: the same bits ({})", result_text(&new_spec, &outcome));
        Ok(0)
    } else {
        println!("   result: DIFFERENT");
        for d in &differences {
            println!("     {d}");
        }
        Ok(2)
    }
}

fn describe_recorded(spec: &RunSpec, machine: &[(String, String)]) -> String {
    let o = Outcome { machine: machine.to_vec(), ..Outcome::default() };
    describe(spec, &o)
}

/// Each way this run's result differs from the recorded one.
fn compare(spec: &RunSpec, recorded: &Json, now: &Outcome) -> Vec<String> {
    let mut d = Vec::new();
    let g = |k: &str| s(recorded, k).unwrap_or_default();
    if spec.backend == Backend::Gpu {
        let was = g("stopped");
        if was != now.stopped {
            match (was.is_empty(), now.stopped.is_empty()) {
                (true, false) => d.push(format!("the kernel stopped now ({}: {}) and did not stop when recorded", now.stopped, now.message)),
                (false, true) => d.push(format!("the kernel stopped when recorded ({was}) and does not stop now")),
                _ => d.push(format!("the kernel stopped with {was} when recorded and with {} now", now.stopped)),
            }
            return d;
        }
        if !was.is_empty() {
            return d;
        }
        let rec: Vec<(String, String, String)> = recorded
            .get("outputs")
            .and_then(Json::arr)
            .unwrap_or(&[])
            .iter()
            .map(|o| (s(o, "param").unwrap_or_default(), s(o, "sha256").unwrap_or_default(), s(o, "bytes").unwrap_or_default()))
            .collect();
        if rec.len() != now.outputs.len() {
            d.push(format!("{} outputs recorded, {} now", rec.len(), now.outputs.len()));
        }
        for (p, h, n) in &now.outputs {
            match rec.iter().find(|r| &r.0 == p) {
                Some(r) if &r.1 == h && r.2 == n.to_string() => {}
                Some(r) => d.push(format!("`{p}`: sha256 {} ({} bytes) recorded, {} ({n} bytes) now", &r.1.get(..16).unwrap_or(""), r.2, &h[..16])),
                None => d.push(format!("`{p}` was not recorded")),
            }
        }
    } else {
        if g("exit") != now.exit {
            d.push(format!("exit {} recorded, {} now", g("exit"), now.exit));
        }
        if g("stdout_sha256") != now.stdout_sha256 || g("stdout_bytes") != now.stdout_bytes.to_string() {
            d.push(format!(
                "output: sha256 {} ({} bytes) recorded, {} ({} bytes) now",
                g("stdout_sha256").get(..16).unwrap_or(""),
                g("stdout_bytes"),
                &now.stdout_sha256[..16],
                now.stdout_bytes
            ));
        }
    }
    d
}

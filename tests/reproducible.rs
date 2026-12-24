//! `@reproducible` (manual 20.12) and the run record (`--record`,
//! `--rerun`).
//!
//! A `@reproducible` function or kernel gives the same bits on every backend,
//! GPU, launch shape and run, or the program is refused by name. The values
//! the tests expect come from `tests/reproducible_oracle.py`, which shares
//! nothing with the compiler: numpy float32 and float64 scalars, one IEEE
//! operation at a time, and exact rationals for the grid sum. Each refusal
//! sits next to a twin that is accepted, each run-time stop next to a launch
//! that does not stop, and the same code without `@reproducible` is measured
//! to give other bits, so these inputs can see a difference.
//!
//! GPU runs go through a small launcher written here (`LAUNCHER_C`), one
//! child process per launch: a stop ends the launch with CUDA_ERROR_ASSERT,
//! and a failed launch poisons the CUDA context of its process.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[path = "common/pinned.rs"]
mod pinned;

#[path = "common/verification.rs"]
mod verification;

// ── running things ───────────────────────────────────────────────────────

struct Ran {
    code: Option<i32>,
    signal: Option<i32>,
    out: String,
    err: String,
}

impl Ran {
    fn text(&self) -> String {
        let sig = self.signal.map(|s| format!("[killed by signal {s}]\n")).unwrap_or_default();
        format!("{sig}{}{}", self.out, self.err)
    }
}

fn run(cmd: &mut Command, dir: &Path) -> Ran {
    use std::os::unix::process::ExitStatusExt;
    let o = cmd.current_dir(dir).output().expect("start a process");
    Ran {
        code: o.status.code(),
        signal: o.status.signal(),
        out: String::from_utf8_lossy(&o.stdout).into_owned(),
        err: String::from_utf8_lossy(&o.stderr).into_owned(),
    }
}

fn y() -> Command {
    Command::new(env!("CARGO_BIN_EXE_Y"))
}

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("repro_{tag}"), pinned::SM_PINNED)
}

/// The oracle's output; `None` (a skip) when python3 with numpy is missing.
fn oracle(args: &[&str]) -> Option<String> {
    let have = Command::new("python3").args(["-c", "import numpy"]).output().is_ok_and(|o| o.status.success());
    if !verification::prerequisite_available(have, "python3 with numpy (tests/reproducible_oracle.py)") {
        return None;
    }
    let o = Command::new("python3")
        .arg(pinned::repo().join("tests/reproducible_oracle.py"))
        .args(args)
        .output()
        .expect("run the oracle");
    assert!(o.status.success(), "the oracle failed: {}", String::from_utf8_lossy(&o.stderr));
    Some(String::from_utf8(o.stdout).unwrap())
}

fn clang_available() -> bool {
    verification::prerequisite_available(
        Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success()),
        "clang",
    )
}

// ── the GPU launcher ─────────────────────────────────────────────────────

/// `launch PTX KERNEL GX GY GZ BX BY BZ PARAM...`, each PARAM one of
/// `z:BYTES` (a zeroed buffer), `f:FILE` (a buffer holding the file),
/// `a:K:OFFSET` (parameter K's buffer plus OFFSET bytes), `s:VALUE` (a
/// 64-bit scalar); an `o:FILE` after a buffer writes it there after the
/// launch. Exit 0 when the launch ended, 3 on CUDA_ERROR_ASSERT (710, a Y
/// stop), 4 on any other error, 5 with no GPU, 2 on a bad command line.
const LAUNCHER_C: &str = r#"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef int R;
typedef unsigned long long U;
int main(int argc, char **argv) {
    if (argc < 9) return 2;
    void *h = dlopen("libcuda.so.1", RTLD_NOW);
    if (!h) return 5;
    R (*init)(unsigned) = (R (*)(unsigned))dlsym(h, "cuInit");
    R (*dev)(int *, int) = (R (*)(int *, int))dlsym(h, "cuDeviceGet");
    R (*ctx)(void **, unsigned, int) = (R (*)(void **, unsigned, int))dlsym(h, "cuCtxCreate_v2");
    R (*load)(void **, const void *) = (R (*)(void **, const void *))dlsym(h, "cuModuleLoadData");
    R (*getf)(void **, void *, const char *) = (R (*)(void **, void *, const char *))dlsym(h, "cuModuleGetFunction");
    R (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) =
        (R (*)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **))dlsym(h, "cuLaunchKernel");
    R (*sync)(void) = (R (*)(void))dlsym(h, "cuCtxSynchronize");
    R (*alloc)(U *, size_t) = (R (*)(U *, size_t))dlsym(h, "cuMemAlloc_v2");
    R (*htod)(U, const void *, size_t) = (R (*)(U, const void *, size_t))dlsym(h, "cuMemcpyHtoD_v2");
    R (*dtoh)(void *, U, size_t) = (R (*)(void *, U, size_t))dlsym(h, "cuMemcpyDtoH_v2");
    R (*memset8)(U, unsigned char, size_t) = (R (*)(U, unsigned char, size_t))dlsym(h, "cuMemsetD8_v2");
    if (!init || !dev || !ctx || !load || !getf || !launch || !sync || !alloc || !htod || !dtoh || !memset8) return 5;
    int d; void *c, *m, *f;
    if (init(0) || dev(&d, 0)) return 5;
    if (ctx(&c, 0, d)) return 5;
    FILE *in = fopen(argv[1], "rb");
    if (!in) return 2;
    fseek(in, 0, SEEK_END); long n = ftell(in); fseek(in, 0, SEEK_SET);
    char *text = calloc(n + 1, 1);
    if (fread(text, 1, n, in) != (size_t)n) return 2;
    fclose(in);
    R r = load(&m, text);
    if (r) { fprintf(stderr, "load %d\n", r); return 4; }
    if ((r = getf(&f, m, argv[2]))) { fprintf(stderr, "function %d\n", r); return 4; }
    unsigned g[3], b[3];
    for (int i = 0; i < 3; i++) { g[i] = (unsigned)strtoul(argv[3 + i], 0, 10); b[i] = (unsigned)strtoul(argv[6 + i], 0, 10); }
    U vals[64]; U sizes[64]; void *ptrs[64]; const char *outs[64];
    int np = 0;
    for (int i = 9; i < argc; i++) {
        char *a = argv[i];
        if (!strncmp(a, "o:", 2)) { if (np == 0) return 2; outs[np - 1] = a + 2; continue; }
        if (np == 64) return 2;
        outs[np] = 0; sizes[np] = 0;
        if (!strncmp(a, "z:", 2)) {
            U bytes = strtoull(a + 2, 0, 10);
            if (alloc(&vals[np], bytes ? bytes : 1)) return 4;
            if (bytes && memset8(vals[np], 0, bytes)) return 4;
            sizes[np] = bytes;
        } else if (!strncmp(a, "f:", 2)) {
            FILE *fi = fopen(a + 2, "rb");
            if (!fi) return 2;
            fseek(fi, 0, SEEK_END); long len = ftell(fi); fseek(fi, 0, SEEK_SET);
            char *bytes = malloc(len ? len : 1);
            if (fread(bytes, 1, len, fi) != (size_t)len) return 2;
            fclose(fi);
            if (alloc(&vals[np], len ? len : 1)) return 4;
            if (len && htod(vals[np], bytes, len)) return 4;
            sizes[np] = len;
        } else if (!strncmp(a, "a:", 2)) {
            int k; U off;
            if (sscanf(a + 2, "%d:%llu", &k, &off) != 2 || k < 0 || k >= np) return 2;
            vals[np] = vals[k] + off;
        } else if (!strncmp(a, "s:", 2)) {
            vals[np] = (U)strtoll(a + 2, 0, 10);
        } else return 2;
        ptrs[np] = &vals[np];
        np++;
    }
    if ((r = launch(f, g[0], g[1], g[2], b[0], b[1], b[2], 0, 0, ptrs, 0))) { fprintf(stderr, "launch %d\n", r); return 4; }
    r = sync();
    fflush(stdout);
    if (r == 710) { fprintf(stderr, "CUDA_ERROR_ASSERT\n"); return 3; }
    if (r) { fprintf(stderr, "sync %d\n", r); return 4; }
    for (int i = 0; i < np; i++) {
        if (!outs[i]) continue;
        char *bytes = malloc(sizes[i] ? sizes[i] : 1);
        if (sizes[i] && dtoh(bytes, vals[i], sizes[i])) return 4;
        FILE *o = fopen(outs[i], "wb");
        if (!o || fwrite(bytes, 1, sizes[i], o) != sizes[i]) return 2;
        fclose(o);
    }
    return 0;
}
"#;

/// The launcher, built once with clang; `None` (a skip) when it cannot be
/// built or there is no GPU.
fn launcher() -> Option<PathBuf> {
    static L: OnceLock<Option<PathBuf>> = OnceLock::new();
    let l = L.get_or_init(|| {
        let dir = pinned::scratch("repro_launcher");
        std::fs::write(dir.join("launch.c"), LAUNCHER_C).unwrap();
        let bin = dir.join("launch");
        let built = Command::new("clang").args(["-O1", "-o"]).arg(&bin).arg(dir.join("launch.c")).arg("-ldl").output();
        if !built.is_ok_and(|o| o.status.success()) {
            return None;
        }
        let probe = dir.join("probe.ptx");
        std::fs::write(&probe, ".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry k()\n{\n\tret;\n}\n").unwrap();
        let gpu = Command::new(&bin)
            .arg(&probe)
            .args(["k", "1", "1", "1", "1", "1", "1"])
            .output()
            .is_ok_and(|o| o.status.code() == Some(0));
        gpu.then_some(bin)
    });
    if verification::prerequisite_available(l.is_some(), "a GPU and clang to build the launcher") {
        l.clone()
    } else {
        None
    }
}

/// One GPU process at a time from this file. With two at once, the driver
/// (620.73.04) crashed in `cuCtxSynchronize` (SIGSEGV inside libcuda.so.1)
/// after the stop of a 2^31 + 1024-thread launch, 3 runs of 4; alone it
/// never did.
fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static G: std::sync::Mutex<()> = std::sync::Mutex::new(());
    G.lock().unwrap_or_else(|e| e.into_inner())
}

/// Launch `kernel` of `ptx` (in `dir`) with grid `g` and block `b`.
fn launch(dir: &Path, ptx: &str, kernel: &str, g: [u32; 3], b: [u32; 3], params: &[String]) -> Ran {
    let l = launcher().expect("checked by the caller");
    let _gpu = gpu_lock();
    let mut c = Command::new(l);
    c.arg(ptx).arg(kernel);
    for v in g.iter().chain(b.iter()) {
        c.arg(v.to_string());
    }
    c.args(params);
    run(&mut c, dir)
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

fn emit_ptx(dir: &Path, file: &str, src: &str) -> String {
    std::fs::write(dir.join(file), src).unwrap();
    let ptx = file.replace(".ysu", ".ptx");
    let r = run(y().args([file, "--emit-ptx", "-o", &ptx]), dir);
    assert_eq!(r.code, Some(0), "{file} did not compile to PTX:\n{}", r.text());
    ptx
}

fn u32s(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn u64s(bytes: &[u8]) -> Vec<u64> {
    bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

// ── the functions every backend computes ─────────────────────────────────

/// Nine functions over F32 and F64 (a polynomial with a decimal literal, a
/// quotient, a Horner loop, float-integer conversions and comparisons) and
/// the generator of their inputs, which includes zeros of both signs, both
/// infinities, a NaN with a payload, the least subnormal, the most negative
/// subnormal and the largest finite value. The oracle computes the same.
const FUNCS: &str = r#"@reproducible
fn mix(i: U64) -> U64 {
    let mut z: U64 = i * 6364136223846793005 + 1442695040888963407;
    z = z ^ (z >> 33);
    z = z * 3935559000370003845;
    z = z ^ (z >> 29);
    return z;
}

@reproducible
fn f32_of(z: U64) -> F32 {
    let sel: U64 = z & 15;
    let r: U32 = (z >> 32) as U32;
    if sel == 0 {
        let k: U64 = (z >> 4) & 7;
        let mut b: U32 = 0;
        if k == 1 { b = 2147483648; }
        if k == 2 { b = 2139095040; }
        if k == 3 { b = 4286578688; }
        if k == 4 { b = 2143289635; }
        if k == 5 { b = 1; }
        if k == 6 { b = 2155872255; }
        if k == 7 { b = 2139095039; }
        return f32_from_bits(b);
    }
    if sel < 8 {
        let e: U32 = ((r >> 23) & 15) + 120;
        return f32_from_bits((r & 2155872255) | (e << 23));
    }
    return f32_from_bits(r);
}

@reproducible
fn f64_of(z: U64) -> F64 {
    let sel: U64 = z & 15;
    let one: U64 = 1;
    let sign: U64 = one << 63;
    if sel == 0 {
        let k: U64 = (z >> 4) & 7;
        let mut b: U64 = 0;
        if k == 1 { b = sign; }
        if k == 2 { b = 9218868437227405312; }
        if k == 3 { b = sign | 9218868437227405312; }
        if k == 4 { b = 9221120237041090851; }
        if k == 5 { b = 1; }
        if k == 6 { b = sign | 4503599627370495; }
        if k == 7 { b = 9218868437227405311; }
        return f64_from_bits(b);
    }
    if sel < 8 {
        let e: U64 = ((z >> 52) & 31) + 1008;
        return f64_from_bits((z & (sign | 4503599627370495)) | (e << 52));
    }
    return f64_from_bits(z);
}

@reproducible
fn poly32(x: F32, y: F32) -> F32 {
    let t: F32 = x * 0.1 + y;
    return t * t - 3.0 * x;
}

@reproducible
fn quot32(x: F32, y: F32) -> F32 {
    return (x + 1.0) / y;
}

@reproducible
fn horner32(x: F32) -> F32 {
    let mut acc: F32 = 0.5;
    @invariant(j >= 0)
    for j in 0..6 {
        acc = acc * x + 0.25;
    }
    return acc;
}

@reproducible
fn conv32(x: F32, n: I32) -> F32 {
    let k: I32 = x as I32;
    return (n as F32) * x - (k as F32);
}

@reproducible
fn cmp32(x: F32, y: F32) -> I32 {
    let mut r: I32 = 0;
    if x < y { r = r + 1; }
    if x != y { r = r + 2; }
    if x == x { r = r + 4; }
    if x >= y { r = r + 8; }
    return r;
}

@reproducible
fn poly64(x: F64, y: F64) -> F64 {
    let t: F64 = x * 0.1 + y;
    return t * t - 3.0 * x;
}

@reproducible
fn quot64(x: F64, y: F64) -> F64 {
    return (x + 1.0) / y;
}

@reproducible
fn horner64(x: F64) -> F64 {
    let mut acc: F64 = 0.5;
    @invariant(j >= 0)
    for j in 0..6 {
        acc = acc * x + 0.25;
    }
    return acc;
}

@reproducible
fn conv64(x: F64, n: I32) -> F64 {
    let k: I64 = x as I64;
    return (n as F64) * x - (k as F64);
}
"#;

/// The nine function names, in the order the programs print them.
const NAMES: [&str; 9] = ["poly32", "quot32", "horner32", "conv32", "cmp32", "poly64", "quot64", "horner64", "conv64"];

fn host_main(n: usize, reproducible: bool) -> String {
    let mut m = String::new();
    if reproducible {
        m.push_str("@reproducible\n");
    }
    m.push_str(&format!(
        "fn main() -> I32 {{\n    @invariant(i >= 0)\n    for i in 0..{n} {{\n        let b: U64 = (i as U64) * 5;\n        \
         let x: F32 = f32_of(mix(b));\n        let y: F32 = f32_of(mix(b + 1));\n        \
         let k: I32 = ((mix(b + 2) & 255) as I32) - 128;\n        let xd: F64 = f64_of(mix(b + 3));\n        \
         let yd: F64 = f64_of(mix(b + 4));\n"
    ));
    for call in [
        "f32_to_bits(poly32(x, y)) as I64",
        "f32_to_bits(quot32(x, y)) as I64",
        "f32_to_bits(horner32(x)) as I64",
        "f32_to_bits(conv32(x, k)) as I64",
        "cmp32(x, y) as I64",
        "f64_to_bits(poly64(xd, yd)) as I64",
        "f64_to_bits(quot64(xd, yd)) as I64",
        "f64_to_bits(horner64(xd)) as I64",
        "f64_to_bits(conv64(xd, k)) as I64",
    ] {
        m.push_str(&format!("        print_int({call});\n        println(\"\");\n"));
    }
    m.push_str("    }\n    return 0;\n}\n");
    m
}

/// A kernel computing the nine values of element `i` into nine buffers.
/// `reproducible` false gives the same kernel without `@reproducible` (and
/// so without `@min_len`).
fn gpu_kernel(reproducible: bool) -> String {
    let (attr, ml) = if reproducible { ("@reproducible\n", "@min_len(n) ") } else { ("", "") };
    let bufs: Vec<String> = [("P32", "U32"), ("Q32", "U32"), ("H32", "U32"), ("C32", "U32"), ("M32", "I32"), ("P64", "U64"), ("Q64", "U64"), ("H64", "U64"), ("C64", "U64")]
        .iter()
        .map(|(n, t)| format!("{ml}{n}: GlobalMemory<{t}>"))
        .collect();
    format!(
        "{attr}kernel values({}, n: I32) {{\n    let i = global_thread_id();\n    if i < n {{\n        \
         let b: U64 = (i as U64) * 5;\n        let x: F32 = f32_of(mix(b));\n        let y: F32 = f32_of(mix(b + 1));\n        \
         let k: I32 = ((mix(b + 2) & 255) as I32) - 128;\n        let xd: F64 = f64_of(mix(b + 3));\n        \
         let yd: F64 = f64_of(mix(b + 4));\n        P32[i] = f32_to_bits(poly32(x, y));\n        \
         Q32[i] = f32_to_bits(quot32(x, y));\n        H32[i] = f32_to_bits(horner32(x));\n        \
         C32[i] = f32_to_bits(conv32(x, k));\n        M32[i] = cmp32(x, y);\n        P64[i] = f64_to_bits(poly64(xd, yd));\n        \
         Q64[i] = f64_to_bits(quot64(xd, yd));\n        H64[i] = f64_to_bits(horner64(xd));\n        \
         C64[i] = f64_to_bits(conv64(xd, k));\n    }}\n}}\n\nfn main() {{}}\n",
        bufs.join(", ")
    )
}

/// The inputs of element i as FUNCS makes them (x, y, k, xd, yd), as the
/// bytes of five buffers, for a kernel that reads them.
fn inputs(n: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    fn mix(i: u64) -> u64 {
        let mut z = i.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        z ^= z >> 33;
        z = z.wrapping_mul(3935559000370003845);
        z ^ (z >> 29)
    }
    const S32: [u32; 8] = [0, 0x8000_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0123, 1, 0x807F_FFFF, 0x7F7F_FFFF];
    const S64: [u64; 8] = [
        0,
        0x8000_0000_0000_0000,
        0x7FF0_0000_0000_0000,
        0xFFF0_0000_0000_0000,
        0x7FF8_0000_0000_0123,
        1,
        0x800F_FFFF_FFFF_FFFF,
        0x7FEF_FFFF_FFFF_FFFF,
    ];
    let f32_of = |z: u64| -> u32 {
        let r = (z >> 32) as u32;
        match z & 15 {
            0 => S32[((z >> 4) & 7) as usize],
            1..=7 => (r & 0x807F_FFFF) | ((((r >> 23) & 15) + 120) << 23),
            _ => r,
        }
    };
    let f64_of = |z: u64| -> u64 {
        match z & 15 {
            0 => S64[((z >> 4) & 7) as usize],
            1..=7 => (z & 0x800F_FFFF_FFFF_FFFF) | ((((z >> 52) & 31) + 1008) << 52),
            _ => z,
        }
    };
    let (mut x, mut y, mut k, mut xd, mut yd) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..n as u64 {
        x.extend(f32_of(mix(5 * i)).to_le_bytes());
        y.extend(f32_of(mix(5 * i + 1)).to_le_bytes());
        k.extend((((mix(5 * i + 2) & 255) as i32) - 128).to_le_bytes());
        xd.extend(f64_of(mix(5 * i + 3)).to_le_bytes());
        yd.extend(f64_of(mix(5 * i + 4)).to_le_bytes());
    }
    (x, y, k, xd, yd)
}

/// The nine values computed inline from five input buffers; the plain
/// version has neither `@reproducible` nor `@min_len`.
fn inline_kernel(reproducible: bool) -> String {
    let (attr, ml) = if reproducible { ("@reproducible\n", "@min_len(n) ") } else { ("", "") };
    let params: Vec<String> = [
        ("X", "F32"), ("Yv", "F32"), ("KK", "I32"), ("XD", "F64"), ("YD", "F64"),
        ("P32", "U32"), ("Q32", "U32"), ("H32", "U32"), ("C32", "U32"), ("M32", "I32"),
        ("P64", "U64"), ("Q64", "U64"), ("H64", "U64"), ("C64", "U64"),
    ]
    .iter()
    .map(|(n, t)| format!("{ml}{n}: GlobalMemory<{t}>"))
    .collect();
    let mut body = String::from(
        "    let i = global_thread_id();\n    if i < n {\n        let x: F32 = X[i];\n        let y: F32 = Yv[i];\n        \
         let k: I32 = KK[i];\n        let xd: F64 = XD[i];\n        let yd: F64 = YD[i];\n",
    );
    for (w, a, b, pre) in [("32", "x", "y", ""), ("64", "xd", "yd", "d")] {
        let ty = if w == "32" { "F32" } else { "F64" };
        let it = if w == "32" { "I32" } else { "I64" };
        body.push_str(&format!(
            "        let t{pre}: {ty} = {a} * 0.1 + {b};\n        P{w}[i] = f{w}_to_bits(t{pre} * t{pre} - 3.0 * {a});\n        \
             Q{w}[i] = f{w}_to_bits(({a} + 1.0) / {b});\n        let mut acc{pre}: {ty} = 0.5;\n        @invariant(j >= 0)\n        \
             for j in 0..6 {{\n            acc{pre} = acc{pre} * {a} + 0.25;\n        }}\n        H{w}[i] = f{w}_to_bits(acc{pre});\n        \
             let kx{pre}: {it} = {a} as {it};\n        C{w}[i] = f{w}_to_bits((k as {ty}) * {a} - (kx{pre} as {ty}));\n"
        ));
        if w == "32" {
            body.push_str(
                "        let mut r: I32 = 0;\n        if x < y {\n            r = r + 1;\n        }\n        if x != y {\n            r = r + 2;\n        }\n        \
                 if x == x {\n            r = r + 4;\n        }\n        if x >= y {\n            r = r + 8;\n        }\n        M32[i] = r;\n",
            );
        }
    }
    body.push_str("    }\n");
    format!("{attr}kernel inline_values({}, n: I32) {{\n{body}}}\n\nfn main() {{}}\n", params.join(", "))
}

fn plain(funcs: &str) -> String {
    funcs.replace("@reproducible\n", "")
}

/// The values a program printed, after the JIT's own lines when `jit`.
fn printed(r: &Ran, jit: bool) -> Vec<i64> {
    let text = if jit {
        let marker = "Running main...\n";
        let i = r.out.find(marker).unwrap_or_else(|| panic!("the JIT did not run main:\n{}", r.text()));
        &r.out[i + marker.len()..]
    } else {
        &r.out
    };
    text.lines().map(|l| l.trim().parse().unwrap_or_else(|_| panic!("not a number: {l:?}"))).collect()
}

/// The nine GPU buffers of `values`, as the host prints them (each value as
/// an I64), element by element.
fn gpu_values(dir: &Path, ptx: &str, n: usize, g: u32, b: u32, inputs: &[&str]) -> Result<Vec<i64>, String> {
    let mut params: Vec<String> = inputs.iter().map(|s| s.to_string()).collect();
    for (k, wide) in [false, false, false, false, false, true, true, true, true].iter().enumerate() {
        params.push(format!("z:{}", n * if *wide { 8 } else { 4 }));
        params.push(format!("o:out{k}_{g}_{b}.bin"));
    }
    params.push(format!("s:{n}"));
    let kernel = if inputs.is_empty() { "values" } else { "inline_values" };
    let r = launch(dir, ptx, kernel, [g, 1, 1], [b, 1, 1], &params);
    if r.code != Some(0) {
        return Err(format!("the launch failed: {}", r.text()));
    }
    let cols: Vec<Vec<i64>> = (0..9)
        .map(|k| {
            let bytes = std::fs::read(dir.join(format!("out{k}_{g}_{b}.bin"))).unwrap();
            match k {
                0..=3 => u32s(&bytes).into_iter().map(|v| v as i64).collect(),
                4 => u32s(&bytes).into_iter().map(|v| v as i32 as i64).collect(),
                _ => u64s(&bytes).into_iter().map(|v| v as i64).collect(),
            }
        })
        .collect();
    Ok((0..n).flat_map(|i| cols.iter().map(move |c| c[i])).collect())
}

/// For each of the nine functions, how many of `n` elements differ.
fn differences(a: &[i64], b: &[i64]) -> [usize; 9] {
    assert_eq!(a.len(), b.len());
    let mut d = [0; 9];
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            d[k % 9] += 1;
        }
    }
    d
}

fn named(d: &[usize; 9]) -> String {
    NAMES.iter().zip(d).map(|(n, c)| format!("{n} {c}")).collect::<Vec<_>>().join(", ")
}

// ── 1. refusals ──────────────────────────────────────────────────────────

struct Refusal {
    name: &'static str,
    /// The backend that compiles both programs.
    flag: &'static str,
    bad: &'static str,
    /// What the compiler prints for `bad`.
    says: &'static str,
    /// What `reproducible::check` says of `bad`, parsed: the same as `says`,
    /// or its own message where an earlier stage (the type checker) refuses
    /// the program first, or "" where the parser refuses it.
    own: &'static str,
    good: &'static str,
    /// The backend that compiles `good`.
    good_flag: &'static str,
}

const fn r(name: &'static str, flag: &'static str, bad: &'static str, says: &'static str, good: &'static str) -> Refusal {
    Refusal { name, flag, bad, says, own: says, good, good_flag: flag }
}

/// Refused by the type checker before the @reproducible checker runs.
const fn typed(name: &'static str, bad: &'static str, says: &'static str, own: &'static str, good: &'static str) -> Refusal {
    Refusal { name, flag: H, bad, says, own, good, good_flag: H }
}

/// Refused by the parser or an emitter: nothing for the checker to say.
const fn early(name: &'static str, flag: &'static str, bad: &'static str, says: &'static str, good: &'static str, good_flag: &'static str) -> Refusal {
    Refusal { name, flag, bad, says, own: "", good, good_flag }
}

const H: &str = "--emit-llvm";
const K: &str = "--emit-ptx";

const REFUSALS: &[Refusal] = &[
    r(
        "loop_counting_in_u32",
        H,
        "@reproducible\nfn f(n: U32) -> U32 {\n    let mut s: U32 = 0;\n    @invariant(k >= 0)\n    for k in 0..n {\n        s = s + k;\n    }\n    return s;\n}\nfn main() -> I32 {\n    return f(4) as I32;\n}\n",
        "Line 5: in @reproducible function `f`: the loop counts in U32; @reproducible loops count in I32 or I64",
        "@reproducible\nfn f(n: I32) -> I32 {\n    let mut s: I32 = 0;\n    @invariant(k >= 0)\n    for k in 0..n {\n        s = s + k;\n    }\n    return s;\n}\nfn main() -> I32 {\n    return f(4);\n}\n",
    ),
    r(
        "recursion",
        H,
        "@reproducible\nfn f(x: I32) -> I32 {\n    if x > 0 {\n        return f(x - 1);\n    }\n    return 0;\n}\nfn main() -> I32 { return f(3); }\n",
        "Line 2: @reproducible function `f` calls itself, directly or through another function",
        "@reproducible\nfn g(x: I32) -> I32 { return x; }\n@reproducible\nfn f(x: I32) -> I32 {\n    if x > 0 {\n        return g(x - 1);\n    }\n    return 0;\n}\nfn main() -> I32 { return f(3); }\n",
    ),
    r(
        "mutual_recursion",
        H,
        "@reproducible\nfn f(x: I32) -> I32 {\n    if x > 0 {\n        return h(x - 1);\n    }\n    return 0;\n}\n@reproducible\nfn h(x: I32) -> I32 { return f(x); }\nfn main() -> I32 { return f(3); }\n",
        "@reproducible function `f` calls itself, directly or through another function",
        "@reproducible\nfn f(x: I32) -> I32 {\n    if x > 0 {\n        return h(x - 1);\n    }\n    return 0;\n}\n@reproducible\nfn h(x: I32) -> I32 { return x; }\nfn main() -> I32 { return f(3); }\n",
    ),
    r(
        "untyped_float_let",
        H,
        "@reproducible\nfn f(x: F32) -> F32 {\n    let t = 2.5;\n    return x * t;\n}\nfn main() {}\n",
        "Line 3: in @reproducible function `f`: the value of `t` is a float literal on its own; give it a type, F32 or F64",
        "@reproducible\nfn f(x: F32) -> F32 {\n    let t: F32 = 2.5;\n    return x * t;\n}\nfn main() {}\n",
    ),
    r(
        "calls_a_plain_function",
        H,
        "fn g(x: F64) -> F64 { return x; }\n@reproducible\nfn f(x: F64) -> F64 { return g(x); }\nfn main() {}\n",
        "`g` is not @reproducible; a @reproducible function calls only @reproducible functions",
        "@reproducible\nfn g(x: F64) -> F64 { return x; }\n@reproducible\nfn f(x: F64) -> F64 { return g(x); }\nfn main() {}\n",
    ),
    r(
        "two_float_literals",
        H,
        "@reproducible\nfn f(x: F64) -> F64 { return x * (0.1 + 0.2); }\nfn main() {}\n",
        "`+` of two float literals; write their value as one literal",
        "@reproducible\nfn f(x: F64) -> F64 { return x * 0.30000000000000004; }\nfn main() {}\n",
    ),
    typed(
        "f32_and_f64",
        "@reproducible\nfn f(x: F32, y: F64) -> F64 { return x + y; }\nfn main() {}\n",
        "Line 2: binary operands mismatch: expected F32, got F64",
        "`+` of an F32 and an F64; convert one with `as`",
        "@reproducible\nfn f(x: F32, y: F64) -> F64 { return (x as F64) + y; }\nfn main() {}\n",
    ),
    typed(
        "integer_and_float",
        "@reproducible\nfn f(x: F64, n: I32) -> F64 { return x * n; }\nfn main() {}\n",
        "Line 2: binary operands mismatch: expected F64, got I32",
        "`*` of an integer and a float; convert one with `as`",
        "@reproducible\nfn f(x: F64, n: I32) -> F64 { return x * (n as F64); }\nfn main() {}\n",
    ),
    r(
        "integer_literal_beside_a_float",
        H,
        "@reproducible\nfn f(x: F64) -> F64 { return x * 2; }\nfn main() {}\n",
        "(or write `2.0`, not `2`)",
        "@reproducible\nfn f(x: F64) -> F64 { return x * 2.0; }\nfn main() {}\n",
    ),
    typed(
        "cast_of_a_literal",
        "@reproducible\nfn f(x: F32) -> F32 {\n    let a: F32 = 0.1 as F32;\n    return x * a;\n}\nfn main() {}\n",
        "Line 3: Cast of a literal: write the literal at the type you want",
        "a literal cast with `as`; write the F32 literal itself",
        "@reproducible\nfn f(x: F32) -> F32 {\n    let a: F32 = 0.1;\n    return x * a;\n}\nfn main() {}\n",
    ),
    typed(
        "tan",
        "@reproducible\nfn f(x: F64) -> F64 { return tan(x); }\nfn main() {}\n",
        "Line 2: argument 1 of `tan` must be a Interval, got `F64`",
        "`tan` is refused: Y has no version of it that gives the same bits everywhere; it has sqrt, fma, exp, log, sin, cos and pow",
        "@reproducible\nfn f(x: F64) -> F64 { return sin(x) / cos(x); }\nfn main() {}\n",
    ),
    r(
        "sqrtf",
        H,
        "@reproducible\nfn f(x: F32) -> F32 { return sqrtf(x); }\nfn main() {}\n",
        "`sqrtf` is refused: write `sqrt`, which takes an F32 or an F64 and gives the same bits everywhere",
        "@reproducible\nfn f(x: F32) -> F32 { return sqrt(x); }\nfn main() {}\n",
    ),
    r(
        "pow_of_two_types",
        H,
        "@reproducible\nfn f(x: F64, y: F32) -> F64 { return pow(x, y); }\nfn main() {}\n",
        "the arguments of `pow` have one type: argument 1 is F64 and argument 2 is F32; convert one with `as`",
        "@reproducible\nfn f(x: F64, y: F32) -> F64 { return pow(x, y as F64); }\nfn main() {}\n",
    ),
    typed(
        "min",
        "@reproducible\nfn f(x: F64, y: F64) -> F64 { return min(x, y); }\nfn main() {}\n",
        "Line 2: argument 1 of `min` must be a Interval, got `F64`",
        "`min` is refused: write it with `if`, so every backend compares the same way",
        "@reproducible\nfn f(x: F64, y: F64) -> F64 {\n    if x < y {\n        return x;\n    }\n    return y;\n}\nfn main() {}\n",
    ),
    r(
        "a_const",
        H,
        "const K2: F64 = 2.0;\n@reproducible\nfn f(x: F64) -> F64 { return x * K2; }\nfn main() {}\n",
        "`K2` is not a local or a parameter (a `const` or global is not part of @reproducible)",
        "@reproducible\nfn f(x: F64) -> F64 {\n    let k2: F64 = 2.0;\n    return x * k2;\n}\nfn main() {}\n",
    ),
    r(
        "with_error_bound",
        H,
        "@reproducible\n@error_bound(abs = 1e-12)\nfn f(@bounds(-1, 1) x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\nfn main() {}\n",
        "@reproducible and @error_bound together",
        "@reproducible\nfn f(x: F64) -> F64 {\n    let y: F64 = x * x;\n    return y + 1.0;\n}\nfn main() {}\n",
    ),
    r(
        "struct_parameter",
        H,
        "struct P {\n    a: I32,\n}\n@reproducible\nfn f(p: P) -> I32 { return 0; }\nfn main() {}\n",
        "parameter `p` has a type @reproducible does not accept",
        "struct P {\n    a: I32,\n}\n@reproducible\nfn f(p: I32) -> I32 { return 0; }\nfn main() {}\n",
    ),
    r(
        "main_returns_a_float",
        H,
        "@reproducible\nfn main() -> F32 {\n    let a: F32 = 1.0;\n    return a;\n}\n",
        "`main` returns I32, I64 or nothing",
        "@reproducible\nfn main() -> I32 {\n    let a: I32 = 1;\n    return a;\n}\n",
    ),
    r(
        "zero_drift_in_a_function",
        H,
        "@reproducible\nfn f(x: F32) -> F32 {\n    @ZeroDrift\n    @bounds(-1000.0, 1000.0)\n    let mut a: F32 = 0.0;\n    a += x;\n    return a;\n}\nfn main() {}\n",
        "`@ZeroDrift` on `a`: in @reproducible code it is accepted in a kernel only",
        "@reproducible\nfn f(x: F32) -> F32 {\n    let mut a: F32 = 0.0;\n    a += x;\n    return a;\n}\nfn main() {}\n",
    ),
    early(
        "given_twice",
        H,
        "@reproducible\n@reproducible\nfn f(x: I32) -> I32 { return x; }\nfn main() {}\n",
        "`@reproducible` is given twice",
        "@reproducible\nfn f(x: I32) -> I32 { return x; }\nfn main() {}\n",
        H,
    ),
    early(
        "not_first_kernel",
        K,
        "@require(sm >= 80)\n@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = 1;\n    }\n}\nfn main() {}\n",
        "Line 2: `@reproducible` comes first, before the item's other attributes",
        "@reproducible\n@require(sm >= 80)\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = 1;\n    }\n}\nfn main() {}\n",
        K,
    ),
    early(
        "before_a_const",
        H,
        "@reproducible\nconst K2: I32 = 1;\nfn main() {}\n",
        "`@reproducible` applies to a `fn` or a `kernel`",
        "const K2: I32 = 1;\nfn main() {}\n",
        H,
    ),
    r(
        "in_a_module",
        H,
        "module m {\n    @reproducible\n    fn f(x: I32) -> I32 { return x; }\n}\nfn main() {}\n",
        "is @reproducible inside a module; @reproducible applies to top-level items",
        "@reproducible\nfn f(x: I32) -> I32 { return x; }\nmodule m {\n    fn g(x: I32) -> I32 { return x; }\n}\nfn main() {}\n",
    ),
    // The same file compiles for the GPU.
    early(
        "llvm_takes_no_reproducible_kernel",
        H,
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = i;\n    }\n}\nfn main() {}\n",
        "Keep host code and kernels in separate files",
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = i;\n    }\n}\nfn main() {}\n",
        K,
    ),
    // Kernels.
    r(
        "print_in_code_a_kernel_runs",
        K,
        "@reproducible\nfn g(x: I32) -> I32 {\n    print_int(x);\n    return x;\n}\n@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = g(i);\n    }\n}\nfn main() {}\n",
        "`print_int` in code a kernel runs: GPU threads print in an order that changes from run to run",
        "@reproducible\nfn g(x: I32) -> I32 {\n    return x;\n}\n@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = g(i);\n    }\n}\nfn main() {}\n",
    ),
    r(
        "block_position",
        K,
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i: I32 = block_idx_x() * 256 + thread_idx_x();\n    if i < n {\n        Y[i] = i;\n    }\n}\nfn main() {}\n",
        "`block_idx_x` is refused: it depends on how the launch is divided into blocks",
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i: I32 = global_thread_id();\n    if i < n {\n        Y[i] = i;\n    }\n}\nfn main() {}\n",
    ),
    r(
        "store_to_the_exact_sums_output",
        K,
        "@reproducible\nkernel total(@min_len(n) X: GlobalMemory<F32>, @min_len(3) ACC: GlobalMemory<I64>, @min_len(1) OUT: GlobalMemory<F32>, n: I32) {\n    \
         @ZeroDrift\n    @bounds(-1000000.0, 1000000.0)\n    let mut acc: F32 = 0.0;\n    let i = global_thread_id();\n    if i < n {\n        \
         acc += X[i];\n        OUT[i] = X[i];\n    }\n    drift_add_to(ACC, OUT, acc);\n}\n\nfn main() {}\n",
        "Line 9: in @reproducible kernel `total`: `OUT` is drift_add_to's; nothing else stores to it",
        "@reproducible\nkernel total(@min_len(n) X: GlobalMemory<F32>, @min_len(3) ACC: GlobalMemory<I64>, @min_len(1) OUT: GlobalMemory<F32>, n: I32) {\n    \
         @ZeroDrift\n    @bounds(-1000000.0, 1000000.0)\n    let mut acc: F32 = 0.0;\n    let i = global_thread_id();\n    if i < n {\n        \
         acc += X[i];\n    }\n    drift_add_to(ACC, OUT, acc);\n}\n\nfn main() {}\n",
    ),
    r(
        "thread_position_in_its_block",
        K,
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i: I32 = thread_idx_x();\n    if i < n {\n        Y[i] = i;\n    }\n}\nfn main() {}\n",
        "`thread_idx_x` is refused: it depends on how the launch is divided into blocks",
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i: I32 = global_thread_id();\n    if i < n {\n        Y[i] = i;\n    }\n}\nfn main() {}\n",
    ),
    r(
        "thread_index_of_another_type",
        K,
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i: I64 = global_thread_id();\n    if i < n as I64 {\n        Y[i] = 1;\n    }\n}\nfn main() {}\n",
        "the value of `i` is I32 where a I64 is expected",
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i: I32 = global_thread_id();\n    if i < n {\n        Y[i] = 1;\n    }\n}\nfn main() {}\n",
    ),
    r(
        "store_to_another_element",
        K,
        "@reproducible\nkernel k(@min_len(n) X: GlobalMemory<F32>, @min_len(n) Y: GlobalMemory<F32>, n: I32) {\n    let i = global_thread_id();\n    if i < n - 1 {\n        Y[i + 1] = X[i] * 2.0;\n    }\n}\nfn main() {}\n",
        "`Y` is stored to at an index other than this thread's own",
        "@reproducible\nkernel k(@min_len(n) X: GlobalMemory<F32>, @min_len(n) Y: GlobalMemory<F32>, n: I32) {\n    let i = global_thread_id();\n    if i < n - 1 {\n        Y[i] = X[i] * 2.0;\n    }\n}\nfn main() {}\n",
    ),
    r(
        "read_another_element_of_a_written_buffer",
        K,
        "@reproducible\nkernel k(@min_len(n) X: GlobalMemory<F32>, @min_len(n) Y: GlobalMemory<F32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = Y[0] + X[i];\n    }\n}\nfn main() {}\n",
        "`Y` is read at an index other than this thread's own",
        // A buffer the kernel only reads is read at any index.
        "@reproducible\nkernel k(@min_len(n) X: GlobalMemory<F32>, @min_len(n) Y: GlobalMemory<F32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = X[0] + X[i];\n    }\n}\nfn main() {}\n",
    ),
    r(
        "no_min_len",
        K,
        "@reproducible\nkernel k(X: GlobalMemory<F32>, @min_len(n) Y: GlobalMemory<F32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = X[i];\n    }\n}\nfn main() {}\n",
        "buffer `X` has no `@min_len(n)`",
        "@reproducible\nkernel k(@min_len(n) X: GlobalMemory<F32>, @min_len(n) Y: GlobalMemory<F32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = X[i];\n    }\n}\nfn main() {}\n",
    ),
    r(
        "min_len_parameter_assigned",
        K,
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    n = n - 1;\n    if i < n {\n        Y[i] = i;\n    }\n}\nfn main() {}\n",
        "`n` is assigned; a thread index, a loop variable and a `@min_len` parameter never change",
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    let m: I32 = n - 1;\n    if i < m {\n        Y[i] = i;\n    }\n}\nfn main() {}\n",
    ),
    r(
        "atomic",
        K,
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        atomic_add(Y, 0, 1);\n    }\n}\nfn main() {}\n",
        "`atomic_add` is refused: the order the threads reach it changes from run to run",
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = 1;\n    }\n}\nfn main() {}\n",
    ),
    r(
        "barrier",
        K,
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    barrier_sync();\n    if i < n {\n        Y[i] = 1;\n    }\n}\nfn main() {}\n",
        "`barrier_sync` is refused: it exchanges values between threads",
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = 1;\n    }\n}\nfn main() {}\n",
    ),
    r(
        "u8_buffer",
        K,
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<U8>, n: I32) {\n    let i = global_thread_id();\n}\nfn main() {}\n",
        "buffer `Y` holds U8; @reproducible buffers hold I32, I64, U32, U64, F32 or F64",
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<U32>, n: I32) {\n    let i = global_thread_id();\n}\nfn main() {}\n",
    ),
    r(
        "bool_parameter",
        K,
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32, flag: Bool) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = 1;\n    }\n}\nfn main() {}\n",
        "parameter `flag` has a type a @reproducible kernel does not accept",
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32, flag: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = 1;\n    }\n}\nfn main() {}\n",
    ),
    r(
        "min_len_above_2_48",
        K,
        "@reproducible\nkernel k(@min_len(281474976710657) Y: GlobalMemory<I32>) {\n    let i = global_thread_id();\n    Y[i] = 1;\n}\nfn main() {}\n",
        "the `@min_len` of buffer `Y` is 281474976710657; a @reproducible kernel takes lengths from 0 to 2^48",
        "@reproducible\nkernel k(@min_len(281474976710656) Y: GlobalMemory<I32>) {\n    let i = global_thread_id();\n    Y[i] = 1;\n}\nfn main() {}\n",
    ),
    r(
        "accumulator_too_short",
        K,
        "@reproducible\nkernel t(@min_len(n) X: GlobalMemory<F32>, @min_len(2) ACC: GlobalMemory<I64>, @min_len(1) OUT: GlobalMemory<F32>, n: I32) {\n    @ZeroDrift\n    @bounds(-1000.0, 1000.0)\n    let mut acc: F32 = 0.0;\n    let i = global_thread_id();\n    if i < n {\n        acc += X[i];\n    }\n    drift_add_to(ACC, OUT, acc);\n}\nfn main() {}\n",
        "drift_add_to's accumulator `ACC` needs `@min_len(3)`",
        "@reproducible\nkernel t(@min_len(n) X: GlobalMemory<F32>, @min_len(3) ACC: GlobalMemory<I64>, @min_len(1) OUT: GlobalMemory<F32>, n: I32) {\n    @ZeroDrift\n    @bounds(-1000.0, 1000.0)\n    let mut acc: F32 = 0.0;\n    let i = global_thread_id();\n    if i < n {\n        acc += X[i];\n    }\n    drift_add_to(ACC, OUT, acc);\n}\nfn main() {}\n",
    ),
    early(
        "min_len_on_a_plain_kernel",
        K,
        "kernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = 1;\n    }\n}\nfn main() {}\n",
        "on a kernel parameter is read only by a `@reproducible` kernel",
        "@reproducible\nkernel k(@min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = 1;\n    }\n}\nfn main() {}\n",
        K,
    ),
];

#[test]
fn refusals_name_what_is_not_reproducible_next_to_accepted_twins() {
    let dir = scratch("refusals");
    let mut bad = Vec::new();
    let out = |flag: &str| if flag == K { "p.ptx" } else { "p.ll" };
    let mut early_refusals = 0;
    for c in REFUSALS {
        std::fs::write(dir.join("p.ysu"), c.bad).unwrap();
        let b = run(y().args(["p.ysu", c.flag, "-o", out(c.flag)]), &dir);
        if b.code == Some(0) || !b.text().contains(c.says) {
            bad.push(format!("{}: refused program gave exit {:?}, wanted the message {:?}:\n{}", c.name, b.code, c.says, b.text()));
        }
        if !c.own.is_empty() {
            let prog = y::parser::Parser::new(y::lexer::Lexer::new(c.bad).tokenize()).parse_program().expect("parses");
            let errors = y::reproducible::check(&prog);
            if !errors.iter().any(|e| e.contains(c.own)) {
                bad.push(format!("{}: reproducible::check gave {errors:?}, wanted {:?}", c.name, c.own));
            }
            if c.own != c.says {
                early_refusals += 1;
            }
        }
        std::fs::write(dir.join("p.ysu"), c.good).unwrap();
        let g = run(y().args(["p.ysu", c.good_flag, "-o", out(c.good_flag)]), &dir);
        if g.code != Some(0) {
            bad.push(format!("{}: the accepted twin gave exit {:?}:\n{}", c.name, g.code, g.text()));
        }
    }
    assert!(bad.is_empty(), "{} of {} cases wrong:\n{}", bad.len(), REFUSALS.len(), bad.join("\n"));
    eprintln!("{} cases; {early_refusals} refused by the type checker before the @reproducible checker", REFUSALS.len());
    let _ = std::fs::remove_dir_all(&dir);
}

// ── 2. backends without @reproducible refuse it by name ─────────────────

#[test]
fn backends_that_do_not_compile_reproducible_code_refuse_it_by_name() {
    let dir = scratch("backends");
    let rp = "@reproducible\nfn f(x: I32) -> I32 {\n    return x + 1;\n}\nfn main() -> I32 {\n    return f(6);\n}\n";
    let twin = rp.replace("@reproducible\n", "");
    let mut bad = Vec::new();
    for (flag, out, twin_must_build) in [
        ("--emit-native", "p.s", true),
        ("--emit-cpu", "p.rs", true),
        ("--emit-coprocessor", "p.cop", false),
        ("--emit-zk-ptx", "p.zk.ptx", false),
        ("--target=r1cs", "p.r1cs", false),
    ] {
        std::fs::write(dir.join("p.ysu"), rp).unwrap();
        let b = run(y().args(["p.ysu", flag, "-o", out]), &dir);
        let says = format!("Line 2: function `f` is @reproducible, and {flag} does not compile @reproducible code");
        if b.code == Some(0) || !b.text().contains(&says) {
            bad.push(format!("{flag}: exit {:?}, wanted {says:?}:\n{}", b.code, b.text()));
        }
        std::fs::write(dir.join("p.ysu"), &twin).unwrap();
        let g = run(y().args(["p.ysu", flag, "-o", out]), &dir);
        if g.text().contains("@reproducible") || (twin_must_build && g.code != Some(0)) {
            bad.push(format!("{flag}: the twin without @reproducible gave exit {:?}:\n{}", g.code, g.text()));
        }
    }
    // The C API's y_interpret_kernel compiles through --emit-cpu's emitter,
    // which refuses every `kernel` item before anything else, so a program
    // with a function is what reaches its @reproducible check.
    for (src, refused) in [(rp.to_string(), true), (twin.clone(), false)] {
        let c = std::ffi::CString::new(src).unwrap();
        let mut err: *mut std::os::raw::c_char = std::ptr::null_mut();
        let rc = unsafe { y::c_api::y_interpret_kernel(c.as_ptr(), &mut err) };
        let msg = if err.is_null() { String::new() } else { unsafe { std::ffi::CStr::from_ptr(err) }.to_string_lossy().into_owned() };
        if refused && (rc == 0 || !msg.contains("function `f` is @reproducible, and --emit-cpu does not compile")) {
            bad.push(format!("y_interpret_kernel: returned {rc} with {msg:?} for a @reproducible function"));
        }
        if !refused && rc != 0 {
            bad.push(format!("y_interpret_kernel: the plain twin gave {rc} with {msg:?}"));
        }
    }
    // The native emitter refuses on its own when the library calls it
    // without the command line's checks.
    for (src, refused) in [(rp, true), (twin.as_str(), false)] {
        let prog = y::parser::Parser::new(y::lexer::Lexer::new(src).tokenize()).parse_program().unwrap();
        let mut native = y::native_emitter::NativeEmitter::new();
        let _ = native.emit_program(&prog);
        let says = native.emit_errors.iter().any(|e| e.contains("is @reproducible, and --emit-native does not compile"));
        if says != refused {
            bad.push(format!("NativeEmitter (refusal expected: {refused}): {:?}", native.emit_errors));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    let _ = std::fs::remove_dir_all(&dir);
}

// ── 3. every backend gives the oracle's bits ─────────────────────────────

const N_VALUES: usize = 2000;

#[test]
fn every_backend_gives_the_oracles_bits() {
    let Some(want) = oracle(&["values", &N_VALUES.to_string()]) else { return };
    let want: Vec<i64> = want.lines().map(|l| l.parse().unwrap()).collect();
    assert_eq!(want.len(), 9 * N_VALUES);
    // The inputs reach what makes floats differ: NaN results (canonical),
    // infinities, subnormal results, and NaN inputs with a payload.
    let w = &want;
    let f32_results: Vec<u32> = (0..N_VALUES).flat_map(|i| (0..4).map(move |k| w[9 * i + k] as u32)).collect();
    let f64_results: Vec<u64> = (0..N_VALUES).flat_map(|i| (5..9).map(move |k| w[9 * i + k] as u64)).collect();
    let count32 = |p: &dyn Fn(u32) -> bool| f32_results.iter().filter(|b| p(**b)).count();
    let count64 = |p: &dyn Fn(u64) -> bool| f64_results.iter().filter(|b| p(**b)).count();
    let coverage = [
        ("F32 NaN", count32(&|b| b == 0x7FC0_0000)),
        ("F32 infinity", count32(&|b| b & 0x7FFF_FFFF == 0x7F80_0000)),
        ("F32 subnormal", count32(&|b| b & 0x7F80_0000 == 0 && b & 0x007F_FFFF != 0)),
        ("F64 NaN", count64(&|b| b == 0x7FF8_0000_0000_0000)),
        ("F64 infinity", count64(&|b| b & !(1 << 63) == 0x7FF0_0000_0000_0000)),
        ("F64 subnormal", count64(&|b| b & 0x7FF0_0000_0000_0000 == 0 && b & 0x000F_FFFF_FFFF_FFFF != 0)),
    ];
    for (what, n) in coverage {
        assert!(n > 0, "the oracle's values hold no {what} result");
    }
    eprintln!("results reached: {coverage:?}");

    let dir = scratch("every_backend");
    std::fs::write(dir.join("host.ysu"), format!("{FUNCS}\n{}", host_main(N_VALUES, true))).unwrap();
    let mut bad = Vec::new();
    for opt in ["-O0", "-O1", "-O2", "-O3"] {
        let b = run(y().args(["host.ysu", opt, "-o", "host.bin"]), &dir);
        assert_eq!(b.code, Some(0), "{opt}: {}", b.text());
        let r = run(&mut Command::new(dir.join("host.bin")), &dir);
        assert_eq!(r.code, Some(0), "{opt}: {}", r.text());
        let d = differences(&printed(&r, false), &want);
        if d.iter().sum::<usize>() > 0 {
            bad.push(format!("native {opt}: {}", named(&d)));
        }
    }
    for opt in ["-O0", "-O3"] {
        let r = run(y().args(["host.ysu", "--jit", opt]), &dir);
        assert_eq!(r.code, Some(0), "--jit {opt}: {}", r.text());
        let d = differences(&printed(&r, true), &want);
        if d.iter().sum::<usize>() > 0 {
            bad.push(format!("--jit {opt}: {}", named(&d)));
        }
    }
    if launcher().is_some() {
        let ptx = emit_ptx(&dir, "gpu.ysu", &format!("{FUNCS}\n{}", gpu_kernel(true)));
        // Three launch shapes, two with spare threads.
        for (g, b) in [(16, 128), (2000, 1), (63, 32)] {
            match gpu_values(&dir, &ptx, N_VALUES, g, b, &[]) {
                Ok(v) => {
                    let d = differences(&v, &want);
                    if d.iter().sum::<usize>() > 0 {
                        bad.push(format!("GPU grid {g} block {b}: {}", named(&d)));
                    }
                }
                Err(e) => bad.push(format!("GPU grid {g} block {b}: {e}")),
            }
        }
    }
    assert!(bad.is_empty(), "values that differ from the oracle's, per function:\n{}", bad.join("\n"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The negative twin: the same functions and kernel without `@reproducible`
/// give other bits, on the host (a decimal literal is an F64 there) and on
/// the GPU (a multiply and an add fuse into one `fma`, an F32 division is
/// `div.approx`), so the inputs above can see the difference the attribute
/// removes.
#[test]
fn the_same_code_without_reproducible_gives_other_bits() {
    let Some(want) = oracle(&["values", &N_VALUES.to_string()]) else { return };
    let want: Vec<i64> = want.lines().map(|l| l.parse().unwrap()).collect();
    let dir = scratch("plain_twin");
    std::fs::write(dir.join("host.ysu"), format!("{}\n{}", plain(FUNCS), host_main(N_VALUES, false))).unwrap();
    let b = run(y().args(["host.ysu", "-o", "host.bin"]), &dir);
    assert_eq!(b.code, Some(0), "{}", b.text());
    let r = run(&mut Command::new(dir.join("host.bin")), &dir);
    let host = printed(&r, false);
    let d = differences(&host, &want);
    eprintln!("plain host against the oracle: {}", named(&d));
    // A decimal literal beside an F32 is an F64 outside @reproducible, so
    // `x * 0.1` is computed in double.
    assert!(d[0] > 0, "plain poly32 matched the oracle everywhere: {}", named(&d));
    // A NaN keeps its payload and sign on the host.
    assert!(d[1] + d[2] > 0, "plain quot32/horner32 matched the oracle everywhere: {}", named(&d));
    if launcher().is_some() {
        // A kernel in plain code calls no function, so this pair of kernels
        // reads the inputs from buffers and computes the nine values inline;
        // the @reproducible one must give the oracle's bits.
        let (x, yv, k, xd, yd) = inputs(N_VALUES);
        std::fs::write(dir.join("x.bin"), &x).unwrap();
        std::fs::write(dir.join("y.bin"), &yv).unwrap();
        std::fs::write(dir.join("k.bin"), &k).unwrap();
        std::fs::write(dir.join("xd.bin"), &xd).unwrap();
        std::fs::write(dir.join("yd.bin"), &yd).unwrap();
        let ins = ["f:x.bin", "f:y.bin", "f:k.bin", "f:xd.bin", "f:yd.bin"];
        let rp = emit_ptx(&dir, "inline_rp.ysu", &inline_kernel(true));
        let same = gpu_values(&dir, &rp, N_VALUES, 16, 128, &ins).expect("the @reproducible kernel runs");
        let dr = differences(&same, &want);
        assert_eq!(dr.iter().sum::<usize>(), 0, "the @reproducible inline kernel against the oracle: {}", named(&dr));
        let pl = emit_ptx(&dir, "inline_plain.ysu", &inline_kernel(false));
        let gpu = gpu_values(&dir, &pl, N_VALUES, 16, 128, &ins).expect("the plain kernel runs");
        let dg = differences(&gpu, &want);
        let dh = differences(&gpu, &host);
        eprintln!("plain GPU against the oracle: {}", named(&dg));
        eprintln!("plain GPU against the plain host: {}", named(&dh));
        // `x * 0.1 + y` and `acc * x + 0.25` fuse into fma; `(x + 1.0) / y`
        // is div.approx.f32.
        for k in [0, 1, 2, 5, 7] {
            assert!(dg[k] > 0, "plain GPU {} matched the oracle everywhere: {}", NAMES[k], named(&dg));
        }
        assert!(dh.iter().sum::<usize>() > 0, "the plain host and GPU agreed everywhere");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ── 4. one NaN ───────────────────────────────────────────────────────────

/// +NaN and -NaN with a payload, F32 and F64.
const NAN_INPUTS: &str = "    let ab: U32 = 2143289635;\n    let a: F32 = f32_from_bits(ab);\n    let bb: U32 = 4290773283;\n    \
                          let b: F32 = f32_from_bits(bb);\n    let cb: U64 = 9221120237041090851;\n    let c: F64 = f64_from_bits(cb);\n    \
                          let one: U64 = 1;\n    let d: F64 = f64_from_bits((one << 63) | cb);\n";

/// A NaN that leaves a @reproducible function is 0x7FC00000 or
/// 0x7FF8000000000000 on every backend; the same addition in plain code keeps
/// the input's payload and sign on the CPU and gives another NaN on the GPU.
#[test]
fn a_nan_leaving_reproducible_code_has_one_bit_pattern() {
    let dir = scratch("nan");
    let funcs = "@reproducible\nfn g(x: F32) -> F32 {\n    return x + 1.0;\n}\n\
                 @reproducible\nfn g64(x: F64) -> F64 {\n    return x + 1.0;\n}\n\
                 fn h(x: F32) -> F32 {\n    return x + 1.0;\n}\n\
                 fn h64(x: F64) -> F64 {\n    return x + 1.0;\n}\n\
                 @reproducible\nfn bits(x: F32) -> U32 {\n    return f32_to_bits(x + 1.0);\n}\n\
                 @reproducible\nfn bits64(x: F64) -> U64 {\n    return f64_to_bits(x + 1.0);\n}\n";
    let host = format!(
        "{funcs}fn main() -> I32 {{\n{NAN_INPUTS}    \
         print_int(f32_to_bits(g(a)) as I64);\n    println(\"\");\n    print_int(f32_to_bits(g(b)) as I64);\n    println(\"\");\n    \
         print_int(f64_to_bits(g64(c)) as I64);\n    println(\"\");\n    print_int(f64_to_bits(g64(d)) as I64);\n    println(\"\");\n    \
         print_int(f32_to_bits(h(a)) as I64);\n    println(\"\");\n    print_int(f32_to_bits(h(b)) as I64);\n    println(\"\");\n    \
         print_int(f64_to_bits(h64(c)) as I64);\n    println(\"\");\n    print_int(f64_to_bits(h64(d)) as I64);\n    println(\"\");\n    \
         print_int(bits(a) as I64);\n    println(\"\");\n    print_int(bits(b) as I64);\n    println(\"\");\n    \
         print_int(bits64(c) as I64);\n    println(\"\");\n    print_int(bits64(d) as I64);\n    println(\"\");\n    return 0;\n}}\n"
    );
    std::fs::write(dir.join("host.ysu"), host).unwrap();
    let b = run(y().args(["host.ysu", "-o", "host.bin"]), &dir);
    assert_eq!(b.code, Some(0), "{}", b.text());
    let v = printed(&run(&mut Command::new(dir.join("host.bin")), &dir), false);
    let canon = [0x7FC0_0000i64, 0x7FC0_0000, 0x7FF8_0000_0000_0000, 0x7FF8_0000_0000_0000];
    assert_eq!(&v[..4], &canon, "@reproducible on the host");
    // x86 keeps a quiet NaN operand's payload and sign.
    assert_eq!(&v[4..8], &[2143289635, 4290773283, 9221120237041090851u64 as i64, ((1u64 << 63) | 9221120237041090851) as i64], "plain code on the host");
    // A NaN made inside a @reproducible function and turned into bits there,
    // never returned as a float.
    assert_eq!(&v[8..], &canon, "f32_to_bits and f64_to_bits of a NaN on the host");
    let j = run(y().args(["host.ysu", "--jit"]), &dir);
    assert_eq!(printed(&j, true), v, "--jit");
    if launcher().is_some() {
        let kernel = format!(
            "{funcs}kernel k(A: GlobalMemory<U32>, B: GlobalMemory<U64>) {{\n{NAN_INPUTS}    A[0] = f32_to_bits(g(a));\n    A[1] = f32_to_bits(g(b));\n    \
             B[0] = f64_to_bits(g64(c));\n    B[1] = f64_to_bits(g64(d));\n    A[2] = f32_to_bits(a + 1.0);\n    A[3] = f32_to_bits(b + 1.0);\n    \
             B[2] = f64_to_bits(c + 1.0);\n    B[3] = f64_to_bits(d + 1.0);\n    A[4] = bits(a);\n    A[5] = bits(b);\n    \
             B[4] = bits64(c);\n    B[5] = bits64(d);\n}}\nfn main() {{}}\n"
        );
        let ptx = emit_ptx(&dir, "k.ysu", &kernel);
        let r = launch(&dir, &ptx, "k", [1, 1, 1], [1, 1, 1], &s(&["z:24", "o:a.bin", "z:48", "o:b.bin"]));
        assert_eq!(r.code, Some(0), "{}", r.text());
        let a = u32s(&std::fs::read(dir.join("a.bin")).unwrap());
        let bb = u64s(&std::fs::read(dir.join("b.bin")).unwrap());
        assert_eq!([a[0], a[1]], [0x7FC0_0000, 0x7FC0_0000], "@reproducible F32 on the GPU");
        assert_eq!([bb[0], bb[1]], [0x7FF8_0000_0000_0000, 0x7FF8_0000_0000_0000], "@reproducible F64 on the GPU");
        assert_eq!([a[4], a[5]], [0x7FC0_0000, 0x7FC0_0000], "f32_to_bits of a NaN on the GPU");
        assert_eq!([bb[4], bb[5]], [0x7FF8_0000_0000_0000, 0x7FF8_0000_0000_0000], "f64_to_bits of a NaN on the GPU");
        eprintln!("plain code on the GPU: F32 {:#x} {:#x}, F64 {:#x} {:#x}", a[2], a[3], bb[2], bb[3]);
        // The PTX ISA: a float add with a NaN operand gives the canonical
        // NaN, 0x7FFFFFFF, not the operand's payload.
        assert_ne!((a[2] as i64, a[3] as i64), (v[4], v[5]), "plain F32 NaN agreed between the host and the GPU");
    }
    if launcher().is_some() {
        // A float a @reproducible kernel stores, computed or copied, has the
        // one NaN too.
        let st = "@reproducible\nkernel st(@min_len(4) X: GlobalMemory<F32>, @min_len(4) Y: GlobalMemory<F32>, @min_len(4) Z: GlobalMemory<F32>, \
                  @min_len(4) XD: GlobalMemory<F64>, @min_len(4) YD: GlobalMemory<F64>) {\n    let i = global_thread_id();\n    if i < 4 {\n        \
                  Y[i] = X[i] + 1.0;\n        Z[i] = X[i];\n        YD[i] = XD[i] + 1.0;\n    }\n}\nfn main() {}\n";
        let stp = emit_ptx(&dir, "st.ysu", st);
        let x: Vec<u8> = [0x7FC0_0123u32, 0xFFC0_0123, 1.5f32.to_bits(), f32::NEG_INFINITY.to_bits()].iter().flat_map(|b| b.to_le_bytes()).collect();
        let xd: Vec<u8> = [0x7FF8_0000_0000_0123u64, 0xFFF8_0000_0000_0123, 1.5f64.to_bits(), f64::NEG_INFINITY.to_bits()].iter().flat_map(|b| b.to_le_bytes()).collect();
        std::fs::write(dir.join("x.bin"), x).unwrap();
        std::fs::write(dir.join("xd.bin"), xd).unwrap();
        let r = launch(&dir, &stp, "st", [1, 1, 1], [4, 1, 1], &s(&["f:x.bin", "z:16", "o:y.bin", "z:16", "o:z.bin", "f:xd.bin", "z:32", "o:yd.bin"]));
        assert_eq!(r.code, Some(0), "{}", r.text());
        let n32 = 0x7FC0_0000u32;
        let n64 = 0x7FF8_0000_0000_0000u64;
        assert_eq!(u32s(&std::fs::read(dir.join("y.bin")).unwrap()), [n32, n32, 2.5f32.to_bits(), f32::NEG_INFINITY.to_bits()]);
        assert_eq!(u32s(&std::fs::read(dir.join("z.bin")).unwrap()), [n32, n32, 1.5f32.to_bits(), f32::NEG_INFINITY.to_bits()]);
        assert_eq!(u64s(&std::fs::read(dir.join("yd.bin")).unwrap()), [n64, n64, 2.5f64.to_bits(), f64::NEG_INFINITY.to_bits()]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A function that ends without `return` gives 0, on the host and on the
/// GPU.
#[test]
fn a_function_that_ends_without_return_gives_0_everywhere() {
    let dir = scratch("fall_off");
    let f = "@reproducible\nfn f(x: I32) -> I32 {\n    if x > 0 {\n        return 7;\n    }\n}\n@reproducible\nfn g(x: F32) -> F32 {\n    if x > 0.0 {\n        return x;\n    }\n}\n";
    let host = format!(
        "{f}@reproducible\nfn main() -> I32 {{\n    print_int(f(-3));\n    println(\"\");\n    print_int(f(3));\n    println(\"\");\n    \
         let m: F32 = -2.0;\n    print_int(f32_to_bits(g(m)) as I64);\n    println(\"\");\n    return 0;\n}}\n"
    );
    std::fs::write(dir.join("h.ysu"), host).unwrap();
    let b = run(y().args(["h.ysu", "-o", "h.bin"]), &dir);
    assert_eq!(b.code, Some(0), "{}", b.text());
    assert_eq!(printed(&run(&mut Command::new(dir.join("h.bin")), &dir), false), [0, 7, 0]);
    if launcher().is_some() {
        let k = format!(
            "{f}@reproducible\nkernel k(@min_len(2) Y: GlobalMemory<I32>, @min_len(2) Z: GlobalMemory<U32>) {{\n    let i = global_thread_id();\n    \
             if i < 2 {{\n        Y[i] = f(2 * i - 1) + 100;\n        let v: F32 = (i as F32) - 1.0;\n        Z[i] = f32_to_bits(g(v));\n    }}\n}}\nfn main() {{}}\n"
        );
        let kp = emit_ptx(&dir, "k.ysu", &k);
        // Garbage in the outputs first, so a value never written shows.
        std::fs::write(dir.join("ff.bin"), [0xFFu8; 8]).unwrap();
        let r = launch(&dir, &kp, "k", [1, 1, 1], [2, 1, 1], &s(&["f:ff.bin", "o:y.bin", "f:ff.bin", "o:z.bin"]));
        assert_eq!(r.code, Some(0), "{}", r.text());
        assert_eq!(u32s(&std::fs::read(dir.join("y.bin")).unwrap()), [100, 107]);
        assert_eq!(u32s(&std::fs::read(dir.join("z.bin")).unwrap()), [0, 0]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A float literal is the F64 nearest its decimal, and beside an F32 that
/// F64's nearest F32, on every backend (manual 20.12). For a literal of more
/// than 17 digits beside an F32 halfway point that is not the F32 nearest the
/// decimal: 1.00000005960464477539062500000000000001 is just above
/// 1 + 2^-24, halfway between 1 and the next F32, so its own nearest F32 is
/// 1 + 2^-23; its F64 is 1 + 2^-24 exactly, whose nearest F32 (the tie goes
/// to the even one) is 1. Every backend gives 1, the host and the GPU alike.
#[test]
fn a_float_literal_is_its_f64_then_the_operands_type_on_every_backend() {
    let dir = scratch("literal");
    let funcs = "@reproducible\nfn long(x: F32) -> U32 {\n    return f32_to_bits(x * 1.00000005960464477539062500000000000001);\n}\n\
                 @reproducible\nfn short(x: F32) -> U32 {\n    return f32_to_bits(x * 1.0000001);\n}\n\
                 @reproducible\nfn long64(x: F64) -> U64 {\n    return f64_to_bits(x * 1.00000005960464477539062500000000000001);\n}\n";
    let want = [0x3F80_0000i64, 0x3F80_0001, 0x3FF0_0000_1000_0000];
    let host = format!(
        "{funcs}fn main() -> I32 {{\n    let one: F32 = 1.0;\n    let oned: F64 = 1.0;\n    \
         print_int(long(one) as I64);\n    println(\"\");\n    print_int(short(one) as I64);\n    println(\"\");\n    \
         print_int(long64(oned) as I64);\n    println(\"\");\n    return 0;\n}}\n"
    );
    std::fs::write(dir.join("host.ysu"), host).unwrap();
    let b = run(y().args(["host.ysu", "-o", "host.bin"]), &dir);
    assert_eq!(b.code, Some(0), "{}", b.text());
    assert_eq!(printed(&run(&mut Command::new(dir.join("host.bin")), &dir), false), want, "on the host");
    assert_eq!(printed(&run(y().args(["host.ysu", "--jit"]), &dir), true), want, "--jit");
    if launcher().is_some() {
        let k = format!(
            "{funcs}@reproducible\nkernel k(@min_len(2) A: GlobalMemory<U32>, @min_len(2) B: GlobalMemory<U64>) {{\n    \
             let i = global_thread_id();\n    if i < 2 {{\n        let one: F32 = 1.0;\n        let oned: F64 = 1.0;\n        \
             if i == 0 {{\n            A[i] = long(one);\n        }} else {{\n            A[i] = short(one);\n        }}\n        \
             B[i] = long64(oned);\n    }}\n}}\nfn main() {{}}\n"
        );
        let kp = emit_ptx(&dir, "k.ysu", &k);
        let r = launch(&dir, &kp, "k", [1, 1, 1], [2, 1, 1], &s(&["z:8", "o:a.bin", "z:16", "o:b.bin"]));
        assert_eq!(r.code, Some(0), "{}", r.text());
        let a = u32s(&std::fs::read(dir.join("a.bin")).unwrap());
        let bb = u64s(&std::fs::read(dir.join("b.bin")).unwrap());
        assert_eq!([a[0] as i64, a[1] as i64, bb[0] as i64], want, "on the GPU");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ── 5. the CPU's floating-point mode ─────────────────────────────────────

/// A @reproducible function that computes with floats stops when MXCSR
/// flushes subnormals (FTZ, DAZ) or rounds other than to nearest, entered
/// from C, from a plain Y function or from another @reproducible function;
/// the plain twin, called the same way, returns a flushed product without a
/// word. The check is made where @reproducible code is entered, not in each
/// call inside it.
#[test]
fn a_cpu_mode_that_changes_float_results_stops_the_function() {
    if !clang_available() {
        return;
    }
    let dir = scratch("mxcsr");
    // `h`, a plain function, calls `f`; `k`, a @reproducible one, calls it
    // too, and checks MXCSR on its own entry (line 12) only.
    let src = "@reproducible\nfn f(x: F32, y: F32) -> F32 {\n    return x * y;\n}\nfn g(x: F32, y: F32) -> F32 {\n    return x * y;\n}\n\
               fn h(x: F32, y: F32) -> F32 {\n    return f(x, y);\n}\n@reproducible\nfn k(x: F32, y: F32) -> F32 {\n    return f(x, y);\n}\nfn main() {}\n";
    std::fs::write(dir.join("p.ysu"), src).unwrap();
    let e = run(y().args(["p.ysu", "--emit-llvm", "-o", "p.ll"]), &dir);
    assert_eq!(e.code, Some(0), "{}", e.text());
    let ll = std::fs::read_to_string(dir.join("p.ll")).unwrap();
    assert!(ll.contains("define float @f(") && ll.contains("define float @g("), "the functions are not @f and @g");
    // Each @reproducible entry checks once and calls its body; the bodies
    // and the calls between @reproducible functions do not check.
    let body = |name: &str| -> String {
        let start = ll.find(&format!("define {name}")).unwrap_or_else(|| panic!("no `define {name}`:\n{ll}"));
        ll[start..].split("\n}\n").next().unwrap().to_string()
    };
    let check = "call void @__y_rp_check_fpenv(";
    assert_eq!(ll.matches(check).count(), 2, "{ll}");
    for (f, line) in [("f", 2), ("k", 12)] {
        let entry = body(&format!("float @{f}("));
        assert!(entry.contains(&format!("{check}i32 {line})")) && entry.contains(&format!("call float @{f}.rp(")), "{entry}");
        assert!(!body(&format!("internal float @{f}.rp(")).contains(check), "{ll}");
    }
    assert!(body("internal float @k.rp(").contains("call float @f.rp("), "{ll}");
    assert!(body("float @h(").contains("call float @f(") && !ll.contains("@g.rp"), "{ll}");
    // Under -g each function stays one definition and checks on entry.
    let e = run(y().args(["p.ysu", "--emit-llvm", "-g", "-o", "pg.ll"]), &dir);
    assert_eq!(e.code, Some(0), "{}", e.text());
    let llg = std::fs::read_to_string(dir.join("pg.ll")).unwrap();
    assert!(!llg.contains(".rp(") && llg.matches(check).count() == 2, "{llg}");
    let main_c = "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <xmmintrin.h>\n\
                  float f(float, float);\nfloat g(float, float);\nfloat h(float, float);\nfloat k(float, float);\n\
                  int main(int argc, char **argv) {\n    unsigned add = (unsigned)strtoul(argv[1], 0, 16);\n    \
                  unsigned xb = 0x0DA24260u, yb = 0x2EDBE6FFu; float x, y; memcpy(&x, &xb, 4); memcpy(&y, &yb, 4);\n    \
                  _mm_setcsr(_mm_getcsr() | add);\n    char w = argv[2][0];\n    float r = w == 'f' ? f(x, y) : w == 'h' ? h(x, y) : w == 'k' ? k(x, y) : g(x, y);\n    unsigned b; memcpy(&b, &r, 4);\n    \
                  printf(\"%u\\n\", b);\n    return 0;\n}\n";
    std::fs::write(dir.join("main.c"), main_c).unwrap();
    let c = run(Command::new("clang").args(["-O0", "-o", "m", "main.c", "p.ll"]), &dir);
    assert_eq!(c.code, Some(0), "{}", c.text());
    // 1e-30 * 1e-10 is subnormal; the product computed here by Rust, in the
    // default mode.
    let exact = (f32::from_bits(0x0DA2_4260) * f32::from_bits(0x2EDB_E6FF)).to_bits();
    assert!(exact & 0x7F80_0000 == 0 && exact != 0, "the product is not subnormal");
    let mut bad = Vec::new();
    for (which, line) in [("f", 2), ("h", 2), ("k", 12)] {
        let ok = run(Command::new(dir.join("m")).args(["0", which]), &dir);
        assert_eq!((ok.code, ok.out.trim()), (Some(0), exact.to_string().as_str()), "{which} in the default mode: {}", ok.text());
        for (what, bits) in [("FTZ", "8000"), ("DAZ", "40"), ("round down", "2000"), ("round up", "4000"), ("round toward zero", "6000")] {
            let r = run(Command::new(dir.join("m")).args([bits, which]), &dir);
            let says = format!("Y: line {line}: the CPU's floating-point control register (MXCSR 0x");
            if r.code != Some(1) || !r.out.contains(&says) || !r.out.contains("a @reproducible result could differ") {
                bad.push(format!("{which}, {what}: exit {:?}, printed {:?}", r.code, r.text()));
            }
        }
    }
    // The plain twin under FTZ and DAZ returns 0, silently.
    let p = run(Command::new(dir.join("m")).args(["8040", "g"]), &dir);
    assert_eq!((p.code, p.out.trim()), (Some(0), "0"), "the plain function under FTZ: {}", p.text());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    let _ = std::fs::remove_dir_all(&dir);
}

// ── 6. the exact grid sum ────────────────────────────────────────────────

const SUM_KERNEL: &str = "@reproducible\nkernel total(@min_len(n) X: GlobalMemory<F32>, @min_len(3) ACC: GlobalMemory<I64>, @min_len(1) OUT: GlobalMemory<F32>, n: I32) {\n    \
                          @ZeroDrift\n    @bounds(-1000000.0, 1000000.0)\n    let mut acc: F32 = 0.0;\n    let i = global_thread_id();\n    if i < n {\n        \
                          acc += X[i];\n    }\n    drift_add_to(ACC, OUT, acc);\n}\n\nfn main() {}\n";

/// In a @reproducible kernel the exact sum's representation is the
/// narrowest that holds its @bounds, whatever this machine measured: the
/// same program compiled where Q16.16 measures cheapest and where it
/// measures dearest is the same PTX. A plain kernel follows the
/// measurements (the control).
#[test]
fn the_exact_sums_representation_does_not_follow_measured_costs() {
    let dir = scratch("drift_costs");
    let src = "@reproducible\nkernel total(@min_len(n) X: GlobalMemory<I32>, @min_len(3) ACC: GlobalMemory<I64>, @min_len(1) OUT: GlobalMemory<F32>, n: I32) {\n    \
               @ZeroDrift\n    @bounds(-1000.0, 1000.0)\n    let mut acc: I32 = 0;\n    let i = global_thread_id();\n    if i < n {\n        \
               acc += X[i];\n    }\n    drift_add_to(ACC, OUT, acc);\n}\n\nfn main() {}\n";
    let plain = src.replace("@reproducible\n", "").replace("@min_len(n) ", "").replace("@min_len(3) ", "").replace("@min_len(1) ", "");
    let cheap = pinned::profile_text(pinned::SM_PINNED);
    let line = "DRIFT_ACC_Q16.16_PinnedByTest=1790.000";
    assert!(cheap.contains(line), "the pinned profile has no {line}");
    let dear = cheap.replace(line, "DRIFT_ACC_Q16.16_PinnedByTest=99999.000");
    let mut ptx = Vec::new();
    for profile in [&cheap, &dear] {
        std::fs::write(dir.join(".ysu_hw_profile"), profile).unwrap();
        let rp = std::fs::read_to_string(dir.join(emit_ptx(&dir, "rp.ysu", src))).unwrap();
        let pl = std::fs::read_to_string(dir.join(emit_ptx(&dir, "plain.ysu", &plain))).unwrap();
        ptx.push((rp, pl));
    }
    let repr = |p: &str| p.lines().find(|l| l.contains("[Y ZERO DRIFT] acc:")).map(str::trim).unwrap_or("none").to_string();
    assert_eq!(repr(&ptx[0].0), "// [Y ZERO DRIFT] acc: I32 accumulated exactly as Q16.16", "the narrowest");
    assert!(ptx[0].0 == ptx[1].0, "the @reproducible kernel changed with the measured costs: {} / {}", repr(&ptx[0].0), repr(&ptx[1].0));
    assert_ne!(repr(&ptx[0].1), repr(&ptx[1].1), "the plain kernel did not follow the measured costs");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The terms of the sum: magnitudes from 2^-40 to 10^5, both signs, and
/// terms that are a half-multiple of 2^-32 exactly (a tie when a term is
/// rounded to Q32.32), whose rounding the oracle decides away from zero.
fn sum_terms(n: usize) -> Vec<f32> {
    let mut z: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = (z >> 40) as f32 / (1u64 << 24) as f32;
        let sign = if (z >> 7) & 1 == 1 { -1.0 } else { 1.0 };
        let v = match i % 8 {
            // k * 2^-33 for odd k: a tie between two multiples of 2^-32.
            0 => sign * ((2 * (z >> 50) + 1) as f32) * 2f32.powi(-33),
            1 => sign * u * 1.0e5,
            2 => sign * u * 2f32.powi(-40),
            3 => sign * u * 1.0e-3,
            _ => sign * u * 100.0,
        };
        out.push(v);
    }
    out
}

#[test]
fn the_exact_grid_sum_is_the_same_for_every_launch_shape() {
    let n = 10_000usize;
    let dir = scratch("grid_sum");
    let terms = sum_terms(n);
    std::fs::write(dir.join("x.bin"), f32_bytes(&terms)).unwrap();
    let Some(want) = oracle(&["sum", dir.join("x.bin").to_str().unwrap()]) else { return };
    let want: u32 = want.trim().parse().unwrap();
    if launcher().is_none() {
        return;
    }
    let ptx = emit_ptx(&dir, "t.ysu", SUM_KERNEL);
    let mut bad = Vec::new();
    let shapes = [(40, 256), (313, 32), (10, 1000), (10_000, 1), (79, 128)];
    for (g, b) in shapes {
        if (g * b) < n {
            // One element a thread: a shape with fewer threads sums fewer.
            continue;
        }
        let out = format!("out_{g}_{b}.bin");
        let r = launch(&dir, &ptx, "total", [g as u32, 1, 1], [b as u32, 1, 1], &s(&["f:x.bin", "z:24", "z:4", &format!("o:{out}"), &format!("s:{n}")]));
        if r.code != Some(0) {
            bad.push(format!("grid {g} block {b}: {}", r.text()));
            continue;
        }
        let got = u32s(&std::fs::read(dir.join(&out)).unwrap())[0];
        if got != want {
            bad.push(format!("grid {g} block {b}: {got:#x} ({}), the oracle {want:#x} ({})", f32::from_bits(got), f32::from_bits(want)));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    eprintln!("exact sum {} ({want:#x}) at every shape", f32::from_bits(want));

    // The negative twin: the same terms summed in F32, as plain code sums
    // them: each of t threads sums a run of consecutive terms and the
    // partials are added in order. The total moves with t.
    let partial = "kernel partial(X: GlobalMemory<F32>, P: GlobalMemory<F32>, c: I32, t: I32) {\n    let i = global_thread_id();\n    \
                   if i < t {\n        let mut s: F32 = 0.0;\n        @invariant(j >= 0)\n        for j in 0..c {\n            \
                   s = s + X[i * c + j];\n        }\n        P[i] = s;\n    }\n}\nfn main() {}\n";
    let pptx = emit_ptx(&dir, "partial.ysu", partial);
    let mut totals = Vec::new();
    // Each of t threads sums n / t consecutive terms.
    for t in [16u32, 80, 400, 1000] {
        let c = n as u32 / t;
        let r = launch(&dir, &pptx, "partial", [t.div_ceil(256), 1, 1], [256, 1, 1], &s(&["f:x.bin", &format!("z:{}", 4 * t), "o:p.bin", &format!("s:{c}"), &format!("s:{t}")]));
        assert_eq!(r.code, Some(0), "{}", r.text());
        let p = u32s(&std::fs::read(dir.join("p.bin")).unwrap());
        let total: f32 = p.iter().fold(0.0f32, |a, b| a + f32::from_bits(*b));
        totals.push(total.to_bits());
    }
    eprintln!("F32 partial sums for 16, 80, 400 and 1000 threads: {totals:x?}");
    assert!(totals.iter().any(|t| *t != totals[0]), "the F32 sums agreed for every thread count");
    assert!(totals.iter().any(|t| *t != want), "an F32 sum gave the exact total at every thread count");
    let _ = std::fs::remove_dir_all(&dir);
}

// ── 7. stops at run time ─────────────────────────────────────────────────

/// Line 4 indexes X and Y at the thread's position with no guard.
const INC: &str = "@reproducible\nkernel inc(@min_len(n) X: GlobalMemory<I32>, @min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    Y[i] = X[i] + 1;\n}\nfn main() {}\n";
/// The same with a guard.
const INC_GUARDED: &str = "@reproducible\nkernel inc(@min_len(n) X: GlobalMemory<I32>, @min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        Y[i] = X[i] + 1;\n    }\n}\nfn main() {}\n";

#[test]
fn a_kernel_stops_on_what_would_make_its_result_differ() {
    if launcher().is_none() {
        return;
    }
    let dir = scratch("stops");
    let xs: Vec<u8> = (0..200i32).flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("x.bin"), &xs).unwrap();
    let inc = emit_ptx(&dir, "inc.ysu", INC);
    let guarded = emit_ptx(&dir, "guarded.ysu", INC_GUARDED);
    let ok_y = |ran: &Ran, n: usize| {
        assert_eq!(ran.code, Some(0), "{}", ran.text());
        let y = u32s(&std::fs::read(dir.join("y.bin")).unwrap());
        for (i, v) in y.iter().enumerate().take(n) {
            assert_eq!(*v as i32, i as i32 + 1, "Y[{i}]");
        }
    };
    let stops = |ran: &Ran, says: &str, what: &str| {
        assert_eq!(ran.code, Some(3), "{what}: not stopped: {}", ran.text().lines().take(3).collect::<Vec<_>>().join("\n"));
        assert!(ran.out.lines().any(|l| l.contains(says)), "{what}: wanted a line holding {says:?}, printed:\n{}", ran.out);
    };
    let args = |x: &str, y: &str, n: i64| s(&[x, y, "o:y.bin", &format!("s:{n}")]);
    // A failure of the launch-wide checks: every thread finds it, one prints.
    let stops_once = |ran: &Ran, says: &str, what: &str| {
        stops(ran, says, what);
        assert_eq!(ran.out.lines().count(), 1, "{what}: one thread reports a launch-wide failure, printed:\n{}", ran.out);
    };

    // An index past @min_len: 128 threads over 100 elements.
    let r = launch(&dir, &inc, "inc", [1, 1, 1], [128, 1, 1], &args("f:x.bin", "z:400", 100));
    stops(&r, " is outside 0 to 99", "index past the length");
    assert!(r.out.lines().all(|l| l.starts_with("Y: line 4: index 1")), "{}", r.out);
    // Twins: the guarded kernel at the same shape, the unguarded one at 100
    // threads.
    ok_y(&launch(&dir, &guarded, "inc", [1, 1, 1], [128, 1, 1], &args("f:x.bin", "z:400", 100)), 100);
    ok_y(&launch(&dir, &inc, "inc", [1, 1, 1], [100, 1, 1], &args("f:x.bin", "z:400", 100)), 100);
    // One thread past the end.
    let r = launch(&dir, &inc, "inc", [1, 1, 1], [101, 1, 1], &args("f:x.bin", "z:400", 100));
    stops(&r, "Y: line 4: index 100 of `", "one thread past the end");
    // A negative index into a buffer the kernel only reads, next to the
    // same kernel reading the buffer backwards.
    let back = "@reproducible\nkernel back(@min_len(n) X: GlobalMemory<I32>, @min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    \
                let i = global_thread_id();\n    if i < n {\n        Y[i] = X[i - 1] + 1;\n    }\n}\nfn main() {}\n";
    let backp = emit_ptx(&dir, "back.ysu", back);
    stops(&launch(&dir, &backp, "back", [1, 1, 1], [100, 1, 1], &args("f:x.bin", "z:400", 100)), "Y: line 5: index -1 of `X` is outside 0 to 99", "index -1");
    let revp = emit_ptx(&dir, "rev.ysu", &back.replace("X[i - 1]", "X[n - 1 - i]"));
    let r = launch(&dir, &revp, "back", [1, 1, 1], [100, 1, 1], &args("f:x.bin", "z:400", 100));
    assert_eq!(r.code, Some(0), "{}", r.text());
    let y = u32s(&std::fs::read(dir.join("y.bin")).unwrap());
    assert!((0..100).all(|i| y[i] as i32 == 100 - i as i32), "X read backwards");

    // A launch that is not one-dimensional.
    let one_d = "Y: line 2: a @reproducible kernel takes a one-dimensional launch";
    stops_once(&launch(&dir, &guarded, "inc", [1, 1, 1], [64, 2, 1], &args("f:x.bin", "z:400", 100)), one_d, "block y 2");
    stops_once(&launch(&dir, &guarded, "inc", [1, 2, 1], [64, 1, 1], &args("f:x.bin", "z:400", 100)), one_d, "grid y 2");
    stops_once(&launch(&dir, &guarded, "inc", [1, 1, 2], [64, 1, 1], &args("f:x.bin", "z:400", 100)), one_d, "grid z 2");
    ok_y(&launch(&dir, &guarded, "inc", [2, 1, 1], [64, 1, 1], &args("f:x.bin", "z:400", 100)), 100);
    // More than 2^31 threads; the twin has 2^31 exactly.
    stops_once(&launch(&dir, &guarded, "inc", [2_097_153, 1, 1], [1024, 1, 1], &args("f:x.bin", "z:400", 0)), one_d, "2^31 + 1024 threads");
    let r = launch(&dir, &guarded, "inc", [2_097_152, 1, 1], [1024, 1, 1], &args("f:x.bin", "z:400", 0));
    assert_eq!(r.code, Some(0), "2^31 threads: {}", r.text());

    // Buffers that share memory, where one of them is written.
    let shares = "Y: line 2: buffers `X` and `Y` share memory";
    stops_once(&launch(&dir, &guarded, "inc", [1, 1, 1], [128, 1, 1], &args("f:x.bin", "a:0:0", 100)), shares, "Y is X");
    stops_once(&launch(&dir, &guarded, "inc", [1, 1, 1], [128, 1, 1], &args("f:x.bin", "a:0:396", 100)), shares, "Y overlaps X by one element");
    // Twin: Y starts where X's 100 elements end.
    let r = launch(&dir, &guarded, "inc", [1, 1, 1], [128, 1, 1], &s(&["f:x.bin", "o:xy.bin", "a:0:400", "s:100"]));
    assert_eq!(r.code, Some(0), "adjacent buffers: {}", r.text());
    let xy = u32s(&std::fs::read(dir.join("xy.bin")).unwrap());
    for i in 0..100 {
        assert_eq!((xy[i] as i32, xy[100 + i] as i32), (i as i32, i as i32 + 1), "adjacent buffers, element {i}");
    }
    // A buffer whose @min_len parameter is 0 holds nothing, so it shares
    // nothing even inside another; with a length of 1 it does.
    let zl = "@reproducible\nkernel z(@min_len(100) A: GlobalMemory<I32>, @min_len(n) B: GlobalMemory<I32>, n: I32) {\n    \
              let i = global_thread_id();\n    if i < 100 {\n        let mut v: I32 = i;\n        if i < n {\n            v = B[i];\n        }\n        \
              A[i] = v;\n    }\n}\nfn main() {}\n";
    let zlp = emit_ptx(&dir, "zl.ysu", zl);
    let r = launch(&dir, &zlp, "z", [1, 1, 1], [128, 1, 1], &s(&["z:400", "o:a.bin", "a:0:4", "s:0"]));
    assert_eq!(r.code, Some(0), "a zero-length buffer inside another: {}", r.text());
    let a = u32s(&std::fs::read(dir.join("a.bin")).unwrap());
    assert!((0..100).all(|i| a[i] as i32 == i as i32));
    stops_once(&launch(&dir, &zlp, "z", [1, 1, 1], [128, 1, 1], &s(&["z:400", "a:0:4", "s:1"])), "Y: line 2: buffers `A` and `B` share memory", "a one-element buffer inside another");
    // So does one whose @min_len is the literal 0.
    let zlit = "@reproducible\nkernel z(@min_len(100) A: GlobalMemory<I32>, @min_len(0) B: GlobalMemory<I32>) {\n    \
                let i = global_thread_id();\n    if i < 100 {\n        A[i] = i;\n    }\n}\nfn main() {}\n";
    let zlitp = emit_ptx(&dir, "zlit.ysu", zlit);
    let r = launch(&dir, &zlitp, "z", [1, 1, 1], [128, 1, 1], &s(&["z:400", "o:a.bin", "a:0:4"]));
    assert_eq!(r.code, Some(0), "a buffer of literal length 0 inside another: {}", r.text());
    let a = u32s(&std::fs::read(dir.join("a.bin")).unwrap());
    assert!((0..100).all(|i| a[i] as i32 == i as i32));
    // Two buffers that are only read may share memory.
    let add = "@reproducible\nkernel add(@min_len(n) A: GlobalMemory<I32>, @min_len(n) B: GlobalMemory<I32>, @min_len(n) Y: GlobalMemory<I32>, n: I32) {\n    \
               let i = global_thread_id();\n    if i < n {\n        Y[i] = A[i] + B[i];\n    }\n}\nfn main() {}\n";
    let addp = emit_ptx(&dir, "add.ysu", add);
    let r = launch(&dir, &addp, "add", [1, 1, 1], [128, 1, 1], &s(&["f:x.bin", "a:0:0", "z:400", "o:y.bin", "s:100"]));
    assert_eq!(r.code, Some(0), "two read buffers sharing memory: {}", r.text());
    let y = u32s(&std::fs::read(dir.join("y.bin")).unwrap());
    assert!((0..100).all(|i| y[i] as i32 == 2 * i as i32));

    // A @min_len parameter outside 0 to 2^48.
    stops_once(
        &launch(&dir, &guarded, "inc", [1, 1, 1], [128, 1, 1], &args("f:x.bin", "z:400", -1)),
        "Y: line 2: the @min_len of `X` is -1, outside 0 to 281474976710656",
        "n = -1",
    );
    let r = launch(&dir, &guarded, "inc", [1, 1, 1], [128, 1, 1], &args("f:x.bin", "z:400", 0));
    assert_eq!(r.code, Some(0), "n = 0: {}", r.text());
    let wide = emit_ptx(&dir, "wide.ysu", &INC_GUARDED.replace("n: I32", "n: I64").replace("if i < n", "if (i as I64) < n"));
    stops_once(
        &launch(&dir, &wide, "inc", [1, 1, 1], [128, 1, 1], &args("f:x.bin", "z:400", (1 << 48) + 1)),
        "the @min_len of `X` is 281474976710657, outside 0 to 281474976710656",
        "n = 2^48 + 1",
    );
    ok_y(&launch(&dir, &wide, "inc", [1, 1, 1], [128, 1, 1], &args("f:x.bin", "z:400", 100)), 100);

    // The exact sum's checks are stops that say why (CUDA_ERROR_ASSERT),
    // not a bare `trap` (CUDA_ERROR_LAUNCH_FAILED): its total past its
    // @bounds (1000 terms of 1500 make 1.5 million, above 10^6), a NaN term,
    // a term Q32.32 cannot hold (2^31 or more), an accumulator that did not
    // start at zero; each next to a twin. The @bounds bound the total, not
    // a term: a term past them is summed exactly when the total is inside.
    let sum = emit_ptx(&dir, "sum.ysu", SUM_KERNEL);
    let sum_text = std::fs::read_to_string(dir.join(&sum)).unwrap();
    let body = &sum_text[sum_text.find(".visible .entry total(").unwrap()..];
    assert!(!body[..body.find("\n}\n").unwrap()].contains("trap"), "the sum kernel holds a trap");
    let total = |terms: &[f32], acc: &[u64; 3]| {
        std::fs::write(dir.join("t.bin"), f32_bytes(terms)).unwrap();
        std::fs::write(dir.join("acc.bin"), acc.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let r = launch(&dir, &sum, "total", [4, 1, 1], [256, 1, 1], &s(&["f:t.bin", "f:acc.bin", "z:4", "o:out.bin", &format!("s:{}", terms.len())]));
        let out = if r.code == Some(0) { Some(f32::from_bits(u32s(&std::fs::read(dir.join("out.bin")).unwrap())[0])) } else { None };
        (r, out)
    };
    let bounds = "Y: line 10: a value added to a @ZeroDrift accumulator, or its total, is outside the accumulator's @bounds or is not a number";
    let (r, out) = total(&[500.0; 1000], &[0; 3]);
    assert_eq!(out, Some(500_000.0), "a total inside @bounds: {}", r.text());
    stops(&total(&[1500.0; 1000], &[0; 3]).0, bounds, "a total past @bounds");
    let mut terms = vec![1.0f32; 1000];
    let (r, out) = total(&terms, &[0; 3]);
    assert_eq!(out, Some(1000.0), "{}", r.text());
    terms[517] = f32::NAN;
    stops(&total(&terms, &[0; 3]).0, &bounds.replace("line 10", "line 8"), "a NaN term");
    terms[517] = 2.0e6;
    stops(&total(&terms, &[0; 3]).0, bounds, "a term past @bounds, and so the total");
    terms[518] = -2.0e6;
    let (r, out) = total(&terms, &[0; 3]);
    assert_eq!(out, Some(998.0), "terms past @bounds whose total is inside: {}", r.text());
    terms[517] = 3.0e9;
    terms[518] = -3.0e9;
    stops(&total(&terms, &[0; 3]).0, &bounds.replace("line 10", "line 8"), "a term of 2^31 or more");
    terms[517] = 1.0;
    terms[518] = 1.0;
    stops(&total(&terms, &[0, 0, 7]).0, "Y: line 10: drift_add_to's accumulator was not zero when the kernel started", "a used accumulator");
    let _ = std::fs::remove_dir_all(&dir);
}

// ── 8. records and reruns ────────────────────────────────────────────────

fn hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname").unwrap_or_default().trim().to_string()
}

/// What no record may hold: an absolute path, the machine's name, the
/// user's name, a GPU's UUID.
fn assert_private(record: &str, dir: &Path) {
    let mut words = vec![dir.display().to_string(), "/home/".into(), "/tmp/".into(), "GPU-".into()];
    let h = hostname();
    if !h.is_empty() {
        words.push(h);
    }
    if let Ok(u) = std::env::var("USER") {
        if u.len() > 2 {
            words.push(u);
        }
    }
    for w in words {
        assert!(!record.contains(&w), "the record holds {w:?}:\n{record}");
    }
}

#[test]
fn a_host_record_reruns_with_the_same_bits_on_every_backend() {
    let dir = scratch("record_host");
    let n = 300;
    std::fs::write(dir.join("r.ysu"), format!("{FUNCS}\n{}", host_main(n, true))).unwrap();
    let rec = run(y().args(["r.ysu", "--record=r.yrun"]), &dir);
    assert_eq!(rec.code, Some(0), "{}", rec.text());
    assert!(rec.out.contains("Y: recorded") && rec.out.contains("result: exit 0"), "{}", rec.out);
    let text = std::fs::read_to_string(dir.join("r.yrun")).unwrap();
    assert_private(&text, &dir);
    for key in ["\"format\": \"yrun 1\"", "\"path\": \"r.ysu\"", "\"backend\": \"native\"", "\"opt\": \"-O2\"", "\"binary_sha256\"", "\"commit\"", "\"cpu\"", "\"glibc\"", "\"stdout_sha256\"", "\"clang\""] {
        assert!(text.contains(key), "the record lacks {key}:\n{text}");
    }
    // The recorded output is the oracle's, byte for byte.
    if let Some(want) = oracle(&["values", &n.to_string()]) {
        std::fs::write(dir.join("want.out"), &want).unwrap();
        let sum = run(Command::new("sha256sum").arg("want.out"), &dir);
        let h = sum.out.split_whitespace().next().unwrap_or("none").to_string();
        assert!(text.contains(&format!("\"stdout_sha256\": \"{h}\"")), "the recorded output is not the oracle's ({h}):\n{text}");
    }
    // Each rerun ran where it says: the JIT reports its LLVM, a native build
    // its clang, and the optimization level is the one asked for; a fact
    // recorded then and not now (the JIT uses no clang) is named.
    let clang_then = text.lines().find_map(|l| l.trim().strip_prefix("\"clang\": \"")).and_then(|v| v.strip_suffix("\",").or(v.strip_suffix('"'))).unwrap_or("?").to_string();
    let clang_gone = format!("clang: {clang_then} -> (not recorded)");
    for (flags, says) in [
        (&["--jit"][..], &["now: `main` under the JIT at -O3", "llvm: (not recorded) -> ", clang_gone.as_str()][..]),
        (&["-O0"], &["now: `main` natively at -O0"]),
        (&["--native", "-O3"], &["now: `main` natively at -O3"]),
        (&["--jit", "-O0"], &["now: `main` under the JIT at -O0", "llvm: (not recorded) -> ", clang_gone.as_str()]),
    ] {
        let r = run(y().args(["--rerun", "r.yrun"]).args(flags), &dir);
        assert_eq!(r.code, Some(0), "rerun {flags:?}: {}", r.text());
        assert!(r.out.contains("the same bits"), "rerun {flags:?}: {}", r.out);
        for w in says {
            assert!(r.out.contains(w), "rerun {flags:?} does not say {w:?}: {}", r.out);
        }
    }
    // A record made under the JIT reruns natively.
    let j = run(y().args(["r.ysu", "--record=j.yrun", "--jit"]), &dir);
    assert_eq!(j.code, Some(0), "{}", j.text());
    let jt = std::fs::read_to_string(dir.join("j.yrun")).unwrap();
    assert!(jt.contains("\"backend\": \"jit\"") && jt.contains("\"llvm\": \"") && !jt.contains("\"clang\""), "{jt}");
    let r = run(y().args(["--rerun", "j.yrun", "--native"]), &dir);
    assert_eq!(r.code, Some(0), "{}", r.text());
    assert!(r.out.contains("now: `main` natively at -O") && r.out.contains("clang: (not recorded) -> "), "{}", r.out);
    assert!(r.out.contains("llvm: ") && r.out.contains(" -> (not recorded)"), "the JIT's LLVM is not named: {}", r.out);
    // A machine fact this machine does not record (here a GPU in a host
    // record, as a sandbox hides a GPU driver) is named, and the bits are
    // still the same.
    let extra = text.replacen("\"machine\": {", "\"machine\": {\n    \"nvidia_driver\": \"999.1\",", 1);
    assert_ne!(extra, text, "the record's machine");
    std::fs::write(dir.join("extra.yrun"), extra).unwrap();
    let r = run(y().args(["--rerun", "extra.yrun"]), &dir);
    assert_eq!(r.code, Some(0), "{}", r.text());
    assert!(r.out.contains("nvidia_driver: 999.1 -> (not recorded)") && r.out.contains("the same bits"), "{}", r.out);
    // The record names the commit the compiler was built from, and whether
    // its sources differed from it, as git says now (cargo rebuilds the
    // compiler when they change); with no git there is nothing to compare.
    let git = |args: &[&str]| {
        Command::new("git").args(args).current_dir(pinned::repo()).output().ok().filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    if let Some(head) = git(&["rev-parse", "HEAD"]) {
        let status = git(&["status", "--porcelain", "--", "src", "crates", "c_src", "Cargo.toml", "Cargo.lock", "build.rs"]).unwrap_or_default();
        let differ = if status.is_empty() { "no" } else { "yes" };
        assert!(text.contains(&format!("\"commit\": \"{head}\"")), "the record does not name {head}:\n{text}");
        assert!(text.contains(&format!("\"sources_differ_from_commit\": \"{differ}\"")), "git status says {differ:?}:\n{text}");
    }

    // A changed result is a difference (exit 2); a changed source cannot be
    // rerun (exit 1).
    let bad_hash = text.replacen("\"stdout_sha256\": \"", "\"stdout_sha256\": \"00", 1);
    std::fs::write(dir.join("bad.yrun"), bad_hash).unwrap();
    let r = run(y().args(["--rerun", "bad.yrun"]), &dir);
    assert_eq!(r.code, Some(2), "{}", r.text());
    assert!(r.text().contains("output: sha256"), "{}", r.text());
    let bad_exit = text.replacen("\"exit\": \"0\"", "\"exit\": \"7\"", 1);
    assert_ne!(bad_exit, text, "the record's exit status");
    std::fs::write(dir.join("bad.yrun"), bad_exit).unwrap();
    let r = run(y().args(["--rerun", "bad.yrun"]), &dir);
    assert_eq!(r.code, Some(2), "{}", r.text());
    assert!(r.text().contains("exit 7 recorded, 0 now") && !r.text().contains("output: sha256"), "{}", r.text());
    let src = std::fs::read_to_string(dir.join("r.ysu")).unwrap();
    std::fs::write(dir.join("r.ysu"), format!("{src}// changed\n")).unwrap();
    let r = run(y().args(["--rerun", "r.yrun"]), &dir);
    assert_eq!(r.code, Some(1), "{}", r.text());
    assert!(r.text().contains("cannot rerun: r.ysu is not the file recorded"), "{}", r.text());
    std::fs::write(dir.join("r.ysu"), &src).unwrap();
    assert_eq!(run(y().args(["--rerun", "r.yrun"]), &dir).code, Some(0), "the restored source reruns");

    // A program whose main is not @reproducible is not recorded; the same
    // program with it is.
    std::fs::write(dir.join("p.ysu"), "fn main() -> I32 {\n    print_int(7);\n    return 0;\n}\n").unwrap();
    let r = run(y().args(["p.ysu", "--record=p.yrun"]), &dir);
    assert_eq!(r.code, Some(1), "{}", r.text());
    assert!(r.text().contains("`main` is not @reproducible; --record runs a program whose result is the same on every machine"), "{}", r.text());
    std::fs::write(dir.join("p.ysu"), "@reproducible\nfn main() -> I32 {\n    print_int(7);\n    return 0;\n}\n").unwrap();
    assert_eq!(run(y().args(["p.ysu", "--record=p.yrun"]), &dir).code, Some(0));
    // An unknown option is named.
    let r = run(y().args(["--rerun", "p.yrun", "--fast"]), &dir);
    assert!(r.code == Some(1) && r.text().contains("`--fast` is not an option of --record or --rerun"), "{}", r.text());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_kernel_record_reruns_with_the_same_bits_at_other_block_sizes() {
    if launcher().is_none() {
        return;
    }
    let _gpu = gpu_lock();
    let dir = scratch("record_gpu");
    let n = 10_000usize;
    let k = "@reproducible\nfn g(x: F32, y: F32) -> F32 {\n    let a: F32 = x * 0.1 + y;\n    return a / y;\n}\n\n\
             @reproducible\nkernel scale(@min_len(n) X: GlobalMemory<F32>, @min_len(n) Y: GlobalMemory<F32>, n: I32) {\n    \
             let i = global_thread_id();\n    if i < n {\n        Y[i] = g(X[i], 2.5);\n    }\n}\n\nfn main() {}\n";
    std::fs::write(dir.join("k.ysu"), k).unwrap();
    std::fs::write(dir.join("x.bin"), f32_bytes(&sum_terms(n))).unwrap();
    let rec = run(
        y().args(["k.ysu", "--record=k.yrun", "--kernel=scale", "--grid=40", "--block=256", "--arg=x.bin", "--arg=zeros:10000", "--arg=10000"]),
        &dir,
    );
    assert_eq!(rec.code, Some(0), "{}", rec.text());
    let text = std::fs::read_to_string(dir.join("k.yrun")).unwrap();
    assert_private(&text, &dir);
    for key in ["\"backend\": \"gpu\"", "\"file\": \"x.bin\"", "\"zeros\": 10000", "\"value\": \"10000\"", "\"gpu\"", "\"compute_capability\"", "\"cuda_driver\"", "\"nvidia_driver\"", "\"kind\": \"ptx\"", "\"param\": \"Y\""] {
        assert!(text.contains(key), "the record lacks {key}:\n{text}");
    }
    // The recorded Y is what Rust computes from the same terms, one IEEE
    // operation at a time.
    let want: Vec<u8> = sum_terms(n)
        .iter()
        .flat_map(|x| {
            let a = *x * 0.1f32 + 2.5f32;
            let v = a / 2.5f32;
            let v = if v.is_nan() { f32::from_bits(0x7FC0_0000) } else { v };
            v.to_le_bytes()
        })
        .collect();
    std::fs::write(dir.join("want.bin"), &want).unwrap();
    let h = run(Command::new("sha256sum").arg("want.bin"), &dir).out.split_whitespace().next().unwrap_or("none").to_string();
    assert!(text.contains(&h), "the recorded Y is not Rust's ({h}):\n{text}");
    for flags in [&[][..], &["--block=64"], &["--block=1000"], &["--block=1"], &["--grid=10", "--block=1000"]] {
        let r = run(y().args(["--rerun", "k.yrun"]).args(flags), &dir);
        assert_eq!(r.code, Some(0), "rerun {flags:?}: {}", r.text());
        assert!(r.out.contains("the same bits"), "rerun {flags:?}: {}", r.out);
    }
    // The run's scratch folder may hold spaces (a TMPDIR's path).
    let tmp = dir.join("tmp with  spaces");
    std::fs::create_dir_all(&tmp).unwrap();
    let r = run(y().args(["--rerun", "k.yrun", "--block=128"]).env("TMPDIR", &tmp), &dir);
    assert_eq!(r.code, Some(0), "rerun with TMPDIR {tmp:?}: {}", r.text());
    assert!(r.out.contains("the same bits"), "{}", r.out);
    // Fewer threads than elements leave elements unwritten: a difference.
    let r = run(y().args(["--rerun", "k.yrun", "--grid=1", "--block=1024"]), &dir);
    assert_eq!(r.code, Some(2), "{}", r.text());
    assert!(r.text().contains("`Y`: sha256"), "{}", r.text());
    // A changed input cannot be rerun.
    let mut x = std::fs::read(dir.join("x.bin")).unwrap();
    x[0] ^= 1;
    std::fs::write(dir.join("x2.bin"), &x).unwrap();
    std::fs::rename(dir.join("x.bin"), dir.join("x.orig")).unwrap();
    std::fs::rename(dir.join("x2.bin"), dir.join("x.bin")).unwrap();
    let r = run(y().args(["--rerun", "k.yrun"]), &dir);
    assert_eq!(r.code, Some(1), "{}", r.text());
    assert!(r.text().contains("cannot rerun"), "{}", r.text());
    std::fs::rename(dir.join("x.orig"), dir.join("x.bin")).unwrap();
    // A buffer shorter than its @min_len is refused, and the twin that is
    // long enough is not.
    std::fs::write(dir.join("short.bin"), f32_bytes(&sum_terms(100))).unwrap();
    let base = ["k.ysu", "--record=s.yrun", "--kernel=scale", "--grid=1", "--block=128"];
    let r = run(y().args(base).args(["--arg=short.bin", "--arg=zeros:10000", "--arg=10000"]), &dir);
    assert_eq!(r.code, Some(1), "{}", r.text());
    assert!(r.text().contains("buffer `X` holds 100 elements, and its @min_len(n) is 10000"), "{}", r.text());
    assert_eq!(run(y().args(base).args(["--arg=short.bin", "--arg=zeros:100", "--arg=100"]), &dir).code, Some(0));
    // A kernel that stops is recorded as stopped and reruns the same.
    std::fs::write(dir.join("inc.ysu"), INC).unwrap();
    let xs: Vec<u8> = (0..100i32).flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("xi.bin"), &xs).unwrap();
    let r = run(y().args(["inc.ysu", "--record=i.yrun", "--kernel=inc", "--grid=1", "--block=128", "--arg=xi.bin", "--arg=zeros:100", "--arg=100"]), &dir);
    assert_eq!(r.code, Some(0), "{}", r.text());
    let it = std::fs::read_to_string(dir.join("i.yrun")).unwrap();
    assert!(it.contains("\"stopped\": \"CUresult 710\""), "{it}");
    assert!(it.contains("is outside 0 to 99"), "{it}");
    assert_eq!(run(y().args(["--rerun", "i.yrun"]), &dir).code, Some(0));
    assert_eq!(run(y().args(["--rerun", "i.yrun", "--block=100", "--grid=1"]), &dir).code, Some(2), "100 threads do not stop");
    // The exact sum's accumulator must start at zero.
    std::fs::write(dir.join("t.ysu"), SUM_KERNEL).unwrap();
    std::fs::write(dir.join("acc.bin"), [0u8; 24]).unwrap();
    let tb = ["t.ysu", "--record=t.yrun", "--kernel=total", "--grid=40", "--block=256", "--arg=x.bin"];
    let r = run(y().args(tb).args(["--arg=acc.bin", "--arg=zeros:1", "--arg=10000"]), &dir);
    assert_eq!(r.code, Some(1), "{}", r.text());
    assert!(r.text().contains("`ACC` is drift_add_to's accumulator, which starts at zero: give it as --arg=zeros:3"), "{}", r.text());
    let r = run(y().args(tb).args(["--arg=zeros:3", "--arg=zeros:1", "--arg=10000"]), &dir);
    assert_eq!(r.code, Some(0), "{}", r.text());
    for b in ["--block=1000", "--block=32", "--block=1"] {
        let r = run(y().args(["--rerun", "t.yrun", b]), &dir);
        assert_eq!(r.code, Some(0), "the exact sum at {b}: {}", r.text());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ── 9. the code each backend emits is read back ──────────────────────────

/// The emitted PTX of a @reproducible kernel passes the reader; each
/// instruction that could make a result differ, put in its place, is refused.
/// A thread's own local memory (its arrays, since 2026-12-24) is accepted:
/// a load gives what that thread stored last.
#[test]
fn the_ptx_reader_refuses_instructions_that_could_change_a_result() {
    let dir = scratch("read_ptx");
    let src = format!("{FUNCS}\n{}", gpu_kernel(true));
    let ptx = std::fs::read_to_string(dir.join(emit_ptx(&dir, "gpu.ysu", &src))).unwrap();
    let start = ptx.find(".visible .entry values(").expect("the kernel");
    let body = &ptx[start..start + ptx[start..].find("\n}\n").expect("its end") + 3];
    y::reproducible::check_ptx("kernel `values`", body).expect("the emitted kernel passes");
    let mut swaps = vec![
        ("mul.rn.f32", "mul.f32"),
        ("add.rn.f32", "add.f32"),
        ("sub.rn.f64", "sub.f64"),
        ("div.rn.f32", "div.approx.f32"),
        ("div.rn.f32", "div.full.f32"),
        ("add.rn.f32", "add.rn.ftz.f32"),
        ("mul.rn.f64", "fma.rn.f64"),
        ("ld.param", "ld.shared"),
        ("st.global", "st.shared"),
    ];
    let mut inserts = vec![
        "fma.rn.f32 %f1, %f2, %f3, %f4;",
        "mad.rn.f32 %f1, %f2, %f3, %f4;",
        "sqrt.approx.f32 %f1, %f2;",
        "sqrt.rn.ftz.f32 %f1, %f2;",
        // `fma` only where the program wrote it, and then with one rounding
        // and subnormal numbers.
        "fma.rn.f32 %f1, %f2, %f3, %f4; // fma",
        "fma.rz.f64 %fd1, %fd2, %fd3, %fd4; // [Y fma]",
        "fma.rn.ftz.f32 %f1, %f2, %f3, %f4; // [Y fma]",
        "ex2.approx.f32 %f1, %f2;",
        // The library's print functions, and printing in another way.
        "call (__y_cr), __y_print_f64, (__y_c0);",
        "call (__y_cr), __y_print_f32, (__y_c0);",
        "call __y_print_text, (__y_a0);",
        "call (__y_vr), vprintf, (__y_v0, __y_v1);",
        "call (__y_cr), exp, (__y_c0);",
        "mov.u32 %r1, %clock;",
        "mov.u64 %rd1, %globaltimer;",
        "mov.u32 %r1, %smid;",
        "mov.u32 %r1, %laneid;",
        "atom.global.add.f32 %f1, [%rd1], %f2;",
        "red.global.add.f32 [%rd1], %f2;",
        "ld.shared.u32 %r1, [%rd1];",
        "call.uni foo, (%rd1);",
        "cvt.rni.s32.f32 %r1, %f1;",
        "cvt.rn.ftz.f32.f64 %f1, %fd1;",
        "min.f32 %f1, %f2, %f3;",
        "testp.normal.f32 %p1, %f1;",
        "trap;",
        "@%p1 trap;",
        // Accepted opcodes, refused for the qualifier alone.
        "setp.lt.ftz.f32 %p1, %f1, %f2;",
        "neg.ftz.f32 %f1, %f2;",
    ];
    let mut bad = Vec::new();
    for (from, to) in swaps.drain(..) {
        assert!(body.contains(from), "the kernel holds no {from}");
        let m = body.replacen(from, to, 1);
        match y::reproducible::check_ptx("kernel `values`", &m) {
            Ok(()) => bad.push(format!("{from} -> {to} passed")),
            // A qualifier that changes the rounding is named.
            Err(e) => {
                for q in [".approx", ".full", ".ftz"] {
                    if to.contains(q) && !e.contains(&format!("`{q}`, which changes the result")) {
                        bad.push(format!("{from} -> {to}: the refusal does not name {q}: {e}"));
                    }
                }
            }
        }
    }
    // The kernel ends by falling off its last instruction.
    let anchor = body.rfind("\n}").expect("the kernel's end");
    for ins in inserts.drain(..) {
        let m = format!("{}\n    {ins}{}", &body[..anchor], &body[anchor..]);
        match y::reproducible::check_ptx("kernel `values`", &m) {
            Ok(()) => bad.push(format!("{ins} passed")),
            Err(e) => {
                assert!(e.contains("the code emitted for @reproducible kernel `values` holds"), "{e}");
                if ins.contains(".ftz") && !e.contains("`.ftz`, which changes the result") {
                    bad.push(format!("{ins}: the refusal does not name .ftz: {e}"));
                }
            }
        }
    }
    // A thread's own local loads and stores pass, and the float functions:
    // `sqrt` and an `fma` the program wrote, and calls of the math library.
    for ins in [
        "ld.local.u64 %rd1, [%rd2];",
        "st.local.u32 [%rd2+4], 0;",
        "ld.local.u32 %r1, [%rd2];",
        "sqrt.rn.f32 %f1, %f2;",
        "sqrt.rn.f64 %fd1, %fd2;",
        "fma.rn.f32 %f1, %f2, %f3, %f4; // [Y fma]",
        "fma.rn.f64 %fd1, %fd2, %fd3, %fd4; // [Y fma]",
        "call (__y_cr), __y_exp_f64, (__y_c0);",
        "call (__y_cr), __y_pow_f32, (__y_c0, __y_c1);",
        "mul.hi.u64 %rd1, %rd2, %rd3;",
        "clz.b64 %r1, %rd2;",
    ] {
        let m = format!("{}\n    {ins}{}", &body[..anchor], &body[anchor..]);
        if let Err(e) = y::reproducible::check_ptx("kernel `values`", &m) {
            bad.push(format!("{ins} was refused: {e}"));
        }
    }
    // The library's own print function prints.
    y::reproducible::check_ptx("function `__y_print_f64`, inlined", "    call __y_print_text, (__y_a0);\n").unwrap();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_llvm_reader_refuses_instructions_that_could_change_a_result() {
    let dir = scratch("read_llvm");
    std::fs::write(dir.join("h.ysu"), format!("{FUNCS}\nfn main() {{}}\n")).unwrap();
    let e = run(y().args(["h.ysu", "--emit-llvm", "-o", "h.ll"]), &dir);
    assert_eq!(e.code, Some(0), "{}", e.text());
    let ll = std::fs::read_to_string(dir.join("h.ll")).unwrap();
    let fns: std::collections::HashSet<String> = ll
        .lines()
        .filter_map(|l| l.strip_prefix("define ").and_then(|r| r.split(" @").nth(1)).map(|r| r.split('(').next().unwrap().to_string()))
        .collect();
    let mut bad = Vec::new();
    for (name, o, ty) in [("poly32", "fmul", "float"), ("quot64", "fdiv", "double"), ("horner32", "fadd", "float"), ("conv64", "fsub", "double")] {
        // The function's body, `NAME.rp`; `NAME` checks MXCSR and calls it.
        let def = |sym: &str| {
            let start = ll
                .match_indices("define ")
                .map(|(i, _)| i)
                .find(|i| ll[*i..].lines().next().unwrap().contains(&format!(" @{sym}(")))
                .unwrap_or_else(|| panic!("no `@{sym}`"));
            &ll[start..start + ll[start..].find("\n}\n").unwrap() + 3]
        };
        let entry = def(name);
        y::reproducible::check_llvm(name, entry, &fns).unwrap_or_else(|e| panic!("{name}'s entry as emitted: {e}"));
        let body = def(&format!("{name}.rp"));
        y::reproducible::check_llvm(name, body, &fns).unwrap_or_else(|e| panic!("{name} as emitted: {e}"));
        let op = format!("{o} {ty}");
        assert!(body.contains(&op), "{name} holds no {op}:\n{body}");
        let mut mutants = vec![];
        for flag in ["fast", "contract", "reassoc", "afn", "nnan"] {
            mutants.push(body.replacen(&op, &format!("{o} {flag} {ty}"), 1));
        }
        let anchor = body.find("\n  ret ").expect("a ret");
        for ins in [
            format!("  %m1 = call {ty} @llvm.fma.f{}({ty} 1.0, {ty} 1.0, {ty} 1.0)", if ty == "float" { 32 } else { 64 }),
            format!("  %m1 = call {ty} @llvm.fmuladd.f{}({ty} 1.0, {ty} 1.0, {ty} 1.0) ; [Y fma]", if ty == "float" { 32 } else { 64 }),
            format!("  %m1 = call {ty} @llvm.exp.f{}({ty} 1.0)", if ty == "float" { 32 } else { 64 }),
            format!("  %m1 = call {ty} @sqrt({ty} 1.0)"),
            // Only a function of the module has a body named `NAME.rp`.
            format!("  %m1 = call {ty} @sqrt.rp({ty} 1.0)"),
            format!("  %m1 = frem {ty} 1.0, 1.0"),
            "  %m1 = atomicrmw add ptr null, i32 1 seq_cst".into(),
            "  call void asm sideeffect \"nop\", \"\"()".into(),
            "  %m1 = call i64 @llvm.readcyclecounter()".into(),
            format!("  %m1 = call {ty} %fp({ty} 1.0)"),
        ] {
            mutants.push(format!("{}\n{ins}{}", &body[..anchor], &body[anchor..]));
        }
        // The program's own `sqrt` and `fma`, and the math library, pass.
        let f = if ty == "float" { 32 } else { 64 };
        for ins in [
            format!("  %m1 = call {ty} @llvm.sqrt.f{f}({ty} 1.0)"),
            format!("  %m1 = call {ty} @llvm.fma.f{f}({ty} 1.0, {ty} 1.0, {ty} 1.0) ; [Y fma]"),
            "  %m1 = call i64 @__y_exp_f64(i64 0)".into(),
        ] {
            let m = format!("{}\n{ins}{}", &body[..anchor], &body[anchor..]);
            if let Err(e) = y::reproducible::check_llvm(name, &m, &fns) {
                bad.push(format!("{ins} was refused: {e}"));
            }
        }
        for m in mutants {
            let changed: Vec<&str> = m.lines().filter(|l| !body.contains(l)).collect();
            match y::reproducible::check_llvm(name, &m, &fns) {
                Ok(()) => bad.push(format!("{name}: {changed:?} passed")),
                // Inline assembly is refused as such, not only as a call.
                Err(e) if m.contains(" asm ") && !e.contains("inline assembly") => {
                    bad.push(format!("{name}: {changed:?} refused without naming inline assembly: {e}"))
                }
                Err(_) => {}
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    let _ = std::fs::remove_dir_all(&dir);
}

// ── 9. pieces outside @reproducible that it needed ───────────────────────

/// A float `!=` is true when either side is a NaN, on the GPU as on the CPU,
/// in every kernel (the GPU's ordered `setp.ne` made `x != x` false for a
/// NaN; it is `setp.neu` now). The CPU gives the expected values too.
#[test]
fn a_float_not_equal_is_true_for_a_nan_on_the_gpu_as_on_the_cpu() {
    let dir = scratch("nan_ne");
    let src = "kernel ne(X: GlobalMemory<F32>, D: GlobalMemory<F64>, A: GlobalMemory<I32>, B: GlobalMemory<I32>, C: GlobalMemory<I32>, n: I32) {\n    \
               let i = global_thread_id();\n    if i < n {\n        let v: F32 = X[i];\n        let d: F64 = D[i];\n        \
               let mut a: I32 = 0;\n        let mut b: I32 = 0;\n        let mut c: I32 = 0;\n        \
               if v != v {\n            a = 1;\n        }\n        if v != 1.0 {\n            b = 1;\n        }\n        if d != d {\n            c = 1;\n        }\n        \
               A[i] = a;\n        B[i] = b;\n        C[i] = c;\n    }\n}\nfn main() {}\n";
    let want_a = [1, 0, 0, 0];
    let want_b = [1, 0, 1, 1];
    // The CPU: the same comparisons in a host program.
    let host = "fn main() -> I32 {\n    let z: F32 = 0.0;\n    let zd: F64 = 0.0;\n    let x: F32 = z / z;\n    let d: F64 = zd / zd;\n    \
                let one: F32 = 1.0;\n    let inf: F32 = 1.0 / z;\n    let mut r: I32 = 0;\n    \
                if x != x {\n        r = r + 1;\n    }\n    if one != one {\n        r = r + 2;\n    }\n    if x != 1.0 {\n        r = r + 4;\n    }\n    \
                if inf != 1.0 {\n        r = r + 8;\n    }\n    if d != d {\n        r = r + 16;\n    }\n    return r;\n}\n";
    std::fs::write(dir.join("h.ysu"), host).unwrap();
    let b = run(y().args(["h.ysu", "-o", "h"]), &dir);
    assert_eq!(b.code, Some(0), "{}", b.text());
    let r = run(&mut Command::new(dir.join("h")), &dir);
    assert_eq!(r.code, Some(1 + 4 + 8 + 16), "the CPU's comparisons: {}", r.text());
    if launcher().is_none() {
        return;
    }
    let ptx = emit_ptx(&dir, "ne.ysu", src);
    let text = std::fs::read_to_string(dir.join(&ptx)).unwrap();
    assert!(text.contains("setp.neu.f32") && text.contains("setp.neu.f64") && !text.contains("setp.ne.f32"), "{text}");
    let xs = f32_bytes(&[f32::NAN, 1.0, f32::INFINITY, 0.0]);
    let ds: Vec<u8> = [f64::NAN, 1.0, f64::INFINITY, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("x.bin"), xs).unwrap();
    std::fs::write(dir.join("d.bin"), ds).unwrap();
    let ran = launch(&dir, &ptx, "ne", [1, 1, 1], [4, 1, 1], &s(&["f:x.bin", "f:d.bin", "z:16", "o:a.bin", "z:16", "o:b.bin", "z:16", "o:c.bin", "s:4"]));
    assert_eq!(ran.code, Some(0), "{}", ran.text());
    let got = |f: &str| u32s(&std::fs::read(dir.join(f)).unwrap()).iter().map(|v| *v as i32).collect::<Vec<_>>();
    assert_eq!(got("a.bin"), want_a, "x != x on the GPU");
    assert_eq!(got("b.bin"), want_b, "x != 1.0 on the GPU");
    assert_eq!(got("c.bin"), want_a, "d != d on the GPU (F64)");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The launch child (`Y --y-launch-child FILE`, which `--record` and
/// `--rerun` start for a kernel) takes a Y stop, CUDA_ERROR_ASSERT, as the
/// run's result (exit 3), and any other failure of the launch as a failure
/// to run (exit 4), which is never recorded. A `trap`, which no
/// @reproducible kernel holds, stands in for a fault of the machine.
#[test]
fn only_a_y_stop_is_taken_as_the_runs_result() {
    if launcher().is_none() {
        return;
    }
    let dir = scratch("launch_child");
    std::fs::write(dir.join("trap.ptx"), ".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry k()\n{\n\ttrap;\n\tret;\n}\n").unwrap();
    std::fs::write(dir.join("trap.launch"), format!("dir {}\nptx trap.ptx\nkernel k\ngrid 1\nblock 1\nidentity id\n", dir.display())).unwrap();
    let r = run(y().args([y::run_record::LAUNCH_CHILD, "trap.launch"]), &dir);
    assert_eq!(r.code, Some(4), "a trap: {}", r.text());
    assert!(r.err.contains("the launch failed: ") && r.err.contains("(CUresult 719)") && !r.err.contains("stopped"), "a trap: {}", r.text());
    // A Y stop: an index past the @min_len.
    let xs: Vec<u8> = (0..100i32).flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.join("x.bin"), &xs).unwrap();
    emit_ptx(&dir, "inc.ysu", INC);
    let launch_file = |threads: u32| {
        format!("dir {}\nptx inc.ptx\nkernel inc\ngrid 1\nblock {threads}\nidentity id\nbuffer 400 x.bin -\nbuffer 400 zeros y.bin\nscalar 100\n", dir.display())
    };
    std::fs::write(dir.join("stop.launch"), launch_file(128)).unwrap();
    let r = run(y().args([y::run_record::LAUNCH_CHILD, "stop.launch"]), &dir);
    assert_eq!(r.code, Some(3), "a Y stop: {}", r.text());
    assert!(r.err.contains("stopped: CUresult 710") && r.out.contains("Y: line 4: index 100 of `"), "a Y stop: {}", r.text());
    // The twin, 100 threads: it runs and writes Y.
    std::fs::write(dir.join("ok.launch"), launch_file(100)).unwrap();
    let r = run(y().args([y::run_record::LAUNCH_CHILD, "ok.launch"]), &dir);
    assert_eq!(r.code, Some(0), "100 threads: {}", r.text());
    assert!(u32s(&std::fs::read(dir.join("y.bin")).unwrap()).iter().enumerate().all(|(i, v)| *v as usize == i + 1));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A record whose paths hold non-ASCII characters, a quote and a control
/// character reruns: the record writes them as JSON escapes and reads them
/// back as the same bytes.
#[test]
fn a_record_with_unusual_file_names_reruns() {
    let dir = scratch("record_names");
    let sub = dir.join("src ç \"q\"");
    std::fs::create_dir_all(&sub).unwrap();
    std::fs::create_dir_all(dir.join("recs")).unwrap();
    let name = "ğ\u{1}ü.ysu";
    std::fs::write(sub.join(name), "@reproducible\nfn main() -> I32 {\n    print_int(41);\n    return 1;\n}\n").unwrap();
    let rel = format!("src ç \"q\"/{name}");
    let rec = run(y().arg(&rel).arg("--record=recs/r.yrun"), &dir);
    assert_eq!(rec.code, Some(0), "{}", rec.text());
    let text = std::fs::read_to_string(dir.join("recs/r.yrun")).unwrap();
    assert!(text.contains(r#""path": "../src ç \"q\"/ğ\u0001ü.ysu""#), "{text}");
    assert!(text.contains("\"exit\": \"1\""), "{text}");
    let r = run(y().args(["--rerun", "recs/r.yrun", "--jit"]), &dir);
    assert_eq!(r.code, Some(0), "{}", r.text());
    assert!(r.out.contains("the same bits"), "{}", r.out);
    let _ = std::fs::remove_dir_all(&dir);
}

// ── 10. a bundle for another machine ─────────────────────────────────────

/// Writes this file's programs and their inputs into the folder named by
/// `Y_REPRO_BUNDLE`, to be recorded here and rerun on another machine (run
/// on request: `cargo test --test reproducible -- --ignored write_bundle`).
/// The `_plain` twins have no `@reproducible` (they cannot be recorded) and
/// are run directly on each machine, as controls; `launch.c` is this file's
/// GPU launcher.
#[test]
#[ignore]
fn write_bundle() {
    let Ok(dir) = std::env::var("Y_REPRO_BUNDLE") else {
        panic!("set Y_REPRO_BUNDLE to the folder to write");
    };
    let dir = PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let w = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
    let (host_n, inline_n, terms_n) = (100_000, 200_000, 1_000_000);
    w("values.ysu", &format!("{FUNCS}\n{}", host_main(host_n, true)));
    w("values_plain.ysu", &format!("{}\n{}", plain(FUNCS), host_main(host_n, false)));
    // A kernel calls only @reproducible functions (the PTX backend inlines
    // no others), so the GPU's plain twins are written inline.
    w("kvalues.ysu", &format!("{FUNCS}\n{}", gpu_kernel(true)));
    w("kinline.ysu", &inline_kernel(true));
    w("kinline_plain.ysu", &inline_kernel(false));
    let (x, y, k, xd, yd) = inputs(inline_n);
    for (name, bytes) in [("x.bin", x), ("y.bin", y), ("k.bin", k), ("xd.bin", xd), ("yd.bin", yd)] {
        std::fs::write(dir.join(name), bytes).unwrap();
    }
    let scale = "@reproducible\nfn g(x: F32, y: F32) -> F32 {\n    let a: F32 = x * 0.1 + y;\n    return a / y;\n}\n\n\
                 @reproducible\nkernel scale(@min_len(n) X: GlobalMemory<F32>, @min_len(n) Y: GlobalMemory<F32>, n: I32) {\n    \
                 let i = global_thread_id();\n    if i < n {\n        Y[i] = g(X[i], 2.5);\n    }\n}\n\nfn main() {}\n";
    w("scale.ysu", scale);
    w(
        "scale_plain.ysu",
        "kernel scale(X: GlobalMemory<F32>, Y: GlobalMemory<F32>, n: I32) {\n    let i = global_thread_id();\n    if i < n {\n        \
         let a: F32 = X[i] * 0.1 + 2.5;\n        Y[i] = a / 2.5;\n    }\n}\n\nfn main() {}\n",
    );
    std::fs::write(dir.join("terms.bin"), f32_bytes(&sum_terms(terms_n))).unwrap();
    // The test's bounds hold 10^6; the million terms add to about 7.6
    // million, so `sum.ysu` stops (a result too) and `sum_big.ysu` sums.
    w("sum.ysu", SUM_KERNEL);
    w("sum_big.ysu", &SUM_KERNEL.replace("@bounds(-1000000.0, 1000000.0)", "@bounds(-1000000000.0, 1000000000.0)"));
    w("launch.c", LAUNCHER_C);
    w("sizes.txt", &format!("host_n {host_n}\ninline_n {inline_n}\nterms_n {terms_n}\n"));
}

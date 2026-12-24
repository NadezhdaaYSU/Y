//! Arrays in GPU code. Until 2026-12-24 the PTX backend had no local
//! storage at all: `let a: [U64; 64] = {};` was refused by name, and
//! @reproducible code refused arrays on every backend, so a search that keeps
//! a small table per thread (tools/golay/golay_elim.ysu) ran on the CPU only.
//! Now a kernel, or a @reproducible function inlined into one, holds arrays
//! of I32, U32, I64 or U64 of a literal length from 1 to 4096, each in the
//! thread's own `.local` memory, every element zero where it is declared;
//! a @reproducible function takes `&[T; N]` and `&mut [T; N]` parameters,
//! which name the caller's array. Every index is checked at run time and an
//! index outside the array stops the program, as on the host.
//!
//! The same @reproducible functions (an insertion sort with `while` and
//! `break`, Gaussian elimination over GF(2) through `&mut` and `&`
//! parameters passed on by name, signed prefix sums, an array declared in a
//! loop (small and big, each zeroed again on every pass), a callee's array
//! named as its caller's, four sizes and indexes of
//! three types, compound assignments) run inlined into kernels on the GPU,
//! one of them in a @reproducible kernel, and through `--emit-llvm` at -O0
//! and -O2, against a Rust model of each, on 512 words; a kernel declares an
//! array in its own body too. An index outside its array stops on the GPU
//! and on the host, with a control that does not. What the backends do not
//! lower is refused by name, each with a control that compiles.
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "common/pinned.rs"]
mod pinned;

#[path = "common/verification.rs"]
mod verification;

#[path = "common/one_thread_launch.rs"]
mod one_thread_launch;

const FUNCTIONS: &str = r#"// Insertion sort of the 16 nibbles of x, with `while` and `break`.
@reproducible
@unsafe
fn nibble_sort(x: U64) -> U64 {
    let a: [U32; 16] = {};
    let fifteen: U64 = 15;
    @invariant(i >= 0)
    for i in 0..16 {
        let sh: U64 = (i * 4) as U64;
        a[i] = ((x >> sh) & fifteen) as U32;
    }
    @invariant(i >= 0)
    for i in 1..16 {
        let v: U32 = a[i];
        let j: I32 = i - 1;
        @invariant(j >= -1)
        while j >= 0 {
            if a[j] <= v {
                break;
            }
            a[j + 1] = a[j];
            j = j - 1;
        }
        a[j + 1] = v;
    }
    let out: U64 = 0;
    @invariant(i >= 0)
    for i in 0..16 {
        let sh: U64 = (i * 4) as U64;
        out = out | ((a[i] as U64) << sh);
    }
    return out;
}

// The first row whose pivot bit r has, or -1.
@reproducible
fn first_hit(piv: &[U64; 8], cnt: I32, r: U64) -> I32 {
    let out: I32 = -1;
    @invariant(c >= 0)
    for c in 0..cnt {
        if (r & piv[c & 7]) != 0 {
            out = c;
            break;
        }
    }
    return out;
}

// r0 reduced against the rows, at most 8 steps, and kept when not zero.
@reproducible
@unsafe
fn reduce(rows: &mut [U64; 8], piv: &mut [U64; 8], cnt: I32, r0: U64) -> I32 {
    let r: U64 = r0;
    let h: I32 = first_hit(piv, cnt, r);
    @invariant(k >= 0)
    for k in 0..8 {
        if h >= 0 {
            r = r ^ rows[h & 7];
            h = first_hit(piv, cnt, r);
        }
    }
    let zero: U64 = 0;
    let out: I32 = cnt;
    if r != 0 {
        rows[cnt & 7] = r;
        piv[cnt & 7] = r & (zero - r);
        out = cnt + 1;
    }
    return out;
}

// The bytes of x as rows over GF(2): their count and the rows kept.
@reproducible
@unsafe
fn gf2(x: U64) -> U64 {
    let rows: [U64; 8] = {};
    let piv: [U64; 8] = {};
    let cnt: I32 = 0;
    let m: U64 = 255;
    @invariant(k >= 0)
    for k in 0..8 {
        let sh: U64 = (k * 8) as U64;
        cnt = reduce(&mut rows, &mut piv, cnt, (x >> sh) & m);
    }
    let d: U64 = cnt as U64;
    @invariant(k >= 0)
    for k in 0..8 {
        d = d * 1000003 + rows[k] * 7 + piv[k];
    }
    return d;
}

// Signed prefix sums in an I32 array.
@reproducible
fn prefix_signed(x: U64) -> U64 {
    let a: [I32; 12] = {};
    let m: U64 = 31;
    @invariant(i >= 0)
    for i in 0..12 {
        let sh: U64 = (i * 5) as U64;
        a[i] = (((x >> sh) & m) as I32) - 16;
    }
    @invariant(i >= 1)
    for i in 1..12 {
        a[i] += a[i - 1];
    }
    let lo: I64 = 0;
    let s: I64 = 0;
    @invariant(i >= 0)
    for i in 0..12 {
        let v: I64 = a[i] as I64;
        if v < lo {
            lo = v;
        }
        s = s * 3 + v;
    }
    return ((s + 100000000) as U64) * 1000 + ((lo + 500) as U64);
}

// An array declared in a loop starts at zero on every pass.
@reproducible
fn rezero(x: U64) -> U64 {
    let s: U64 = 0;
    @invariant(r >= 0)
    for r in 0..4 {
        let c: [U64; 4] = {};
        c[r] = x + (r as U64);
        s = s * 31 + c[0] + c[1] * 3 + c[2] * 5 + c[3] * 7;
    }
    return s;
}

// Bigger arrays declared in a loop, each zeroed by a loop of its own on
// every pass (a GPU's local memory may well start at zero, so only a second
// pass shows a missing zeroing).
@reproducible
fn rezero_big(x: U64) -> U64 {
    let s: U64 = 0;
    let low: U64 = 4294967295;
    @invariant(r >= 0)
    for r in 0..3 {
        let c: [U32; 40] = {};
        let d: [U64; 20] = {};
        let sh: U64 = r as U64;
        c[r * 13] = ((x >> sh) & low) as U32;
        d[r * 7] = x + sh;
        @invariant(t >= 0)
        for t in 0..40 {
            s = s * 3 + (c[t] as U64);
        }
        @invariant(t >= 0)
        for t in 0..20 {
            s = s ^ d[t];
        }
    }
    return s;
}

// A function's own `a` is not its caller's `a`.
@reproducible
fn inner(b: &mut [U64; 4], x: U64) -> U64 {
    let a: [U64; 4] = {};
    a[1] = x;
    b[2] = a[1] + 1;
    return a[0] + a[2];
}

@reproducible
fn shadow(x: U64) -> U64 {
    let a: [U64; 4] = {};
    a[0] = 5;
    let z: U64 = inner(&mut a, x);
    return z * 7 + a[0] * 11 + a[1] * 13 + a[2] * 17 + a[3];
}

// Four sizes (each way of zeroing) and indexes of three types.
@reproducible
@unsafe
fn sizes(x: U64) -> U64 {
    let a: [U32; 5] = {};
    let b: [U64; 100] = {};
    let c: [U32; 33] = {};
    let d: [I64; 3] = {};
    let three: U64 = 3;
    let i: I32 = (x & three) as I32;
    let j: I64 = ((x >> 8) % 100) as I64;
    let k: U32 = ((x >> 16) % 33) as U32;
    a[i] = 7;
    b[j] = x;
    c[k] = 9;
    d[2] = -5;
    let s: U64 = 0;
    @invariant(t >= 0)
    for t in 0..5 {
        s = s * 3 + (a[t] as U64);
    }
    @invariant(t >= 0)
    for t in 0..100 {
        s = s ^ (b[t] + (t as U64));
    }
    @invariant(t >= 0)
    for t in 0..33 {
        s = s * 5 + (c[t] as U64);
    }
    return s + ((d[2] + 10) as U64) + ((d[0] + 1) as U64);
}

// Compound assignments to elements.
@reproducible
fn compound(x: U64) -> U64 {
    let a: [U64; 6] = {};
    @invariant(i >= 0)
    for i in 0..6 {
        let sh: U64 = (i * 7) as U64;
        a[i] += x >> sh;
        a[i] = a[i] ^ x;
        a[i] *= 3;
        a[i] -= 1;
    }
    return a[0] ^ (a[1] << 1) ^ (a[2] << 2) ^ (a[3] << 3) ^ (a[4] << 4) ^ (a[5] << 5);
}
"#;

const NAMES: [&str; 10] = [
    "nibble_sort", "gf2", "prefix_signed", "rezero", "rezero_big", "shadow", "sizes", "compound", "direct", "rp",
];

fn first_hit(piv: &[u64; 8], cnt: i32, r: u64) -> i32 {
    for c in 0..cnt {
        if r & piv[(c & 7) as usize] != 0 {
            return c;
        }
    }
    -1
}

fn reduce(rows: &mut [u64; 8], piv: &mut [u64; 8], cnt: i32, r0: u64) -> i32 {
    let mut r = r0;
    let mut h = first_hit(piv, cnt, r);
    for _ in 0..8 {
        if h >= 0 {
            r ^= rows[(h & 7) as usize];
            h = first_hit(piv, cnt, r);
        }
    }
    if r != 0 {
        rows[(cnt & 7) as usize] = r;
        piv[(cnt & 7) as usize] = r & r.wrapping_neg();
        cnt + 1
    } else {
        cnt
    }
}

fn gf2(x: u64) -> u64 {
    let (mut rows, mut piv, mut cnt) = ([0u64; 8], [0u64; 8], 0);
    for k in 0..8 {
        cnt = reduce(&mut rows, &mut piv, cnt, (x >> (8 * k)) & 255);
    }
    let mut d = cnt as u64;
    for k in 0..8 {
        d = d.wrapping_mul(1000003).wrapping_add(rows[k].wrapping_mul(7)).wrapping_add(piv[k]);
    }
    d
}

fn sizes(x: u64) -> u64 {
    let (mut a, mut b, mut c) = ([0u32; 5], [0u64; 100], [0u32; 33]);
    a[(x & 3) as usize] = 7;
    b[((x >> 8) % 100) as usize] = x;
    c[((x >> 16) % 33) as usize] = 9;
    let mut s = 0u64;
    for v in a {
        s = s.wrapping_mul(3).wrapping_add(v as u64);
    }
    for (t, v) in b.iter().enumerate() {
        s ^= v.wrapping_add(t as u64);
    }
    for v in c {
        s = s.wrapping_mul(5).wrapping_add(v as u64);
    }
    s.wrapping_add(5).wrapping_add(1)
}

fn model(name: &str, x: u64) -> u64 {
    match name {
        "nibble_sort" => {
            let mut a: Vec<u64> = (0..16).map(|i| (x >> (4 * i)) & 15).collect();
            a.sort();
            a.iter().enumerate().fold(0, |o, (i, v)| o | (v << (4 * i)))
        }
        "gf2" => gf2(x),
        "prefix_signed" => {
            let mut a = [0i32; 12];
            for (i, v) in a.iter_mut().enumerate() {
                *v = ((x >> (5 * i)) & 31) as i32 - 16;
            }
            for i in 1..12 {
                a[i] += a[i - 1];
            }
            let (mut lo, mut s) = (0i64, 0i64);
            for v in a {
                lo = lo.min(v as i64);
                s = s * 3 + v as i64;
            }
            ((s + 100000000) as u64) * 1000 + (lo + 500) as u64
        }
        "rezero" => {
            let mut s = 0u64;
            for r in 0..4u64 {
                let mut c = [0u64; 4];
                c[r as usize] = x.wrapping_add(r);
                s = s.wrapping_mul(31).wrapping_add(c[0]).wrapping_add(c[1].wrapping_mul(3))
                    .wrapping_add(c[2].wrapping_mul(5)).wrapping_add(c[3].wrapping_mul(7));
            }
            s
        }
        "rezero_big" => {
            let mut s = 0u64;
            for r in 0..3u64 {
                let (mut c, mut d) = ([0u32; 40], [0u64; 20]);
                c[(r * 13) as usize] = ((x >> r) & 0xFFFF_FFFF) as u32;
                d[(r * 7) as usize] = x.wrapping_add(r);
                for v in c {
                    s = s.wrapping_mul(3).wrapping_add(v as u64);
                }
                for v in d {
                    s ^= v;
                }
            }
            s
        }
        "shadow" => 55u64.wrapping_add(x.wrapping_add(1).wrapping_mul(17)),
        "sizes" => sizes(x),
        "compound" => {
            let mut a = [0u64; 6];
            for (i, v) in a.iter_mut().enumerate() {
                *v = (v.wrapping_add(x >> (7 * i)) ^ x).wrapping_mul(3).wrapping_sub(1);
            }
            a[0] ^ (a[1] << 1) ^ (a[2] << 2) ^ (a[3] << 3) ^ (a[4] << 4) ^ (a[5] << 5)
        }
        "direct" => {
            let mut h = [0u64; 8];
            for t in 0..64 {
                if (x >> t) & 1 == 1 {
                    h[t & 7] += 1;
                }
            }
            h.iter().fold(0u64, |s, v| s.wrapping_mul(65).wrapping_add(*v))
        }
        "rp" => gf2(x) ^ sizes(x),
        _ => unreachable!("{name}"),
    }
}

fn inputs() -> Vec<u64> {
    let mut v: Vec<u64> = vec![0, 1, 3, u64::MAX, 1 << 63, 0x8000_0000_0000_0001, 0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA, 0xFFFF_0000_FFFF_0000, 0x00FF_00FF_00FF_00FF, 0x0123_4567_89AB_CDEF,
        0xFEDC_BA98_7654_3210, 0x0101_0101_0101_0101, 0x7FFF_FFFF_FFFF_FFFF];
    for i in 0..64 {
        v.push(1 << i);
        v.push(!(1u64 << i));
    }
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    while v.len() < 512 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.push(s);
    }
    v
}

fn scratch(tag: &str) -> PathBuf {
    pinned::pinned_scratch(&format!("local_arrays_{tag}"), pinned::SM_PINNED)
}

fn y(dir: &Path, file: &str, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg(dir.join(file)).args(args)
        .current_dir(dir).output().expect("run Y");
    (out.status.success(),
     format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
}

/// Lines `<name> <input hex> <result>`, checked against `model`; every name
/// in `names` must appear once per input.
fn check_results(what: &str, names: &[&str], printed: &str) -> usize {
    let mut seen = 0;
    let mut wrong = Vec::new();
    for line in printed.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() != 3 || !names.contains(&p[0]) {
            continue;
        }
        let x = u64::from_str_radix(p[1], 16).unwrap();
        let got: u64 = p[2].parse().unwrap();
        let want = model(p[0], x);
        if got != want {
            wrong.push(format!("{}({x:#x}) = {got}, the model gives {want}", p[0]));
        }
        seen += 1;
    }
    let total = names.len() * inputs().len();
    assert_eq!(seen, total, "{what}: the harness printed {seen} of {total} results");
    assert!(wrong.is_empty(), "{what}: {} of {seen} differ:\n{}", wrong.len(),
            wrong.iter().take(20).cloned().collect::<Vec<_>>().join("\n"));
    seen
}

/// A kernel of its own, with an array in its body: the set bits of x
/// counted by position modulo 8.
const DIRECT_KERNEL: &str = "kernel k_direct(X: GlobalMemory<U64>, Out: GlobalMemory<U64>) {
    let i: I32 = global_thread_id();
    let x: U64 = X[i];
    let h: [U64; 8] = {};
    let one: U64 = 1;
    @invariant(t >= 0)
    for t in 0..64 {
        let sh: U64 = t as U64;
        if ((x >> sh) & one) == one {
            h[t & 7] += 1;
        }
    }
    let s: U64 = 0;
    @invariant(t >= 0)
    for t in 0..8 {
        s = s * 65 + h[t];
    }
    Out[i] = s;
}
";

/// A @reproducible kernel: its PTX is read back by the checker, which now
/// accepts a thread's own local loads and stores.
const RP_KERNEL: &str = "@reproducible
kernel k_rp(@min_len(n) X: GlobalMemory<U64>, @min_len(n) Out: GlobalMemory<U64>, n: I32) {
    let i = global_thread_id();
    if i < n {
        let x: U64 = X[i];
        Out[i] = gf2(x) ^ sizes(x);
    }
}
";

#[test]
fn arrays_on_the_gpu_match_the_model() {
    let Some(ctx) = y::cuda_runtime::CudaContext::new() else {
        verification::prerequisite_available(false, "a CUDA device, which runs the kernels");
        eprintln!("SKIP: no CUDA device, so the kernels were not run");
        return;
    };
    let dir = scratch("ptx");
    let mut src = String::from(FUNCTIONS);
    for name in &NAMES[..8] {
        writeln!(src, "kernel k_{name}(X: GlobalMemory<U64>, Out: GlobalMemory<U64>) {{\n    \
                       let i: I32 = global_thread_id();\n    let x: U64 = X[i];\n    Out[i] = {name}(x);\n}}").unwrap();
    }
    src.push_str(DIRECT_KERNEL);
    src.push_str(RP_KERNEL);
    std::fs::write(dir.join("k.ysu"), &src).unwrap();
    let (ok, log) = y(&dir, "k.ysu", &["--emit-ptx", "-o", "k.ptx"]);
    assert!(ok, "--emit-ptx failed:\n{log}");
    let ptx = std::fs::read_to_string(dir.join("k.ptx")).unwrap();
    // Each array is a `.local` variable, loaded and stored as such, with
    // the index checked first.
    for want in [".local .align 8 .b8 __y_arr_", "ld.local.u64", "st.local.u32", "call __y_stop_array_index"] {
        assert!(ptx.contains(want), "no `{want}` in the PTX:\n{ptx}");
    }

    let xs = inputs();
    let bytes: Vec<u8> = xs.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut printed = String::new();
    for name in NAMES {
        let module = ctx.load_ptx(&ptx, &format!("k_{name}")).expect("load");
        let x = ctx.alloc(bytes.len()).unwrap();
        let out = ctx.alloc(xs.len() * 8).unwrap();
        ctx.memcpy_htod_at(&x, 0, &bytes).unwrap();
        ctx.memset_u8(&out, 0xA5).unwrap();
        let mut args = vec![x.device_ptr(), out.device_ptr()];
        if name == "rp" {
            // `n: I32`: the driver reads the low four bytes of the value.
            args.push(xs.len() as u64);
        }
        // 128 threads a block: 512 in one block need more registers than
        // a multiprocessor has for some of these kernels.
        ctx.launch(&module, (xs.len() as u32 / 128, 1, 1), (128, 1, 1), 0, &args).expect("launch");
        ctx.synchronize().unwrap();
        let mut got = vec![0u8; xs.len() * 8];
        ctx.memcpy_dtoh_at(&mut got, &out, 0).unwrap();
        for (k, v) in xs.iter().enumerate() {
            let r = u64::from_le_bytes(got[k * 8..k * 8 + 8].try_into().unwrap());
            writeln!(printed, "{name} {v:x} {r}").unwrap();
        }
    }
    let n = check_results("PTX on the GPU", &NAMES, &printed);
    eprintln!("PTX on {}: {n} results equal the model", ctx.device_name());
}

#[test]
fn arrays_through_llvm_match_the_model() {
    if !verification::clang_host() {
        return;
    }
    let dir = scratch("llvm");
    std::fs::write(dir.join("f.ysu"), format!("{FUNCTIONS}fn main() -> I32 {{\n    return 0;\n}}\n")).unwrap();
    let (ok, log) = y(&dir, "f.ysu", &["--emit-llvm", "-o", "f.ll"]);
    assert!(ok, "--emit-llvm failed:\n{log}");
    let names = &NAMES[..8];
    let mut c = String::from("#include <stdint.h>\n#include <stdio.h>\n");
    for name in names {
        writeln!(c, "uint64_t {name}(uint64_t);").unwrap();
    }
    c.push_str("int main(void) {\n");
    for name in names {
        for x in inputs() {
            writeln!(c, "  printf(\"{name} {x:x} %llu\\n\", (unsigned long long){name}(0x{x:x}ull));").unwrap();
        }
    }
    c.push_str("  return 0;\n}\n");
    std::fs::write(dir.join("harness.c"), c).unwrap();
    for opt in ["-O0", "-O2"] {
        let bin = dir.join(format!("f{opt}"));
        let built = Command::new("clang").args([opt, "-Wno-override-module", "-o"]).arg(&bin)
            .arg(dir.join("harness.c")).arg(dir.join("f.ll")).output().unwrap();
        assert!(built.status.success(), "clang {opt}: {}", String::from_utf8_lossy(&built.stderr));
        let run = Command::new(&bin).output().unwrap();
        assert!(run.status.success());
        let n = check_results(&format!("LLVM {opt}"), names, &String::from_utf8_lossy(&run.stdout));
        eprintln!("LLVM {opt}: {n} results equal the model");
    }
}

struct Ran {
    code: Option<i32>,
    out: String,
    err: String,
}

fn run(cmd: &mut Command, dir: &Path) -> Ran {
    let o = cmd.current_dir(dir).output().expect("start a process");
    Ran {
        code: o.status.code(),
        out: String::from_utf8_lossy(&o.stdout).into_owned(),
        err: String::from_utf8_lossy(&o.stderr).into_owned(),
    }
}

/// `put(j)` stores at index `j` of a 4-element array: it is @unsafe, so the
/// index is checked at run time and not proved.
const PUT: &str = "@reproducible
@unsafe
fn put(j: I32) -> I32 {
    let a: [I32; 4] = {};
    a[j] = 7;
    return a[3];
}
";

/// An index outside its array stops the program on the GPU (a Y stop,
/// CUDA_ERROR_ASSERT, the line, the index and the array named) and on the
/// host; index 3 is the control that does not stop. Each GPU run is a child
/// process: a stop ends in `trap`, which poisons the launching context.
#[test]
fn an_index_outside_its_array_stops_on_the_gpu_and_on_the_host() {
    if !verification::clang_host() {
        return;
    }
    let gpu = one_thread_launch::launcher();
    let have_gpu = verification::prerequisite_available(gpu.is_some(), "an NVIDIA GPU, which runs the PTX cases");
    let dir = scratch("stops");
    let cases: [(&str, &str, &str, Option<(&str, &str)>); 3] = [
        ("past_the_end", "thread_idx_x() + 4", "4", Some((
            "Y: line 5: index 4 of `a` is outside 0 to 3\n",
            "Index out of bounds panic: index 4, array size 4\n",
        ))),
        ("negative", "thread_idx_x() - 1", "0 - 1", Some((
            "Y: line 5: index -1 of `a` is outside 0 to 3\n",
            "Index out of bounds panic: index -1, array size 4\n",
        ))),
        ("last", "thread_idx_x() + 3", "3", None),
    ];
    let mut bad = Vec::new();
    for (name, gpu_index, host_index, stop) in cases {
        std::fs::write(dir.join("h.ysu"), format!(
            "{PUT}fn main() -> I32 {{\n    print_int(put({host_index}) as I64);\n    println(\"\");\n    return 0;\n}}\n"
        )).unwrap();
        let (ok, log) = y(&dir, "h.ysu", &["-o", "h.bin"]);
        assert!(ok, "{name}: the host program did not compile:\n{log}");
        let h = run(&mut Command::new(dir.join("h.bin")), &dir);
        let (want_out, want_code) = match stop {
            Some((_, host)) => (host.to_string(), Some(1)),
            None => ("7\n".to_string(), Some(0)),
        };
        if h.out != want_out || h.code != want_code {
            bad.push(format!("{name} on the host: exit {:?}, printed {:?}; want {want_code:?} and {want_out:?}", h.code, h.out));
        }
        let Some(launcher) = gpu.as_deref() else { continue };
        std::fs::write(dir.join("k.ysu"), format!(
            "{PUT}kernel k() {{\n    print_int(put({gpu_index}));\n    println(\"\");\n}}\n"
        )).unwrap();
        let (ok, log) = y(&dir, "k.ysu", &["--emit-ptx", "-o", "k.ptx"]);
        assert!(ok, "{name}: the kernel did not compile:\n{log}");
        let g = run(Command::new(launcher).args(["k.ptx", "k"]), &dir);
        let (want_out, want_code) = match stop {
            Some((gpu, _)) => (gpu.to_string(), Some(3)),
            None => ("7\n".to_string(), Some(0)),
        };
        if g.out != want_out || g.code != want_code {
            bad.push(format!("{name} on the GPU: exit {:?}, printed {:?}; want {want_code:?} and {want_out:?}; stderr {}",
                             g.code, g.out, g.err.trim()));
        }
        if stop.is_some() && !g.err.contains("Assertion `an index outside its array` failed") {
            bad.push(format!("{name} on the GPU: the assertion does not name an array: {}", g.err.trim()));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    eprintln!("3 cases on the host{}", if have_gpu { " and on the GPU" } else { "; no GPU, so not on the GPU" });
}

/// What the backends do not lower is refused by name, on the host (LLVM)
/// and for the GPU, each next to a control that compiles. Some refusals are
/// the type checker's, which comes first.
#[test]
fn what_arrays_cannot_do_is_refused_by_name() {
    let f = |body: &str| format!("@reproducible\nfn f(x: U64) -> U64 {{\n{body}}}\n");
    let g = |sig: &str, body: &str, caller: &str| format!("@reproducible\nfn g({sig}) -> U64 {{\n{body}}}\n{}", f(caller));
    let cases: Vec<(&str, String, Option<&str>)> = vec![
        ("float", f("    let a: [F32; 4] = {};\n    return x;\n"),
         Some("Line 3: in @reproducible function `f`: `a`: a local array of GPU or @reproducible code holds I32, U32, I64 or U64")),
        ("bool", f("    let a: [bool; 4] = {};\n    return x;\n"), Some("holds I32, U32, I64 or U64")),
        ("byte", f("    let a: [U8; 4] = {};\n    return x;\n"), Some("holds I32, U32, I64 or U64")),
        ("empty", f("    let a: [U64; 0] = {};\n    return x;\n"),
         Some("has a length that is an integer literal from 1 to 4096")),
        ("too_long", f("    let a: [U64; 5000] = {};\n    return x;\n"),
         Some("has a length that is an integer literal from 1 to 4096")),
        ("whole", f("    let a: [U64; 4] = {};\n    let b: [U64; 4] = {};\n    a = b;\n    return x;\n"),
         Some("Line 5: in @reproducible function `f`: the array `a` is assigned as a whole")),
        ("through_shared_ref", g("a: &[U64; 4]", "    a[1] = 3;\n    return a[0];\n", "    let a: [U64; 4] = {};\n    return g(&a);\n"),
         Some("Line 3: in @reproducible function `g`: `a` is a `&` array; its elements are stored to through `&mut` only")),
        ("wrong_length", g("a: &[U64; 4]", "    return a[0];\n", "    let a: [U64; 8] = {};\n    return g(&a);\n"),
         Some("expected &[U64; 4], got &[U64; 8]")),
        ("wrong_element", g("a: &[U64; 4]", "    return a[0];\n", "    let a: [I64; 4] = {};\n    return g(&a);\n"),
         Some("expected &[U64; 4], got &[I64; 4]")),
        ("no_reference", g("a: &[U64; 4]", "    return a[0];\n", "    let a: [U64; 4] = {};\n    return g(a);\n"),
         Some("expected &[U64; 4], got [U64; 4]")),
        ("shared_for_mut", g("a: &mut [U64; 4]", "    a[0] = 1;\n    return a[0];\n", "    let a: [U64; 4] = {};\n    return g(&a);\n"),
         Some("expected &mut [U64; 4], got &[U64; 4]")),
        ("control", g("a: &mut [U64; 4], v: U64", "    a[1] = v;\n    return a[0] + a[1];\n",
                      "    let a: [U64; 4] = {};\n    return g(&mut a, x);\n"), None),
    ];
    let dir = scratch("refused");
    let mut bad = Vec::new();
    for (name, src, want) in &cases {
        for (backend, tail, args) in [
            ("LLVM", "fn main() -> I32 {\n    print_int(f(1) as I64);\n    return 0;\n}\n", &["-o", "p.bin"][..]),
            ("PTX", "kernel k(Out: GlobalMemory<U64>) {\n    let i: I32 = global_thread_id();\n    Out[i] = f(1);\n}\n",
             &["--emit-ptx", "-o", "p.ptx"][..]),
        ] {
            std::fs::write(dir.join("p.ysu"), format!("{src}{tail}")).unwrap();
            let out = Command::new(env!("CARGO_BIN_EXE_Y")).arg("p.ysu").args(args).current_dir(&dir).output().unwrap();
            let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            if text.contains("panicked") {
                bad.push(format!("{name} on {backend}: the compiler panicked:\n{text}"));
            }
            match want {
                Some(w) if out.status.success() || !text.contains(w) => {
                    bad.push(format!("{name} on {backend}: want a refusal naming {w:?}, got exit {:?}:\n{text}", out.status.code()))
                }
                None if !out.status.success() => bad.push(format!("{name} on {backend}: the control did not compile:\n{text}")),
                _ => {}
            }
        }
    }
    // For the GPU alone: an array in a kernel's own body.
    let k = |body: &str| format!("kernel k(Out: GlobalMemory<U64>, N: I32) {{\n    let t: I32 = global_thread_id();\n{body}}}\n");
    let gpu_cases: Vec<(&str, String, Option<&str>)> = vec![
        ("kernel_float", k("    let a: [F32; 4] = {};\n    Out[t] = 1;\n"),
         Some("[PTX] line 3: `let a`: a local array of GPU or @reproducible code holds I32, U32, I64 or U64")),
        ("kernel_too_long", k("    let a: [U64; 5000] = {};\n    Out[t] = 1;\n"),
         Some("has a length that is an integer literal from 1 to 4096")),
        ("atomic_add_of_an_array", k("    let a: [U64; 4] = {};\n    atomic_add(a, 0, 1);\n    Out[t] = a[0];\n"),
         Some("the local array `a` given to `atomic_add`")),
        ("load_of_an_element", k("    let a: [U64; 4] = {};\n    let v: U64 = GlobalMemory::load(a[1]);\n    Out[t] = v;\n"),
         Some("the local array `a` given to a memory built-in")),
        ("store_to_an_element", k("    let a: [U64; 4] = {};\n    store(a[1], 5);\n    Out[t] = a[1];\n"),
         Some("the local array `a` given to a memory built-in")),
        // An element is what this thread stored: a barrier under a test of
        // one is a barrier some threads may skip.
        ("barrier_under_an_element", k("    let a: [U64; 4] = {};\n    a[t & 3] = 9;\n    if a[0] > 3 {\n        barrier_sync();\n    }\n    Out[t] = a[0];\n"),
         Some("[PTX] Line 6: this statement emits `bar.sync`")),
        ("barrier_control", k("    let a: [U64; 4] = {};\n    a[t & 3] = 9;\n    if N > 3 {\n        barrier_sync();\n    }\n    Out[t] = a[0];\n"), None),
        ("kernel_control", k("    let a: [U64; 4] = {};\n    a[t & 3] = 9;\n    Out[t] = a[t & 3];\n"), None),
    ];
    for (name, src, want) in &gpu_cases {
        std::fs::write(dir.join("q.ysu"), src).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_Y")).args(["q.ysu", "--emit-ptx", "-o", "q.ptx"]).current_dir(&dir).output().unwrap();
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        if text.contains("panicked") {
            bad.push(format!("{name}: the compiler panicked:\n{text}"));
        }
        match want {
            Some(w) if out.status.success() || !text.contains(w) => {
                bad.push(format!("{name}: want a refusal naming {w:?}, got exit {:?}:\n{text}", out.status.code()))
            }
            None if !out.status.success() => bad.push(format!("{name}: the control did not compile:\n{text}")),
            _ => {}
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n\n"));
}

/// The code that zeroes each array, run on its own by a small interpreter
/// (`mov` of the array's address, `add`, `st.local` of 0, `setp.lt`, a
/// branch back): it writes each byte of the array once and nothing outside
/// it. A word written past an array is undefined behaviour that a run on the
/// GPU need not show, so the emitted instructions are read instead. Sizes
/// on both sides of the unrolled limit (16 words), in 4- and 8-byte words,
/// up to the longest array.
#[test]
fn the_zeroing_writes_each_byte_of_an_array_once() {
    let dir = scratch("zeroing");
    let sizes: [(&str, u64, u64); 9] = [
        ("U32", 5, 4), ("I64", 3, 8), ("U64", 16, 8), ("U64", 17, 8), ("U32", 32, 4), ("U32", 33, 4), ("I32", 34, 4),
        ("U64", 100, 8), ("U32", 4096, 4),
    ];
    let mut src = String::from("kernel k(Out: GlobalMemory<U64>) {\n    let t: I32 = global_thread_id();\n");
    for (i, (ty, n, _)) in sizes.iter().enumerate() {
        writeln!(src, "    let a{i}: [{ty}; {n}] = {{}};\n    a{i}[0] = 1;").unwrap();
    }
    src.push_str("    Out[t] = a0[0] as U64;\n}\n");
    std::fs::write(dir.join("z.ysu"), &src).unwrap();
    let (ok, log) = y(&dir, "z.ysu", &["--emit-ptx", "-o", "z.ptx"]);
    assert!(ok, "--emit-ptx failed:\n{log}");
    let ptx = std::fs::read_to_string(dir.join("z.ptx")).unwrap();
    let lines: Vec<&str> = ptx.lines().map(str::trim).collect();
    for (i, (ty, n, width)) in sizes.iter().enumerate() {
        let bytes = n * width;
        let decl = format!(".local .align 8 .b8 __y_arr_{i}[{bytes}];");
        let at = lines.iter().position(|l| *l == decl).unwrap_or_else(|| panic!("no `{decl}` for [{ty}; {n}]:\n{ptx}"));
        let sym = format!("__y_arr_{i}");
        let mut regs: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
        let mut preds: std::collections::HashMap<String, bool> = std::collections::HashMap::new();
        let mut written = vec![0u32; bytes as usize];
        let mut outside = Vec::new();
        let val = |regs: &std::collections::HashMap<String, i64>, s: &str| -> i64 {
            regs.get(s).copied().unwrap_or_else(|| s.parse().unwrap_or_else(|_| panic!("operand {s}")))
        };
        let (mut pc, mut steps) = (at + 1, 0);
        while pc < lines.len() {
            steps += 1;
            assert!(steps < 1_000_000, "[{ty}; {n}]: the zeroing does not end");
            let l = lines[pc].trim_end_matches(';');
            let w: Vec<&str> = l.split(|c: char| c.is_whitespace() || c == ',').filter(|s| !s.is_empty()).collect();
            match w.as_slice() {
                ["mov.u64", r, s] if *s == sym => {
                    regs.insert(r.to_string(), 0);
                }
                ["add.u64", r, a, b] => {
                    let v = val(&regs, a) + val(&regs, b);
                    regs.insert(r.to_string(), v);
                }
                [op, addr, "0"] if op.starts_with("st.local.u") => {
                    let size = if *op == "st.local.u64" { 8 } else { 4 };
                    let inner = addr.trim_start_matches('[').trim_end_matches(']');
                    let (r, off) = inner.split_once('+').unwrap_or((inner, "0"));
                    let start = val(&regs, r) + off.parse::<i64>().unwrap();
                    for b in start..start + size {
                        match written.get_mut(b as usize) {
                            Some(c) if b >= 0 => *c += 1,
                            _ => outside.push(b),
                        }
                    }
                }
                ["setp.lt.u64", p, a, b] => {
                    let v = val(&regs, a) < val(&regs, b);
                    preds.insert(p.to_string(), v);
                }
                [p, "bra", label] if p.starts_with('@') => {
                    if preds[p.trim_start_matches('@')] {
                        let target = format!("{label}:");
                        pc = lines.iter().position(|l| *l == target).expect("the loop's label");
                    }
                }
                [label] if label.ends_with(':') && label.starts_with("$Y_arr_zero") => {}
                _ => break,
            }
            pc += 1;
        }
        let twice: Vec<usize> = (0..written.len()).filter(|&b| written[b] > 1).collect();
        let never: Vec<usize> = (0..written.len()).filter(|&b| written[b] == 0).collect();
        assert!(outside.is_empty() && twice.is_empty() && never.is_empty(),
                "[{ty}; {n}] ({bytes} bytes): {} bytes written outside it (first {:?}), {} twice, {} never",
                outside.len(), outside.first(), twice.len(), never.len());
    }
}

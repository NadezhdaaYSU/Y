//! Y worker for tools/benchmark_cpu_jit_fair.py, the Y-versus-C# comparison
//! with both sides in their normal configuration.
//!
//! `default` compiles the fifteen benchmark kernels with `JitOptions::default()`
//! (every optimization on, no profile). `pgo` compiles them instrumented, calls
//! each kernel TRAINING times with the seeds the old harness used, and
//! recompiles with the measured branch profile. Each kernel is then warmed for
//! at least WARM_SECONDS and 64 calls and timed in ROUNDS rounds of CALLS
//! calls, the same scheme as the C# worker in benchmarks/cpu_jit/fair/. Buffers
//! a kernel writes are reset before every round, outside the timer, so every
//! round must return the same outputs; the runner checks the last round's
//! against independent Python references.
use std::hint::black_box;
use std::time::Instant;
use y::cpu_jit::{CpuJit, JitOptions};

const SOURCE: &str = include_str!("../benchmarks/cpu_jit/kernels.ysu");
const RUNTIME_SOURCE: &str = include_str!("../benchmarks/cpu_jit/kernels_runtime.ysu");
const COPIES_SOURCE: &str = include_str!("../benchmarks/cpu_jit/kernels_copies.ysu");
const HELPERS_SOURCE: &str = include_str!("../benchmarks/cpu_jit/kernels_helpers.ysu");
const UNSIGNED_SEED: u64 = 0xfedc_ba98_7654_3210;
const INTEGER_N: i64 = 250_000;
const FIB_N: i64 = 25;
const FLOAT_N: i64 = 1_000_000;
const MEMORY_N: i64 = 262_144;
const UNSIGNED_N: i64 = 250_000;
const DOT_N: i64 = 262_157;
const LOGICAL_N: i64 = 250_000;
const SEARCH_N: i64 = 20_000;
const STRING_N: i64 = 16_384;
const VEC_N: i64 = 16_384;
const DYNAMIC_BYTE_N: i64 = 16_384;
const DYNAMIC_I64_N: i64 = 16_384;
const BULK_N: i64 = 512;

type Error = Box<dyn std::error::Error>;

struct Kernels {
    integer: unsafe extern "C" fn(i64, i64) -> i64,
    fib: unsafe extern "C" fn(i64) -> i64,
    float: unsafe extern "C" fn(i64, f64) -> f64,
    memory: unsafe extern "C" fn(*mut i64, i64, i64) -> i64,
    unsigned: unsafe extern "C" fn(i64, u64) -> u64,
    dot: unsafe extern "C" fn(*const f64, *const f64, i64, i64) -> f64,
    logical: unsafe extern "C" fn(*mut i64, i64, i64) -> i64,
    search: unsafe extern "C" fn(*const i64, i64, i64) -> i64,
    string: unsafe extern "C" fn(i64, i64) -> i64,
    vector: unsafe extern "C" fn(i64, i64) -> i64,
    byte: unsafe extern "C" fn(i64, i64, i32) -> i64,
    word: unsafe extern "C" fn(i64, i64, i32) -> i64,
    bulk: unsafe extern "C" fn(i64, i64) -> i64,
    helper_string: unsafe extern "C" fn(i64, i64) -> i64,
    helper_vector: unsafe extern "C" fn(i64, i64) -> i64,
}

impl Kernels {
    fn new(jit: &CpuJit) -> Result<Self, Error> {
        // Each signature matches its declaration in benchmarks/cpu_jit/*.ysu,
        // and `jit` outlives every call made through these pointers.
        unsafe {
            Ok(Self {
                integer: std::mem::transmute(jit.function_address("integer_branch")?),
                fib: std::mem::transmute(jit.function_address("recursive_fib")?),
                float: std::mem::transmute(jit.function_address("float_recurrence")?),
                memory: std::mem::transmute(jit.function_address("indexed_memory")?),
                unsigned: std::mem::transmute(jit.function_address("unsigned_mix")?),
                dot: std::mem::transmute(jit.function_address("float_dot")?),
                logical: std::mem::transmute(jit.function_address("short_circuit")?),
                search: std::mem::transmute(jit.function_address("binary_search")?),
                string: std::mem::transmute(jit.function_address("string_scan")?),
                vector: std::mem::transmute(jit.function_address("vec_scan_append")?),
                byte: std::mem::transmute(jit.function_address("vec_dynamic_byte")?),
                word: std::mem::transmute(jit.function_address("vec_dynamic_i64")?),
                bulk: std::mem::transmute(jit.function_address("string_bulk_append")?),
                helper_string: std::mem::transmute(jit.function_address("string_scan_helper")?),
                helper_vector: std::mem::transmute(
                    jit.function_address("vec_scan_append_helper")?,
                ),
            })
        }
    }
}

struct Buffers {
    data: Vec<i64>,
    a: Vec<f64>,
    b: Vec<f64>,
    sorted: Vec<i64>,
    counters: [i64; 3],
}

impl Buffers {
    fn new() -> Self {
        let mut buffers = Self {
            data: vec![0; 65536],
            a: (0..65536).map(|i| ((i * 17 + 3) & 1023) as f64 / 1024.0).collect(),
            b: (0..65536).map(|i| ((i * 29 + 7) & 1023) as f64 / 2048.0).collect(),
            sorted: (0..65536).map(|i| i * 3 + 1).collect(),
            counters: [0; 3],
        };
        buffers.reset();
        buffers
    }

    fn reset(&mut self) {
        for (i, value) in self.data.iter_mut().enumerate() {
            *value = ((i * 13 + 5) & 1023) as i64;
        }
        self.counters = [0; 3];
    }
}

fn memory_hash(data: &[i64]) -> u64 {
    data.iter().fold(14695981039346656037_u64, |hash, &value| {
        (hash ^ value as u64).wrapping_mul(1099511628211)
    })
}

/// Output of one call, printed so that Python reads it exactly.
#[derive(Clone, Copy, PartialEq)]
enum Out {
    I(i64),
    U(u64),
    F(f64),
}

impl Out {
    fn json(self) -> String {
        match self {
            Out::I(v) => format!("\"{v}\""),
            Out::U(v) => format!("\"{v}\""),
            // `{:?}` prints the shortest text that reads back as the same f64.
            Out::F(v) => format!("{v:?}"),
        }
    }
}

/// Calls kernel `k` once as call number `i` of a batch, with the seeds of
/// tools/benchmark_cpu_jit.py.
unsafe fn call(k: &Kernels, buffers: &mut Buffers, kernel: &str, i: usize) -> Out {
    let seed = 123 + i as i64 * 17;
    unsafe {
        match kernel {
            "integer_branch" => Out::I((k.integer)(INTEGER_N, seed)),
            "recursive_fib" => Out::I((k.fib)(FIB_N + i as i64 % 2)),
            "float_recurrence" => Out::F((k.float)(FLOAT_N, 0.5 + i as f64 * 0.0001)),
            "indexed_memory" => Out::I((k.memory)(buffers.data.as_mut_ptr(), MEMORY_N, seed)),
            "unsigned_mix" => {
                Out::U((k.unsigned)(UNSIGNED_N, UNSIGNED_SEED.wrapping_add(i as u64 * 17)))
            }
            "float_dot" => Out::F((k.dot)(buffers.a.as_ptr(), buffers.b.as_ptr(), DOT_N, seed)),
            "short_circuit" => {
                Out::I((k.logical)(buffers.counters.as_mut_ptr(), LOGICAL_N, seed))
            }
            "binary_search" => Out::I((k.search)(buffers.sorted.as_ptr(), SEARCH_N, seed)),
            "string_scan" => Out::I((k.string)(STRING_N, seed)),
            "vec_scan_append" => Out::I((k.vector)(VEC_N, seed)),
            "vec_dynamic_byte" => Out::I((k.byte)(DYNAMIC_BYTE_N, seed, 1)),
            "vec_dynamic_i64" => Out::I((k.word)(DYNAMIC_I64_N, seed, 8)),
            "string_bulk_append" => Out::I((k.bulk)(BULK_N, seed)),
            "string_scan_helper" => Out::I((k.helper_string)(STRING_N, seed)),
            "vec_scan_append_helper" => Out::I((k.helper_vector)(VEC_N, seed)),
            _ => unreachable!("kernel names come from KERNELS"),
        }
    }
}

const KERNELS: [&str; 15] = [
    "integer_branch",
    "recursive_fib",
    "float_recurrence",
    "indexed_memory",
    "unsigned_mix",
    "float_dot",
    "short_circuit",
    "binary_search",
    "string_scan",
    "vec_scan_append",
    "vec_dynamic_byte",
    "vec_dynamic_i64",
    "string_bulk_append",
    "string_scan_helper",
    "vec_scan_append_helper",
];

fn run() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 5 {
        return Err("usage: cpu_jit_fair_bench default|pgo WARM_SECONDS ROUNDS CALLS TRAINING".into());
    }
    let mode = args[0].as_str();
    let warm_seconds: f64 = args[1].parse()?;
    let rounds: usize = args[2].parse()?;
    let calls: usize = args[3].parse()?;
    let training: usize = args[4].parse()?;
    if !(warm_seconds >= 0.0) || rounds == 0 || calls == 0 {
        return Err("invalid warmup, rounds or calls".into());
    }
    let source = format!("{SOURCE}\n{RUNTIME_SOURCE}\n{COPIES_SOURCE}\n{HELPERS_SOURCE}");
    let options = JitOptions::default();
    let prepare_started = Instant::now();
    let (jit, observations) = match mode {
        "default" => (CpuJit::compile_with_options(&source, options)?, 0),
        "pgo" => {
            if training == 0 {
                return Err("pgo needs at least one training call".into());
            }
            let trainer = CpuJit::compile_instrumented(&source, options)?;
            let k = Kernels::new(&trainer)?;
            let mut buffers = Buffers::new();
            for i in 0..training {
                for kernel in KERNELS {
                    black_box(unsafe { call(&k, &mut buffers, kernel, i) });
                }
            }
            let profile = trainer.branch_profile()?;
            let observations = profile.total_observations();
            if observations == 0 {
                return Err("profile training recorded no branches".into());
            }
            (CpuJit::compile_with_profile(&source, options, &profile)?, observations)
        }
        _ => return Err("mode must be default or pgo".into()),
    };
    let prepare_ns = prepare_started.elapsed().as_secs_f64() * 1e9;
    let k = Kernels::new(&jit)?;
    let mut buffers = Buffers::new();
    let mut results = Vec::new();
    for kernel in KERNELS {
        let warm = Instant::now();
        let mut warm_calls = 0usize;
        while warm.elapsed().as_secs_f64() < warm_seconds || warm_calls < 64 {
            black_box(unsafe { call(&k, &mut buffers, kernel, warm_calls % 64) });
            warm_calls += 1;
        }
        let mut round_ms = Vec::with_capacity(rounds);
        let mut outputs: Vec<Out> = Vec::new();
        let mut round_outputs = vec![Out::I(0); calls];
        for round in 0..rounds {
            buffers.reset();
            let started = Instant::now();
            for (i, output) in round_outputs.iter_mut().enumerate() {
                *output = unsafe { call(&k, &mut buffers, kernel, i) };
            }
            round_ms.push(started.elapsed().as_secs_f64() * 1e3 / calls as f64);
            if round == 0 {
                outputs = round_outputs.clone();
            } else if outputs != round_outputs {
                return Err(format!("{kernel}: round {round} gave other outputs").into());
            }
        }
        let outputs: Vec<String> = outputs.iter().map(|o| o.json()).collect();
        let mut extra = String::new();
        if kernel == "indexed_memory" {
            extra = format!(",\"memory_hash\":\"{}\"", memory_hash(&buffers.data));
        } else if kernel == "short_circuit" {
            extra = format!(",\"counters\":{:?}", buffers.counters);
        }
        results.push(format!(
            "{{\"name\":{kernel:?},\"round_ms\":{round_ms:?},\"warm_calls\":{warm_calls},\"outputs\":[{}]{extra}}}",
            outputs.join(",")
        ));
    }
    println!(
        "{{\"engine\":\"y\",\"mode\":{mode:?},\"llvm\":{:?},\"options\":\"JitOptions::default()\",\"profile_observations\":{observations},\"training_calls\":{},\"prepare_ns\":{prepare_ns},\"warm_seconds\":{warm_seconds},\"rounds\":{rounds},\"calls\":{calls},\"results\":[{}]}}",
        jit.llvm_version(),
        if mode == "pgo" { training } else { 0 },
        results.join(",")
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

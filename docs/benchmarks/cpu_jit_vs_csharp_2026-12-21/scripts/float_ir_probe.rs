// Probe used once for this record, as examples/zz_tmp_float_ir_probe.rs, then
// deleted: print float_recurrence's optimized IR with JitOptions::default()
// and with a branch profile from 12 training calls. Argument: an output
// directory, which receives the whole modules as default.ll and pgo.ll.
// The assembly in raw/float_ir/ is `llc -O3 -mcpu=native` (LLVM 23.1.5) of
// those modules, a reconstruction: ORC compiles in-process with its own
// code model, so addresses and constant loads can differ from the live code.
use y::cpu_jit::{CpuJit, JitOptions};
const SOURCE: &str = include_str!("../benchmarks/cpu_jit/kernels.ysu");
fn function(ir: &str, name: &str) -> String {
    let start = ir.find(&format!("@{name}(")).map(|i| ir[..i].rfind("\ndefine").unwrap() + 1).unwrap();
    let end = start + ir[start..].find("\n}\n").unwrap() + 3;
    ir[start..end].to_string()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = JitOptions::default();
    let plain = CpuJit::compile_with_options(SOURCE, options.clone())?;
    std::fs::write(std::env::args().nth(1).unwrap() + "/default.ll", plain.optimized_ir())?;
    println!("=== default\n{}", function(plain.optimized_ir(), "float_recurrence"));
    let trainer = CpuJit::compile_instrumented(SOURCE, options.clone())?;
    let f: unsafe extern "C" fn(i64, f64) -> f64 = unsafe { std::mem::transmute(trainer.function_address("float_recurrence")?) };
    for i in 0..12 { unsafe { f(1_000_000, 0.5 + i as f64 * 0.0001) }; }
    let profile = trainer.branch_profile()?;
    let tuned = CpuJit::compile_with_profile(SOURCE, options, &profile)?;
    std::fs::write(std::env::args().nth(1).unwrap() + "/pgo.ll", tuned.optimized_ir())?;
    println!("=== pgo\n{}", function(tuned.optimized_ir(), "float_recurrence"));
    Ok(())
}

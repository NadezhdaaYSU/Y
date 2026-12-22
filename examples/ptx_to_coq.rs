//! Writes the Coq file for one int8 GEMM's PTX (`src/ptx_coq_block.rs`):
//!
//! ```sh
//! cargo run --example ptx_to_coq -- DEF FILE.ptx > Def.v
//! ```
//!
//! `DEF` names the Coq definitions. `tools/ptx_coq/run_block.sh` uses it to
//! give the emitted kernels to Coq's semantics. The file is only as good as
//! what `coqc` says about it: it states that Coq prints `FILE.ptx` back.

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [def, file] = a.as_slice() else {
        eprintln!("usage: ptx_to_coq DEF FILE.ptx > Def.v");
        std::process::exit(2);
    };
    let out = std::fs::read_to_string(file)
        .map_err(|e| format!("{file}: {e}"))
        .and_then(|ptx| y::ptx_coq_block::proof_file(def, &ptx, "* An emitted int8 GEMM, read into Coq"));
    match out {
        Ok(v) => print!("{v}"),
        Err(e) => {
            eprintln!("{file}: {e}");
            std::process::exit(1);
        }
    }
}

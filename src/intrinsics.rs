//! Names and scalar results of compiler-provided functions.
//!
//! Paths use the same `Namespace_member` spelling as LLVM call lowering.
//! Recognition does not promise that every backend implements a function:
//! known unsupported GPU operations must reach the backend's specific error.
//! Argument and shape checks belong to the checker/lowering that models them.

use crate::llvm_emitter::{LIBC_SYMBOLS, RUNTIME_SYMBOLS};

pub fn is_known_function(name: &str) -> bool {
    scalar_return_type(name).is_some()
        // Its result has its arguments' type (`crate::float_math`).
        || crate::float_math::arity(name).is_some()
        || crate::float_math::print_type(name).is_some()
        || RUNTIME_SYMBOLS.contains(&name)
        || LIBC_SYMBOLS.contains(&name)
        || matches!(
            name,
            // LLVM host allocation APIs and CPU filesystem lowering.
            "malloc"
                | "File_read"
                | "File_read_to_string"
                | "String_new"
                | "String_clone"
                | "Vec_new"
                // Generic construction and typed/shape-dependent memory APIs.
                | "Pipeline_init"
                | "Fragment_zero"
                | "SharedMemory_alloc"
                | "GlobalMemory_load"
                | "GlobalMemory_load_v4"
                | "GlobalMemory_ld_v4"
                | "BlockTile_load"
                | "load"
                | "ldmatrix"
                | "cp_async"
                | "mma_sync"
                | "block_tile_load"
                | "tile_load"
                | "make_block_ptr2d"
                | "make_block_ptr3d"
                | "block_ptr2d_load"
                | "block_ptr2d_load_v4"
                | "block_ptr2d_advance"
                | "block_ptr3d_load"
                | "block_ptr3d_load_v4"
                | "block_ptr3d_advance"
                | "ld_global_v4_f32"
                | "load_v4"
                | "shared_alloc_u32"
                | "shared_load_v4"
                // A shuffle moves raw 32-bit data; its source determines the
                // scalar interpretation, including for the `_b32` spelling.
                | "shfl_sync_bfly"
                | "shfl_sync_bfly_b32"
                | "shfl_sync_idx"
                // Exact names with coprocessor mappings in IrGrapher. These
                // mappings stage structured results in shared memory, so this
                // scalar-only table cannot supply their result types.
                | "bvh_traverse"
                | "rt_trace"
                | "rt_nearest_neighbor"
                | "nns_query"
                | "sparse_route"
                | "attention_mask_bvh"
                | "wmma_mma"
                // PTX recognizes these and reports why their lowering is absent.
                | "cp_async_bulk"
                | "tma_load"
                | "tma_load_2d"
                | "wgmma_async"
                | "wgmma_mma_async"
                | "mbarrier_init"
                | "mbarrier_arrive"
                | "mbarrier_try_wait"
                // The R1CS backend derives this result from its active field.
                | "poseidon_hash"
        )
}

/// The bit reinterpretations, Rust's `f64::to_bits` and friends, as
/// `(argument type, result type)`. The bits are unchanged, NaN payloads and
/// signalling NaNs included: no backend may lower these through a numeric
/// conversion. The argument must have exactly the named type (the checker
/// refuses a literal, which has no type of its own until context gives it
/// one, as for `as`).
pub fn bit_reinterpretation(name: &str) -> Option<(&'static str, &'static str)> {
    Some(match name {
        "f64_to_bits" => ("F64", "U64"),
        "f64_from_bits" => ("U64", "F64"),
        "f32_to_bits" => ("F32", "U32"),
        "f32_from_bits" => ("U32", "F32"),
        _ => return None,
    })
}

/// The packed integer dot products, PTX's `dp4a.s32.s32` and
/// `dp2a.{lo,hi}.s32.s32`, on 32-bit words: `dp4a(a, b, c)` is `c` plus the
/// four products of `a`'s and `b`'s signed bytes, byte i with byte i;
/// `dp2a_lo(a, b, c)` is `c` plus `a`'s two signed 16-bit halves times `b`'s
/// signed bytes 0 and 1, `dp2a_hi` the same with bytes 2 and 3. Sums wrap at 32
/// bits, as the instructions' do.
pub fn integer_dot(name: &str) -> bool {
    matches!(name, "dp4a" | "dp2a_lo" | "dp2a_hi")
}

/// The population counts, Rust's `u32::count_ones` and `u64::count_ones`:
/// the number of one bits in the argument, as `(argument and result type,
/// width in bits)`. The result has the argument's type, so `popcount_u64`
/// gives a `U64` from 0 to 64. PTX has one instruction for each (`popc.b32`,
/// `popc.b64`), LLVM one intrinsic (`llvm.ctpop`). Like the bit
/// reinterpretations, the argument must have exactly the named type and may
/// not be a bare literal.
pub fn population_count(name: &str) -> Option<(&'static str, u32)> {
    Some(match name {
        "popcount_u32" => ("U32", 32),
        "popcount_u64" => ("U64", 64),
        _ => return None,
    })
}

/// The two built-ins on 64-bit words that hold what no `U64` operator gives,
/// with how many arguments each takes: `mul_hi_u64(a, b)`, the high 64 bits
/// of the 128-bit product (`a * b` is the low 64), and `clz_u64(x)`, how
/// many zeros stand above the highest one bit (64 for 0). Arguments and
/// result are `U64`; the arguments follow the rule of `population_count`.
pub fn word_op(name: &str) -> Option<usize> {
    match name {
        "mul_hi_u64" => Some(2),
        "clz_u64" => Some(1),
        _ => None,
    }
}

/// Builtins whose arguments must have exactly these types (the checker's
/// general rule lets any integer stand for any other), and their result.
pub fn exact_signature(name: &str) -> Option<(&'static [&'static str], &'static str)> {
    if integer_dot(name) {
        return Some((&["I32", "I32", "I32"], "I32"));
    }
    Some(match name {
        "popcount_u32" => (&["U32"], "U32"),
        "popcount_u64" | "clz_u64" => (&["U64"], "U64"),
        "mul_hi_u64" => (&["U64", "U64"], "U64"),
        "f64_to_bits" => (&["F64"], "U64"),
        "f64_from_bits" => (&["U64"], "F64"),
        "f32_to_bits" => (&["F32"], "U32"),
        "f32_from_bits" => (&["U32"], "F32"),
        _ => return None,
    })
}

/// A result fixed by the builtin's contract, independent of arguments/shapes.
/// `None` means this table cannot supply a scalar type; it does not mean void.
pub fn scalar_return_type(name: &str) -> Option<&'static str> {
    if let Some((_, to)) = exact_signature(name) {
        return Some(to);
    }
    Some(match name {
        "thread_id" | "global_thread_id" | "thread_idx" | "thread_idx_x" | "thread_idx_y"
        | "thread_idx_z" | "block_idx_x" | "block_idx_y" | "block_idx_z" | "block_dim_x"
        | "block_dim_y" | "block_dim_z" | "grid_dim_x" | "grid_dim_y" | "grid_dim_z"
        | "block_arange" | "block_cdiv" => "I32",
        "mul_wide_u32" => "U64",
        "mul_wide_s32" => "I64",
        "u64_lo32" | "u64_hi32" | "add_cc_u32" | "addc_u32" | "addc_cc_u32" | "sub_cc_u32"
        | "subc_u32" | "subc_cc_u32" | "mad_lo_cc_u32" | "madc_lo_u32" | "madc_lo_cc_u32"
        | "mad_hi_cc_u32" | "madc_hi_u32" | "madc_hi_cc_u32" => "U32",
        "sqrtf" | "math_sqrt" | "math_fmin" | "math_fmax" | "warp_reduce_sum"
        | "warp_reduce_max" => "F32",
        "String_eq" | "String_eq_cstr" | "ystr_eq" | "ystr_eq_cstr" => "bool",
        "String_len" | "Vec_len" | "ystr_len" | "yvec_len" | "str_to_i64" => "I64",
        "String_char_at" | "Vec_get_char" | "ystr_char_at" | "yvec_get_char" => "char",
        "printf" | "ychar_to_ascii" | "usleep" => "I32",
        "print"
        | "print_int"
        | "println"
        | "free"
        | "exit"
        | "File_write"
        | "yfile_write"
        | "String_push"
        | "String_push_str"
        | "String_free"
        | "Vec_push"
        | "Vec_free"
        | "ystr_push"
        | "ystr_push_str"
        | "ystr_free"
        | "yvec_push"
        | "yvec_free"
        | "store"
        | "st_global_v4_f32"
        | "store_v4"
        | "GlobalMemory_store_v4"
        | "GlobalMemory_st_v4"
        | "BlockTile_store"
        | "block_tile_store"
        | "tile_store"
        | "block_ptr2d_store"
        | "block_ptr2d_store_v4"
        | "block_ptr3d_store"
        | "block_ptr3d_store_v4"
        | "shared_store_v4"
        | "atomic_add"
        | "atomic_max"
        | "drift_add_to"
        | "drift_add_at"
        | "drift_finish"
        | "drift_close"
        | "drift_convert"
        | "barrier_sync"
        | "membar"
        | "vec_add_v4"
        | "vector_add_v4"
        | "vec_add_unrolled4"
        | "rmsnorm_fast"
        | "rmsnorm_v4"
        | "swiglu_fast"
        | "swiglu_v4" => "void",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ptx_named_dispatch_entries_have_frontend_names() {
        // Read the producer rather than repeating its list in a second test
        // table. Adding a PTX dispatch arm must keep name resolution in sync.
        let source = include_str!("ptx_emitter.rs");
        for tail in source.split("fname == \"").skip(1) {
            let name = tail.split('"').next().unwrap();
            assert!(is_known_function(name), "PTX dispatch missing: {name}");
        }
    }

    #[test]
    fn coprocessor_mapping_entries_have_frontend_names() {
        let mapping = include_str!("ir_grapher.rs")
            .split("fn apply_mappings(")
            .nth(1)
            .expect("coprocessor mapping dispatch")
            .split("fn ")
            .next()
            .unwrap();
        for line in mapping.lines().map(str::trim) {
            if line.starts_with('"') && line.contains("=> {") {
                for name in line.split('"').skip(1).step_by(2) {
                    assert!(
                        is_known_function(name),
                        "coprocessor mapping missing: {name}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_known_namespace_does_not_admit_arbitrary_functions() {
        for name in [
            "String_typo",
            "Vec_typo",
            "File_typo",
            "GlobalMemory_typo",
            "Pipeline_typo",
            "made_up_function",
        ] {
            assert!(
                !is_known_function(name),
                "unknown function admitted: {name}"
            );
        }
    }

    #[test]
    fn shape_dependent_results_are_not_reported_as_scalars_or_void() {
        for name in [
            "load",
            "BlockTile_load",
            "block_ptr2d_load_v4",
            "cp_async",
            "shfl_sync_bfly",
            "shfl_sync_bfly_b32",
            "rt_nearest_neighbor",
        ] {
            assert!(is_known_function(name));
            assert_eq!(scalar_return_type(name), None);
        }
        assert_eq!(scalar_return_type("store"), Some("void"));
        assert_eq!(scalar_return_type("mul_wide_u32"), Some("U64"));
        assert_eq!(scalar_return_type("String_eq"), Some("bool"));
    }
}

//! The static coherence pass sees shared-memory accesses made through the raw
//! U64 handle returned by `shared_alloc_u32`.
//!
//! It checks per buffer, not per address, so it cannot tell a race from
//! threads that each read and rewrite only their own elements (the in-place
//! butterflies of `tests/bn254_ntt4_fused.ysu`, checked against a DFT on the
//! GPU). A hazard on such a buffer is therefore a warning naming both lines,
//! not a refusal; a hazard on a variable the checker types (`ptr`, `[T; N]`,
//! `SmemLayout`) is still refused.
use std::process::Command;

use y::{lexer::Lexer, parser::Parser, type_checker::TypeChecker};

#[path = "common/pinned.rs"]
mod pinned;

struct Found {
    errors: Vec<String>,
    warnings: Vec<String>,
}

fn check(source: &str) -> Found {
    let program = Parser::new(Lexer::new(source).tokenize())
        .parse_program()
        .expect("source parses");
    let mut checker = TypeChecker::new();
    checker.check_program(&program);
    Found {
        errors: checker.errors,
        warnings: checker.warnings,
    }
}

fn kernel(params: &str, body: &str) -> String {
    format!("kernel k({params}) {{\n{body}\n}}\nfn main() {{}}\n")
}

fn hazards(list: &[String]) -> Vec<&String> {
    list.iter().filter(|e| e.contains("[Coherence Hazard]")).collect()
}

#[test]
fn raw_shared_handle_race_is_a_warning_naming_both_lines() {
    let found = check(&kernel(
        "",
        "    let smem: U64 = shared_alloc_u32(64);\n\
             let t: I32 = thread_idx_x();\n\
             shared_store_v4(smem, t, 1, 2, 3, 4);\n\
             let v: U32x4 = shared_load_v4(smem, 63 - t);",
    ));
    assert!(hazards(&found.errors).is_empty(), "a raw-buffer hazard was refused: {:?}", found.errors);
    let warned = hazards(&found.warnings);
    assert!(
        warned.iter().any(|w| w.contains("shared_alloc_u32@2:")
            && w.contains("line 5 and line 4")
            && w.contains("Not refused")),
        "expected a warning on the buffer of line 2 naming lines 4 and 5, got: {:?}",
        found.warnings
    );
}

#[test]
fn a_barrier_separates_raw_shared_handle_accesses() {
    let found = check(&kernel(
        "",
        "    let smem: U64 = shared_alloc_u32(64);\n\
             let t: I32 = thread_idx_x();\n\
             shared_store_v4(smem, t, 1, 2, 3, 4);\n\
             barrier_sync();\n\
             let v: U32x4 = shared_load_v4(smem, 63 - t);",
    ));
    assert!(
        hazards(&found.errors).is_empty() && hazards(&found.warnings).is_empty(),
        "the barrier should order the shared accesses, got: {:?} {:?}",
        found.errors,
        found.warnings
    );
}

#[test]
fn aliases_keep_the_shared_allocation_identity() {
    let found = check(&kernel(
        "",
        "    let smem: U64 = shared_alloc_u32(64);\n\
             let alias: U64 = smem;\n\
             let t: I32 = thread_idx_x();\n\
             shared_store_v4(smem, t, 1, 2, 3, 4);\n\
             let v: U32x4 = shared_load_v4(alias, 63 - t);",
    ));
    assert!(
        hazards(&found.warnings).iter().any(|w| w.contains("shared_alloc_u32@2:")),
        "access through an alias should keep the allocation identity, got: {:?}",
        found.warnings
    );
}

#[test]
fn an_offset_from_a_handle_is_the_same_allocation() {
    let found = check(&kernel(
        "",
        "    let smem: U64 = shared_alloc_u32(64);\n\
             let half: U64 = smem + 128;\n\
             let t: I32 = thread_idx_x();\n\
             shared_store_v4(half, t, 1, 2, 3, 4);\n\
             let v: U32x4 = shared_load_v4(smem, 63 - t);",
    ));
    assert!(
        hazards(&found.warnings).iter().any(|w| w.contains("shared_alloc_u32@2:")),
        "an offset handle should keep the allocation identity, got: {:?}",
        found.warnings
    );
}

#[test]
fn separate_shared_allocations_do_not_create_a_false_hazard() {
    let found = check(&kernel(
        "",
        "    let a: U64 = shared_alloc_u32(64);\n\
             let b: U64 = shared_alloc_u32(64);\n\
             let t: I32 = thread_idx_x();\n\
             shared_store_v4(a, t, 1, 2, 3, 4);\n\
             let v: U32x4 = shared_load_v4(b, 63 - t);",
    ));
    assert!(
        hazards(&found.errors).is_empty() && hazards(&found.warnings).is_empty(),
        "separate allocations should not alias, got: {:?} {:?}",
        found.errors,
        found.warnings
    );
}

#[test]
fn branch_dependent_aliases_are_treated_as_may_alias() {
    let found = check(&kernel(
        "",
        "    let a: U64 = shared_alloc_u32(64);\n\
             let b: U64 = shared_alloc_u32(64);\n\
             let mut p: U64 = a;\n\
             let t: I32 = thread_idx_x();\n\
             if t > 0 { p = b; }\n\
             shared_store_v4(a, t, 1, 2, 3, 4);\n\
             let v: U32x4 = shared_load_v4(p, 63 - t);",
    ));
    assert!(
        hazards(&found.warnings).iter().any(|w| w.contains("untracked shared-memory handle")),
        "a branch-dependent address must be checked as may-alias, got: {:?}",
        found.warnings
    );
}

#[test]
fn a_handle_reassigned_in_a_loop_is_treated_as_may_alias() {
    for lp in ["for i in 0..4 { p = a; }", "while t > 100 { p = a; }"] {
        let found = check(&kernel(
            "",
            &format!(
                "    let a: U64 = shared_alloc_u32(64);\n\
                 \x20   let b: U64 = shared_alloc_u32(64);\n\
                 \x20   let mut p: U64 = b;\n\
                 \x20   let t: I32 = thread_idx_x();\n\
                 \x20   {lp}\n\
                 \x20   shared_store_v4(a, t, 1, 2, 3, 4);\n\
                 \x20   let v: U32x4 = shared_load_v4(p, 63 - t);"
            ),
        ));
        assert!(
            hazards(&found.warnings).iter().any(|w| w.contains("untracked shared-memory handle")),
            "`{lp}`: a loop-dependent address must be checked as may-alias, got: {:?}",
            found.warnings
        );
    }
}

/// The shape of the fused NTT kernels: each thread loads its own four words,
/// computes, and stores them back to the same place before the barrier.
#[test]
fn an_in_place_update_is_warned_not_refused() {
    let found = check(&kernel(
        "",
        "    let smem: U64 = shared_alloc_u32(256);\n\
             let t: I32 = thread_idx_x();\n\
             let v: U32x4 = shared_load_v4(smem, t * 4);\n\
             shared_store_v4(smem, t * 4, v.x, v.y, v.z, v.w);\n\
             barrier_sync();",
    ));
    assert!(hazards(&found.errors).is_empty(), "the in-place update was refused: {:?}", found.errors);
    assert_eq!(hazards(&found.warnings).len(), 1, "expected one warning, got: {:?}", found.warnings);
}

#[test]
fn a_hazard_on_a_typed_buffer_is_still_refused() {
    let found = check(&kernel(
        "X: ptr",
        "    let t: I32 = thread_idx_x();\n\
             let v: U32 = load(X, t);\n\
             store(X, 63 - t, v);",
    ));
    assert!(
        hazards(&found.errors).iter().any(|e| e.contains("`X`")),
        "a race on a `ptr` parameter was not refused: {:?}",
        found.errors
    );
}

/// A read and a write of one buffer on the same line (an in-place update in
/// one statement) are not a hazard, as before.
#[test]
fn a_read_and_write_on_one_line_are_not_a_hazard() {
    let found = check(&kernel(
        "X: ptr",
        "    let t: I32 = thread_idx_x();\n\
             store(X, t, load(X, t) + 1);",
    ));
    assert!(
        hazards(&found.errors).is_empty() && hazards(&found.warnings).is_empty(),
        "a one-line update was reported: {:?} {:?}",
        found.errors,
        found.warnings
    );
}

/// A `let` inside a block ends with the block: after it, the outer name is
/// the outer allocation again.
#[test]
fn a_shadowing_let_ends_with_its_block() {
    let found = check(&kernel(
        "",
        "    let a: U64 = shared_alloc_u32(64);\n\
             let b: U64 = shared_alloc_u32(64);\n\
             let p: U64 = a;\n\
             let t: I32 = thread_idx_x();\n\
             if t > 0 { let p: U64 = b; shared_store_v4(p, t, 1, 2, 3, 4); }\n\
             shared_store_v4(a, t, 1, 2, 3, 4);\n\
             let v: U32x4 = shared_load_v4(p, 63 - t);",
    ));
    let warned = hazards(&found.warnings);
    assert!(
        warned.iter().any(|w| w.contains("shared_alloc_u32@2:"))
            && !warned.iter().any(|w| w.contains("untracked")),
        "after the block `p` should be the allocation of line 2, got: {:?}",
        found.warnings
    );
}

/// The value of a three-argument `store` is read: a race through it is the
/// race written with a `let` (it was not seen before 2026-12-20).
#[test]
fn a_read_inside_a_stored_value_is_seen() {
    let found = check(&kernel(
        "X: ptr, Y: ptr",
        "    let t: I32 = thread_idx_x();\n\
             store(X, t, 1);\n\
             store(Y, t, load(X, 63 - t));",
    ));
    assert!(
        hazards(&found.errors).iter().any(|e| e.contains("`X`") && e.contains("line 4 and line 3")),
        "the read of `X` inside the stored value was not seen: {:?}",
        found.errors
    );
}

/// A typed race beside an untracked shared write is reported on the typed
/// buffer, as an error, not as the weaker raw-handle warning.
#[test]
fn a_typed_hazard_beside_an_untracked_write_stays_an_error() {
    let found = check(&kernel(
        "X: ptr, H: U64",
        "    let t: I32 = thread_idx_x();\n\
             shared_store_v4(H, t, 1, 2, 3, 4);\n\
             let v: U32 = load(X, t);\n\
             store(X, 63 - t, v);",
    ));
    assert!(
        hazards(&found.errors).iter().any(|e| e.contains("`X`")),
        "the typed race was not refused: errors {:?}, warnings {:?}",
        found.errors,
        found.warnings
    );
}

/// The four fused NTT kernels compile to PTX (they were refused while a
/// raw-buffer hazard was an error). Their results are checked against a DFT
/// on the GPU in `tests/zk_gpu_ntt.rs` (the zk build).
#[test]
fn the_fused_ntt_kernels_compile_with_a_warning() {
    let dir = pinned::pinned_scratch("coherence_ntt4", pinned::SM_PINNED);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for name in [
        "bn254_ntt4_fused",
        "bn254_ntt4_fused_high2",
        "bn254_ntt4_fused_high3",
        "bn254_ntt4_fused_high4",
    ] {
        let src = dir.join(format!("{name}.ysu"));
        std::fs::copy(root.join("tests").join(format!("{name}.ysu")), &src).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_Y"))
            .current_dir(&dir)
            .arg(&src)
            .args(["--emit-ptx", "--no-autotune", "-o"])
            .arg(dir.join(format!("{name}.ptx")))
            .output()
            .expect("run Y");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success(), "{name} was refused:\n{text}");
        assert!(
            text.contains("[Warning] Line") && text.contains("[Coherence Hazard] possible"),
            "{name} compiled without the hazard warning:\n{text}"
        );
        let ptx = std::fs::read_to_string(dir.join(format!("{name}.ptx"))).unwrap();
        assert!(ptx.contains(".entry"), "{name} wrote no kernel");
    }
}

//! The kernel barrier check (`src/type_checker/coherence.rs`) since
//! 2026-12-20: it follows `GlobalMemory<T>` and `SharedMemory<T>` values and
//! `SharedMemory::alloc` results, runs each loop to a fixed point so the
//! accesses after a loop's barrier meet the next pass's accesses before it,
//! joins the two sides of a branch, and calls a barrier redundant only when
//! nothing before it meets anything after it.
//!
//! Before, the check saw only `shared_alloc_u32` handles and kernel
//! parameters typed `ptr`, `[T; N]` or `SmemLayout`; it walked the body in
//! one pass from top to bottom (a barrier anywhere, even inside an `if`,
//! ended a segment); it counted only `store` as a write; and it called a
//! barrier after reads "redundant" although it orders them before later
//! writes. Each test below has a twin the check must stay quiet on.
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

/// A kernel whose body starts on line 2, one line for each entry of `body`.
fn kernel(params: &str, body: &[&str]) -> String {
    format!("kernel k({params}) {{\n{}\n}}\nfn main() {{}}\n", body.join("\n"))
}

fn hazards(list: &[String]) -> Vec<&String> {
    list.iter().filter(|e| e.contains("[Coherence Hazard]")).collect()
}

fn redundant(list: &[String]) -> Vec<&String> {
    list.iter().filter(|e| e.contains("Redundant barrier")).collect()
}

/// The program checks with no error at all, so a quiet check is not a
/// refusal for another reason.
fn clean(found: &Found, what: &str) {
    assert!(found.errors.is_empty(), "{what}: unexpected errors: {:?}", found.errors);
}

fn quiet(found: &Found, what: &str) {
    clean(found, what);
    assert!(
        hazards(&found.warnings).is_empty() && redundant(&found.warnings).is_empty(),
        "{what}: expected no barrier warning, got: {:?}",
        found.warnings
    );
}

/// One hazard warning (no error) containing every piece of `parts`.
fn warned(found: &Found, what: &str, parts: &[&str]) {
    clean(found, what);
    let list = hazards(&found.warnings);
    assert!(
        list.len() == 1 && parts.iter().all(|p| list[0].contains(p)),
        "{what}: expected one hazard warning with {parts:?}, got: {:?}",
        found.warnings
    );
}

const GLOBAL_RACE: [&str; 3] = [
    "    let t: I32 = thread_idx_x();",
    "    let v: U32 = X[t];",
    "    X[63 - t] = v;",
];

#[test]
fn a_global_memory_parameter_is_followed() {
    let found = check(&kernel("X: GlobalMemory<U32>", &GLOBAL_RACE));
    warned(
        &found,
        "a read and a write of X",
        &["global memory `X`", "line 3 and line 4", "a barrier orders only the threads of one block"],
    );
    // The same race written with `store`.
    let found = check(&kernel(
        "X: GlobalMemory<U32>",
        &["    let t: I32 = thread_idx_x();", "    let v: U32 = X[t];", "    store(X[63 - t], v);"],
    ));
    warned(&found, "store(X[63 - t], v)", &["`X`", "line 3 and line 4"]);
    // Twin: a barrier between them.
    let found = check(&kernel(
        "X: GlobalMemory<U32>",
        &[GLOBAL_RACE[0], GLOBAL_RACE[1], "    barrier_sync();", GLOBAL_RACE[2]],
    ));
    quiet(&found, "a barrier between the read and the write");
}

#[test]
fn a_copy_of_a_global_buffer_is_the_buffer_and_another_buffer_is_not() {
    let found = check(&kernel(
        "X: GlobalMemory<U32>, Y: GlobalMemory<U32>",
        &[
            "    let t: I32 = thread_idx_x();",
            "    let p: GlobalMemory<U32> = X;",
            "    let v: U32 = p[t];",
            "    X[63 - t] = v;",
        ],
    ));
    warned(&found, "a read through a copy of X", &["`X`", "line 4 and line 5"]);
    let found = check(&kernel(
        "X: GlobalMemory<U32>, Y: GlobalMemory<U32>",
        &[
            "    let t: I32 = thread_idx_x();",
            "    let p: GlobalMemory<U32> = Y;",
            "    let v: U32 = p[t];",
            "    X[63 - t] = v;",
        ],
    ));
    quiet(&found, "a read of Y and a write of X");
}

/// A buffer chosen by a branch is either buffer; one declared with no value
/// is a buffer of its own.
#[test]
fn a_buffer_chosen_by_a_branch_is_either_and_a_declared_one_is_its_own() {
    let chosen = |written: &str| {
        kernel(
            "X: GlobalMemory<U32>, Y: GlobalMemory<U32>, Z: GlobalMemory<U32>",
            &[
                "    let t: I32 = thread_idx_x();",
                "    let mut p: GlobalMemory<U32> = X;",
                "    if t > 0 { p = Y; }",
                "    let v: U32 = p[t];",
                &format!("    {written}[63 - t] = v;"),
            ],
        )
    };
    let found = check(&chosen("Y"));
    warned(&found, "a read of X or Y, a write of Y", &["`Y`", "line 5 and line 6"]);
    let found = check(&chosen("X"));
    warned(&found, "a read of X or Y, a write of X", &["`X`", "line 5 and line 6"]);
    let found = check(&chosen("Z"));
    quiet(&found, "a read of X or Y, a write of Z");

    let declared = |written: &str| {
        kernel(
            "X: GlobalMemory<U32>",
            &[
                "    let t: I32 = thread_idx_x();",
                "    let g: GlobalMemory<U32>;",
                "    let v: U32 = g[t];",
                &format!("    {written}[63 - t] = v;"),
            ],
        )
    };
    let found = check(&declared("g"));
    let list = hazards(&found.warnings);
    assert!(
        list.len() == 1 && list[0].contains("`g@3:") && list[0].contains("line 4 and line 5"),
        "a buffer declared with no value: {:?} {:?}",
        found.errors,
        found.warnings
    );
    let found = check(&declared("X"));
    assert!(hazards(&found.warnings).is_empty(), "a read of g, a write of X: {:?}", found.warnings);
}

/// `cp_async(source, destination)` writes its destination: a read of it
/// before a barrier is a hazard (`pipe.wait` makes a thread's own copies
/// complete, not the other threads'). The linear tracker refuses these
/// kernels for their pending transfer; only the barrier check is looked at.
#[test]
fn cp_async_writes_its_destination() {
    let program = |read: &str, between: &str| {
        kernel(
            "Q: GlobalMemory<F16>",
            &[
                "    type QK_Tile = SmemLayout<F16, rows=16, cols=64, swizzle=0>;",
                "    let smem_Q = SharedMemory::alloc<QK_Tile>();",
                "    let other = SharedMemory::alloc<QK_Tile>();",
                "    let t: I32 = thread_idx_x();",
                "    let tx_Q: Transfer<Global, Shared, Async<1>, 128> = cp_async(Q[t], smem_Q);",
                between,
                &format!("    let frag: Fragment<MMA_m16n8k16, A, F16> = ldmatrix({read});"),
            ],
        )
    };
    let found = check(&program("smem_Q", ""));
    let list = hazards(&found.warnings);
    assert!(
        list.len() == 1 && list[0].contains("`SharedMemory::alloc@3:") && list[0].contains("line 8 and line 6"),
        "an ldmatrix of the copy's destination: {:?}",
        found.warnings
    );
    for (read, between) in [("other", ""), ("smem_Q", "    barrier_sync();")] {
        let found = check(&program(read, between));
        assert!(hazards(&found.warnings).is_empty(), "ldmatrix({read}) after `{between}`: {:?}", found.warnings);
    }
}

/// The arms of a `match` are walked.
#[test]
fn a_write_in_a_match_arm_is_seen() {
    let program = |between: &str| {
        kernel(
            "X: GlobalMemory<U32>",
            &[
                "    let t: I32 = thread_idx_x();",
                "    match t {",
                "        0 => store(X[t], 1),",
                "        _ => print_int(t),",
                "    }",
                between,
                "    let w: U32 = X[63 - t];",
            ],
        )
    };
    let found = check(&program(""));
    let list = hazards(&found.warnings);
    assert!(
        list.len() == 1 && list[0].contains("`X`") && list[0].contains("line 8 and line 4"),
        "a write in a match arm: {:?} {:?}",
        found.errors,
        found.warnings
    );
    let found = check(&program("    barrier_sync();"));
    assert!(hazards(&found.warnings).is_empty(), "with a barrier after the match: {:?}", found.warnings);
}

#[test]
fn shared_memory_parameters_and_allocations_are_followed() {
    let found = check(&kernel(
        "S: SharedMemory<F32>",
        &["    let t: I32 = thread_idx_x();", "    let w: F32 = S[t];", "    S[63 - t] = w;"],
    ));
    warned(&found, "a SharedMemory parameter", &["shared memory `S`", "line 3 and line 4"]);

    let alloc = |second: &str, between: &str| {
        kernel(
            "C: GlobalMemory<F16>",
            &[
                "    type ATile = SmemLayout<F16, rows=16, cols=64, swizzle=0>;",
                "    let s = SharedMemory::alloc<ATile>();",
                &format!("    let u = {second};"),
                "    let i: I32 = thread_idx_x() & 63;",
                "    let v: F16 = s[i];",
                between,
                "    u[63 - i] = v;",
            ],
        )
    };
    let found = check(&alloc("s", ""));
    warned(&found, "an allocation and a copy of it", &["`SharedMemory::alloc@3:", "line 6 and line 8"]);
    let found = check(&alloc("SharedMemory::alloc<ATile>()", ""));
    quiet(&found, "two allocations");
    let found = check(&alloc("s", "    barrier_sync();"));
    quiet(&found, "a barrier between the read and the write");
}

/// The shape of a double-buffered loop that forgot its second barrier: each
/// pass reads, waits, then writes, so the write of one pass meets the read
/// of the next. The old one-pass walk saw no hazard and called the barrier
/// redundant.
#[test]
fn a_loop_s_last_accesses_meet_the_next_pass() {
    for (name, head, step) in [
        ("for", "    for i in 0..4 {", ""),
        ("while", "    while i < 4 {", "        i = i + 1;"),
    ] {
        let body = |end: &str| {
            kernel(
                "",
                &[
                    "    let smem: U64 = shared_alloc_u32(256);",
                    "    let t: I32 = thread_idx_x() & 15;",
                    "    let mut i: I32 = 0;",
                    "    @invariant(i >= 0)",
                    head,
                    "        let v: U32x4 = shared_load_v4(smem, t * 4);",
                    "        barrier_sync();",
                    "        shared_store_v4(smem, 60 - t * 4, v.x, v.y, v.z, v.w);",
                    end,
                    step,
                    "    }",
                ],
            )
        };
        let found = check(&body(""));
        warned(&found, name, &["shared_alloc_u32@2:", "line 7 and line 9"]);
        assert!(redundant(&found.warnings).is_empty(), "{name}: the barrier was called redundant: {:?}", found.warnings);
        // Twin: a barrier at the end of the body too.
        let found = check(&body("        barrier_sync();"));
        quiet(&found, &format!("{name} with a barrier at the end of the body"));
    }
}

/// A barrier on one side of a branch does not order the other side.
#[test]
fn a_barrier_on_one_side_of_a_branch_orders_only_that_side() {
    let body = |barrier: &str| {
        kernel(
            "",
            &[
                "    let smem: U64 = shared_alloc_u32(64);",
                "    let t: I32 = thread_idx_x();",
                "    shared_store_v4(smem, t, 1, 2, 3, 4);",
                barrier,
                "    let v: U32x4 = shared_load_v4(smem, 63 - t);",
            ],
        )
    };
    let found = check(&body("    if t > 0 { barrier_sync(); }"));
    warned(&found, "a barrier in the `then` side only", &["line 6 and line 4"]);
    let found = check(&body("    if t > 0 { barrier_sync(); } else { barrier_sync(); }"));
    quiet(&found, "a barrier on both sides");
}

/// A `break` leaves the loop before its barrier; a `return` ends the path.
#[test]
fn break_and_return_paths_are_followed() {
    let with_break = |exit: &str| {
        kernel(
            "",
            &[
                "    let smem: U64 = shared_alloc_u32(64);",
                "    let t: I32 = thread_idx_x();",
                "    let mut i: I32 = 0;",
                "    @invariant(i >= 0)",
                "    while i < 4 {",
                "        shared_store_v4(smem, t, 1, 2, 3, 4);",
                exit,
                "        barrier_sync();",
                "        i = i + 1;",
                "    }",
                "    let v: U32x4 = shared_load_v4(smem, 63 - t);",
            ],
        )
    };
    let found = check(&with_break("        if i == t { break; }"));
    warned(&found, "a break before the barrier", &["line 12 and line 7"]);
    let found = check(&with_break("        if i == t { barrier_sync(); break; }"));
    quiet(&found, "a barrier before the break");

    let with_return = |exit: &str| {
        kernel(
            "",
            &[
                "    let smem: U64 = shared_alloc_u32(64);",
                "    let t: I32 = thread_idx_x();",
                &format!("    if t > 0 {{ shared_store_v4(smem, t, 1, 2, 3, 4); {exit} }}"),
                "    let v: U32x4 = shared_load_v4(smem, 63 - t);",
            ],
        )
    };
    let found = check(&with_return("return;"));
    quiet(&found, "a write on a path that returns");
    let found = check(&with_return(""));
    warned(&found, "the same write without the return", &["line 5 and line 4"]);
}

/// A copy of a typed parameter is the parameter: a race through it is
/// refused (the copy was not followed before 2026-12-20). Naming a typed
/// parameter is a read of it, as before, so the copy's own line is in the
/// message too.
#[test]
fn a_copy_of_a_typed_parameter_is_the_parameter() {
    let program = |copied: &str| {
        kernel(
            "X: ptr, Y: ptr",
            &[
                "    let t: I32 = thread_idx_x();",
                &format!("    let p: ptr = {copied};"),
                "    let v: U32 = load(p, t);",
                "    store(X, 63 - t, v);",
            ],
        )
    };
    let found = check(&program("X"));
    assert!(
        hazards(&found.errors)
            .iter()
            .any(|e| e.contains("`X`") && e.contains("line 5") && e.contains("among lines 3, 4, 5")),
        "a race through a copy of X was not refused: {:?} {:?}",
        found.errors,
        found.warnings
    );
    let found = check(&program("Y"));
    assert!(
        hazards(&found.errors).is_empty() && hazards(&found.warnings).is_empty(),
        "a read through a copy of Y, a write of X: {:?} {:?}",
        found.errors,
        found.warnings
    );
}

/// Statements after a `return` are reached by no path, and a `for` loop's
/// variable hides a parameter of its name.
#[test]
fn unreachable_statements_and_loop_variables_are_not_buffers() {
    let found = check(&kernel(
        "X: GlobalMemory<U32>",
        &["    let t: I32 = thread_idx_x();", "    return;", "    let v: U32 = X[t];", "    X[63 - t] = v;"],
    ));
    assert!(hazards(&found.warnings).is_empty(), "accesses after a return: {:?}", found.warnings);
    let found = check(&kernel(
        "X: GlobalMemory<U32>",
        &["    let t: I32 = thread_idx_x();", "    let v: U32 = X[t];", "    X[63 - t] = v;", "    return;"],
    ));
    warned(&found, "the same accesses before the return", &["`X`", "line 3 and line 4"]);

    let program = |var: &str| {
        kernel(
            "X: ptr, Y: ptr",
            &[
                "    let t: I32 = thread_idx_x();",
                "    @invariant(i >= 0)",
                &format!("    for {var} in 0..4 {{ let v: U32 = load(Y, {var}); }}"),
                "    store(X, t, 1);",
            ],
        )
    };
    let found = check(&program("X"));
    assert!(
        hazards(&found.errors).is_empty() && hazards(&found.warnings).is_empty(),
        "a loop variable named X was taken for the parameter X: {:?} {:?}",
        found.errors,
        found.warnings
    );
    let found = check(&program("i"));
    assert!(hazards(&found.errors).is_empty(), "the twin with `i`: {:?}", found.errors);
}

/// A barrier is redundant only when nothing before it meets anything after
/// it, and never when a write comes before it.
#[test]
fn a_barrier_after_reads_is_redundant_only_when_no_write_follows() {
    let body = |rest: &[&str]| {
        let mut lines = vec![
            "    let smem: U64 = shared_alloc_u32(64);",
            "    let t: I32 = thread_idx_x();",
            "    let v: U32x4 = shared_load_v4(smem, 63 - t);",
        ];
        lines.extend_from_slice(rest);
        kernel("", &lines)
    };
    let write = "    shared_store_v4(smem, t, v.x, v.y, v.z, v.w);";
    // Reads, a barrier, a write: the barrier orders the reads before the
    // write (before 2026-12-20 it was called redundant).
    let found = check(&body(&["    barrier_sync();", write]));
    quiet(&found, "reads, a barrier, a write");
    let found = check(&body(&[write]));
    warned(&found, "the same without the barrier", &["line 4 and line 5"]);

    // Reads and a barrier with nothing after it; reads, a barrier, reads.
    for (what, rest) in [
        ("a last barrier after reads", &["    barrier_sync();"][..]),
        (
            "a barrier between reads",
            &["    barrier_sync();", "    let w: U32x4 = shared_load_v4(smem, t);"][..],
        ),
    ] {
        let found = check(&body(rest));
        clean(&found, what);
        assert!(hazards(&found.warnings).is_empty(), "{what}: {:?}", found.warnings);
        let list = redundant(&found.warnings);
        assert!(
            list.len() == 1 && list[0].starts_with("Line 5:"),
            "{what}: expected the barrier of line 5 to be redundant, got: {:?}",
            found.warnings
        );
    }

    // A write before a barrier: never redundant, even with nothing after it.
    let found = check(&body(&[write, "    barrier_sync();"]));
    assert!(redundant(&found.warnings).is_empty(), "a barrier after a write: {:?}", found.warnings);
    // Two barriers in a row: the second orders nothing.
    let found = check(&body(&[write, "    barrier_sync();", "    barrier_sync();"]));
    let list = redundant(&found.warnings);
    assert!(
        list.len() == 1 && list[0].starts_with("Line 7:"),
        "the second of two barriers: {:?}",
        found.warnings
    );
}

/// Every built-in that writes its first argument is a write (only `store`
/// was before); the other arguments are read.
#[test]
fn each_storing_built_in_writes_its_first_argument() {
    let writers = [
        "store_v4(X[t], v, v, v, v);",
        "st_global_v4_f32(X[t], 2.0);",
        "GlobalMemory::store_v4(X[t], v);",
        "GlobalMemory::st_v4(X[t], v);",
        "BlockTile::store(X, t, v, 128);",
        "block_tile_store(X, t, v, 128);",
        "atomic_add(X, t, 1);",
    ];
    for writer in writers {
        let program = |read: &str| {
            kernel(
                "X: GlobalMemory<F32>, Y: GlobalMemory<F32>",
                &["    let t: I32 = thread_idx_x();", &format!("    let v: F32 = {read}[63 - t];"), &format!("    {writer}")],
            )
        };
        let found = check(&program("X"));
        let list = hazards(&found.warnings);
        assert!(
            list.len() == 1 && list[0].contains("`X`") && list[0].contains("line 3 and line 4"),
            "`{writer}` after a read of X: expected one warning on X, got: {:?} {:?}",
            found.errors,
            found.warnings
        );
        let found = check(&program("Y"));
        assert!(
            hazards(&found.warnings).is_empty() && hazards(&found.errors).is_empty(),
            "`{writer}` after a read of Y: {:?} {:?}",
            found.errors,
            found.warnings
        );
    }
    // A stored value is read: a write of X, then X read inside a value.
    let found = check(&kernel(
        "X: GlobalMemory<F32>, Y: GlobalMemory<F32>",
        &["    let t: I32 = thread_idx_x();", "    X[t] = 1.0;", "    st_global_v4_f32(Y[t], X[63 - t]);"],
    ));
    warned(&found, "a read inside a stored value", &["`X`", "line 4 and line 3"]);
}

/// `x[i] += v` reads and writes `x[i]` (it was a read only).
#[test]
fn a_compound_assignment_is_a_write() {
    let program = |value: &str| {
        kernel(
            "X: GlobalMemory<I32>",
            &["    let t: I32 = thread_idx_x();", &format!("    let v: I32 = {value};"), "    X[t] += v;"],
        )
    };
    let found = check(&program("X[63 - t]"));
    warned(&found, "a read, then `X[t] += v`", &["`X`", "line 3 and line 4"]);
    let found = check(&program("t"));
    quiet(&found, "`X[t] += v` alone (its own read is on its line)");
    // On a typed buffer it is refused.
    let found = check(&kernel(
        "A: [I32; 64]",
        &["    let t: I32 = thread_idx_x() & 63;", "    let v: I32 = A[63 - t];", "    A[t] += v;"],
    ));
    assert!(
        hazards(&found.errors).iter().any(|e| e.contains("`A`") && e.contains("line 3 and line 4")),
        "a compound assignment racing on a typed array was not refused: {:?} {:?}",
        found.errors,
        found.warnings
    );
}

/// The pairs of one region (every read and every write of an in-place
/// update) are one message; another buffer's race is its own message.
#[test]
fn one_message_for_each_group_of_accesses_that_meet() {
    let found = check(&kernel(
        "",
        &[
            "    let smem: U64 = shared_alloc_u32(256);",
            "    let other: U64 = shared_alloc_u32(64);",
            "    let t: I32 = thread_idx_x();",
            "    let a: U32x4 = shared_load_v4(smem, t * 8);",
            "    let b: U32x4 = shared_load_v4(smem, t * 8 + 4);",
            "    shared_store_v4(smem, t * 8, b.x, b.y, b.z, b.w);",
            "    shared_store_v4(smem, t * 8 + 4, a.x, a.y, a.z, a.w);",
            "    shared_store_v4(other, t, 1, 2, 3, 4);",
            "    let c: U32x4 = shared_load_v4(other, 63 - t);",
        ],
    ));
    clean(&found, "two regions");
    let list = hazards(&found.warnings);
    assert_eq!(list.len(), 2, "expected two warnings, got: {:?}", found.warnings);
    assert!(
        list[0].contains("shared_alloc_u32@2:")
            && list[0].contains("line 5 and line 7")
            && list[0].contains("nor are 3 more pairs among lines 5, 6, 7, 8"),
        "the in-place region: {}",
        list[0]
    );
    assert!(
        list[1].contains("shared_alloc_u32@3:") && list[1].contains("line 10 and line 9") && !list[1].contains("more pair"),
        "the other buffer: {}",
        list[1]
    );

    // The pair named is the earliest read's (with its earliest write), not
    // the earliest write's: here the read of `a` (line 7) meets only the
    // write through `p` (line 10), and the write of `b` (line 6) only the
    // reads through `p`.
    let found = check(&kernel(
        "",
        &[
            "    let a: U64 = shared_alloc_u32(64);",
            "    let b: U64 = shared_alloc_u32(64);",
            "    let t: I32 = thread_idx_x();",
            "    let mut p: U64 = a;",
            "    shared_store_v4(b, t, 1, 2, 3, 4);",
            "    let x: U32x4 = shared_load_v4(a, t);",
            "    if t > 0 { p = b; }",
            "    let y: U32x4 = shared_load_v4(p, 63 - t);",
            "    shared_store_v4(p, t, 5, 6, 7, 8);",
        ],
    ));
    clean(&found, "a group joined through a handle that may be either buffer");
    let list = hazards(&found.warnings);
    assert!(
        list.len() == 1 && list[0].contains("line 7 and line 10") && list[0].contains("nor are 2 more pairs"),
        "the earliest read's pair: {:?}",
        found.warnings
    );
}

/// A race on a typed parameter in a loop is refused, the loop's wrap-around
/// included.
#[test]
fn a_typed_race_around_a_loop_is_refused() {
    let found = check(&kernel(
        "X: ptr",
        &[
            "    let t: I32 = thread_idx_x();",
            "    let mut i: I32 = 0;",
            "    @invariant(i >= 0)",
            "    while i < 4 {",
            "        let v: U32 = load(X, t);",
            "        barrier_sync();",
            "        store(X, 63 - t, v);",
            "        i = i + 1;",
            "    }",
        ],
    ));
    assert!(
        hazards(&found.errors).iter().any(|e| e.contains("`X`") && e.contains("line 6 and line 8")),
        "the wrap-around race on a ptr was not refused: {:?} {:?}",
        found.errors,
        found.warnings
    );
}

/// Through the compiler: the loop race builds with the warning printed; its
/// twin with the second barrier builds with no barrier warning.
#[test]
fn the_compiler_prints_the_warning_and_builds() {
    let dir = pinned::pinned_scratch("barrier_check_follows", pinned::SM_PINNED);
    let program = |end: &str| {
        kernel(
            "",
            &[
                "    let smem: U64 = shared_alloc_u32(256);",
                "    let t: I32 = thread_idx_x() & 15;",
                "    @invariant(i >= 0)",
                "    for i in 0..4 {",
                "        let v: U32x4 = shared_load_v4(smem, t * 4);",
                "        barrier_sync();",
                "        shared_store_v4(smem, 60 - t * 4, v.x, v.y, v.z, v.w);",
                end,
                "    }",
            ],
        )
    };
    for (name, end, expect) in [("race", "", true), ("ordered", "        barrier_sync();", false)] {
        let src = dir.join(format!("{name}.ysu"));
        std::fs::write(&src, program(end)).unwrap();
        let ptx = dir.join(format!("{name}.ptx"));
        let out = Command::new(env!("CARGO_BIN_EXE_Y"))
            .current_dir(&dir)
            .arg(&src)
            .args(["--emit-ptx", "--no-autotune", "-o"])
            .arg(&ptx)
            .output()
            .expect("run Y");
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "{name} was refused:\n{text}");
        assert!(std::fs::read_to_string(&ptx).unwrap().contains(".entry"), "{name} wrote no kernel");
        let warning = "[Warning] Line 8: [Coherence Hazard] possible Read-After-Write";
        assert_eq!(text.contains(warning), expect, "{name}: warning printed = {}:\n{text}", !expect);
        assert!(!text.contains("Redundant barrier"), "{name}: a barrier was called redundant:\n{text}");
    }
}

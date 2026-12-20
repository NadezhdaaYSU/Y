# Checker fixes, 2026-12-20

Work left uncommitted in the main checkout on 2026-12-17, finished and checked
on 2026-12-20 on top of 7b96d76. Four changes:

1. **`--emit-cpu` refuses GPU kernels.** It lowered a `kernel` as an unsafe
   Rust function with every `GlobalMemory<T>` written `*mut f32`, element reads
   as addresses and element stores that rustc rejects, with no grid. It now
   refuses any program with a `kernel` item, naming the kernel, before writing
   anything. The C API's `y_interpret_kernel` runs the same emitter, so it
   refuses such a program too (no caller passes one).
2. **The type checker types more integer operations by the rule.** The
   backends compute `a OP b` in the type `src/int_rules.rs` gives (manual
   20.1); the checker gave it `a`'s type unless both operands were names,
   literals, casts or negations. It now follows the rule when an operand is a
   call with a known integer result, a shuffle, an element of a fixed-size
   array, a `Vec<T>` or a `BlockTile`, a struct field, an enum's `tag` or a
   field of a struct literal. Visible effect: with `a: U32` and `b: U64`,
   `f64_from_bits(a + b)` (an addition in `U64`) was refused ("takes a U64,
   got U32") and is now accepted with the right bits, and
   `f32_from_bits(a + b)` is refused by the checker ("takes a U32, got U64")
   where the old checker passed it and the LLVM backend refused it later.
3. **The kernel barrier check follows `shared_alloc_u32` buffers.** It looks
   for a read and a write of one buffer between two barriers. A buffer from
   `shared_alloc_u32` is a `U64` address, so its `shared_store_v4` and
   `shared_load_v4` accesses were invisible: no race on one was reported, and
   a barrier after its stores was called "redundant" (a false warning on four
   tracked programs, two of them exact decode attention). It now follows each
   allocation through copies, offsets, branches and loops (a handle that
   differs between paths may be any buffer) and warns of such a pair, naming
   both lines.
4. **The barrier check reads a three-argument `store`'s value** (added
   2026-12-20, for every buffer). `store(p, i, v)` recorded the write to `p`
   and the read of `i` but never looked at `v`, so `store(Y, t, load(X, 63 - t))`
   after a store to `X` was not reported, while the same race written as
   `let v: U32 = load(X, 63 - t); store(Y, t, v);` was refused
   (`raw/probes/`, `store_value_race`). Found by a missed break (H16) whose
   test never saw its read.

## What was changed from the 2026-12-17 draft, and why

- **A hazard on a `shared_alloc_u32` buffer is a warning, not a refusal.** The
  check is per buffer, not per address, so it cannot tell a race from threads
  that each read and rewrite only their own words. The draft refused the four
  fused NTT kernels (`tests/bn254_ntt4_fused.ysu`, `_high2`, `_high3`,
  `_high4`), which do exactly that and are checked against a DFT on the GPU
  in `tests/zk_gpu_ntt.rs`; only the zk suite runs that file, and the sweep
  below found it. A hazard on a variable the checker types as a `ptr`, a
  `[T; N]` or a `SmemLayout` tile is still refused, as before.
- **The write a read is paired with is chosen in a fixed order**: writes on the
  read's own line are skipped, the same buffer's write comes first, then the
  earliest. The draft took whichever matching write its hash map gave first,
  so a typed race beside an untracked shared write could come out as a
  warning or as an error from run to run, and a write on the read's own line
  could hide one on another line. Reads are visited in line order, so
  messages come out in the same order every run.
- **Branches that can never run were removed**: an element of a
  `GlobalMemory<T>` and `load`/`block_ptr*_load` of one (the checker never
  builds a `GlobalMemory` type: `resolve_type` gives every generic base but
  `Vec`, `SmemLayout`, `Transfer` and `BlockTile` the type `Unknown`),
  `warp_reduce_*` (already typed `F32` by `intrinsics::scalar_return_type`)
  and `self` (no variable is ever named `self`: a parameter cannot be).
- **Docs corrected.** The draft's known-issues text said the checker follows
  element types through global-memory indexing (it cannot, see above) and
  deleted the barrier-check entry; the entry now says what is followed, what
  is refused, what is only warned about and what is not seen.
- **Tests rewritten and added** (below), and `y_interpret_kernel`'s comment
  says it refuses kernels.

## Found on the way, older than this change, listed as open

Each reproduced with 7b96d76's compiler too (`raw/probes/results.txt`):

- The barrier check does not see a `GlobalMemory<T>` or `SharedMemory<T>`
  value or the result of `SharedMemory::alloc` (all typed `Unknown`): a race
  on one is not reported (`unseen_globalmemory_race`,
  `unseen_sharedmemory_alloc_race`).
- In a loop with a barrier, the accesses after the barrier are not compared
  with the next pass's accesses before it (`unseen_loop_wrap_race`), and a
  barrier with no write since the previous one is called "redundant",
  although it orders those reads before the writes after it (same probe).
- The LLVM backend writes code clang refuses for an enum's `tag` and for a
  field of a struct literal (`backend_enum_tag`,
  `backend_struct_literal_field`). Not a wrong answer: the program does not
  build.

`docs/known_issues.md` lists all four.

## Tests

- `tests/shared_memory_coherence.rs` (14): a race on one buffer is a warning
  naming the buffer's line and both access lines, not an error; a barrier
  between them; a copy and an offset of the handle (same buffer); two buffers
  (no hazard); a handle that differs after an `if`, a `for` and a `while`
  (may be any buffer); the in-place update of the NTT kernels (one warning,
  no error); a read and write on one line (no hazard); a read inside a
  stored value (refused, as with a `let`); a `let` inside a block
  shadowing a handle (the outer one is back after the block); a race on a
  `ptr` parameter (still an error), also beside an untracked shared write;
  and the four fused NTT kernels compiled to PTX with the warning.
- `tests/checker_types_operations_by_the_rule.rs` (4): `f64_from_bits` of a
  `U32` plus a `U64` through calls, array elements and struct fields, built
  and run (exit 7 only with the rule's bits); the `f32_from_bits` twins
  refused naming `U64`; a `U32` (and a `U16`) beside a literal it can hold
  keeping its type; an enum's `tag` and a struct-literal field (checker
  only, see above); a shuffle in a kernel.
- `tests/cpu_emitter_kernel_refusal.rs` (2): the refusal, no file written,
  and a host-only control whose Rust compiles. `tests/cpu_emitter_output_compiles.rs`,
  `tests/emit_cpu_claims_no_simd.rs` and `tests/backends_refuse_empty_artifacts.rs`
  count host-only programs now that kernel programs are refused;
  `tests/shared_memory_surface.rs` checks the false "redundant" warning is gone.
- Six more tests sent a kernel to `--emit-cpu` (found by the suites, below):
  `tests/ptx_bf16.rs`, `tests/ptx_e4m3.rs`, `tests/ptx_builtin_arity.rs`,
  `tests/zero_drift_grid_sum.rs`, `tests/zero_drift_scatter.rs` and
  `tests/test_high_priority_features.rs`. Each now expects the kernel refusal,
  and the first five also send the same form in a host `fn`, which still gets
  its own refusal (a `GlobalMemory<BF16>` or `GlobalMemory<E4M3>` parameter,
  `store` in its three forms, `drift_add_to`, `drift_finish`, `drift_close`).

## Sweep: every tracked program, before and after

`scripts/sweep.sh` compiled each of the 545 `.ysu` files tracked at 7b96d76
with 7b96d76's compiler and this one, four ways (`--emit-guarantees`,
`--emit-llvm`, `--emit-llvm -g`, `--emit-ptx --no-autotune`), each in a
fresh folder with the pinned profile and the GPU hidden; `scripts/sweep_timing.sh`
masked the prover's printed time and compared the certificates.

Run 2026-12-20 13:48:58 to 13:49:18, no game running. 537 programs gave the
same exit code, output and log all four ways, 61 of them once the prover's
time is masked; their certificates are the same byte for byte
(`results.csv`, `counts.txt`, `timing_masked.csv`). No program is newly
refused or newly accepted. The other 8 gave the same exit codes and the same
output files all four ways; only warning lines differ (`differences.txt`):

| Program | false "redundant barrier" warnings gone | "possible hazard" warnings added |
| --- | --- | --- |
| `python/y_lang/exact/exact_decode_attention.ysu` | 2 | 0 |
| `tests/exact_decode_attention.ysu` | 2 | 0 |
| `tests/smem_roundtrip.ysu` | 1 | 0 |
| `tests/v4_lane_copy_assigned.ysu` | 1 | 0 |
| `tests/bn254_ntt4_fused.ysu` | 5 | 4 |
| `tests/bn254_ntt4_fused_high2.ysu` | 2 | 1 |
| `tests/bn254_ntt4_fused_high3.ysu` | 3 | 2 |
| `tests/bn254_ntt4_fused_high4.ysu` | 4 | 3 |

The NTT warnings are the in-place updates described above. With the draft
(hazards refused), the four NTT kernels were refused all four ways; that
sweep (2026-12-20 04:01) is not kept, as its compiler is not the one
committed.

## Deliberate breaks

`scripts/breaks.py` breaks one piece of the change at a time and runs the
eight test files it touches (debug build, GPU hidden, 30 minutes each). The
six test files the suites found later (below) are not among them.

31 breaks, each built; 29 caught (`results.json`, `log.txt`; 325 s in
all, 2026-12-20, no game running). Before them the unbroken tree passed all 49
tests of the eight files (`control.txt`).

| Break | What it does | Caught by |
| --- | --- | --- |
| C1 | cpu: a kernel is not refused (the old path emits it) | `gpu_kernel_is_refused_without_writing_a_host_blob`, `no_emitted_blob_is_invalid_rust` and 1 more |
| C2 | cpu: the refusal is recorded but the program is still emitted | **not caught** (below) |
| R1 | rule: a call operand has no rule type | `a_narrower_conversion_of_the_same_operations_is_refused_by_the_checker`, `a_shuffle_has_its_sources_type_in_an_operation` and 1 more |
| R2 | rule: an element operand has no rule type | `a_narrower_conversion_of_the_same_operations_is_refused_by_the_checker`, `an_operation_on_calls_elements_and_fields_has_the_rules_type` |
| R3 | rule: a field operand has no rule type | `a_narrower_conversion_of_the_same_operations_is_refused_by_the_checker`, `an_enum_tag_and_a_literal_field_have_their_types_in_an_operation` and 1 more |
| R4 | known type: an array element has none | `a_narrower_conversion_of_the_same_operations_is_refused_by_the_checker`, `an_operation_on_calls_elements_and_fields_has_the_rules_type` |
| R5 | known type: a struct field has none | `a_narrower_conversion_of_the_same_operations_is_refused_by_the_checker`, `an_enum_tag_and_a_literal_field_have_their_types_in_an_operation` and 1 more |
| R6 | known type: shfl_sync_idx has none | `a_shuffle_has_its_sources_type_in_an_operation` |
| R7 | rule: an operation's result is its left operand's type again | `a_narrower_conversion_of_the_same_operations_is_refused_by_the_checker`, `a_shuffle_has_its_sources_type_in_an_operation` and 2 more |
| R8 | rule: a literal operand is typed on its own (rule 2 lost) | `a_narrower_conversion_of_the_same_operations_is_refused_by_the_checker` |
| R9 | rule: integer operands are matched by the old helper again | **not caught** (below) |
| R10 | known type: an enum's tag has none | `an_enum_tag_and_a_literal_field_have_their_types_in_an_operation` |
| R11 | known type: a struct literal has none | `an_enum_tag_and_a_literal_field_have_their_types_in_an_operation` |
| H1 | barrier: shared_store_v4 is not a write | `a_handle_reassigned_in_a_loop_is_treated_as_may_alias`, `a_shadowing_let_ends_with_its_block` and 7 more |
| H2 | barrier: shared_load_v4 is not a read | `a_handle_reassigned_in_a_loop_is_treated_as_may_alias`, `a_shadowing_let_ends_with_its_block` and 6 more |
| H3 | barrier: a let does not bind a handle | `a_shadowing_let_ends_with_its_block`, `aliases_keep_the_shared_allocation_identity` and 3 more |
| H4 | barrier: a name is never a known handle | `a_shadowing_let_ends_with_its_block`, `aliases_keep_the_shared_allocation_identity` and 3 more |
| H5 | barrier: a handle plus an offset is untracked | `an_offset_from_a_handle_is_the_same_allocation` |
| H6 | barrier: every allocation is one buffer | `a_handle_reassigned_in_a_loop_is_treated_as_may_alias`, `a_shadowing_let_ends_with_its_block` and 5 more |
| H7 | barrier: an if keeps the else side's handles | `branch_dependent_aliases_are_treated_as_may_alias` |
| H8 | barrier: a for loop keeps its body's handles | `a_handle_reassigned_in_a_loop_is_treated_as_may_alias` |
| H9 | barrier: a while loop keeps its body's handles | `a_handle_reassigned_in_a_loop_is_treated_as_may_alias` |
| H10 | barrier: a disagreeing join keeps one side | `a_handle_reassigned_in_a_loop_is_treated_as_may_alias`, `branch_dependent_aliases_are_treated_as_may_alias` |
| H11 | barrier: a raw-buffer hazard is refused (the first version) | `a_handle_reassigned_in_a_loop_is_treated_as_may_alias`, `a_shadowing_let_ends_with_its_block` and 6 more |
| H12 | barrier: a raw-buffer hazard is dropped | `a_handle_reassigned_in_a_loop_is_treated_as_may_alias`, `a_shadowing_let_ends_with_its_block` and 6 more |
| H13 | barrier: a raw-buffer hazard is printed but not listed | `a_handle_reassigned_in_a_loop_is_treated_as_may_alias`, `a_shadowing_let_ends_with_its_block` and 5 more |
| H14 | barrier: the same buffer's write is not preferred | `a_typed_hazard_beside_an_untracked_write_stays_an_error` |
| H15 | barrier: an untracked handle meets nothing | `a_handle_reassigned_in_a_loop_is_treated_as_may_alias`, `branch_dependent_aliases_are_treated_as_may_alias` |
| H16 | barrier: a write on the read's own line can be chosen (and then hides the hazard) | `a_read_and_write_on_one_line_are_not_a_hazard` |
| H18 | barrier: a three-argument store's value is not read (as before) | `a_read_inside_a_stored_value_is_seen` |
| H17 | barrier: a block's lets leak out of it | `a_shadowing_let_ends_with_its_block` |

The two not caught cannot change anything a program or a caller sees:

- **C2**: every caller of the CPU emitter (`src/main.rs` and
  `y_interpret_kernel`) checks its errors before using its output, so the
  early return after the refusal only saves work.
- **R9**: the old compatibility helper already accepts any two of the eight
  integer types, and a `usize` does not reach it as an integer
  (`let a: usize = 3;` is refused; a `usize` parameter beside a `U32` was
  accepted by both compilers, probe `rule_usize`). A compiler built with R9
  by hand (before change 4) gave the same results as the compiler it was
  built from on three such programs.

Two earlier runs are kept. `run1/` (31 breaks, the tests as first written)
was stopped by the end of a session while H15 was in place; H15's text was
put back by hand, every break's text was then found once in the tree and a
fresh build was byte for byte the compiler of the sweep, and H15 to H17 were
run after. It missed C2, R9, R10, R11, R12, H16 and H17: tests were added for
the enum `tag`, the struct-literal field and the shadowing `let`, and R12's
branch (`self`) was removed as it can never apply. `run2/` (30 breaks)
missed C2, R9 and H16: H16's test never saw its read, because a
three-argument `store` did not read its value, which led to change 4 and
its break H18.

## Suites

The suites of the build instructions except the zk one (from Stage 6 on it
runs once, after the last stage; the user said to leave it for now):
`scripts/suites.sh`, with `Y_REQUIRE_LEAN=1` and `Y_REQUIRE_GAPPA=1`, the
GPU visible and the new files marked with `git add -N` first, in a git
worktree of 7b96d76 holding only this change (its `proofs/lean/.lake` a
symbolic link to the main checkout's built Mathlib), 2026-12-20 13:56:13 to
14:35:33, no game running, nothing measured meanwhile (`raw/suites/`):

- cargo test: 1627 passed, 7 failed, 30 ignored;
- `cargo test -p y-gpu`: 8 passed, 1 ignored;
- python/tests: 268 OK; python/y_lang/tests: 204 OK.

One failure was `generated_files_are_ignored`, as in the earlier records:
git will not check a path beyond a symbolic link, and the worktree's
`proofs/lean/.lake` is one. With the link moved aside it passed 2 of 2,
twice (`generated_files_rerun.txt`).

The other six were tests that sent a GPU kernel to `--emit-cpu` and expected
what the emitter said about the kernel's body, which change 1 now refuses
before reading it (`cargo_test_failures.txt`):
`backends_without_the_conversion_refuse_it` in `tests/ptx_bf16.rs` and in
`tests/ptx_e4m3.rs`, `the_host_backend_refuses_store_instead_of_crashing`
in `tests/ptx_builtin_arity.rs`,
`what_would_make_the_total_depend_on_the_launch_is_refused` in
`tests/zero_drift_grid_sum.rs`,
`what_would_make_a_total_wrong_or_launch_dependent_is_refused` in
`tests/zero_drift_scatter.rs`, and `test_cpu_interpreter_mode` in
`tests/test_high_priority_features.rs`, which checked that the kernel came
out as `pub unsafe fn vector_add`: the output change 1 removes. Every one of
these programs was still refused (exit 1). The draft had updated three such
tests and missed these six. Each now expects the kernel refusal; the five
that checked a message about the body also send the same form in a host
`fn`, which still gets that message (see Tests); the sixth, renamed
`test_cpu_interpreter_mode_refuses_a_kernel`, checks the refusal and that
nothing is emitted.

No compiler source changed after the suites. The six files then passed, 43
tests, 2026-12-20 14:38:52 to 14:39:51 (`six_tests_rerun.txt`), so every
test has passed on the final code. The ignored tests are those of the
earlier records. After the suites only the six tests, this section, the
last bullet of Tests, the note under Deliberate breaks, line 4,
`raw/suites/`, `SHA256` and the `--emit-cpu` row of `docs/known_issues.md`
were written.

## Files

- `raw/sweep/`: `results.csv` (per program and way: same, same refusal or
  DIFFERENT), `counts.txt`, `timing_masked.csv`, `when`, and
  `differences.txt` (for each program that differs: each way's exit codes,
  whether the outputs are the same, and the log lines only one compiler
  printed).
- `raw/breaks/`: `results.json`, `log.txt`, `control.txt` (the unbroken
  run; the tree's path is written `TREE`), and the earlier runs `run1/` and
  `run2/`.
- `raw/probes/`: the probe programs and `results.txt` (`scripts/probes.sh`).
- `raw/suites/`: `when`, each suite's result lines, the cargo failures'
  first lines (`cargo_test_failures.txt`) and the two reruns
  (`generated_files_rerun.txt`, `six_tests_rerun.txt`).
- `scripts/`: the sweep, the breaks, the probes, the suites and the pinned
  profile. `SHA256` lists every file.

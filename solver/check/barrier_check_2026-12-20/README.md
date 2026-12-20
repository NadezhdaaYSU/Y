# Barrier check and LLVM value fields, 2026-12-20

The four problems found while finishing 0486ebb and listed then in
`docs/known_issues.md`, fixed on top of 0486ebb. All four are older than
7b96d76 (the record `solver/check/checker_fixes_2026-12-20/` reproduced them
with its compiler).

1. **The barrier check did not follow `GlobalMemory<T>` or `SharedMemory<T>`
   values or `SharedMemory::alloc` results.** The checker types them
   `Unknown`, and the check followed only parameters typed `ptr`, `[T; N]` or
   `SmemLayout` and `shared_alloc_u32` handles, so no race on them was reported.
2. **In a loop, the accesses after a barrier were not compared with the next
   pass's accesses before it.** The check walked a kernel once from top to
   bottom, ending a segment at each barrier. So a loop that reads, waits and
   writes (`raw/probes/unseen_loop_wrap_race.ysu`) had its race missed, and a
   barrier on one side of an `if` ended the segment for both sides.
3. **A barrier after reads only was called "redundant",** although it orders
   those reads before the writes after it (the same probe got that warning).
4. **The LLVM backend wrote IR clang refused** for an enum's `tag` (an enum with
   no payload is stored as its `i32` tag, but `e.tag` was a `getelementptr` into
   `%E`, a type never defined) and for a field of a struct literal
   (`P { lo: 9, hi: 2 }.lo` took the address of a value that has none). While
   fixing it, two more forms of the same kind turned up, both failing the same
   way with 0486ebb's compiler: a field of a call's result (`mk().lo`) and a
   field of a call returning a reference (`mkr(&p).lo`, where the reference was
   loaded once more, as if the call were a variable holding it). The type
   checker accepted all of them.

## What changed

### The barrier check (`src/type_checker/coherence.rs`)

The old code (about 380 lines in `src/type_checker.rs`) is replaced by a module
of its own.

- **Control flow.** At each point the check knows the accesses made since the
  last barrier on some path. The two sides of an `if` are joined; a `match`
  joins its arms; a loop is walked again from the join of its entry and the end
  of its body until that join stops growing, so the accesses after its last
  barrier meet the next pass's accesses before its first one; the states at a
  `break` reach the end of the loop; a `return` ends its path, and statements
  no path reaches are skipped. A kernel whose loops have not settled after 64
  passes would be refused rather than half checked; this cannot happen (every
  set only grows and is finite) and no test reaches it.
- **What it follows.** A `GlobalMemory<T>` or `SharedMemory<T>` parameter, a
  `SharedMemory::alloc` result, a local declared as one of these with no value
  the check can name (a buffer of its own), and copies and offsets of any of
  them, also of a typed parameter (`let p: ptr = X` is `X`). A buffer chosen by
  a branch is either buffer; a `shared_alloc_u32` handle chosen by a branch may
  be any shared buffer, as before. A `for` loop's variable hides a buffer of its
  name, as a `let` does.
- **What is a write.** `store`, `store_v4`, `st_global_v4_f32`,
  `GlobalMemory::store_v4`, `GlobalMemory::st_v4`, `BlockTile::store`,
  `tile_store`, `block_tile_store`, the four block-pointer stores, `atomic_add`
  and `atomic_max` write their first argument; `cp_async` its second (its
  destination); `shared_store_v4` its handle; `x[i] = v` and `x[i] += v` write
  `x` (`+=` was a read only). Every other argument, and every argument of any
  other call, is read (`load` and `ldmatrix` read all their arguments; only the
  first was looked at).
- **Pairs.** A read and a write of buffers that can be the same, on different
  lines, with no barrier between them on some path. Two writes are not paired
  (as before). `membar` counts as a barrier: it lowers to `bar.sync 0`.
- **Messages.** The pairs are split into groups that share an access (every
  read and write of one in-place update is one group), and each group gives one
  message naming one pair, chosen in a fixed order (a refused pair first, then
  the earliest read with a write to its own buffer, then the earliest write),
  and how many more pairs there are on which lines. A race on a typed parameter
  is refused, as before. A race on any other buffer is a warning: the check is
  per buffer, not per address, and cannot see that each thread touches only its
  own elements; for global memory the warning adds that a barrier orders only
  the threads of one block. Warnings are printed and kept in
  `TypeChecker::warnings`.
- **Redundant barriers.** A barrier is called redundant only when no write is
  open at it (a write before it may be ordered before a write after it, which
  the check does not pair) and, with that barrier taken away, no access open at
  it meets an access after it.

### The LLVM backend (`src/llvm_emitter.rs`)

- `e.tag` of an enum with no payload is the variable's slot (its `i32`).
- A field of a value that is in no variable (a struct literal, a call returning
  a struct or an enum by value, or a field of one) is read with `extractvalue`
  from the value (`aggregate_value_type`, `emit_field_of_value`); the `tag` of
  such an enum value is the value itself (no payload) or element 0.
- A field of a call returning `&S` or `&mut S` uses the call's value as the
  address (`reference_call_type`), for struct fields, nested fields, `tag` and a
  payload read `.data.V._N`.
- An enum payload read from a value that is in no variable (`mkf().data.X._0`)
  has no address and is refused by name: "`._0` of a value that is not in a
  variable cannot be read; bind the value to a `let` first". The same read
  through a `let` runs, as before.

The CPU JIT compiles the same IR, so it gets the same fixes. `--emit-cpu`
already refuses struct literals and enums by name.

## Decisions

- **Newly followed buffers warn, not refuse.** The check cannot tell a race
  from threads that each read and rewrite their own elements, which is what the
  newly warned tracked kernels do (below), and no kernel declares its launch
  shape (`@launch_bounds` holds only a maximum thread count), so "each thread
  touches its own element" cannot be proved per address here. Typed parameters
  keep their refusal; it now also applies through loops, branches, copies,
  compound assignments and the stores that were not counted as writes. Two
  probes that the old compiler accepted are now refused this way
  (`compound_assign_race`, `typed_loop_wrap_race`); no tracked program is.
- **Naming a typed parameter is still a read of it** (as before), so a copy
  `let p: ptr = X` adds a read of `X` on its own line. This over-approximates
  (copying a pointer reads no memory) and is kept so that nothing refused
  before is accepted now.
- **A barrier inside an expression is not taken as one** (a `match` arm body is
  an expression; barriers are statements). Missing a barrier can only add
  warnings.
- **One guard removed.** A guard keeping calls that return a reference out of
  the `extractvalue` path could not be reached (`infer_struct_type` gives such
  a call `ptr`, never a struct): break L8 changed nothing, so it was removed and
  a comment says why.

## Open limits (also in `docs/known_issues.md`)

Two writes of one buffer are never paired; a read and a write on one line are
not paired; for global memory, other blocks are not modelled; a call the check
does not know (a Y function, `vec_add_v4`, `rmsnorm_*`, `drift_*`) reads its
arguments and writes none; a buffer reached in any other way than by name, copy
or offset (a struct field, an address built from an integer) is not followed;
`pipe.wait` is not a barrier; every loop is taken to run any number of times,
so a loop that runs once can be warned about. On the LLVM backend an enum
payload read from a value in no variable is refused (bind it to a `let`).

## Tests

- `tests/barrier_check_follows_buffers.rs` (17, new): a `GlobalMemory` race
  (with `store`, and a barrier twin); a copy of a global buffer and another
  buffer; a buffer chosen by a branch and one declared with no value; a
  `SharedMemory` parameter, an allocation, a copy, two allocations and a
  barrier; `cp_async`'s destination read by `ldmatrix`; a write in a `match`
  arm; the loop wrap-around in a `for` and a `while` (no "redundant" warning;
  quiet with a second barrier); a barrier on one side of an `if`; `break`
  before the barrier and a write on a path that returns; accesses after a
  `return` and a loop variable named like a parameter; the redundant rule
  (reads, a barrier, a write is quiet and races without the barrier; a last
  barrier after reads and a barrier between reads are redundant; a barrier
  after a write never is; the second of two barriers is); each storing
  built-in writes its first argument and a stored value is read; `x[i] += v`
  is a write (refused on a `[T; N]` parameter); one message per group, with
  the pair named being the earliest read's; a copy of a typed parameter; a
  typed race around a loop refused; and the compiler printing the warning and
  writing the PTX, with a twin that prints none.
- `tests/llvm_fields_of_values.rs` (2, new): 15 forms (a variable's tag for
  enums with and without payload, a tag through `&E`, nested and plain fields
  of struct literals, fields of calls by value and by reference, tags of calls,
  a payload through a call returning a reference) natively at -O0 and -O2 and
  under `--jit`, each value and the exit status worked out by hand; the payload
  read from a value refused by name on both host paths, and its `let` twin
  running.
- `tests/checker_types_operations_by_the_rule.rs`: the tag and literal-field
  test, checked only at the checker before (the backend could not build
  them), now builds and runs `f64_from_bits(e.tag + w)` and
  `f64_from_bits(P { lo: 1, hi: 2 }.lo + w)` and gets the rule's bits.

`raw/old_code_tests/results.txt`: these files built against 0486ebb's sources
(only the tests copied in): all 17 + 2 new tests and the changed one fail, and
the 14 + 4 + 3 older tests in these files pass.

## The sweep (`raw/sweep/`)

Every `.ysu` file tracked at 0486ebb (561, `programs.txt`), compiled by
0486ebb's release compiler (SHA-256 `4e2be845...d3ddc590`) and by this one
(`024602a2...6aeb9ff`) four ways each (`--emit-guarantees`, `--emit-llvm`,
`--emit-llvm -g`, `--emit-ptx --no-autotune`), each from a fresh folder with the
pinned profile (`scripts/profile`), 2026-12-20 15:27:45 to 15:28:07, Sober
(Roblox) running, Steam not (compiling only). `counts.txt` before the prover's
time is masked; after it (`timing_masked.csv`) 14 programs differ, none in an
exit code (`differences.txt`):

- `python/examples/kernels/flash_attention.ysu` (refused by both, as before,
  for other reasons): three warnings, lines 40 to 42: `cp_async` writes
  `smem_Q`, `smem_K`, `smem_V` (lines 34 to 36) and `ldmatrix` reads them with
  only `pipe.wait` between.
- `tests/bn254_fr_mul.ysu` (`T`, line 50), `tests/bn254_ntt_stage.ysu` (`X`,
  line 536) and `tests/bn254_ntt4_stage.ysu` (`X`, line 1910): one global
  warning each, all on block-pointer loads and stores of the thread's own row
  (`tid`, `i0`), which a per-buffer check cannot tell from a race.
- The four fused NTT kernels: the same number of warnings (one per in-place
  update), each now naming the update's first read and how many more pairs.
- `tests/test_drift.ysu` (refused by both): the redundant-barrier warning's new
  wording, at the same line.
- Five probes of the record `checker_fixes_2026-12-20`: the global, loop and
  `SharedMemory::alloc` races now warn (the loop one loses its false
  "redundant"), and the two backend probes' `--emit-llvm` output is now valid
  (they build and run, `raw/probes/results.txt`).

## Probes (`raw/probes/`)

13 programs, each compiled (and a host program run) with both compilers by
`scripts/probes.sh`, the GPU hidden; `results.txt`. With 0486ebb's compiler the
five host programs fail in clang (`payload_from_value` too) and the kernels get
no hazard; with this one the host programs run with the right values
(`value_fields` prints 2027512, `reference_call_fields` 97203, the two backend
probes exit 1 and 9), `payload_from_value` is refused by name, the newly
followed races warn, the one-sided barrier warns, the reads-barrier-write
program loses its false "redundant", and the two typed races
(`compound_assign_race`, `typed_loop_wrap_race`) are refused.

## Deliberate breaks (`raw/breaks/`, `scripts/breaks.py`)

Each break changes the source, runs the five test files above with the GPU
hidden and a 30-minute limit, and puts the text back. Run 1 (43 breaks, 3.6 to
4.9 s each): 40 caught. F9 (a copy of a typed parameter not followed) and M2
(the message names the earliest write's pair) were gaps: no test copied a typed
parameter or had a group whose two orders name different pairs. Two tests were
added (`a_copy_of_a_typed_parameter_is_the_parameter`, and a second case in
`one_message_for_each_group_of_accesses_that_meet`), and run 2 caught both. L8
changed nothing a program can see (above) and its guard was removed. So 42
breaks, all caught.

## Suites

The suites of the build instructions except the zk one (it runs once, after
the last stage; the user said to leave it for now): `scripts/suites.sh`, with
`Y_REQUIRE_LEAN=1` and `Y_REQUIRE_GAPPA=1`, the GPU visible and the new files
marked with `git add -N` first, in a git worktree of 0486ebb holding only this
change (its `proofs/lean/.lake` a symbolic link to the main checkout's built
Mathlib), 2026-12-20 15:29:58 to 16:09:12, Sober (Roblox) running at the
start and closed during `cargo test`, Steam not, nothing measured meanwhile
(`raw/suites/`):

- cargo test: 1649 passed, 4 failed, 30 ignored;
- `cargo test -p y-gpu`: 8 passed, 1 ignored;
- python/tests: 268 OK; python/y_lang/tests: 204 OK.

The failures (`cargo_test_failures.txt`) were not about this change. Three
were the Gappa tests of `tests/error_bound.rs`: Gappa was not on the `PATH`
of this run, and `Y_REQUIRE_GAPPA=1` makes that a failure, not a skip. The
fourth was `generated_files_are_ignored`, as in the earlier records: git will
not check a path beyond a symbolic link, and the worktree's
`proofs/lean/.lake` is one. Then, with no source changed, `tests/error_bound.rs`
with Gappa on the `PATH` (and both variables set) passed 14 with 1 ignored (its
child-process test), and `tests/generated_files_are_ignored.rs` with the link
moved aside passed 2 of 2 (`reruns.txt`), so every test has passed on the final
code. The ignored tests are those of the earlier records.

## Files

`scripts/`: `sweep.sh`, `sweep_one.sh`, `sweep_timing.sh`, `differences.sh`
(this copy selects programs by `grep DIFFERENT` in `timing_masked.csv`; the
previous record's dropped a program with a `same_but_time` way, which happened
to drop none), `profile`, `probes.sh`, `breaks.py`, `suites.sh`. `SHA256` lists
every file here but itself.

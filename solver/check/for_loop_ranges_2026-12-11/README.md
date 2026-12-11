# A `for` loop's range, and index proofs from a range no value lies in (2026-12-11)

A change to Y, not to the solver. Every one of the repository's 292 `.ysu` programs, the
solver's among them, compiles to the same guarantees table and the same LLVM module (or the
same refusal) as with 9f1749b.

## What was wrong

The type checker gave a `for` loop's variable the range `start..end - 1` of the header
values as written, and an index proved from that range was emitted with no run-time check.
That range holds only when each step is positive, `i + step` does not wrap, and the values
are read as the loop reads them: every backend converts each header value to the loop's
`I32` (a `U32` of 2^31 or more reads as negative, a wider value is cut to its low 32 bits).
The z3 model of the loop already did that (`smt_loop_bound`); the range did not.

Each of these read outside its array with no check, and its index fact said `proved`
(`raw/probes/`, both compilers' output in `raw/probes.txt`):

| program | what ran (9f1749b) | now |
| --- | --- | --- |
| `neg_step_array`: `@unsafe`, `for i in 0..5 step k`, `k = -1`, eight elements | read v[-1], v[-2], v[-3] (the native build and `--jit`) | stops: index -1 |
| `neg_step_vec`: the same over a `@min_len(8)` vector | read v[-1], v[-2], v[-3] | stops: index -1 |
| `wrap_step`: `@unsafe`, `for i in 7..8 step 2147483641` | `i` went 7, -2147483648, -7 | stops: index -2147483648 |
| `u32_start_checked`: `let st: U32 = 3000000000; @invariant(true) for i in st..8`, checked code | `i` ran from -1294967296 | refused: possible negative index (-1294967296) |
| `u32_start_unsafe`: the same in `@unsafe` code | `i` ran from -1294967296 | refused, the same |
| `i64_start_unsafe`: `@unsafe`, an `I64` start of 6442450949 (low bits -2147483643) | read v[-2147483643], v[-2147483642] | refused: possible negative index |
| `i64_end_unsafe`: `@unsafe`, `for i in 0..en`, `en: I64 = 0 - 8589934587` (low bits 5), `v[i + 6]` | read v[8], v[9], v[10], exit 0 | stops: index 8 |
| `unverified_step`: checked code whose loop proof cannot be modelled, `step k`, `k = -1`, under `Y_ALLOW_UNVERIFIED_INVARIANTS=1` | read v[-1], v[-2] (the invariant marked NOT verified, the index proved) | refused: no provable bounds |

In checked code the step was safe: the invariant's proof requires a positive step that does
not wrap, and refuses the program otherwise. `@unsafe` code has no such proof, and an
`@invariant` there is not checked. The `U32` case was wrong in checked code too: its range
[3000000000, 7] holds no value, so the facts of the invariant's proof contradicted each other
and z3 accepted `@invariant(true)` for an empty reason. The empty-proof warning of 9f1749b
fired on that loop and said the code never runs; it ran.

How it was found: while extending the empty-proof check (9f1749b) to index proofs, by
asking which loop shapes give a range that holds no value, and then which give a range that
is wrong.

## What the compiler does now

- Each header value is read as the loop reads it (`loop_header_i32`, the interval twin of
  `smt_loop_bound`): a value inside `I32` as itself, a `U32` of 2^31 or more as its negative,
  anything else as any `I32`.
- `i`'s upper bound is `end - 1` (the loop runs while `i < end`). Its lower bound is `start`
  only where the invariant's proof requires the step rule (checked code, an `@invariant`,
  and no `Y_ALLOW_UNVERIFIED_INVARIANTS`) or the step's range shows it: at least 1, and
  `end - 1 + step` within `I32`. Otherwise `i` has no range: an index from it is refused in
  checked code and checked when the program runs in `@unsafe` code.
- An index whose range holds no value, or one of whose names has such a range, is not
  proved: its fact is `empty`, a warning names it, and it keeps its run-time check (on a
  line that, if every range is right, never runs). This covers array, vector and
  shared-memory tile indexes. The vector facts take a range that holds no value as no range,
  so a store into an `@elems` vector from one is checked when the program runs; so is a
  `@bounds` `let` whose initializer has one (it was `checked`).

Before, inside `for i in 20..2`: `v[i]` proved from [20, 1], `v[i * 0]` proved from [0, 0]
(the product of a range no value lies in), `w[i]` and `w[e[i]]` proved, `e[0] = i` "proved
inside @elems", `@bounds(0, 7) let c = i` checked from [20, 1], all with no check
(`dead_loop_body`, `dead_for`, `dead_tile`).

Which backends this reaches: only the LLVM backend and the JIT lower a local array or
vector. PTX has no local arrays, `--emit-cpu` cannot lower a zero-filled one
("`ZeroInit` cannot be lowered"), `--emit-native` refuses loops over them, no backend
accepts a shared-memory tile (`tests/shared_memory_surface.rs`), and a kernel cannot be
`@unsafe`, so its loops always carry a checked proof. The rule is in the type checker, which
every backend reads (`SAFE_INDICES`, `VEC_PROVED`).

## The repository's programs

`scripts/sweep_one.sh`, run on every tracked `.ysu` file (292) with 9f1749b's compiler and
this one, from a fresh folder holding a pinned profile (`scripts/profile.txt`, so nothing is
probed or timed on the GPU): `--emit-guarantees` and `--emit-llvm`, each exit code and the
sha256 of the table, the module and the messages (`raw/sweep/sweep.csv`; started and ended
in `raw/sweep/when`). 548 tables and 430 modules came out; **0 of 292 programs differ** in
any of them, the solver's cdcl, bvblast and lrat_check included. As a control, the same
script on `dead_for.ysu` and `neg_step_array.ysu` shows both differ, in table and module
(`raw/sweep/control.csv`).

## Tests

`tests/for_loop_ranges.rs` (5) and two new tests in `tests/empty_proofs.rs`; every case is
set next to the same loop whose range holds, which must still be proved and run:

- `a_negative_step_in_unsafe_code_keeps_the_check`: `step k`, `k = -1`, over an array
  (native build and `--jit`) and a `@min_len` vector, with an unchecked `@invariant`, and
  with `@bounds(-1, 4)` on `k`: each `run-time` and stops at index -1; `@bounds(1, 4)` on
  `k` proves the index and the walk prints 15.
- `a_step_that_wraps_keeps_the_check`: `7..8 step 2147483641` stops at -2147483648;
  `step 2147483640` (no wrap, the boundary) and `step 2` are proved and run.
- `a_bound_is_read_as_the_loop_reads_it`: the `U32` start in checked and `@unsafe` code and
  the `I64` start are refused, each naming the least index; the same loops from 6 are proved
  and print 67.
- `an_end_bound_is_read_as_the_loop_reads_it`: the `I64` end is `run-time` and stops at
  index 8; an end of 2 is proved.
- `an_unproved_loop_lends_no_range`: under `Y_ALLOW_UNVERIFIED_INVARIANTS` the step back is
  refused and `step 1` is proved and runs; without the variable the program is refused.
- `an_index_from_a_range_no_value_lies_in_keeps_its_check`: over `20..2`, `v[i]`, `w[i]`,
  `v[i * 0]`, `w[e[i]]` (and `e[i]`) are `empty` with one warning each, the stores into the
  `@elems` vector and the `@bounds` `let` are `run-time`, and the module holds two array
  checks, the vector check of `w[i]`'s line and the `@bounds` check of `c`'s line; it runs
  and prints 0. Over `2..8` all are proved or checked, the module has none of those checks,
  and it prints 27.
- `a_tile_index_from_a_range_no_value_lies_in_is_empty`: `T[i]` over `20..2` is `empty` with
  a warning, over `2..8` proved.

On 9f1749b's compiler (the same test files in its tree) all 7 new tests fail, each at its
first claim (`proved` where `run-time` or `empty` is expected, or a program that should be
refused compiling), and the 9 older tests of `empty_proofs.rs` pass
(`raw/old_compiler_tests.txt`).

## Deliberate breaks

`scripts/breaks.py`: 29 breaks of the change, one at a time, each running both test files
(release build, 2026-12-11 17:49:41 to 17:56:33, no game running at the start or the end;
E14 again at 17:57, `raw/breaks/e14_again/`). 27 caught, 2 survived, both changing nothing:

| break | what it does | caught by |
| --- | --- | --- |
| L1 | header values not converted to I32 | bound read, end bound |
| L2 | a U32 of 2^31 or more read as any I32, not as its negative | bound read |
| L3 | a value outside I32 kept as written | bound read, end bound |
| L4 | the start not converted | bound read |
| L5 | the end not converted | end bound |
| L6 | the step not converted | **survived** |
| L7 | every loop's step taken as proved (the old rule) | negative step, wraps, unproved loop |
| L8 | an @unsafe loop's unchecked invariant taken as proving the step | negative step |
| L9 | a proof Y_ALLOW_UNVERIFIED_INVARIANTS may skip taken as proving the step | unproved loop |
| L10 | the step's sign read from its largest value | negative step |
| L11 | no wrap check | wraps |
| L12 | the wrap check one too strict | wraps |
| L13 | the wrap check one too lax | wraps |
| E1 | an array index's empty range not looked for | empty index |
| E2 | only names' ranges looked at, not the array index's own | empty index |
| E3 | an array index proved from an empty range | empty index |
| E4 | a tile index's empty range not looked for | tile index |
| E5 | a tile index proved from an empty range | tile index |
| E6 | no name's empty range found | empty index |
| E7 | a vector index proved where a name's range is empty | empty index |
| E8 | a name's empty range given to vector facts as numbers | empty index |
| E9 | an atom's empty range used to bound a form | empty index |
| E10 | empty when any visit was, not every | **survived** |
| E11 | an empty visit not counted | tile index, empty index |
| E12 | a vector index from an empty range reported as checked, not empty | empty index |
| E13 | an array index from an empty range reported as checked, not empty | tile index, empty index |
| E14 | no warning for an array index from an empty range (run again: the first form did not build) | tile index, empty index |
| E15 | a @bounds let from an empty range marked checked | empty index |
| E16 | a @bounds let from an empty range said to exceed it | empty index |

- **L6** (the step not converted): a step whose range leaves `I32` passes the wrap check
  (`end - 1 + step` within `I32`) only when `end` is at most `2^31 - step`, so at most 0.
  For a step in [2^31, 2^32) the loop reads it as `step - 2^32`, and `start + step - 2^32`
  is below `I32` (as `start < end <= 2^31 - step`), so it wraps to `start + step`, which is
  at least `end`: the loop stops after `i = start`. For a larger step `end` would be below
  `I32`, so the loop never runs; a step below 1 fails the check either way. In every case
  `i` stays in [start, end - 1]. The conversion stays, as the loop's own semantics.
- **E10** (empty when any visit was): each item and each statement is type-checked once; an
  index position is seen twice only when one expression is read twice (`v[i] op= x`), under
  the same ranges, so "every visit" and "any visit" agree. The stricter rule stays.

## The suites

Run once on this tree, one after another (`scripts/suites.sh`), with the GPU visible,
2026-12-11 18:01:00 to 18:57:01; no game at the start, Steam running from some time in the
zk suite (it was not running at 18:21:28, and was at 18:43:38) to the end (`raw/suites/when`):
cargo 1511 passed 0 failed, `--features zk` 1769 passed 0 failed, y-gpu 8 passed,
python/tests 268 OK, python/y_lang/tests 199 OK (`raw/suites/results.txt`, the summary lines).

## Files

- `raw/probes/*.ysu`: the programs above. `raw/probes.txt`: each with each compiler, from
  `scripts/probes.sh` (the build's messages, the program's output and exit code, and its
  index, bounds and vector facts).
- `raw/sweep/`: the 292-program comparison.
- `raw/breaks/`: `breaks.json`, `log`, `when_start`, `when_end` (date and whether a game
  was running), and `e14_again/`, the same for E14's second form.
- `raw/old_compiler_tests.txt`: the new test files run on 9f1749b's compiler.
- `raw/suites/`: `when` and `results.txt`, the suites' run.
- `scripts/`: `breaks.py`, `probes.sh`, `sweep_one.sh` (run as `sweep_one.sh <repo> <old Y>
  <new Y> <res dir> <file>`, with `profile` and `work/` beside `<res dir>`), `profile.txt`,
  `suites.sh` (run as `suites.sh <log dir>` from the repository).
- `SHA256`: of every file here.

Machine: Ryzen 9 9950X, 2026-12-11. Nothing here is timed.

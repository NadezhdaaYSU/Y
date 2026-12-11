# A fuzzer for the proofs that remove run-time checks, and what it found (2026-12-11)

A change to Y, not to the solver. Every one of the repository's 303 tracked `.ysu`
programs, the solver's among them, compiles to the same guarantees table and the same LLVM
module (or the same refusal) as with fc9d6b6.

## The fuzzer

`tests/proof_fuzz.rs`. In checked code the type checker proves array, vector and `@bounds`
facts, and the LLVM backend then emits no check for them. A wrong proof is a read or write
outside an array that nothing stops. fc9d6b6 fixed one such fault (a `for` loop's range),
found by hand; this looks for others.

Each random program P is built next to a twin M. M is P with one difference: every index,
every `@bounds` `let`'s initializer, every `@min_len` vector's length, every value stored or
pushed into an `@elems` vector and every argument for a `@bounds` parameter goes through
`y_id_<type>`, a function that returns its argument, and every function of M is `@unsafe`.
The checker cannot see through the function, so nothing of M is proved and M checks all of
these when it runs (the fuzzer reads M's table to make sure: no index of M may be `proved`).
P and M compute the same values, so they must print the same things and stop at the same
check. The verdicts:

- UNSOUND: M stops at a check and P runs on. P left out a check that a run reached with a
  value outside: a proof was wrong.
- DIFFERENT: the outputs or exit codes differ.
- STOPPED ELSEWHERE: both stop, at different checks.
- HARNESS: P stops and M does not, or M did not build, or M has a proved fact. The twin
  should never do this; it is a fault of the fuzzer or of the compiler.

Programs mix checked and `@unsafe` functions; `I32`, `I64`, `U32`, `U8` and `I16` values;
casts; every integer operator (divisors and shift amounts kept where no backend is
undefined); `if`s; `for` loops with any header (a step back, a step that wraps, a bound of
another type); `while` loops; `break`; calls to earlier functions; `@bounds` `let`s and
parameters; arrays; and vectors with `@min_len` and `@elems`. Every loop has a guard that
leaves it after 64 iterations. `main` makes call c when the program gets c arguments, so
each call runs in its own process and a call that stops does not hide the ones after it.
When checked code is refused for an index, the fuzzer masks that statement's array reads
(`x & m`, m + 1 the largest power of two not above the length) and tries again, up to 5
times; any other refusal makes the function `@unsafe`. Many indexes are a variable near
its known range, some of them one past an edge, so many runs reach a check.

`cargo test --test proof_fuzz` runs 120 programs (18 s in a release build); `PF_N`,
`PF_SEED`, `PF_JOBS`, `PF_Y` (another compiler) and `PF_KEEP` (a folder for each finding's
files) set a longer run. Two unit tests check the oracle itself: each kind of difference is named, and the
twin hides every index (every `[` of M is followed by `y_id_` or an array type).

## What it found

Four faults of the LLVM backend (and so of the JIT, which uses it), all fixed here, each
found by a fuzz run and then cut down by hand (`raw/probes/`, both compilers' output in
`raw/probes.txt`):

| program | fc9d6b6 | now |
| --- | --- | --- |
| `narrow_index_strict`: checked code, `a[x]` with `x: U8 = 200` into 256 elements | printed 4194304 natively and a different 14-digit number on each run under `--jit`: LLVM read the `i8` index as signed, element -56, and the index was proved, so nothing checked it | 7 |
| `narrow_index_checked`: `@unsafe`, `a[x]` with `x: U8`, `a[y]` with `y: I16` | clang refused the module: the check compared an `i8` as an `i64` | reads 7 and 8, then stops at index -3 |
| `u32_literal`: `@unsafe`, `(h as U32) + 4294967295` with `h = 1` | 4294967296 when cast or used as an index; the array index stopped the program | 0 |
| `u8_literal_index`: `@unsafe`, `y + 1` with `y: U8 = 255` | printed 256, `y + 1 == 0` false, `a[y + 1]` read element 256 | 0, true, element 0 |
| `fuzz_101997_p`: the fuzzer's program, `v[((p1 ^ 0) * p1)]` with `p1: U8 = 127` | stopped: index 16129 outside a vector of 9 | 3231, as its twin |
| `loop_cast`: `i as I64` of a `for` loop's variable | refused: "cannot name the type of the operand" | 6 |
| `u32_index_stop`: `@unsafe`, `a[u]` with `u: U32 = 3000000000` into 8 elements | stops, naming index -1294967296 | stops, naming index 3000000000, as the vector check already did |

What was wrong, and the fix (`src/llvm_emitter.rs`):

- An 8- or 16-bit index went into `getelementptr` as it was, and LLVM reads every index as
  signed. Now an `i1`, `i8` or `i16` index is widened to 64 bits by its own signedness
  before the check and the address.
- An unsigned operand beside an integer literal was computed in the literal's type, which
  is chosen by its value: `i32`, or `i64` above `i32::MAX`. So `U8 + 1` was a 32-bit sum
  and `U32 + 4294967295` a 64-bit one, cut to the variable's width only where it was stored.
  The type checker and z3 take such a pair in the unsigned type (`smt_operand_types`, and
  a literal outside the type is refused there), and `--emit-cpu` writes
  `u8::wrapping_add`. Now a literal that fits the unsigned operand's type (`U8`, `U16`,
  `U32`) takes that type, and the operator is unsigned (`unsigned_beside_literal`). A shift
  keeps the wider type: `y << 8` is defined in 32 bits and would be poison in 8. A literal
  outside the type and a signed operand keep the old typing.
- The backend did not record a `for` loop variable's Y type, which `as` reads. It records
  `I32`.
- The message of a failed array check extended a 32-bit index as signed. The check was
  right (an unsigned comparison catches a negative `I32` and a large `U32` alike); only the
  name of the index was wrong. It now extends by the index's signedness. Found by run 5
  (below): seed 206272's twin, whose index was a `U32`,
  stopped at -2147483648 where its program, whose index the backend made an `I64`, stopped
  at 2147483648.

None of the four was a proof that was wrong. The first is a read the proof was right
about, made at the wrong address. The second gives wrong values; checked code proves no
index from such arithmetic (`narrow_index_refused`: `a[y + 1]`, `a[y * 2]`, `a[y << 1]` and
`a[(y ^ 0) * y]` with `y: U8` are all refused; `a[y & 255]` is not).

The fuzzer also finds fc9d6b6's `for` loop fault on 9f1749b's compiler (below).

## Found and not fixed

In `docs/known_issues.md` ("Integer arithmetic"):

- An integer divisor of 0, `MIN / -1` and a shift by the width or more are not checked on
  the LLVM backend or the JIT, in checked code too. Each is undefined in LLVM:
  `div_shift_strict` printed 4194304 for `7 / 0` natively, and under `--jit` a different
  14-digit number on each run.
  The fuzzer keeps divisors and shift amounts in the defined range, so it does not test
  this.
- A signed operand beside a literal outside its type (`x + 3000000000`, `x: I32`): LLVM
  computes it in 64 bits (3000000005), PTX in 32 (`add.u32`, `kernel_i32_wide_literal`),
  and `--emit-cpu` writes Rust that does not compile.
- 8- and 16-bit arithmetic differs between backends. PTX refuses a sub-word local but loads
  a sub-word kernel parameter into a 32-bit register and adds in 32 bits with no wrap
  (`kernel_u8_literal`, `kernel_u8_sum`: `ld.param.u8` then `add.u32`; read from the PTX,
  not run). `--emit-cpu` computes `w + 1` with `w: I8` as `i8::wrapping_add` (-128 for 127)
  where z3 and LLVM combine two signed operands in `I32` (128), and `y << 1` as a `u8`
  where LLVM shifts in 32 bits (`narrow_forms`).

The fuzzer reaches only the LLVM backend and the JIT: only they lower local arrays and
vectors, and a kernel cannot be `@unsafe`, so it cannot have a twin.

## Fuzz runs

Seven runs of 10,000 programs each, 12 at a time, under `scripts/campaign.sh` (the
fuzzer's built test binary, `PF_Y` set to the compiler), 2026-12-11, one after another
with nothing else running except where said. Steam was running (`pgrep -x steam`) at the
start and the end of each, and Sober was not; no game was on the GPU. Seeds 100000 to
109999, and 200000 to 209999 for runs 5 and 7. Each run's report, start and end, and
findings are in `raw/campaigns/<run>/` (`log`, `when`, `findings.csv`), with the files of
each finding but the 1,843 twins that did not build (one of those is kept, in run 2).

| run | compiler | seeds | compared | calls | stopped by the same check | proved indexes | findings |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | 9f1749b (before the `for` loop fix) | 100000+ | 4,933 | 9,705 | 4,135 | 89,801 | 1,862: 15 UNSOUND, 4 STOPPED ELSEWHERE, 1,843 twins that did not build |
| 2 | fc9d6b6 | 100000+ | 4,934 | 9,781 | 4,180 | 89,110 | 1,843: twins that did not build |
| 3 | the first three fixes (narrow index, `U32` beside a literal, loop cast) | 100000+ | 9,029 | 35,440 | 15,286 | 350,209 | 1: seed 101997, P stopped at index 16129 and M did not |
| 4 | + the rule for `U8` and `U16` | 100000+ | 9,029 | 35,444 | 15,288 | 350,209 | 0 |
| 5 | the same | 200000+ | 9,088 | 35,893 | 15,926 | 353,246 | 1: seed 206272, P stopped naming index 2147483648, M naming -2147483648 |
| 6 | + the stop message (this commit) | 100000+ | 9,029 | 35,444 | 15,288 | 350,209 | 0 |
| 7 | the same | 200000+ | 9,088 | 35,896 | 15,928 | 353,246 | 0 |

Run 3 was started from `cargo test` at 19:45:20 and ended 19:54:17, before the others; its
compiler, the tree of that moment, was not kept. Runs 1, 2, 4 and 5 used one build of the
fuzzer and runs 6 and 7 another, from the same source. The others ran from 20:24:08 to 20:53:05 (1, 2, 4, 5) and 21:09:03 to
21:26:54 (6, 7).

What the findings of runs 1 and 2 are:

- The 1,843 twins that did not build are the narrow-index fault: built again with fc9d6b6's
  compiler, every one fails in clang with an `i8` (958) or an `i16` (885) used as an `i64`.
  They are the same 1,843 seeds in both runs. Their programs are not compared, so these
  runs see less: about half the programs are compared, against 90% on the fixed compiler.
- 4,048 programs of each of runs 1 and 2 were refused by the loop-cast fault ("cannot name
  the type of the operand of `as I64`" or `as U32`), so they are not compared either.
- The 15 UNSOUND and 4 STOPPED ELSEWHERE of run 1 are fc9d6b6's `for` loop fault: none of
  the 19 seeds is a finding in run 2, and each program has a `for` loop whose step is a
  variable (16 of them) or 2147483647, which wraps (the other 3). In 15, P read outside an
  array or vector with no check (index -1, -2, -3, -12, -2147483643, -2147483647 in M's
  stop), and 4 of those P died of a signal. The files of all 19 are kept.

So on the fixed compiler, 20,000 programs (runs 6 and 7) made 71,340 calls with 703,455
proved indexes in them, 31,216 calls stopping at the same check in program and twin, and no
difference.

## The new tests on fc9d6b6's compiler

`tests/llvm_operand_widths.rs` copied into a checkout of fc9d6b6 and run there: all 5 fail
(`raw/old_compiler_tests.txt`), each with the wrong output above. The fuzzer's unit tests
do not depend on the compiler.

## The repository's programs

`scripts/sweep_one.sh` (the script of `../for_loop_ranges_2026-12-11/`), run on every tracked
`.ysu` file (303) with fc9d6b6's compiler and this one, from a fresh folder holding a
pinned profile (`scripts/profile.txt`, so nothing is probed on the GPU):
`--emit-guarantees` and `--emit-llvm`, each exit code and the sha256 of the table, the
module and the messages (`raw/sweep/sweep.csv`; start and end in `raw/sweep/when`). 562
tables and 442 modules came out; **0 of 303 programs differ** in any of them, the solver's
cdcl, bvblast and lrat_check included. So none of them has a form the fixes change: an 8-
or 16-bit index, a `U8` or `U16` beside a literal (or a `U32` beside one above
`i32::MAX`), `as` on a loop variable, or a checked `U32` array index. As a control, the same script on four probes (`loop_cast`,
`narrow_index_strict`, `u8_literal_index`, `u32_index_stop`) gives a different module for
each and the same table (`raw/sweep/control.csv`): the fixes are in the backend only. The
sweep was run with this commit's compiler, after the last change to the backend.

## Deliberate breaks

`scripts/breaks.py`: 25 breaks, one at a time. Each replaces one piece of source text,
runs `cargo test --release --test llvm_operand_widths --test proof_fuzz` (the fuzzer with
its default 120 programs), and writes the source back. Run 2026-12-11 20:56:42 to 21:09:03;
Steam was running (`pgrep -x steam`) and Sober was not, at the start and the end. The 1,843
twins of run 2 were built again alongside, 20:57:23 to 20:58:23, during W2 and W3, each of
which a width test also caught.
**All 25 caught** (`raw/breaks/breaks.json`). In the table, `narrow_literal`,
`u32_literal`, `narrow_index`, `loop_cast` and `u32_index_stop` are the five tests of
`tests/llvm_operand_widths.rs`.

| break | what it does | caught by |
| --- | --- | --- |
| W1 | the rule off (the old typing) | narrow_literal, u32_literal |
| W2 | the rule taken for signed operands too | narrow_literal, u32_index_stop, fuzz (120 programs) |
| W3 | the pair's operator not read as unsigned | narrow_literal, u32_literal |
| W4 | the result's type not following the rule | narrow_literal, u32_literal |
| W5 | the operands not brought to the rule's type | narrow_literal, u32_literal |
| W6 | no upper limit on the literal | narrow_literal |
| W7 | a negative literal allowed | narrow_literal |
| W8 | shifts taken by the rule | narrow_literal |
| W9 | the rule for 32 bits only (the first fix) | narrow_literal |
| W10 | U16's limit taken as U8's | narrow_literal |
| W11 | the literal on the left not seen | narrow_literal |
| N1 | a narrow index not widened (the old lowering) | narrow_index, narrow_literal, fuzz (120 programs) |
| N2 | a narrow index always sign-extended | narrow_index |
| N3 | a narrow index always zero-extended | narrow_index |
| N4 | only 8-bit indexes widened | narrow_index, fuzz (120 programs) |
| S1 | a 32-bit index named signed (the old message) | u32_index_stop |
| S2 | a 32-bit index named unsigned | u32_index_stop |
| C1 | the loop variable's Y type not recorded | loop_cast, fuzz (120 programs) |
| C2 | the loop variable recorded as U32 | loop_cast, fuzz (120 programs) |
| F1 | M stopping where P does not read as the same | oracle unit test |
| F2 | the twin hides nothing | fuzz (120 programs), twin unit test |
| F3 | an array check's stop not seen as a stop | oracle unit test |
| F4 | any two fact messages taken as the same | oracle unit test |
| F5 | P's line for the strict mark dropped (P and M lines apart) | fuzz (120 programs), twin unit test |
| F6 | the twin leaves a @bounds let's initializer visible | fuzz (120 programs) |

Two earlier runs of the breaks (20:00 to 20:11 and 20:12 to 20:24, their logs not kept)
caught all they had, 23 each; S1 and S2 came with the stop-message fix after them. In the
first, W2 was caught only by the fuzzer: the width test's values came out the same under it
(`w + 1` with `w: I8 = 127` is 128 whether the sum is made in 32 bits, or in 8 bits and
read unsigned). The test then got `w - 128`, -1 in 32 bits and 255 in 8 bits read
unsigned. `z + 40000` (for W10) and `y + -9223372036854775808` (for W7, the one negative
literal the parser makes) were there from the first run. F1, F3 and F4 are caught only by
the unit test of the oracle: on the fixed compiler no fuzz run has an UNSOUND verdict to
lose.

## The suites

`scripts/suites.sh`, once, on this tree with the GPU visible, 2026-12-11 21:27:22 to
22:26:02, after a release build. No game at the start; Sober (Roblox) was running from the
zk suite on, and Steam throughout (`raw/suites/when`). Results in
`raw/suites/results.txt`:

- cargo: 1,518 passed, 1 failed: `zero_drift_scatter`
  `every_launch_shape_gives_the_exact_totals`, Xid 109 CTX SWITCH TIMEOUT at 21:49:04, the
  known flake (one thread scattering a million elements holds the desktop GPU too long). It
  passed in the zk suite.
- zk: 1,776 passed, 1 failed: `f32_simt_gemm`
  `compute_sanitizer_finds_no_invalid_access_and_no_race`, Xid 109 CTX SWITCH TIMEOUT at
  21:57:10 in its child process (the largest GEMM under compute-sanitizer's memcheck; the
  child's own result line, 1 failed, is printed inside the failure). It passed in the cargo
  suite.
- y-gpu 8 passed; python/tests 268 OK; python/y_lang/tests 199 OK.

Each of the two failed tests then passed run alone, 22:26:26 to 22:28:38, with Sober and
Steam running (`raw/suites/reruns.txt`). Neither is code this change touches: both are
GPU kernels, and the change is in the LLVM host backend.

## Files

- `raw/probes/`: the probe programs; `raw/probes.txt`: both compilers' output on each
  (`scripts/probes.sh`).
- `raw/campaigns/`: each fuzz run's report (`log`), its start and end (`when`), and the
  files of each finding.
- `raw/old_compiler_tests.txt`: the new tests on fc9d6b6's compiler.
- `raw/sweep/`: `sweep.csv`, `control.csv`, `when`.
- `raw/breaks/`: `breaks.json`, `breaks.log`, `when`.
- `raw/suites/`: `when`, `results.txt` and `reruns.txt`, the suites' run.
- `scripts/`: `breaks.py` (run as `breaks.py <repo> <out.json>`), `campaign.sh` (one fuzz
  run), `to_record.sh` and `findings.py` (a run's report and findings into `raw/campaigns/`,
  scratch paths replaced by `<scratch>`), `mbuild.sh` (builds a kept twin again, for its
  clang message), `probes.sh`, `sweep_one.sh`, `suites.sh`, `profile.txt`.
- `SHA256`: of every file here.

Machine: Ryzen 9 9950X, 2026-12-11. Nothing here is timed.

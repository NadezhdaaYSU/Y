# Integer division and shift checks on the LLVM backend (2026-12-12)

A change to Y, not to the solver. Of the repository's 365 tracked `.ysu` programs, every
one gives the same guarantees table as with 6e7832f; 226 compile to the same LLVM module,
52 to the same module with the new checks added (and nothing else), and 87 are refused as
before. The solver's `cdcl` builds to the same bytes; `bvblast` gains checks and writes the
same CNF and map.

## The change

On the LLVM backend, and so the JIT, an integer `/` or `%` (and `/=`) by 0, the least value
of a signed type divided by -1, and a `<<` or `>>` by an amount outside 0 to the width - 1
now stop the program with the line:

```text
Y: line 26: division by zero
Y: line 28: -2147483648 / -1 does not fit in 32 bits
Y: line 30: shift amount 33 is outside 0 to 31
```

Each of these is undefined in LLVM (`udiv`, `sdiv`, `urem`, `srem` are undefined behaviour,
`shl`, `lshr`, `ashr` give poison), and until now the program went on with whatever the
optimizer left, in strict code too, and exited 0. No proof used these cases: the z3 model
(`expr_to_smt`) requires every divisor to be other than 0 and not MIN / -1, and the interval
rules give no range to a shift whose amount can reach the width. So only programs that did
something undefined behave differently.

`emit_int_op_guard` (`src/llvm_emitter.rs`) emits, before the operator, a comparison and a
branch to a block that calls a helper that prints the message and exits 1
(`@__y_div_zero`, `@__y_div_overflow`, `@__y_shift_range`, defined only in a module that
uses them). The width is the type the operator computes in, the operands' common type: `y
<< s` with `y` and `s` both `U8` is an 8-bit shift, while `y << 8` (a literal amount) is a
32-bit one. The amount is compared unsigned in that type, so a negative amount fails too;
the message names it by its own signedness (-1, not 4294967295). A literal divisor other
than 0 and a literal amount inside the width are not checked. LLVM removes the other checks
where it can show they never fail: after `clang -O2`, `a / (k | 1)` keeps only the MIN / -1
check (`k | 1` is never 0 but can be -1), `a >> (k & 31)` keeps none, and in the solver's
`cdcl` both checks of its one division are gone, so it builds to the same bytes.

Not changed: PTX, `--emit-cpu` and `--emit-native` do not stop with a message. Per the PTX
ISA (not run) a divisor of 0 gives an unspecified value and an amount past the width is
clamped; `--emit-cpu`'s Rust panics on a divisor of 0 and on MIN / -1 and, in a release
build, masks an amount; a program built by `--emit-native` dies of SIGFPE (exit 136) on a
divisor of 0 and on MIN / -1, and returns 14 for `7 << 33` (`raw/probes.txt`).
`docs/known_issues.md` lists this under Integer arithmetic.

## What the old compiler did

`raw/probes/`, both compilers' output in `raw/probes.txt` (`scripts/probes.sh`):

| program | 6e7832f | now |
| --- | --- | --- |
| `probe`: 11 calls, each making one fault (`/` and `%` by 0, MIN / -1 and MIN % -1, `<<` by 33 and by -1, `>>` by a `U32` 4294967295, an `I64` `<<` by 64, a `U8` `<<` by 8, `/=` by 0 and MIN `/=` -1), after 7 operations on defined values | each call printed 1 for the fault and went on, exit 0 | the 7 values as before, then the message with the line, exit 1 |
| `strict`: checked code, `a / b` with `b = 0` | died of SIGFPE (exit 136) | `Y: line 2: division by zero` |
| `lit`: `a / 0` and a strict `a << 40` | printed 0 and went on | each stops with its message |

Under `--jit` the same calls stop with the same messages (`tests/llvm_arith_checks.rs`); on
6e7832f `7 / 0` printed a 14-digit number there, a different one on each run (94276221503432,
then 93888848385992).

## The tests

`tests/llvm_arith_checks.rs`, 4 tests:

- `each_undefined_division_and_shift_stops_at_its_line`: 13 cases, in strict and `@unsafe`
  functions, `/`, `%` and `/=`, `<<` and `>>`, `I16`, `I32`, `I64`, `U8` and `U32`. Call k
  makes case k's fault and must print the good answers of the cases before it, then the
  message with the right line, and exit 1; call 0 makes none and must print every good
  answer, then `7 / -1`, `(MIN + 1) % -1` and `MIN / 2`, which are defined.
- `the_jit_stops_at_the_same_lines`: 7 of the calls under `--jit`.
- `literal_operands_need_no_check_unless_they_are_undefined`: a module whose divisors and
  amounts are literals inside the range has no helper and computes 151; `a / 0` and a strict
  `a << 40` stop; a program with a division and no shift, and one with a shift and no
  division, build (each brings its helpers), stop on the bad value and run on the good one.
- `the_optimizer_removes_the_checks_it_can_prove`: after `clang -O2`, `a / b` keeps both
  checks, `a / (k | 1)` the MIN / -1 one, `a >> (k & 31)` none.

On 6e7832f's compiler all four fail (`raw/old_compiler_tests.txt`).

`tests/proof_fuzz.rs` now makes one divisor or shift amount in ten any value (it kept them
inside the defined range before: a literal from a list without 0, `(x & 7) + 1`, or `x &
(width - 1)`). P and its twin M divide and shift alike, so where one stops at such a check
the other must stop at the same line. Its default run (120 programs) must see calls stop at
a division by 0 and at a shift amount (19 and 30 of its 422 calls do).

The longer runs below found one fault of the fuzzer itself, fixed here. The LLVM backend
computes an 8- or 16-bit operator beside a literal in 32 bits (the open narrow-arithmetic
issue of `docs/known_issues.md`): with `p0: I16 = 32767`, `a8[(p0 - p0) + (p0 << 6)]`
indexes with 2097088. P did, and stopped there; M passed the index through `y_id_i16`,
which cut it to -64, and stopped at -64 (seed 309139; seed 405333 the same with 32786 and
-32750). Neither is a wrong proof: the twin changed the value. M now passes such an index,
an 8- or 16-bit expression with an operator and a name in it, through `y_id_i64` as an
`I64`, which keeps the value as computed (`hide_index`); one of literals alone keeps
`y_id_<type>` (`as` refuses a literal, and every such index form is masked or divided
small). `the_twin_keeps_a_narrow_index_as_computed` checks the text of both forms and runs
seed 309139, which now stops at the same index in both.

## Fuzz runs

`scripts/campaign.sh` runs the fuzz test's binary with `PF_Y` (the compiler), `PF_SEED`,
`PF_N` and `PF_JOBS`; `raw/campaigns/` holds each run's report and start and end, with the
files of both twin findings and of 5 of run 1's 97 (every program comes back from its seed
with the fuzzer of this commit; runs 1 to 4 used it before `hide_index`). "Stops" are the
calls a division by 0 or a shift amount stopped in both P and M; no call made MIN / -1 (the
tests do).

| run | compiler, fuzzer | seeds | compared | calls | stops: division, shift | findings |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 6e7832f, twin before the fix | 300000 to 301999 | 1,795 | 6,729 | none (no such check) | 97: 46 UNSOUND, 30 STOPPED ELSEWHERE, 14 DIFFERENT, 7 HARNESS |
| 2 | this commit, twin before the fix | 300000 to 301999 | 1,795 | 7,158 | 312, 486 | 0 |
| 3 | this commit, twin before the fix | 300000 to 309999 | 9,024 | 35,786 | 1,295, 2,504 | 1: seed 309139, the twin's fault above |
| 4 | this commit, twin before the fix | 400000 to 409999 | 9,080 | 35,563 | 1,269, 2,297 | 1: seed 405333, the same |
| 5 | this commit | 300000 to 309999 | 9,024 | 35,791 | 1,295, 2,504 | 0 |
| 6 | this commit | 400000 to 409999 | 9,080 | 35,568 | 1,269, 2,297 | 0 |

Run 1's 97 come from the undefined operators: run 2 is the same 2,000 programs with only the
compiler changed, and finds none; there P and M, compiled separately, went on from an
undefined operator in different ways. Runs 5 and 6: 20,000 programs, 71,359 calls, 700,840
proved indexes, 2,564 calls stopped at a division by 0 and 4,801 at a shift amount, in both
P and M at the same line.

When (2026-12-12): run 1 18:07:02 to 18:09:04, run 2 to 18:10:53 (12 jobs; sober not
running, Steam running); run 3 18:25:25 to 18:40:03, run 4 to 18:54:27 (8 jobs, beside the
breaks); run 5 18:54:45 to 19:04:45, run 6 to 19:14:20 (12 jobs); runs 3 to 6 with sober
and Steam running. Nothing here is timed.

## The repository's programs

`scripts/sweep_one.sh` compiles each of the 365 tracked `.ysu` files with both compilers,
`--emit-guarantees` and `--emit-llvm`, from fresh folders holding the pinned profile
(`raw/sweep/`). Where the modules differ, `scripts/normalize.py` takes the new checks out
of the new module (each branch to a stopping block, the comparisons feeding it, the block,
and the helpers with their messages) and renames temporaries and labels in order of
appearance, function by function, in both; then the two must be the same text, and clang
must compile the new module.

- Guarantees tables (exit code, table and log): the same for all 365.
- Modules: 226 the same; 52 the same once the checks are taken out, all 52 compiled by
  clang; 87 refused by both, with the same exit code and log.
- The 52 hold 464 checks: 164 for a divisor of 0, 156 for MIN / -1 and 144 for a shift
  amount. The solver: `cdcl.ysu` 2 (one division), `bvblast.ysu` 30, `lrat_check.ysu` none.

When: 2026-12-12 18:14:00 to 18:14:10; sober not running, Steam running.

## The solver

Built with each compiler (`raw/solver/builds.sha256`): `cdcl` is the same bytes, so its
search is unchanged. `bvblast` differs. On 30 files drawn (seed 20261212,
`scripts/select_blast.py`) from the 120 whose blast took 0.3 to 20 s in the full run of
0cf0420, each blasted by both builds in turn, 3 rounds, order alternating, pinned to one
core (`scripts/time_blast.py`, `raw/solver/`):

- The CNF and the map are the same bytes in all 180 runs.
- Sum of each file's fastest run: 30.787 s with the old build, 30.984 s with the new
  (new / old 1.0064). Per file, new / old from 0.930 to 1.062, median 1.000.
- Roblox (`sober`) and Steam were running (2026-12-12 18:16:22 to 18:20:08), so the
  spread is that of a loaded machine; a difference below a few percent cannot be told from
  noise here.

## Deliberate breaks

`scripts/breaks.py`: each break changes one piece of source, runs `llvm_arith_checks`,
`proof_fuzz`, `llvm_operand_widths` and `llvm_rotates`, and writes the source back
(`raw/breaks/`). 37 runs of 34 breaks; 33 caught, 1 survives:

- 32 at first (2026-12-12 18:22:47 to 18:44:14): 30 caught. H1 (no helpers after a division
  check) survived because every test program with a division also had a shift, whose check
  brings the helpers; a program with a division alone was added, and H1 run again was
  caught (18:44:47 to 18:46:13). H2 (no helpers after a shift check) was caught only by
  `llvm_rotates`; a program with a shift alone was added, and H2 run again was caught by
  `llvm_arith_checks` too (18:55:41 to 18:56:30).
- H3 (the block after a stop not marked open) survives, twice: the flag is already false
  whenever an operator is emitted, as its operands were just emitted into an open block.
  The line stays, as in `emit_range_check`; it changes no module.
- F4 and F5 break the twin's fix (`hide_index` off; a literal index cast too): both caught
  (18:51:43 to 18:52:29).
- D5 (the MIN / -1 check firing for any divisor of -1) is caught only by the controls of
  call 0 (`7 / -1` and `(MIN + 1) % -1`), added for it before the breaks ran. D11 (the
  check placed after the operator) is caught by four tests.

Sober (Roblox) and Steam were running during all of them; nothing here is timed.

## The suites

`scripts/suites.sh`, after a release build, one after another, on this tree with the GPU
visible (`raw/suites/`), 2026-12-12 19:15:26 to 20:14:35; Sober (Roblox) and Steam running
at the start, Sober closed during the zk suite:

- `cargo test`: 1523 passed, 1 failed, 27 ignored.
- `cargo test --features zk`: 1781 passed, 1 failed, 51 ignored.
- `cargo test -p y-gpu`: 8 passed, 1 ignored.
- `python/tests`: 268 OK. `python/y_lang/tests`: 199 OK.

The failure, in both, is `zero_drift_scatter` `every_launch_shape_gives_the_exact_totals`:
"cuCtxSynchronize failed (CUresult 719)", with Xid 109 CTX SWITCH TIMEOUT in the kernel log
at 19:37:28 and 19:59:20, its known flake. Run alone afterwards (20:14:57 to 20:16:06, Sober
not running), it passed 3 times of 3 and once with `--features zk` (`raw/suites/reruns.txt`).

## Files

- `raw/probes/`, `raw/probes.txt`: the probes and both compilers' output.
- `raw/old_compiler_tests.txt`: the new tests run on 6e7832f's compiler.
- `raw/campaigns/`: each fuzz run's report, start and end, and the kept findings.
- `raw/sweep/`: `sweep.csv` (one line per program), `hashes.txt` (each compiler's exit
  codes and hashes), `when`.
- `raw/solver/`: the sample, every timed run, the summary, the builds' hashes.
- `raw/breaks/`: the first 32 (`breaks.json`, `breaks.log`, `when`), then H1 and H3
  (`*_rerun`), F4 and F5 (`*_twin`) and H2 (`*_h2`).
- `raw/suites/`: start and end, the results, any rerun.
- `scripts/`: `probes.sh`, `run.sh`, `sweep_one.sh`, `normalize.py`, `select_blast.py`,
  `time_blast.py`, `campaign.sh`, `breaks.py`, `suites.sh`, `profile.txt` (the pinned
  profile).
- `SHA256`: every file above.

Machine: AMD Ryzen 9 9950X, 48 GB, Linux 7.3.6 (CachyOS). No local paths are recorded.

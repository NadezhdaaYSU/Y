# Functions in prove blocks, 2026-12-20

Stage T2 of the interval functions, on top of 7b9f7a4 (stage T1): a `prove`
block may use `exp`, `log`, `sin`, `cos`, `tan` and `pi()`. The compiler
proves such a statement with the interval functions of
`src/interval/elementary.rs`, as it proves any other, and writes a version 2
certificate that stores the bound of every function on every leaf.
`tools/ycert_check.py`, which shares no code with the compiler, checks each
stored bound against enclosures it computes itself, in exact integer
arithmetic. The Lean bridge (`--prove-lean`) refuses these functions by name.

The manual (20.9 and 20.10) has the rules; `docs/known_issues.md` the limits.

## What changed

- **`src/prove.rs`.** `exp`, `log`, `sin`, `cos` and `tan` of one argument
  and `pi()` are lowered like `sqrt`: each application's result is a stored
  bound, in the order the checker meets them (the lets, then `lhs`, then
  `rhs`; each operand before its operation, the left before the right). A
  statement with any of them writes `ycert 2` and `bounds N`; one without
  them writes version 1 (`ycert 1`, `sqrts N`) byte for byte as before. A
  wrong number of arguments is refused by name (`exp takes 1 argument, not
  2`, `pi takes no argument, not 1`); `atan`, `exp2`, `log10` and the other
  C library functions are still refused, and so are `series` and `pi`
  without `()`. Two messages name the functions when the statement has one:
  a NaI bound ("a log of values at or below 0, or a tan of a piece that may
  hold a pole") and a decided bound whose stored bounds are not finite.
- **`src/prove/lean.rs`.** `check_names` refuses a statement that uses one
  of the six anywhere (a let, `lhs`, `rhs`, inside another call or an
  operand), before anything is proved: `proofs/lean/YCert` has no
  expression or checked bound for them.
- **`tools/ycert_check.py`.** Reads version 1 and 2 (`bounds N` in version
  2, `sqrts N` in version 1, anything else refused); parses `pi()`. For each
  function application it evaluates the argument exactly (rationals, with
  the stored bounds of inner square roots and functions), takes the stored
  bound `[l, h]` and checks it with `check_function`:
  - *Arithmetic.* Fixed point: an enclosure is a pair of integers `[lo, hi]`
    in units of `2^-P`, each operation rounded down for `lo` and up for
    `hi` (`fixed`, `cdiv`).
  - *log q* (`log_bounds`): `q = f 2^e` with `f` in `[1/sqrt 2, sqrt 2]`,
    `log f = 2 atanh z`, `z = (f - 1)/(f + 1)`, `|z| <= 0.1716`;
    `atanh z = sum z^(2j+1)/(2j+1)` with the rest after a term at most that
    term times `9/8` (`atanh_fixed`); `ln 2 = 2 atanh(1/3)`. `P` is the
    precision asked plus 16 bits, the bits of `e`, and the leading zeros of
    `z` (so that `log` near 1 is as precise relative to itself).
  - *pi* (`pi_fixed`): Machin's `16 atan(1/5) - 4 atan(1/239)`, each `atan`
    an alternating series with falling terms, the rest at most the next term.
    Kept in a cache at the highest precision computed and rounded down/up to
    the precision asked.
  - *sin x, cos x* (`sin_cos_bounds`): `k` = the integer nearest
    `x / (pi/2)` (any `k` is right; this one keeps `r` small); `r = x - k
    pi/2` lies in an interval from pi's enclosure; `r0` is a dyadic near its
    middle and `eps` the distance to its far end (sin and cos change by at
    most `|r - r0|`); the Taylor series of `sin r0` and `cos r0` alternate
    with falling terms for `|r0| <= 1`, the rest at most the next term; the
    quadrant `k mod 4` picks `+-sin` or `+-cos`. Arguments of size beyond
    `2^16384` or below `2^-16384` are refused by name.
  - *Checks.* `exp`: `l <= exp(a)` is asked as `log(l) <= a` (or `l <= 0`),
    `exp(b) <= h` as `b <= log(h)` with `h > 0`; `log`: `a > 0`,
    `l <= log(a)`, `log(b) <= h`; `sin`, `cos`: `h` at least the value at
    both ends and 1 if a peak lies inside, `l` at most the value at both
    ends and -1 if a dip lies inside (the peaks and dips inside are the
    integers `k` with `k pi/2` in `[a, b]`, found exactly by `quarter_turns`:
    `k pi/2` is irrational unless `k = 0`, so its place is settled at some
    precision); a piece 7 or more wide needs `[-1, 1]`; `tan`: a piece wider
    than 16/5 or holding an odd multiple of `pi/2` is refused ("a tangent
    over a pole"), else `l <= tan(a)` and `tan(b) <= h` (`tan` increases
    between poles; at each end an enclosure of `sin/cos`); `pi()`:
    `l <= pi <= h`.
  - *Deciding.* Each comparison (`decide`) is tried at 64 bits, then 128,
    and so on; one still open at 16,384 bits rejects the certificate. The
    true values are irrational except `exp(0) = 1`, `log(1) = 0`,
    `sin(0) = tan(0) = 0`, `cos(0) = 1`, which are taken exactly, so every
    comparison with a true value is settled at some precision.
  - *Messages* are built only when a check fails (see "Long numbers"
    below); a fraction of more than 512 bits is printed approximately.
- **Tests.** `tests/prove_functions.rs` (new, 9 tests) and
  `tests/prove_functions_oracle.py` (new, mpmath); `tests/prove.rs` and
  `tests/interval_functions.rs` expected the old refusal ("not yet accepted
  in a prove block") and now check the arity refusals beside accepted twins.
- **Docs.** Manual 20.9 (operations, an example, version 2, the checker's
  function checks, the refusals, FPBench and Hartmann 6), 20.10 (the Lean
  refusal), `docs/known_issues.md` (the interval and prove-block entries,
  the checker's precision cap and speed, the Lean refusal), `README.md`.

## Decisions

- **Version 2 only where it is needed.** A statement without the functions
  writes the same version 1 certificate as before, so every existing
  certificate, checker and Lean file is unchanged (the sweep shows it).
- **A stored bound per application, checked against the checker's own
  enclosure,** as for `sqrt`. The checker never trusts the compiler's
  functions: it evaluates each argument exactly from the leaf's box and
  checks the bound with code written separately, with different methods
  (Machin's pi, atanh after taking out the power of two, Taylor series with
  a Lipschitz `eps`; the compiler uses `F64` constant pairs, 20
  compare-and-scale steps, and Cody-Waite reduction).
- **exp through log.** `exp` is increasing, so its bounds are checked as
  comparisons of logs at the dyadic ends of the stored bound; the checker
  needs no exp series, and a large argument (`exp(700)`) costs no more than
  a small one.
- **Integers, not a library.** The checker uses only the Python standard
  library, as before; mpmath, Arb and MPFI are used only to test it.
- **Fail closed.** Anything undecided at the precision cap, an argument
  beyond its size range, a log of values at or below 0, a tan over a pole,
  a function in a version 1 certificate, a version other than 1 or 2:
  rejected, each by name.
- **The Lean bridge refuses** rather than writing a theorem without the
  functions; giving `YCert` checked bounds for them is later work.

## Tests (`tests/prove_functions.rs`, 9 tests)

- `statements_with_functions_are_proved_and_their_certificates_pass`: ten
  statements (sin^2 + cos^2, exp, log, tan, pi, sin(pi t), sqrt with exp,
  exp on [-700, 700], log on [10^-6, 10^6], and one with only sqrt), each
  proved, its version, `bounds`/`sqrts` count and leaf width checked, each
  certificate passing the checker, and the GPU's certificates the same byte
  for byte as the CPU's (the GPU part ran).
- `an_exp_that_overflows_is_never_certified`: `exp(x) + 1 > 0` on
  `[700, 800]` is not proved, the message naming the functions and a piece
  past `ln(MAX)`; on `[700, 709]` it is proved and checked.
- `false_statements_with_functions_are_never_proved`: three false statements
  reported false on a piece inside the region where they fail (worked out
  by hand), each beside a true twin; `log(x) < 1` on `[0, 1]` and
  `tan(x)^2 > -1` on `[1, 2]` stop at a limit naming the log and the pole.
- `misuses_and_the_lean_bridge_are_refused_by_name`: arities, `pi` without
  `()`, `atan`, `series`, each beside an accepted twin; `--prove-lean` with
  each function in a let, `exp` inside `sqrt` and `sin` as a right operand
  refused by name and nothing written, each statement proved without the
  option, and a statement with only `sqrt` still getting its Lean file.
- `tampered_function_bounds_are_rejected`: a real certificate of
  `exp(x*y) + log(x+y) + sin(x/y) + cos(x-y) + tan(x*0.5) + pi() > 3`, each
  of the six bounds raised, lowered or made infinite, the version changed to
  1 and 3, `sqrts` in version 2, a wrong count, another function: each
  rejected, naming the function or the reason.
- `the_checker_decides_each_function_to_2_pow_minus_200`: one function on
  one piece (16 cases: increasing and decreasing parts, peaks and dips
  inside, a whole turn, `sin(10^6)`, the five exact values), each end set
  just outside the true range (accepted) and just inside (rejected, naming
  the end) by `2^-60` and by `2^-200`, the true values from mpmath; log on
  `[0, 1]` and tan over the poles at `pi/2`, `-pi/2` and `3 pi/2` rejected.
- `the_checker_places_an_end_next_to_a_quarter_turn`: an end within
  `2^-110` of `pi/2` (mpmath), where 64 bits cannot tell its side: on
  `[A, 2]` a high end just below 1 is accepted, on `[1, A]` it is rejected
  (the peak is inside) and 1 accepted.
- `long_arguments_and_the_precision_cap`: `sin(x^300) < 1.0001` on
  `[0.1, 0.2]` proved and its certificate passing (an exact argument of
  about 16,000 bits); a low end `2^-48000` above `sin(2^-16000)` rejected at
  the cap, one below it accepted; `sin(2^-17000)` refused by name.
- `the_checker_s_enclosures_hold_against_mpmath`: below.

## Oracles

- **mpmath, the checker's enclosures** (`prove_functions_oracle.py
  enclosures`): 2,000 random rationals in the test (seed 20261220) and
  20,000 in `raw/oracle/enclosures_20000.txt` (seed 20261221, 12 s): any
  size from `2^-1100` to `2^200`, near 1, near multiples of `pi/2` up to
  300,000 quarter turns, at precisions 64 to 512; each `log`, `sin`, `cos`
  and `pi` enclosure holds mpmath's value (2,000 bits) and is at least
  `p - 8` bits narrow. 0 failures in both. Since the first breaks run (C7),
  also pi, ln 2, atan(1/5), atan(1/239), atanh(1/3) and atanh(1/7) at every
  precision from 8 to 399 bits and at 1,000 and 5,000, each with an empty
  cache.
- **mpmath, the true values** of the forged certificates (`floors`,
  `quarter`): computed from the definitions, not from the checker.

## FPBench (`raw/fpbench/`, `scripts/fpbench_to_y.py`, `scripts/run_fpbench.sh`)

The FPBench suite of the prove record (`solver/check/prove_2026-12-13/`,
its `sources.txt` hashes match the copy used) converted again with
`exp`, `log`, `sin`, `cos`, `tan` and `PI` accepted: of 90 benchmarks, 11
more convert (`problems/benchmarks.csv` gives the reason for each other one:
44 have none of these functions and were run in the prove record, 25 have a
precondition that is not a box, 1 a variable without a range, and 9 use an
operation still refused: `atan` 3, `if` 3, `while` 2, a cast 1). Each gave
an upper and a lower bound from sampling, moved out by 1% of the sampled
range (probably true, not known to be). Each statement was proved with both
split rules, CPU only, `--prove-boxes=20000000 --prove-seconds=600`, in a
fresh folder with the pinned profile, 2026-12-20 21:51:29 to 21:51:40, Sober
(Roblox) running, Steam not:

- 21 of 22 statements proved by both rules; all 42 certificates passed the
  checker (largest `hartman3` widest, 2.17 MB, 3.6 s; `results.csv`,
  `logs/`, `certs.sha256`).
- The 22nd, `hartman6`'s lower bound -3.24266, was reported false by both
  rules, on the same piece. It is false: `check_false.py` evaluates the
  benchmark with Python floats and the converter's own evaluator (no
  compiler code) at the piece's centre and 10,000 seeded random points
  inside it, and all 10,001 lie below -3.24266 (the largest -3.2745,
  `check_false_hartman6.*.txt`). Hartmann 6's published least value is
  -3.32237 (Surjanovic and Bingham's test-function library), at a point just
  outside that piece; sampling had missed it.

## Hartmann 6 (`raw/hartman6/`, `scripts/hartman6_bounds.sh`)

The same `lower` statement with the bound moved below the published least
value, CPU only, 2026-12-20 21:55:58 to 21:59:35, Sober running, Steam not:

| bound | pieces | leaves | depth | prover | certificate | check |
|---|---|---|---|---|---|---|
| -3.4 | 71,209 | 5,935 | 33 | 0.207 s | 1.3 MB | 3.0 s |
| -3.33 | 4,870,465 | 405,873 | 52 | 0.503 s | 88.3 MB | 212 s |

Both proved and checked. The check of -3.33 is 405,873 leaves of four
`exp` bounds each: about 0.13 ms per bound, with the leaf's own arithmetic,
in Python.

## Precision (`raw/census/`, `scripts/census.sh`, `scripts/precision_census.py`)

The 22 certificates of the FPBench and Hartmann 6 (-3.4) runs checked again
with `decide` counted (the checker unchanged, the function wrapped): all
54,320 comparisons were settled at the first step, 64 bits. The higher
precisions are reached by the forged certificates of the tests
(`2^-200`, `2^-110` from `pi/2`, the cap).

## Long numbers (`raw/long_numbers/`)

Found by the first breaks run, in this change's own checker code, before
any commit: `check_function` built each message (with the exact argument in
it) before its check. Python prints at most 4,300 digits of an integer, so
a certificate whose function argument was an exact fraction with a
numerator or denominator of more than 4,300 digits (about 14,300 bits) was
rejected with "Exceeds the limit (4300 digits) for integer string
conversion". `sin(pow(x, 300)) < 1.0001` on `[0.1, 0.2]`, a
true statement, was proved by Y and its certificate rejected. Messages are
now built only when a check fails, and a fraction of more than 512 bits is
printed approximately: the certificate passes, and the cap's forged
certificates give their real reasons (`results.txt`). The checker also got a
little faster: on the Hartmann 6 (-3.4) certificate, three interleaved
rounds each, 3.02 to 3.17 s before and 2.88 to 2.95 s after
(`speed.txt`; the breaks were running in another worktree, Steam running,
Sober not). Version 1 messages were already built only on failure. A
number of more than 4,300 digits in a certificate itself is still rejected
by Python's limit (caught as a rejection); Y writes only `F64` ends.

## Deliberate breaks (`scripts/breaks.py`, `raw/breaks/`)

39 breaks in all (`scripts/breaks.py`): 28 of the checker (C), 11 of the
compiler (P), each applied alone and run against `tests/prove_functions.rs`
and `tests/prove.rs` in release (P9 to P11 also `tests/lean_bridge.rs`,
with `Y_REQUIRE_LEAN=1`), the GPU visible, in a worktree of 7b9f7a4 holding
this change; each file written back fresh after its run.

**First run** (`raw/breaks/run1/`, 37 breaks, before the tests and the fix
below): 28 caught. The 9 missed:

- **C5** (Machin's low end takes atan(1/239)'s low end, a few units of
  `2^-Q`) changes no answer: with it, pi's enclosure still holds pi at every
  precision from 8 to 399 bits and at 1,000, 5,000 and 16,384, each with an
  empty cache; the low end's least margin falls from 31.42 to 19.42 units of
  `2^-P` (`scripts/break_still_holds.py`, `C5_still_holds.txt`,
  `control_still_holds.txt`). No test can see it.
- **C7** (atan's negative terms rounded the wrong way) does: pi's enclosure
  misses pi at 152 of those 395 precisions, by up to 165 units of `2^-P`
  (`C7_still_holds.txt`). The tests missed it because the cache keeps pi at
  a higher precision than asked and rounds it down, which shifts the error
  out of sight. The oracle now checks the constants with an empty cache at
  every precision from 8 to 399 bits and at 1,000 and 5,000.
- **C13** (tan's poles at `3 pi/2 + 2 pi k` not seen): no case had only such
  a pole. Two forged pieces were added, `[4.5, 4.75]` and `[-1.75, -1.5]`.
- **C14** (where an end lies among the multiples of `pi/2` taken at 64 bits,
  settled or not): no end was that close.
  `the_checker_places_an_end_next_to_a_quarter_turn` was added.
- **C20** (a comparison not settled at 16,384 bits passes): nothing reached
  the cap. Writing its test found the message bug ("Long numbers" above);
  `long_arguments_and_the_precision_cap` was added.
- **C25** (arguments beyond `2^16384` evaluated, not refused): the refusal
  was not pinned; it was added to the same test.
- **P8** (the not-finite message names only a square root):
  `an_exp_that_overflows_is_never_certified` was added.
- **P10**, **P11** (`--prove-lean` misses a function inside another call,
  or as a right operand): two statements were added to the Lean part of
  `misuses_and_the_lean_bridge_are_refused_by_name`.

**Second run** (`raw/breaks/run2/`, all on the final code, with C27 and C28
added): 37 of 39 caught, among them all eight
that the first run missed and could be caught. The two missed change no
answer: C5, as above, and **C27**, which builds each message before its
check again but leaves `show()`, so a long fraction is still printed
short: building messages early then only costs time. **C28**, the first
version whole (messages built early and every fraction printed exactly),
is caught by `long_arguments_and_the_precision_cap`. C28 was added after
the run and run alone into the same results.

## The sweep (`raw/sweep/`)

Every `.ysu` file tracked at 7b9f7a4 (579, `programs.txt`), compiled by
7b9f7a4's release compiler (`Y.base` in `compilers.sha256`, built in a
worktree of that commit) and by this change's (`Y.new`, built from the
final compiler sources) four ways each (`--emit-guarantees`, `--emit-llvm`,
`--emit-llvm -g`, `--emit-ptx --no-autotune`), each from a fresh folder with
the pinned profile, the GPU hidden, 2026-12-21 00:15:14 to 00:15:38, Steam
running, Sober not (compiling only; the second breaks run was going in
another worktree). `identity.txt` shows which is which: `Y.base` refuses
`exp` in a prove block, `Y.new` proves it.

- 518 programs give the same exit codes, outputs and logs four ways
  (`results.csv`, `counts.txt`). The other 61 differ only where the prover
  prints its measured time: with the time masked (`scripts/sweep_masked.sh`)
  all 61 are the same four ways (`masked.csv`).
- The 59 programs with a `prove` block, compiled again in fresh folders:
  92 certificates from each compiler, the same byte for byte, all version 1,
  and the final checker accepts all 92 (`certificates.csv`).

## Suites

The suites of the build instructions except the zk one (it runs once, after
the last stage; the user said to leave it for now): `scripts/suites.sh`, with
`Y_REQUIRE_LEAN=1` and `Y_REQUIRE_GAPPA=1`, Gappa on the `PATH`, the GPU
visible and the new files marked with `git add -N` first, in a git worktree
of 7b9f7a4 holding only this change (its `proofs/lean/.lake` a copy of the
main checkout's built Mathlib, not a symbolic link), 2026-12-21 00:44:07 to
01:24:18, Steam running throughout, Sober not, nothing measured meanwhile
(`raw/suites/`):

- cargo test: 1666 passed, 1 failed, 30 ignored;
- `cargo test -p y-gpu`: 8 passed, 1 ignored;
- python/tests: 268 OK; python/y_lang/tests: 204 OK.

The failure (`cargo_test_failures.txt`) was `tests/cdcl.rs`
`the_portfolio_takes_the_first_answer_and_stops_the_rest`, a test of
`solver/portfolio.sh` with bash stand-ins for bvblast and cdcl; this change
touches neither the test nor the script. Its log has `blast 0 unlimited`
but not `cdcl 0 unlimited`: the stand-in for copy 1 answers at once, and
the portfolio stopped copy 0 between its bvblast and the first line its
cdcl writes. The test asks that copy 0's cdcl has started by then, which
the script does not promise, so on a loaded machine the test can fail
with a right portfolio. Run alone afterwards in the same worktree, with no
source changed and no game running, it passed 10 of 10 (`reruns.txt`), so
every test has passed on the final code. `generated_files_are_ignored`
passed (the worktree's `.lake` was a copy). The tests of this change passed
in the run: `prove_functions` 9, `prove` 15, `lean_bridge` 7,
`interval_functions` 4. The ignored tests are those of the earlier records.

After the suites no code changed: only this section, `raw/suites/` and
`SHA256` were written.

## Open

- `--prove-lean` refuses the functions; `YCert` has no bounds for them.
- The checker is slow on large certificates (Python, about 0.13 ms per
  function bound), and refuses what it cannot settle at 16,384 bits.
- `atan`, `asin`, `acos`, the hyperbolic functions, `exp2`, `log2`, `log10`
  and the rest are refused in prove blocks and on intervals; FPBench's
  `atan` benchmarks (3) and those with `if`, `while` or casts (6) still do
  not convert.
- `log` of a piece reaching 0 is NaI, so a statement whose box touches 0
  under a `log` is never proved there.

## Files

- `scripts/`: `breaks.py`, `break_still_holds.py`, `census.sh`,
  `check_false.py`, `fpbench_to_y.py`, `hartman6_bounds.sh`,
  `precision_census.py`, `run_fpbench.sh`, `suites.sh`, `sweep.sh`,
  `sweep_one.sh`, `sweep_masked.sh`, `profile` (the pinned hardware
  profile).
- `raw/`: `breaks/`, `census/`, `fpbench/`, `hartman6/`, `long_numbers/`,
  `oracle/`, `suites/`, `sweep/`.
- `SHA256`: every file here but itself.

No local paths; no PTX.

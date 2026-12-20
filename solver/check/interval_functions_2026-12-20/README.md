# Interval functions and infinite sums, 2026-12-20

Stage T1 of the interval functions, on top of 0530a4a: `pi()`, `sin`, `cos`,
`tan`, `log` and `exp` on `Interval`, on the CPU (LLVM, `--jit`) and in GPU
kernels (PTX), and `series(k, n, first, ratio)`, an infinite sum with a
checked bound on the part not added. Each result holds the true value; it is
not the tightest interval, but a few `F64`s from it. Found on the way, and
older than this change: the LLVM backend took a program's own function named
like a C library function (`sin`, `exp`, ...) for the library's.

The manual (20.8) has the rules; `docs/known_issues.md` the limits.

## What changed

- **`src/interval/elementary.rs` (new).** The five functions and `pi()`,
  written once with the operations of `ops::Builder`, so the LLVM and PTX
  backends emit the same steps. Straight-line code: both ends always worked
  out, selects choose; no branches.
  - *sin, cos, tan.* `k` = the integer nearest `x * 2/pi` (rounded down; any
    integer is right, this one keeps `|r|` small); `k = kh + kl` with
    `kh = 2^26 rint(k 2^-26)`; `pi/2 = C1 + C2 + C3 + C4 + C5`, C1 to C4 of at
    most 27 significant bits (so `kh * Ci` and `kl * Ci` are exact), C5 an
    interval; `r = x - kh C1 - kl C1 - ... - kl C4 - k C5` in interval
    arithmetic. Then 11 terms each of the sin and cos series in `r^2`
    (Horner, interval coefficients `1/n!` bracketed exactly), plus the first
    term left out, `|r|^23/23!` or `|r|^22/22!`, from the actual `|r|`
    rounded up: for `|r| <= 1.2` the terms alternate and shrink, so it bounds
    the rest. `|k - x 2/pi| < 0.75` for `|x| <= 2^50`, so `|r| < 1.18`. The
    quadrant `k mod 4` picks `+-sin r` or `+-cos r`. A peak or dip inside the
    operand: from each end's `k` and the sign of its `r`, the integers
    `nl..nh` that `x 2/pi` may reach are known exactly; whether one is
    congruent to the peak's (1 for sin, 0 for cos) or dip's modulo 4 is
    decided by exact integer arithmetic in `F64`. tan = sin/cos at each end
    (increasing between poles); NaI if `nl..nh` may hold an odd integer (a
    pole) or a cos enclosure holds 0. An end beyond `2^50` or infinite: sin,
    cos `[-1, 1]`, tan NaI.
  - *log.* `x = m 2^e` exactly (a subnormal scaled by `2^54` first, then 20
    compare-and-scale steps), `m` in `[1/sqrt 2, sqrt 2]`; `log m = 2 atanh z`,
    `z = (m - 1)/(m + 1)`, `|z| <= 0.172`: 12 terms (`z` to `z^23`) and the
    rest `2.07/25 |z|^25`; plus `e ln 2` with `ln 2 = LN2_HI` (32 bits, so
    `e * LN2_HI` is exact) `+ LN2_LO` (an interval). Increasing:
    `[log xl, log xh]`. NaI if `xl <= 0`; `+inf` high end for `xh = +inf`.
  - *exp.* `k` = nearest `x / ln 2`, `r = x - k LN2_HI - k LN2_LO`,
    `|r| <= 0.35`: 17 terms and the rest `1.42 |r|^17/17!` (it is at most
    `e^|r| |r|^17/17!`); then times `2^k` in steps (512, 512, 256, ..., 1, up
    or down), each end rounded its own way, so an overflow (`[MAX, +inf]`)
    or an underflow (`[0, 2^-1074]`) is still held. Ends beyond 709.8 or
    below -745.2 are set to those directly.
  - *Checks that no input reaches.* A reduced argument outside the range its
    bound was worked out for gives `[-1, 1]` (sin, cos) or NaI (tan, log,
    exp).
  - Every constant is a pair of `F64`s around its real (600 bits;
    `tests/interval_functions_oracle.py constants` checks them; the unit test
    `every_series_constant_brackets_its_rational` checks each `1/n!`,
    `1/(2j+1)` and remainder constant by exact integer arithmetic).
- **`src/interval/series.rs` (new).** `series(k, n, first, ratio)` is
  rewritten into ordinary Y right after parsing (only when the program has a
  `series` token): `n` terms added in a loop with its own `@invariant`, then
  `q = hi(abs(ratio))` with `k = [n, +inf]` and, if `q < 1`, the rest bounded
  by `|a_n| / (1 - q)`, else NaI. Names no program can write
  (`series.N.t`, ...). Accepted as the whole value of a `let`, an assignment
  to a variable or a `return`, in any block of a function, method or kernel;
  refused by name elsewhere, nested, with the wrong number of arguments or an
  index that is not a name. A program with its own `series` function is not
  rewritten.
- **Backends.** LLVM: one `noinline` helper per function (`__y_iv_sin`, ...),
  emitted only when called; `rint` is `llvm.roundeven.f64`. PTX: the steps
  written into the kernel at each call; `rint` is `cvt.rni.f64.f64`. `pi()`
  is a constant pair on both.
- **Front end.** `builtin_signature` gives the six functions their types;
  `exp`, `log`, `sin`, `cos`, `tan` left `REFUSED_FUNCTIONS`; `sin(v)` of an
  `F64` is refused with a hint (`sin(interval(v, v))`); in a `prove` block
  the six are refused by name ("not yet accepted in a prove block": the
  certificate checker cannot check them yet; that is stage T2), and `f()`
  with no argument now parses there so that `pi()` gets that message.
- **The older bug.** From `-O1` (and under `--jit`) LLVM folded a call of a
  program's own `fn sin(x: F64) -> F64 { return x + 1.0; }` on 2.0 to the C
  library's 0.909...; reproduced with 0530a4a's compiler (`raw/probes/`).
  Every call of a function the program defines is now written `nobuiltin`
  (`OWN_CALL`, `own_call` in `src/llvm_emitter.rs`).
- **Tests changed.** `tests/interval.rs` and `tests/prove.rs` checked that
  `exp` and `sin` are refused on intervals; they now check `exp2` and `atan`
  (still refused), and in a prove block that `exp` is "not yet accepted".

## Decisions

- **`log` of an interval reaching 0 is NaI**, not `[-inf, log xh]`. The plan
  said `-inf` for an end at 0; NaI matches `sqrt` (no part of the operand is
  dropped) and keeps one rule: an operand outside the domain anywhere is NaI.
- **sin, cos beyond `2^50` are `[-1, 1]`, tan NaI**, rather than a longer
  reduction (the integer `k` must stay exact in an `F64`). Large arguments are
  rare in the uses this is for.
- **`nobuiltin` on the calls, not on the definitions.** The first version put
  it on every definition. That stopped LLVM from working out each function's
  attributes (`nounwind`, `memory(none)`, `nofree`, ...; the -O2 IR of
  `benchmarks/cpu_jit/kernels_original.ysu` shows it), and the clang -O2
  object code of 348 of the 366 tracked programs whose module both compilers
  write changed (`raw/sweep_definition_nobuiltin/objects.csv`: the same
  instructions in the first program looked at, plus an `.eh_frame`). Moving
  the word to the calls (`scripts/callsite.py` on those modules) gave objects
  identical to the old compiler's for all 366 (`raw/callsite_trial/`), and so
  does the final compiler (below).
- **`series` is a rewrite, not a backend construct**, so every backend and
  every check (strict-mode invariants, the barrier check, `--emit-guarantees`)
  sees ordinary code, and no backend has a second implementation.
- **No speed work on `log`.** Its 20 compare-and-scale steps are the slowest
  part; reading the exponent bits would be faster but needs a bit operation
  the shared `Builder` does not have. Left as an open item.

## Tests (`tests/interval_functions.rs`, 4 tests)

- `every_function_holds_the_true_range_on_every_backend_with_the_same_bits`:
  3,700 operands by default (`IVF_N` random ones, seed `IVF_SEED`): zeros,
  subnormals, `k pi/2` for nine `k` and the `F64`s nearest to `k pi/2` for
  `k <= 300,000` (the 12 hardest), the edges of `exp`'s overflow and
  underflow and of its reduction, `2^50` and `2^51`, `MAX`, infinities, NaI,
  the empty set, intervals around the peaks, dips and poles for
  `k = -9..9`, wide and infinite ones, and random ones (any bits, `2^-30` to
  `2^60`, exp's range, near 1). Natively at `-O0` and `-O2` (a C harness), under
  `--jit` and on the GPU (a kernel). `tests/interval_functions_oracle.py`
  (mpmath, 600 bits, 1,200 for `|x| > 2^30`, written from the rules, not the
  emitters) checks each result holds the true range, follows the NaI and
  empty-set rules, has no `-0` end and is within a budget of the tightest
  (sin, cos 16 `F64`s, tan 48, log, exp 8, pi 0), and that all backends
  gave the same bits.
- `series_holds_the_sum_or_is_nai_on_every_backend_with_the_same_bits`: six
  sums (exp, geometric, `log 2`, sin, `sum 1/(k+1)^2`, Leibniz), written as a
  `let`, a `return` and an assignment inside a `while`, on 17 operands and
  12 values of `n` (-2 to 80): 204 cases each, the four backends (a kernel
  for the GPU). Each result holds the sum, is NaI exactly when the ratio's
  bound from term `n` on is 1 or more, and for three sums is within `2^-40`
  of the true value from a given `n` on.
- `every_misuse_is_refused_by_name_next_to_an_accepted_twin`: 9 refusals, each
  beside a form one change away that compiles.
- `a_programs_own_sin_and_series_are_its_own`: a program with its own `sin`,
  `exp` and `series` returns 8 at `-O0` to `-O3` and under `--jit`.
- The unit test `interval::elementary::tests::every_series_constant_brackets_its_rational`.

Default run (`raw/default/`): all four pass; largest excess
sin 9, cos 9, tan 14, log 5, exp 2, pi 0; the four backends' lines the same
after their names; series exp 163 values and 41 NaI, geometric 120 / 84,
`log 2` 187 / 17, sin 170 / 34, the two slow sums 204 NaI each, 0 differences.
`results_gpu.txt.xz` is one backend's results; `SHA256_of_kept_and_dropped_files.txt`
has every file's hash. These files were written by the compiler
`bf9b89de...dbda9`, built before some comments were corrected; the final
compiler (`ff6c911a...2898`, built by the suites from the committed sources)
wrote the same twelve files byte for byte when the test was run again with
`IVF_KEEP` after the suites (4 passed).

## Three oracles

- **mpmath** (the test's oracle), on 100,623 operands (`IVF_N=100000
  IVF_SEED=7`, the compiler `bf9b89de...dbda9`, `raw/random_100623/report.txt`): 0
  failures, 0 differences between the backends, 2,414,952 results; largest
  excess sin 11, cos 14, tan 22, log 5, exp 2, pi 0 `F64`s.
- **Arb** (python-flint 0.9.0, `scripts/arb_check.py`), written from the
  rules without reading the mpmath oracle's code, at 1,200 bits and more
  while a comparison is undecided (`cos` of `2^-1074` is within `2^-2149` of
  1): on the same results 0 failures and the same NaI counts and largest
  excesses (`raw/random_100623/arb.txt`); also on the default run.
  Two mistakes of the first draft of this check, both its own: it compared
  `cos(-a)` with `cos(a)` (equal, which Arb cannot decide) and an end's value
  with itself; it now takes the lower of the two ends' tightest `F64`s.
- **MPFI 1.5.4** (in the benchmark's check, `raw/bench/cpu.csv`): on 65,536
  point intervals per function, every Y result holds MPFI's interval (the
  tightest, MPFR rounding each end correctly); largest excess over it: sin 8,
  cos 9, tan 15, log 4, exp 2.

The 100,623-operand results (118 MB) are not kept; the seed rebuilds them and
`SHA256_of_dropped_files.txt` has their hashes.

## Deliberate breaks (`scripts/breaks.py`, `raw/breaks/`)

54 breaks, each built and run against the unit tests of `src/interval/` and
`tests/interval_functions.rs`, `tests/interval.rs` and `tests/prove.rs` in
release, the GPU visible: 50 caught.

- **K3** (the low end of `pi/2`'s last part raised to its high end: an error
  of `2^-167` per unit of `k`) and **T2** (sin's left-out term not added:
  below `2^-60` of the result) change no result any `F64` test can see.
  Their soundness rests on the argument in `elementary.rs` and the
  constants check.
- **T13** (the reduced argument's range check off): no input reaches it.
- **L4** (log's `x > 0` test made `x >= 0`): log of `[0, ...]` stays NaI
  through the range check (`z = -1`); **L4b**, the same with that check off,
  is caught.
- **S1** (the ratio test `q < 1` made `q < 2`) was missed on the first run:
  with `1 <= q < 2` and a last term whose interval holds 0, the bound becomes
  0 and the sum is wrong, and no case had both. Two operands were added
  (`[-0.5, 1.25]`, `[-1.25, 0.5]`); S1 is then caught. Both runs are in
  `log.txt`.
- B6 was first written for `nobuiltin` on the definitions and was rerun
  against the call-site version, caught. S12 (the `series` token check the
  wrong way round) and L4b were added with it.

## The sweep (`raw/sweep/`)

Every `.ysu` file tracked at 0530a4a (574, `programs.txt`), compiled by
0530a4a's release compiler (SHA-256 `86457ebb...d0640`) and by the final
one (`ff6c911a...2898`, built by the suites from the committed sources)
four ways each (`--emit-guarantees`, `--emit-llvm`, `--emit-llvm -g`,
`--emit-ptx --no-autotune`), each from a fresh folder with the pinned profile,
the GPU hidden, 2026-12-20 21:03:32 to 21:03:54, after the suites, Sober
(Roblox) running, Steam not (compiling only). An earlier sweep with
`bf9b89de...dbda9`, before some comments were corrected, gave the same
`timing_masked.csv` and `objects.csv` byte for byte (its raw `results.csv`
differs on 9 programs only where the prover's printed time does). With the prover's printed time masked and
`nobuiltin` after a call masked (`scripts/sweep_timing.sh`), all 574 give the
same exit codes, outputs and logs four ways (`timing_masked.csv`); 100
modules have a call of their own functions; the 92 certificates of 47
programs are the same byte for byte. `scripts/objects.sh`: the 366 modules
both compilers write, compiled with clang 23.1.5 `-c` at `-O0` and `-O2`,
give the same code and data (`objdump -d -r -s`) for all 366 at both
(`objects.csv`).

## Probes (`raw/probes/`)

`scripts/probes.sh`, each program built at `-O0` to `-O3` and run under
`--jit`, with both compilers, the GPU hidden; run with `bf9b89de...dbda9` and
again after the suites with the final compiler, the same `results.txt`. `own_sin_old_form.ysu` (its own
`sin`, `return sin(2.0) as I32`): 0530a4a's compiler 3 at `-O0` and 0 at
`-O1`, `-O2`, `-O3` and `--jit`; this one 3 at all five. `own_sin.ysu` (its
own `sin`, `exp`, `series`): 8, then 6, 6, 6, 6; this one 8 at all five.
`functions.ysu` (sin 1, log 2, exp 1, pi, e by `series`): refused by
0530a4a's compiler (`exp` is not defined on an Interval); this one prints the
same bits at all five.

## Speed (`raw/bench/`, `scripts/bench/`)

Ryzen 9 9950X (one core) and RTX 4070 Ti SUPER (driver API 13050), clang
23.1.5, CUDA 13.5, 2026-12-20 20:14:15 to 20:15:11, Sober (Roblox) running
and using the GPU, Steam not. Point intervals over `[-4, 4)` (sin, cos, tan),
`[1/16, 8 + 1/16)` (log), `[-16, 16)` (exp). The least ns per element over 15
(CPU) or 21 (GPU) interleaved rounds (`summary.txt` has the medians, within
3% of the least on the CPU):

| | sin | cos | tan | log | exp |
|---|---|---|---|---|---|
| Y interval, CPU | 133.0 | 132.5 | 136.8 | 202.5 | 178.1 |
| MPFI 1.5.4, 53 bits | 1,741.9 | 1,184.4 | 1,963.0 | 1,291.8 | 1,014.0 |
| glibc `double` (holds nothing) | 6.0 | 6.0 | 6.3 | 2.0 | 2.2 |
| Y interval, GPU | 1.889 | 1.880 | 2.113 | 2.684 | 1.576 |
| CUDA `double` (holds nothing) | 0.058 | 0.058 | 0.091 | 0.096 | 0.049 |

MPFI takes 5.7 to 14.4 times as long as Y; Y takes 22 to 102 times a glibc
call and 23 to 33 times a CUDA one. Before timing, the GPU's results were
checked against Y's CPU code: the same bits on 4,194,304 points per function;
CUDA's `double` lay inside Y's interval at every point (not a gate: a
`double` may be an ulp off). The game was running throughout, so the GPU
numbers may be slower than on an idle GPU. Built with `bf9b89de...dbda9`;
the final compiler writes the same `bench.ll` and `k.ptx` byte for byte.

## Suites

The suites of the build instructions except the zk one (it runs once, after
the last stage; the user said to leave it for now): `scripts/suites.sh`, with
`Y_REQUIRE_LEAN=1` and `Y_REQUIRE_GAPPA=1`, Gappa on the `PATH`, the GPU
visible and the new files marked with `git add -N` first, in a git worktree
of 0530a4a holding only this change (its `proofs/lean/.lake` a copy of the
main checkout's built Mathlib, not a symbolic link), 2026-12-20 20:19:17 to
21:01:59, Sober (Roblox) running throughout, Steam not, nothing measured
meanwhile (`raw/suites/`):

- cargo test: 1657 passed, 1 failed, 30 ignored;
- `cargo test -p y-gpu`: 8 passed, 1 ignored;
- python/tests: 268 OK; python/y_lang/tests: 204 OK.

The failure (`cargo_test_failures.txt`) was the known flaky test of
`docs/known_issues.md`, `zero_drift_scatter`
`every_launch_shape_gives_the_exact_totals`: CUresult 719 at the one-thread
launch, with Xid 109 CTX SWITCH TIMEOUT in the kernel log at that moment.
Run alone right after, with no source changed, the file passed 5 of 5
(`reruns.txt`), so every test has passed on the final code.
`generated_files_are_ignored`, which failed in the earlier records because
their worktrees linked `.lake`, passed. The ignored tests are those of the
earlier records.

While they ran, `docs/known_issues.md`'s Fixed row (it still said
`nobuiltin` on the definitions; no test reads that file) and the comment of
`scripts/objects.sh` were corrected. After them, no code changed: the
default run, the sweep, the object check and the probes were run again with
the final compiler (above); a comment of
`a_programs_own_sin_and_series_are_its_own` was corrected (it also said
definitions, and that the old compiler's program returned 5; it returns
0 + 4 + 2 = 6, as `raw/probes/` shows) and `tests/interval_functions.rs` was
run again alone, 4 passed (`reruns.txt`); then only this README, `raw/sweep/`,
`raw/suites/` and `SHA256` were written.

## Files

`scripts/`: `breaks.py`, `sweep.sh`, `sweep_one.sh`, `sweep_timing.sh`,
`objects.sh`, `callsite.py`, `callsite_trial.sh`, `probes.sh`,
`arb_check.py`, `bench/` (`build.sh`, `bench.ysu`, `k.ysu`, `driver.c`,
`plain.c`, `mpfi.c`, `ref.cu`, `host.c`, `summarize.py`), `suites.sh`,
`profile` (the pinned profile). `SHA256` lists every file.

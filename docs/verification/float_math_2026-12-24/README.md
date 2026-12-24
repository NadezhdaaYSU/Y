# Float functions and printing (2026-12-24)

Measured on 2026-12-24, committed on 2026-12-25.

## In short

- **Y has float functions now**: `sqrt`, `fma`, `exp`, `log`, `sin`, `cos`
  and `pow` on `F32` and `F64`. Every result is the exact real result
  rounded once (at most 0.5 ulp off), so the CPU and the GPU give the same
  bits. `print_f64` and `print_f32` print a float as Rust's `{}` does.
- **No wrong result was found.** 1.04 billion `F64` calls against MPFR, and
  218 million more with the slow path alone; `sqrt`, `exp`, `log`, `sin` and
  `cos` of every one of the 2^32 `F32` values, on the CPU and on the GPU;
  6.07 billion `F32` calls of `pow`; 4,194,304 calls of each function on the CPU
  and the GPU, the same bits.
- **Printing**: 522 million `F64` values and every one of the 2^32 `F32` values
  give exactly Rust's text; 8 million more texts are the same on the GPU.
- **It costs time.** On one CPU core a call takes 8 to 47 ns, 2.4 to 21 times as
  long as the C library's, which rounds 0.05% to 1.7% of these arguments
  wrongly; it is 26 to 70 times faster than MPFR, which is exact too. On an RTX
  4070 Ti SUPER the `F32` functions take 8 to 20 times as long as CUDA's (which
  round 6% to 30% wrongly), but the `F64` ones only 0.41 to 0.79 times as long:
  this GPU has few `F64` units, and Y uses integers.
- **What is proved and what is tested.** The error bounds that let a fast path
  decide are derived with exact fractions by a script; no proof assistant
  checked them or the code. The rest is testing.

## What changed

- `src/stdlib/math.ysu` (new): `exp`, `log`, `sin`, `cos`, `pow` and the two
  text functions, written in Y with integers only. The compiler adds those a
  program calls.
- `src/float_math.rs` (new): which calls are taken, with what types, and the
  messages of the refused ones; `src/llvm_emitter/float_math.rs` and
  `src/ptx_emitter/float_math.rs` (new) lower them; `src/cpu_emitter.rs`
  prints them as Rust.
- `src/reproducible.rs`: `@reproducible` code may call the seven functions; its
  read-back of the emitted code accepts an `fma` only where the program wrote
  one.
- `mul_hi_u64` and `clz_u64`: two built-ins the library needs.
- `tools/float_math/constants.py`: writes the library's constants and derives
  its error bounds; `tools/float_math/oracle.py`: the 8,429 reference results
  of `tests/float_math.rs`, computed with mpmath (`sqrt` and `fma` with exact
  integers).
- Found on the way and fixed: a kernel that called a plain function of the
  program named like a built-in got the built-in; `--emit-cpu` rounded some
  `F32` literals once where every other backend rounds twice; `let i: I32 =
  thread_idx_x();` left `i` without a type in a kernel; and with `x` an
  `F64`, `1.0 + x * x` was refused because the literal was taken as an
  `F32` (it now takes `x`'s type).

## How a result gets its last bit right

`sqrt` and `fma` are one machine instruction, which IEEE 754 requires to be
correctly rounded (on an x86-64 CPU without FMA, the C library's `fma`).

The other five compute the bits of the result with integers:

1. **Fast path.** The value as a 128-bit fixed-point number whose error is
   below a bound `eb` (`F64` `exp` 2^-71.48, `log` 2^-71.93, `pow` 2^-71.13,
   `sin` and `cos` 2^-72.75; `F32` `exp` 2^-59.94, `log` 2^-59.34, `sin` and
   `cos` 2^-59.22; what each is relative to is in `constants.py`). If the
   value is farther than `eb` from every middle of two floats, it rounds as
   the exact value does.
2. **Slow path.** Otherwise the same with 320 bits after the point. The
   `F32` functions of one argument do not have it: their fast path decides for
   all 2^32 arguments, which were run.
3. **A stop.** If 320 bits do not decide, the program stops with a message. No
   argument is known that gets there. `tests/float_math.rs` reaches the stop
   with a changed library.

`pow` first looks for the results that lie exactly on a float or in the middle
of two, which no precision could decide.

## The same bits, and the right ones

`scripts/compare.py` reads every raw file and fails if any of them reports a
wrong result, if a part is missing, or if the CPU's and the GPU's sums over
all `F32` arguments differ. `raw/compare.txt`: 0 problems.

| F64 | against MPFR | slow path alone, against MPFR | random calls | not decided | 1 in | wrong without the slow path |
|---|---|---|---|---|---|---|
| `exp` | 398.6 million | 70.8 million | 8.44 billion | 22,954 | 367,554 | 2,036 |
| `log` | 152.0 million | 22.3 million | 7.76 billion | 24,662 | 314,828 | 6,455 |
| `sin` | 164.9 million | 50.8 million | 8.60 billion | 9,826 | 874,991 | 356 |
| `cos` | 246.5 million | 55.5 million | 8.95 billion | 10,186 | 878,218 | 677 |
| `pow` | 81.0 million | 18.8 million | 3.57 billion | 12,403 | 288,045 | 618 |

- "Slow path alone" is the library with its fast path never deciding, so
  every result comes from the 320-bit path.
- The last columns count, on random arguments, how often the fast path did not
  decide, and how often it would then have been wrong. Every one of those
  arguments went to MPFR too, and the function was right on all of them. Of
  the 52 hard arguments in `tools/float_math/oracle.py`, 48 came from an
  earlier run of this kind (12.53 billion calls) and four, with subnormal
  results, from a short search; each is one the fast path alone rounds wrongly
  (`raw/rate.txt`, last line).
- `F32`: for `sqrt`, `exp`, `log`, `sin` and `cos`, every one of the 2^32
  arguments (`raw/f32_all.txt`). The reference is the C library's `F64`
  function where that value, taken to be off by up to 2^-50 of itself, leaves
  no doubt how to round to `F32`, and MPFR for the rest. Each process adds up a
  hash of (argument, result); the GPU ran all 2^32 arguments too, and its sums
  are the same (`raw/gpu_bits.txt`).
- `F32` `pow`: 6.07 billion made-up calls, by the same rule with 2^-49
  (`raw/f32_pow.txt`).
- On the GPU: 4,194,304 calls of each function (`raw/gpu_bits.txt`), the same
  bits as the CPU's; `sqrt` and `fma` on `F64`, and `fma` and `pow` on `F32`,
  also equal to MPFR.
- Text: `raw/text64.txt` and `raw/text32.txt` compare length and characters
  with Rust 1.97.1's `{}`; the longest `F64` text has 327 characters. On the
  GPU, a hash of the text of 4,000,000 values of each type equals the CPU's.

Arguments were made up to hit hard places too: next to 1 and to multiples of
pi/2, subnormal arguments and results, both ends of `exp`, few significant
bits, `pow` with exact and halfway results, and random bit patterns with NaN
and the infinities among them.

## Speed

| CPU, ns per call | Y | C library | it rounds wrongly | MPFR |
|---|---|---|---|---|
| `exp` | 20.5 | 1.1 | 0.08% | 530 |
| `expf` | 7.8 | 1.1 | 0.06% | 415 |
| `log` | 22.9 | 1.5 | 0.05% | 741 |
| `logf` | 11.5 | 1.1 | 0.40% | 661 |
| `sin` | 14.5 | 6.0 | 0.19% | 686 |
| `sinf` | 8.4 | 1.2 | 1.70% | 588 |
| `cos` | 14.0 | 5.9 | 0.12% | 471 |
| `cosf` | 8.4 | 1.3 | 1.05% | 428 |
| `pow` | 44.5 | 4.9 | 0.08% | 1,508 |
| `powf` | 46.5 | 2.2 | 0.06% | 1,317 |

| GPU, ps per call | Y | CUDA | Y takes | CUDA rounds wrongly |
|---|---|---|---|---|
| `exp` | 38.4 | 50.5 | 0.76 x | 6.51% |
| `expf` | 18.8 | 1.2 | 15.32 x | 30.08% |
| `log` | 56.7 | 100.3 | 0.57 x | 0.17% |
| `logf` | 41.5 | 2.1 | 19.59 x | 7.07% |
| `sin` | 47.8 | 62.1 | 0.77 x | 11.41% |
| `sinf` | 23.5 | 2.7 | 8.60 x | 15.01% |
| `cos` | 48.1 | 60.7 | 0.79 x | 13.13% |
| `cosf` | 23.0 | 2.8 | 8.16 x | 17.29% |
| `pow` | 119.3 | 288.0 | 0.41 x | 15.77% |
| `powf` | 98.2 | 6.0 | 16.26 x | 5.68% |
| `sqrt` | 28.8 | 25.4 | 1.13 x | 0.00% |
| `sqrtf` | 1.8 | 1.4 | 1.33 x | 0.00% |
| `none` | 3.4 | 1.2 | 2.83 x | - |
| `nonef` | 1.1 | 0.8 | 1.31 x | - |

- CPU: one core of a Ryzen 9 9950X, `clang -O2 -march=native`, 4,096 arguments
  with |x| from 1/8 to 32 and `pow`'s y from -8 to 8, 15 interleaved rounds,
  the least time. The C library is glibc 2.44. "Rounds wrongly" is the share
  of 2^23 more such arguments where its result is not the nearest float (it
  does not promise that; the errors are small). MPFR is run at 53 and 24 bits.
- GPU: an RTX 4070 Ti SUPER, 65,536 threads times 4,096 calls, 10 interleaved
  rounds, the least time, the whole launch divided by the calls. CUDA's
  functions are those of `nvcc -O3` with no fast-math flag. "none" is the loop
  without a call. "Rounds wrongly" is the share of 2^22 more such arguments
  where CUDA's result is not the nearest float (its manual states errors of up
  to a few ulp).
- The `F64` result is for a consumer GPU, whose `F64` units run at 1/64 of the
  `F32` rate. On a data-centre GPU, where they run at 1/2, CUDA's functions
  should be far faster; that was not measured.
- `sqrt` is the same instruction in both; the difference is the loop around
  it ("none").
- `raw/shape.txt`: registers, stack and instructions of every kernel; none
  spills.

## Planted bugs

`raw/planted_bugs.txt` lists 57 one-line changes to the library, the backends
and the checks, each with the tests that failed. 56 were caught. The one that
was not (number 26) changes nothing that can be printed: it matters only for a
number whose rounding interval ends exactly at a power of ten, the only such
`F64` is the one nearest 10^23, no `F32` is, and its text is the same either
way, because the digit it adds is a 0 that the text has anyway.

Five of the 56 passed every test at first, and tests were added for them: a
slow path that accepts two different roundings, and one that takes a wrong
power of two (`a_rounding_that_320_bits_do_not_decide_stops_the_program`); lost
bits in subnormal results (four hard arguments in the table); the check that
knows which values all threads share (`a_result_is_as_shared_as_its_arguments`);
and a program's own `fmaf` beside `fma`. The first 47 ran before those tests
and the last two fixes (the kernel's calls, the `F32` literals) were in; the
bugs planted in those two, and the survivors, ran after. The last five are in the
checker's rule for a literal beside arithmetic (`sqrt(1.0 + x * x)`), which was
fixed after the measurements. The compiler with that fix writes the same LLVM
and PTX, byte for byte, for all nine programs measured here.

## What this does not show

- The bounds are not checked by a proof assistant, and the code's rounding
  steps are analysed on paper and tested, not proved.
- For `F64` only samples can be run. A wrong result on an argument nobody tried
  is possible if a bound or the code is wrong there.
- One GPU and one CPU were used. The five library functions use integers only,
  so no other result is expected elsewhere; `sqrt` and `fma` rest on the
  machine's instructions.

## How to run it

From the repository root, after `cargo build --release`:

```sh
docs/verification/float_math_2026-12-24/scripts/run.sh WORK build f64 forced rate powf text64 f32 text32 gpu shape
docs/verification/float_math_2026-12-24/scripts/run.sh WORK speed_cpu speed_gpu
python3 docs/verification/float_math_2026-12-24/scripts/compare.py docs/verification/float_math_2026-12-24/raw --markdown
bash docs/verification/float_math_2026-12-24/scripts/controls.sh
```

`raw/tools.txt` names the tools. All raw files but `raw/speed_cpu.txt` and
`raw/speed_gpu.txt` were made while a background search ran on the same GPU,
which changes how long they take and not what they say; it was paused for the
two speed files, and no game was running then.

## Test suites

All suites except zk (it runs once after the last stage; the user said to
leave it for now), run for this commit on top of GitHub's main of 2026-12-25
(8bdc4c3, with the pull requests #254 to #257), in a worktree holding only
that and this change, with the GPU visible, Gappa on the PATH and
`Y_REQUIRE_LEAN=1 Y_REQUIRE_GAPPA=1`, `proofs/lean/.lake` copied in, after
`cargo build --release`, 2026-12-25 20:43:25 to 21:42:53
(`raw/suites/when`). The length-100 Golay search ran on the GPU beside them
the whole time; no game was seen at any note.

| Suite | Result |
| --- | --- |
| `cargo test` | 1,781 passed, 3 failed, 31 ignored |
| `cargo test -p y-gpu` | 8 passed, 1 ignored |
| `python/tests` | 272 OK |
| `python/y_lang/tests` | 204 OK |

No test reported a skip. The three failures, in tests this change does not
touch, run again alone on the same build (`raw/suites/reruns.txt`):
- `tests/ptx_f16_split_k.rs`,
  `the_split_choice_is_measured_and_then_kept_on_the_gpu`: the autotuner
  measured the 16x32 tile fastest (37.65 us against 44.97 us for 32x32), so
  its 128 tiles cover the 66 SMs and the split-K rule kept the kernel unsplit
  without measuring splits, where the test expects that second measurement.
  Which tile wins is a timing, and the GPU was shared. Alone it passed 5
  times of 5, with the Golay search and a game running.
- `tests/rado_results.rs`, two of its three tests, new in #257:
  `solver/check/rado_2026-12-25/recheck.py` sets the folder of the solver
  programs in its own process only, and Python 3.14 (3.14.10 here) starts
  pool workers with forkserver, not fork, so the workers looked for them in
  `bin/` at the repository's top, which does not exist (FileNotFoundError).
  Alone it fails the same way. With the folder handed to the workers when
  they start (a separate commit) it passes 3 of 3, and `recheck.py` passes
  197 of 197 certificates and 863 of 863 pairs.

The same change on 0c8df63, before #254 to #257, passed every suite
(2026-12-24 23:37:42 to 2026-12-25 00:30:34: `cargo test` 1,734 passed,
0 failed, 30 ignored; y-gpu 8 passed, 1 ignored; 272 and 204 OK), and a run
on cde42ab (#254 to #256) was stopped after 26 minutes, with 1,190 passed and
none failed, to take in #257. After the suites only this section,
`raw/suites/` and `SHA256` were written. The tests that read the
repository's files passed again on the final files (`raw/suites/reruns.txt`).
Local paths in the logs are written as `<repo>` (the worktree),
`<main checkout>` (where the Python environment lives) and `<tmp>`.

# Interval arithmetic in Y, 2026-12-12

Y has a new type, `Interval`: a pair of F64 ends that holds the true real
result of every operation. Comparisons give a `Tribool` (true, false or
unknown). It is lowered by the LLVM backend (native binaries and the JIT) and
by the PTX backend. Every other backend refuses it by name. The manual's 20.8
describes the language side. This folder holds the evidence: tests, deliberate
breaks, a sweep of every tracked program, and speed against plain F64, Boost
and MPFI on the CPU and against hand-written CUDA C on the GPU.

Everything here was run on 2026-12-12 on one machine (`raw/environment.txt`:
Ryzen 9 9950X, RTX 4070 Ti SUPER, driver 620.73.04, clang 23.1.5, CUDA 13.5).
Steam was running during every run; Sober (Roblox) was not
(`pgrep -x sober`, `pgrep -x steam` before each timed run). Every job ran
under `systemd-run --user --scope -p MemoryMax=... -p MemorySwapMax=0
-p OOMPolicy=continue nice`.

## What an interval is

| Value | Ends | Comes from |
|---|---|---|
| a non-empty interval | `lo <= hi`, no NaN, `lo` not +inf, `hi` not -inf; a zero end is +0 | `interval(a, b)`, literals, operations |
| the empty set | `[+inf, -inf]` | `empty()`, `intersect` of intervals that do not meet |
| NaI, not an interval | both ends NaN (`0x7FF8000000000000`) | `interval(a, b)` with `a > b`, a NaN end, `a = +inf` or `b = -inf`; a divisor holding 0; `sqrt` of an interval reaching below 0; `pow(x, n)` with `n < 0` |

An operation with a NaI operand gives NaI. Otherwise one with an empty
operand gives the empty set (`hull` excepted). The edge cases, decided:

| Case | Decision |
|---|---|
| NaN input | `interval` with a NaN end is NaI; `contains(x, NaN)` is unknown |
| infinite ends | allowed (`entire()` is `[-inf, +inf]`); `[+inf, +inf]` and `[-inf, -inf]` are NaI, as they hold no real |
| signed zeros | every zero end is stored as +0, so results never depend on the sign of a zero |
| subnormals | computed exactly like other values; a CPU that flushes them (FTZ or DAZ in MXCSR) stops the program, with its line, before any interval is computed |
| overflow | a high end that overflows rounds up to +inf, a low end down to -inf; a low end rounded down from a positive overflow is MAX |
| 0 times an infinity | the product counts as 0 (the reals inside are finite) |
| division by an interval holding 0 | NaI, never a half-infinite guess |
| `sqrt` of an interval partly below 0 | NaI, not the square root of the part at or above 0 |
| comparisons | true if the relation holds for every pair of reals inside, false if for none, else unknown (and unknown for NaI and the empty set) |
| `if` on a `Tribool` | refused; write `certainly(c)` or `possibly(c)` |
| literals | rounded outward from the decimal as written (`0.1` is the interval holding the real 0.1), not from its nearest F64 |
| `exp`, `log`, `sin` and the other C library functions | refused on an interval by name: the C library does not round them correctly |

## Why AVX-512 rounding on the CPU

Each rounded end is one AVX-512 instruction carrying its own rounding mode and
suppressing exceptions (`llvm.x86.avx512.mask.{add,sub,mul,div}.sd.round` and
`mask.sqrt.sd`, mode 9 for down and 10 for up; `vaddsd {rd-sae}` in the
assembly). The other way is to switch the global rounding mode (`fesetround`)
around ordinary operations. That was not chosen because:

1. LLVM assumes round to nearest unless every operation is a constrained
   intrinsic (`strictfp`). Ordinary operations can be folded, reordered or
   moved across a mode switch, and then they run in the wrong mode. With the
   mode inside the instruction there is nothing to move across.
2. The mode is visible in every instruction, so a test can read the optimized
   assembly and check that each operation kept it. `the_cpu_assembly_keeps_each_rounding`
   does this at `-O0` and `-O2`.
3. No mode switch is paid per operation.

The cost: a host without AVX-512, and `--portable`, refuse intervals by name.
Embedded rounding does not override FTZ and DAZ, and `mid` and plain F64 code
need round to nearest, so every function that uses intervals first reads
MXCSR and stops if FTZ, DAZ or a rounding mode other than nearest is set.

On the GPU, PTX has the mode in the instruction too: `add/sub/mul/div/sqrt.rm.f64`
for low ends and `.rp.f64` for high ends, never `.ftz` or `.approx`.

## Tests: `tests/interval.rs`, 12 tests

`raw/tests/interval_test_output.txt` is the final run (all 12 pass, nothing
skipped).

- **Every operation against an exact oracle.** 26 operations (`+ - * /`,
  `-x`, `sqrt`, `abs`, `square`, `pow`, `min`, `max`, `hull`, `intersect`,
  `interval`, `width`, `mid`, the six comparisons, `contains`, `subset`,
  `is_valid`, `is_empty`) on 4,689 cases: every pair of 33 hand-picked
  intervals (zeros of both signs, points, intervals straddling 0, the least
  subnormal, the least normal, 1's neighbours, near sqrt(MAX) to 2^512, MAX,
  `[-MAX, MAX]`, half-infinite intervals, `[-inf, +inf]`, the empty set and five
  forms of NaI); 3,000 random cases (seed 20261212) whose ends are drawn from
  48 special values (the subnormals, 2^-512, 0.1, 1/3, 2^53 + 2, MAX and its
  neighbour, ±inf, NaNs, and their negations), any bits, or modest values; and
  600 adversarial ones (sums and products at the edge of overflow and of
  underflow, exact results, perfect squares). Run natively at `-O0` and `-O2`,
  under `--jit` and on the GPU: 121,914 results each, 0 missing, 0 differences.
  The four runs give the same results bit for bit (`raw/tests/results_sha256.txt`;
  `cases.txt.xz` and `results_native-O2.txt.xz` are kept).
- **The oracle** (`tests/interval_oracle.py`) is written separately from the
  compiler: exact rationals (`fractions.Fraction`) with ±inf, each end rounded
  with `float()` and `nextafter`, square roots by exact squares, division from
  all four end quotients (the compiler picks two). Every end must be the
  tightest F64, bit for bit. `pow` must equal the oracle's own chain of
  rounded products, and that result must hold the exact power (3,239 checks).
  `the_oracle_fails_wrong_results_and_passes_exact_ones` feeds it an end one
  ulp too narrow, one too wide, a round-to-nearest end, a wrong Tribool and a
  missing result: each fails.
- **Literals**, 24 decimals (0.1, 0.2, 0.3, 123456789.123456789, 2^53 + 1,
  2^53 + 3, MAX, MAX + 0.5, a value below the least subnormal, the least
  subnormal's decimal, six of them negated, and others), as `interval(d, d)`
  and as `zero + d`, on the JIT and the GPU: 96 checked, 0 differences. A
  literal that would round to infinity is refused (it already was).
- **Misuses refused by name, each next to the accepted form**: 15 in host code
  (`if` on a Tribool, `!c`, `c && c`, an Interval beside an F64, `exp`, `sin`,
  `%`, `interval(2.0, 1.0)`, arithmetic on literals in `interval`, Interval to
  F64, an alias, `f64_to_bits`, `print_int`, `pow` with one argument, `match`)
  and 7 about where intervals may live (a struct field, a struct named
  `Interval`, an array, a kernel parameter, `GlobalMemory<Interval>`,
  `Out[0] = x`, `store(Out[0], x)`).
- **Backends without intervals refuse them by name**: `--emit-cpu`,
  `--emit-native`, `--target=r1cs`, `--emit-zk-ptx`, `--emit-coprocessor` and
  `--portable`, each next to the same program without intervals.
- **MXCSR**: FTZ, DAZ and the three other rounding modes each stop the program
  (`Y: line 1: the CPU's floating-point control register ...`, exit 1, no
  result printed) at `-O0` and `-O2`; the default state and an exception flag
  run and give 1/3 rounded up, `0x3FD5555555555556`.
- **The CPU assembly keeps each rounding**: at `-O0` and `-O2` every scalar
  add, subtract, multiply, divide and square root in the interval functions
  carries `{rd-sae}` or `{ru-sae}`, and nothing is fused into an FMA.
- **The GPU code keeps each rounding**: every `.f64` operation in the PTX has
  `.rm`, `.rp` or `.rn` (exactly 5 `.rn`, all in `mid`), no `.ftz`, no
  `.approx`, no F32 arithmetic; in the sm_89 SASS of `x * y + z`, 4 `DMUL.RM`,
  4 `DMUL.RP`, 1 `DADD.RM`, 1 `DADD.RP` and no plain or fused round-to-nearest
  `DMUL`, `DADD` or `DFMA`; division and square root keep `DFMA.RM` and
  `DFMA.RP` in ptxas's subroutines.
- **Loops and assignment** agree between the JIT and the GPU.
- **The debugger** (gdb, `-g`) shows `x = {lo = 1, hi = 2}` and `c = true`.

## Deliberate breaks: 61, 56 caught, 5 change nothing

`scripts/breaks.py` applies one change at a time, runs `tests/interval.rs`, and
writes the file back (a fresh mtime). `raw/breaks/run1/` is the first run of
60 breaks; `raw/breaks/run2/` reran three after the first run.

- Caught: 27 of 30 in the shared operations (`src/interval/ops.rs`: rounding
  direction, a missing product, the divisor tests, `-0`, empty and NaI order,
  `mid`'s overflow, comparison edges, `contains`, `subset`, `pow`'s sign and
  `n` cases, `abs`, `square`, `max`), 5 of 5 in literal rounding (I4 after
  the fix below), 6 of 7 in the LLVM
  lowering (modes swapped or nearest, MXCSR mask without FTZ or without DAZ,
  no MXCSR check, a `pow` product rounded the wrong way), 8 of 9 in the PTX
  lowering (`.rn` for `.rm` and for `.rp`, `pow`'s rounding, `lo(x)` not
  copied, assignment and compound assignment rebinding the name, a kernel not
  marked as using intervals, `mid` halving by 0.25), 7 of 7 in the type
  checker and 3 of 3 in the backends' refusal and the debugger. Every break's failing tests are
  in `breaks.json`.
- **I4, a gap the tests had**: an integer literal whose nearest F64 is above
  it was not stepped down. No test literal was such an integer (2^53 + 1
  rounds below). `9007199254740995` (2^53 + 3, nearest F64 2^53 + 4) was
  added to the literal list; I4 is caught since (`run2`).
- **Five change nothing**, by reasoning, and the tests agree:
  - O6, a divisor with high end 0 treated as negative: such a divisor holds 0
    (its low end is at most 0), so the result is NaI either way.
  - O7, the low end's divisor chosen by `> 0` instead of `>= 0`: it differs
    only when the dividend's end is 0, and 0 divided by either end of a
    positive divisor is 0 (a -0 is made +0).
  - O15, `hull` and `intersect` ignoring a NaI second operand: `min` and `max`
    return their second operand when a comparison is false, and every
    comparison with NaN is false, so both ends are NaN anyway. O15b, the same
    for the first operand, is caught.
  - L7 and P4, `pow`'s exponent halved with a signed instead of an unsigned
    shift (LLVM and PTX): inside the loop the exponent is above 0, where the
    two shifts agree.

## Every tracked program: the same output as before

`scripts/sweep_one.sh` compiled each of the 386 tracked `.ysu` files with the
compiler of 41ceb05 and with this one, each from a fresh folder holding the
pinned profile (`scripts/profile`), four ways: `--emit-guarantees`,
`--emit-llvm`, `--emit-llvm -g` and `--emit-ptx --no-autotune`.

- Guarantees tables: 363 the same, 23 the same refusal.
- LLVM modules: 299 the same, 87 the same refusal. With `-g`: the same.
- PTX: 214 the same, 172 the same refusal.

Same means the same exit code and the same bytes of output and log (paths
replaced). Controls (`raw/sweep/control/`): `sqrt2.ysu`, which uses intervals,
differs all four ways (41ceb05 refuses it); two programs with a literal that
rounds to infinity are refused by both with the same message.

## Speed

Method: correctness first, then timing. Each harness first checks that the
variants give the same bits and stops if they do not. Then 21 rounds; in each
round every variant runs once, in an order shuffled per round (seed 20261212).
The tables give the least time per element over the rounds; `raw/summary.csv`
also has the median and the greatest, the raw CSVs every measurement.

### CPU (one core, `taskset -c 4`; run 23:33:47 to 23:34:32)

The work: a degree-8 polynomial by Horner's rule on 2^20 subintervals of
[-1, 1] (MPFI on 2^18), and `+`, `*`, `/`, `sqrt` with `y = [0.75, 1.25]` on
2^22 subintervals. Coefficients are dyadic and the subinterval ends exact, so
every variant computes the same intervals. Interval variants return a
rotate-xor checksum of the ends' bits, which no rounding mode changes: all 64
pairs in `check.csv` are the same.

| ns per element | poly | add | mul | div | sqrt |
|---|---|---|---|---|---|
| Y `Interval` | 66.557 | 2.274 | 7.173 | 3.824 | 3.854 |
| Y `F64` | 1.606 | 0.869 | 0.491 | 0.722 | (Y has no F64 sqrt) |
| C `double` (`-ffp-contract=off`) | 1.689 | 0.847 | 0.471 | 0.721 | 1.385 |
| Boost.Interval 1.87, default | 473.381 | 18.077 | 19.344 | 19.902 | 111.076 |
| Boost.Interval, rounding mode set once (fastest) | 42.819 | 1.104 | 2.114 | 5.610 | 15.931 |
| MPFI 1.5.4 (53 bits) | 543.153 | 43.230 | 44.781 | 67.525 | 57.115 |

Y's interval is 41x its own F64 on the polynomial. Against Boost's fastest
setting it is 1.55x slower on the polynomial, 2.06x on `+` and 3.39x on `*`,
and faster on `/` (0.68x) and `sqrt` (0.24x). It is faster than Boost's
default setting and than MPFI everywhere. Y's `*` computes all eight rounded
end products and every operation checks for NaI, the empty set and
0 times an infinity; that this is the CPU cost was not measured.

Boost, two lessons. Boost's fast setting needs its rounding object in scope:
a first harness used `save_state_nothing`, which never set rounding up, and
gave ends narrower than the true result; the bit check against Y caught it.
And a running sum of ends, computed while Boost holds the mode at up, is not
the same sum as Y's (computed at nearest); the rounding-free checksum fixed
that. `scripts/bench_cpu/one.cpp` is the single-division check used then.

### GPU (RTX 4070 Ti SUPER; run 23:48:20 to 23:48:22)

The same polynomial on 2^22 subintervals, one thread per subinterval, each
kernel launched 10 times between two CUDA events per measurement.

| ns per element | least | median |
|---|---|---|
| Y `Interval` kernel | 0.8438 | 0.8713 |
| CUDA C, the same eight products, no NaI or empty checks | 0.4059 | 0.4148 |
| CUDA C, two products chosen by the signs (Boost's method) | 0.1886 | 0.1986 |
| Y `F64` kernel (`fma.rn.f64`) | 0.0391 | 0.0393 |
| CUDA C `F64` (`fma`) | 0.0391 | 0.0397 |

Checks before timing: the three interval kernels give the same ends on all
4,194,304 elements; both F64 kernels match the same fma chain run on the CPU;
and Y's GPU ends give the same rotate-xor checksum as Y's CPU ends
(`b9040cbf7062e7ce`, `29a95269440c5c89`; `raw/bench_gpu/cpu_checksum.txt`).

Y is 2.08x the same method in CUDA C. The SASS says why
(`raw/bench_gpu/sass_counts.txt`): Y's kernel has 249 instructions on the
FP64 unit (60 `DMUL`, 16 `DADD`, 173 `DSETP`) against 120 (60, 16, 44); the
extra `DSETP`s are the checks for NaI, the empty set, NaN products and -0
ends. On this card FP64 runs at 1/64 of the F32 rate, so they cost as much as
the products. The CUDA C references are written for this record; they are not
a library, and they do not have Y's semantics for NaI and the empty set.

## Not done, and open

- No speed work. Ways to recover the gap (skip checks a value's range rules
  out, use the sign-case method) are open; `docs/known_issues.md` lists them
  with these numbers.
- The MXCSR check is tested in native binaries only, not under `--jit`.
- The SASS check was run for sm_89 only.

## Suites

Run once on this tree, one after another, with the GPU visible, 2026-12-13
00:00:58 to 00:58:53 (`scripts/suites.sh`; `raw/suites/when`, `results.txt`).
Sober (Roblox) and Steam were running at the start; Sober closed during the zk
suite. New files were marked with `git add -N` first, so the gates that list
files with `git ls-files` saw them.

- `cargo test`: 1538 passed, 0 failed, 27 ignored.
- `cargo test --features zk`: 1796 passed, 0 failed, 51 ignored.
- `cargo test -p y-gpu`: 8 passed, 0 failed, 1 ignored.
- `python/tests`: 268 OK; `python/y_lang/tests`: 199 OK; `liby.so` built from
  these sources (no source file newer than it).

The ignored tests are marked `#[ignore]` in the source and were ignored before
this change. The known flake (`zero_drift_scatter`, Xid 109) did not occur.
A first start of the suites, before `git add -N`, was stopped after a few
minutes and is not counted.

## Files

- `scripts/breaks.py`: the deliberate breaks. `scripts/sweep_one.sh`,
  `scripts/profile`: the sweep. `scripts/summarize.py`: `raw/summary.csv`.
- `scripts/bench_cpu/`: `bench.ysu` (Y), `plain.c`, `boost.cpp`, `mpfi.c`,
  `driver.c`, `build.sh` (arguments: the Y compiler, the Boost include folder,
  the MPFI prefix), `one.cpp`. Run: `taskset -c 4 ./bench 21`.
- `scripts/bench_gpu/`: `k.ysu` (Y), `ref.cu`, `host.c`, `cpu_check.ysu`,
  `cpu_main.c`, `build_gpu.sh`, `sass_counts.py`.
- `raw/tests/`, `raw/breaks/`, `raw/sweep/`, `raw/bench_cpu/`, `raw/bench_gpu/`
  (with the PTX of both GPU benchmarks, compressed: the suite's gates read
  every tracked `.ptx` as a test artifact), `raw/environment.txt` (tools, the
  Boost and MPFI download addresses and SHA256), `raw/summary.csv`.
- `SHA256`: every file of this folder but itself.

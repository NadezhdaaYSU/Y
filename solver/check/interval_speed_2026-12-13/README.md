# Faster interval arithmetic, 2026-12-13

Interval arithmetic came in 3cf3a7d (record `../interval_2026-12-12/`), and
it was slow: a degree-8 polynomial took 66.6 ns per element on one CPU core
(Boost.Interval's fastest setting: 42.8 ns) and 0.84 ns on the GPU (CUDA C
with the same eight products: 0.41 ns). This change makes ordinary operands
fast. Every result keeps the same bits: the exact oracle still finds 0
differences natively, under `--jit` and on the GPU.

Now, least of 21 rounds: the polynomial takes **23.4 ns** on the CPU (1.82x
faster than Boost's fastest setting) and **0.204 ns** on the GPU (1.92x
faster than the eight-product CUDA C, 1.08x slower than CUDA C that picks
two products by sign and checks nothing).

## What changed

`+`, `-`, `*`, `/`, unary `-`, `sqrt` and `square` each have a fast path
now. A test decides: where it holds, the fast path runs, and it gives the
same bits as the full operation; where it fails, the old full operation
runs (NaI, the empty set, infinite ends, a divisor holding 0, ...). A test
that fails on operands the fast path could have handled only costs time.
The rules are written once (`src/interval/ops.rs`, "the fast paths"); each
backend picks the tests that are cheap for it.

**CPU** (LLVM backend and `--jit`): one floating-point comparison per
operation.

| Operation | Test | Fast result |
|---|---|---|
| `+`, `-`, `-x`, `sqrt` | the fast result has no NaN end | the two rounded ends; a zero low end made +0 |
| `*` | every end finite | all four end products rounded down and up; least and greatest |
| `/` | every end finite, and `y.lo * y.hi` rounded down is above 0 | two quotients picked by sign |
| `square` | `lo <= hi` | two products picked by sign |

For `+`, `-`, `-x` and `sqrt` the result test is enough: a NaI operand gives
a NaN end, and the empty set gives a NaN end or exactly `[+inf, -inf]`,
which is the empty set. "Every end finite" is one comparison too: the ends
are added (rounded up) into `s`, and `s - s` is NaN exactly when `s` is
infinite or NaN. The full operation is its own function (`noinline cold`),
so each use carries only the fast path and a call.

**GPU** (PTX): integer tests on the bits, because the GPU's F64 unit is much
slower than its integer unit. "Finite" is `|bits| < bits(+inf)`; signs come
from the sign bit; `*` picks two products down and two up by the signs of
the ends (four multiplies where all four pairs take eight). If the lanes of
a warp disagree, the warp runs both paths.

**Both backends:**

- `interval(a, b)` tests `b - a` rounded up `>= 0`: one comparison where
  `a <= b`, `a < +inf` and `b > -inf` were three. They decide the same (the
  comment on `ops::make` goes through every case).
- A -0 end is made +0 by `x + 0` rounded up on the CPU (one instruction, not
  a compare and a select) and by an integer compare of the bits on the GPU.

**How the CPU design was found** (`raw/explore/`; in-between versions of the
code, a debug build of the compiler, not this commit's code):

| Version | poly | `*` | `+` | Harness |
|---|---|---|---|---|
| 3cf3a7d (the old record) | 66.6 | 7.17 | 2.27 | full bench, 21 rounds |
| v1: tests on the operands (`abs(x) < inf`, joined with `and`) | 63.1 | 3.43 | 3.38 | full bench, 21 rounds |
| v2: result tests; `*` from four products, tests joined with `and` | 24.7 | 4.29 | 1.37 | full bench, 21 rounds |
| v2 with `*` by signs (selects) | 51.4 | 4.78 | 1.37 | `scripts/quick.c`, 15 runs |
| one comparison per test (this design) | 23.4 | 2.71 | 1.27 | `scripts/quick.c`, 15 runs |

In v1, LLVM turned `abs(x) < inf` into integer tests on the exponent, about
20 instructions per operation. In v2, the tests joined with `and` became
`setae %al`, `andb`, `orb` and mask moves. Each 8-bit `setcc` write depends on
the register's old value, which tied each loop pass to the one before.
Picking products by sign needs selects, and on the CPU these cost more than
the four extra products. The embedded rounding costs nothing: on this CPU
`vaddsd {ru-sae}` and `vmulsd {rd-sae}` run two per cycle with the same
latency as the plain instructions (2 and 3 cycles; `raw/uarch/`).

## Tests: `tests/interval.rs`, 12 tests, all pass

The oracle checks are the same as in 3cf3a7d: 26 operations on 4,689 cases,
natively at -O0 and -O2, under `--jit` and on the GPU. Each run has 121,914
results, and every end is checked bit for bit against the exact-rational
oracle: 0 differences (`raw/tests/`). The cases reach both paths: breaking a
fast path is caught for each operation (F1 to F16), and so is letting the
fast path run where it must not, for each operation on the CPU (T3, T6, T8
to T11) and for all at once on the GPU (P6). Two tests changed:

- `the_cpu_assembly_keeps_each_rounding` also reads the out-of-line full
  operations (`__y_iv_{add,sub,mul,div,sqrt,square,neg}_full`): every
  rounded instruction carries `{rd-sae}` or `{ru-sae}`, and nothing is fused.
- `the_gpu_code_keeps_each_rounding`: the SASS of `x * y + z` now has 6
  `DMUL.RM` and 6 `DMUL.RP` (2 each on the fast path, 4 on the full one),
  2 `DADD.RM` and 5 `DADD.RP` (one each per path of `+`, and one per
  `interval(a, b)` for its test). There is still no round-to-nearest `DMUL`,
  `DADD` or `DFMA`.

## Deliberate breaks: 47

`scripts/breaks.py` made each break alone, ran `tests/interval.rs`, and
wrote the source back. Run 01:33:00 to 03:17:31 (`raw/breaks/`).

- 39 change results and are caught.
- 4 change no result but are caught by the tests that read the x86
  assembly or the SASS: M2, L3, P8, P12.
- 4 change no result and nothing catches them: F12, T5, T7, P2 (explained
  below).

| Id | Break | Result |
|---|---|---|
| F1 | add fast path: a zero low end left -0 | caught: native, GPU, JIT |
| F2 | sub fast path: a zero low end left -0 | caught: native, GPU, JIT |
| F3 | sub fast path: the high end takes y's high end | caught: native, GPU, JIT |
| F4 | neg fast path: a zero high end left -0 | caught: native, GPU, JIT |
| F5 | mul by signs (GPU): M times M low end from (a, c), not (b, c) | caught: GPU |
| F6 | mul by signs (GPU): M times P high end from (a, c) | caught: GPU |
| F7 | mul by signs (GPU): the high end the lesser of its two products | caught: GPU |
| F8 | mul by signs (GPU): a zero high end left -0 | caught: GPU |
| F9 | mul by products (CPU): two of the four low products left out | caught: native, JIT |
| F10 | mul by products (CPU): a zero low end left -0 | caught: native, JIT |
| F11 | div fast path: the low end's divisor chosen the wrong way | caught: native, GPU, JIT |
| F12 | div fast path: the divisor's sign read from its low end | **changes nothing** (below) |
| F13 | div fast path: a zero high end left -0 | caught: native, GPU, JIT |
| F14 | sqrt fast path: the high end rounded down | caught: native, GPU, JIT, x86 asm |
| F15 | square fast path: the larger magnitude of a mixed interval taken as the smaller | caught: native, GPU, JIT |
| F16 | square fast path: a negative interval squared as a positive one | caught: native, GPU, JIT |
| T1 | finite_or_nan: s instead of s - s (an infinite end passes) | caught: native, JIT |
| T2 | finite_or_nan: the last end left out of the sum | caught: native, JIT |
| T3 | mul test (CPU): always passes | caught: native, JIT, x86 asm |
| T4 | div test (CPU): a product of 0 passes (> made >=) | caught: native, JIT |
| T5 | div test (CPU): the divisor's product rounded up | **changes nothing** (below) |
| T6 | div test (CPU): finiteness dropped | caught: native, JIT |
| T7 | square test (CPU): a point interval sent to the full operation (<= made <) | **changes nothing** (below) |
| T8 | square test (CPU): always passes | caught: native, JIT, x86 asm |
| T9 | add test (CPU): always passes | caught: native, JIT, x86 asm |
| T10 | sqrt test (CPU): always passes | caught: native, JIT, x86 asm |
| T11 | neg test (CPU): always passes | caught: native, JIT, x86 asm |
| T12 | no NaN test (CPU): only the low end looked at | caught: native, JIT |
| M1 | interval(a, b): a point refused (>= made >) | caught: MXCSR, native, GPU, JIT, literals |
| M2 | interval(a, b): h - a rounded down | caught: x86 asm, PTX/SASS (no result changes) |
| M3 | interval(a, b): a - h, not h - a | caught: native, GPU, JIT, literals, loops, gdb |
| L1 | LLVM: +0 made by x + 0 rounded down (keeps -0) | caught: native, JIT, x86 asm |
| L2 | LLVM: the fast path taken whatever the test | caught: native, JIT, x86 asm |
| L3 | LLVM: the full operation taken whatever the test | caught: x86 asm (no result changes) |
| L4 | LLVM: the slow path calls the operation itself, not its full version | caught: native, x86 asm; the JIT test looped forever (below) |
| P1 | PTX finite: +inf counted finite (lt made le) | caught: GPU |
| P2 | PTX finite: the sign bit kept (negative ends never finite) | **changes nothing** (below) |
| P3 | PTX nonneg: +0 counted negative (ge made gt) | caught: GPU |
| P4 | PTX nonpos: +0 counted positive (le made lt) | caught: GPU |
| P5 | PTX fix: +0 replaced, -0 kept | caught: GPU |
| P6 | PTX: the fast path taken where its test fails | caught: GPU |
| P7 | PTX: the fast result's ends swapped | caught: GPU, literals, loops |
| P8 | PTX: no branch over the full path (its result always replaces the fast one) | caught: PTX/SASS (no result changes) |
| P9 | PTX: + tests only x's ends | caught: GPU |
| P10 | PTX: / takes the plain finite test (a divisor holding 0 goes fast) | caught: GPU |
| P11 | PTX: sqrt takes the plain finite test (a negative low end goes fast) | caught: GPU |
| P12 | PTX: * takes the CPU's four products | caught: PTX/SASS (no result changes) |

**The four that change nothing:**

- **F12.** On the fast path the divisor does not hold 0, so both of its ends
  are nonzero and have the same sign. Reading the sign from the low end
  gives the same answer as reading it from the high end.
- **T5.** The `/` test needs only the sign of `y.lo * y.hi`. Rounded up, a
  positive product stays positive and a negative one becomes at most -0, so
  `> 0` decides the same. The one difference: a positive product too small
  for an F64 rounds down to 0, but up to the least subnormal. Rounded up, such
  divisors take the fast path, which is right for them too (both ends nonzero
  and of one sign).
- **T7.** With `<` in place of `<=`, a point interval `[a, a]` fails the
  `square` test and takes the full operation, which gives the same bits. It
  is only slower.
- **P2.** With the sign bit kept, every negative end looks "not finite" to
  the GPU test. Those operands take the full operation, which gives the same
  bits. It is only slower; no test measures speed. The benchmark would show
  it: about half of the polynomial's points are negative.

**L4 never finished.** The slow path called the operation itself. At -O2
that call became an endless loop, and the JIT test (which runs in the test
process) spun for 1 h 42 min until I stopped it by hand. The native test
and the assembly test had already failed. The harness has no time limit per
break; the next one should have one.

## Every tracked program: the same output as before

`scripts/sweep_one.sh` compiled each of the 392 tracked `.ysu` files with
3cf3a7d's compiler and with this one, four ways (`--emit-guarantees`,
`--emit-llvm`, `--emit-llvm -g`, `--emit-ptx --no-autotune`), each from a
fresh folder holding the pinned profile. Run 03:18:42 to 03:19:01
(`raw/sweep/`; the compilers' SHA-256 in `raw/sweep/compilers.txt`).

- Guarantees tables: 367 the same, 25 the same refusal.
- LLVM modules: 299 the same, 90 the same refusal, 3 different. With `-g`:
  the same counts.
- PTX: 214 the same, 177 the same refusal, 1 different.

The four that differ are exactly the tracked programs that use intervals,
all in `../interval_2026-12-12/`: `sqrt2.ysu`, the CPU benchmark
`bench.ysu`, `cpu_check.ysu` (LLVM) and the GPU benchmark `k.ysu` (PTX).
They differ because of the fast paths. `sqrt2.ysu` prints the same with
both compilers, natively and under `--jit` (`raw/sweep/control/`; the JIT
logs differ only in the line giving the compile time). The benchmarks below
check the other three.

## Speed

Each benchmark first checks every variant: interval variants of one workload
must give the same bits (each is the tightest for these operations), and
plain F64 variants must match each other. Then 21 rounds, each running every
variant once in an order shuffled per round (fixed seed). The tables give
the least time per element; `raw/summary.csv` has the least, median and
greatest. The sources are the same as in 3cf3a7d's record.

### CPU (one Ryzen 9 9950X core, `taskset -c 4`; run 03:19:30 to 03:20:11)

Sober (Roblox) was not running; Steam was, before and after
(`raw/bench_cpu/run1.others`). All 64 checks gave the same bits
(`raw/bench_cpu/check.csv`).

| ns per element | 3cf3a7d | now | Boost fast | Boost default | MPFI 1.5.4 | plain F64 (Y) |
|---|---|---|---|---|---|---|
| polynomial | 66.56 | **23.43** | 42.69 | 727.65 | 540.15 | 1.60 |
| `*` | 7.17 | **2.72** | 2.11 | 19.27 | 44.29 | 0.49 |
| `+` | 2.27 | **1.27** | 1.10 | 17.99 | 42.98 | 0.86 |
| `/` | 3.82 | **2.77** | 5.58 | 19.84 | 67.04 | 0.72 |
| `sqrt` | 3.85 | **2.72** | 15.91 | 33.49 | 56.83 | 1.37 (C) |

The 3cf3a7d column is that record's run. Against Boost's fastest setting, Y
is now 1.82x faster on the polynomial, 2.0x on `/` and 5.8x on `sqrt`, and
1.29x slower on `*` and 1.15x on `+`. Boost's default setting switches the
rounding mode around each operation; it varied a lot between the two
records' runs (polynomial 473 then 728 ns, `sqrt` 111 then 33 ns).

### GPU (RTX 4070 Ti SUPER, sm_89; run 03:20:24 to 03:20:25)

Steam was running, Sober was not (`raw/bench_gpu/run1.others`). Before the
run the GPU showed 11% use (`raw/bench_gpu/run1.gpu_before.csv`). The three
interval kernels gave the same ends on all 4,194,304 points. Y's GPU ends
give the same checksum as Y's CPU ends (`b9040cbf7062e7ce`,
`29a95269440c5c89`; `raw/bench_gpu/cpu_checksum.txt`).

| ns per element | 3cf3a7d | now |
|---|---|---|
| Y interval | 0.844 | **0.204** |
| CUDA C, all eight products, no checks | 0.406 | 0.391 |
| CUDA C, two products by sign, no checks | 0.189 | 0.189 |
| Y F64 / CUDA C F64 | 0.039 / 0.039 | 0.039 / 0.039 |

On the fast paths Y's kernel runs 66 F64 operations per point: 32
multiplies, 17 adds and subtracts, and 17 compares (counted in the PTX
outside the full-operation blocks). Counted statically, both paths
together have 288 FP64-unit SASS instructions (`raw/bench_gpu/sass_counts.txt`).

## Not done, and open

- `abs`, `pow`, `min`, `max`, `hull`, `intersect`, the comparisons and `mid`
  have no fast path; they are as in 3cf3a7d.
- On the CPU, `*` alone is still 1.29x Boost's fastest setting and `+` 1.15x.
  Boost picks the products with branches, which the CPU predicts right
  every time in that loop (every operand is positive).
- No test measures speed, so a break that only slows things (P2) passes
  the tests.

## Suites

Run on this tree, one after another, with the GPU visible, 2026-12-13
14:29:24 to 15:23:58 (`scripts/suites.sh`; `raw/suites/when`, `results.txt`).
Neither Sober (Roblox) nor Steam was running at the start or at any stage's end.
New files were marked with `git add -N` first, so the gates that list files
with `git ls-files` saw them.

- `cargo test`: 1538 passed, 0 failed, 27 ignored.
- `cargo test --features zk`: 1796 passed, 0 failed, 51 ignored.
- `cargo test -p y-gpu`: 8 passed, 0 failed, 1 ignored.
- `python/tests`: 268 OK; `python/y_lang/tests`: 199 OK; `liby.so` built from
  these sources (no source file newer than it).

The ignored tests are marked `#[ignore]` in the source and were ignored before
this change. The known flake (`zero_drift_scatter`, Xid 109) did not occur.
A first run on the same tree started at 03:23:59; the machine restarted at
03:37 during `cargo test`, after 162 test binaries had passed and none had
failed. It is not counted.

## Files

- `scripts/bench_cpu/`, `scripts/bench_gpu/`: the benchmarks (the same
  sources as 3cf3a7d's record); `build.sh` and `build_gpu.sh` say how to
  build and run them. `scripts/profile` is the pinned hardware profile
  (the GPU build sets `SM_VERSION=8.9` and `COMPUTE_CAPABILITY=8.9`).
- `scripts/uarch/`: the instruction timings (`rounding_cost.c`,
  `min_compare_cost.c`, `clock.c`).
- `scripts/quick.c`: the timing harness of the exploration.
- `scripts/breaks.py`, `scripts/sweep_one.sh`, `scripts/summarize.py`,
  `scripts/suites.sh`.
- `raw/tests/`, `raw/breaks/`, `raw/sweep/`, `raw/bench_cpu/`,
  `raw/bench_gpu/` (the PTX compressed: `k.ptx.xz`, `ref.ptx.xz`),
  `raw/uarch/`, `raw/explore/`, `raw/suites/`, `raw/summary.csv`.
- `SHA256`: the SHA-256 of every other file here.

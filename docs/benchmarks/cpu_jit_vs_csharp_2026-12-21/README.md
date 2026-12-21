# Y's CPU JIT against C#, measured fairly (2026-12-21)

## In short

- The earlier Y-against-C# reports (2026-10-06 to 2026-10-08) favoured Y in
  four ways, listed below. This record fixes them and runs Y and C# in one
  session, on the same CPUs, with every output checked.
- Both sides with profile-guided optimization (PGO): Y with a measured branch
  profile, and C# on .NET 10 as it runs by default (tiered, dynamic PGO).
  Y is faster on 10 of the 15 kernels and level on 5. "Faster" means C#
  took longer in all 7 paired processes, each by more than 2%. C# is not
  faster on any kernel.
- The old headline ratios shrink. The three string kernels go from 9.2-12.2x
  to 2.4-2.6x, and vec_dynamic_i64 from 2.7x to 1.7x. integer_branch is
  1.75x, recursive_fib 1.88x, indexed_memory 1.18x, and the four Vec kernels
  1.42-1.68x.
- Without a profile on either side, Y loses one kernel: float_recurrence,
  where C# is 1.9x faster (2.06 against 1.08 ms). The cause is shown below.
  LLVM turns the loop's rarely-taken `if` into a select, which lengthens the
  loop's dependency chain. With a profile, Y and C# are level on it.
- Only warm, steady-state speed is measured here. Compile time is not compared.

## What was unfair before

The older harness is tools/benchmark_cpu_jit.py with
benchmarks/cpu_jit/Program.cs. It and its reports are unchanged; each report
now carries a note pointing here.

| # | Before | Effect, measured in this record |
|---|---|---|
| 1 | C# ran with tiered compilation and ReadyToRun off. So .NET's dynamic PGO never ran, while Y used a branch profile trained on the timed inputs. | Small. On .NET 10, turning dynamic PGO on changes each kernel by -4% to +11% (run 2, cs10_nopgo / cs10_pgo from 0.96 to 1.11). |
| 2 | Only .NET 8 was measured. Its support ended on 2026-11-10. | .NET 10 makes indexed_memory 1.30x faster (0.163 to 0.126 ms). The other kernels change by at most 6%. .NET 11 is within 7% of .NET 10, except for the StringBuilder rows, which run 1.8-1.9x faster on it. |
| 3 | The three string kernels read the text one character at a time from a `StringBuilder`. Its indexer walks a list of chunks, so each read is slow. Normal C# calls `ToString()` once and scans the string. | Large. The StringBuilder version takes 2.8-3.2x as long on .NET 8 and 10, and 1.4-1.7x on .NET 11. The old code still runs here as three C#-only rows, `*_stringbuilder`. |
| 4 | Each process was pinned to one logical CPU (CPU 0) and warmed with 12 calls. | Harmless with tiering off, since nothing compiles in the background then. But default .NET cannot finish tiering on one CPU. With the real harness pinned to one CPU, 16 of 18 kernels were left at Tier0 or Tier1-OSR code (control below). Every process here gets two CPUs, 2 and 3. |

Numbers from different days must not be mixed. On the same code, today's
run is faster than the published 2026-10-08 medians on both sides:
- Y with PGO by 1.01-1.32x;
- C# with the old settings by 1.01-1.75x (string kernels against their
  StringBuilder rows).

Some kernels gained much more on the C# side than on Y's: recursive_fib
1.31x against 1.01x, and the strings 1.39-1.42x against 1.02-1.04x. So the
old setup also cost C# more than Y in a way this record does not isolate.
Its CPU (0, against 2-3), the number of CPUs, the .NET 8 patch release
(8.0.31, against 8.0.34) and the day all differ. Every ratio below comes
from one session.

## How it was measured

Six arms, each a separate process:

| Arm | What runs |
|---|---|
| y_default | Y, `JitOptions::default()`: every optimization, no profile |
| y_pgo | Y compiled instrumented, 12 training calls per kernel, recompiled with the branch profile |
| cs10_pgo | C# on .NET 10.0.16 as it runs by default: tiered compilation, dynamic PGO |
| cs10_nopgo | C# on .NET 10.0.16 with the old setting: tiering and ReadyToRun off |
| cs11_pgo | C# on .NET 11.0.1, default |
| cs8_old | C# on .NET 8.0.34 with the old setting (the published configuration, apart from the CPUs) |

- **Workers.**
  - Y: examples/cpu_jit_fair_bench.rs compiles the four kernel files of
    benchmarks/cpu_jit/ together.
  - C#: benchmarks/cpu_jit/fair/. Kernels.cs is the old Program.cs and
    Program.Helpers.cs kernels with one change: the string kernels call
    `ToString()` once. The old versions stay as C#-only rows.
  - The algorithms, widths and inputs are those of the old harness.
- **Training.** Y's profile is trained with seeds 123 + 17i for i < 12. The
  timed calls use i < 32, so the first 12 timed inputs are the training
  inputs. .NET's dynamic PGO also profiles the timed inputs, during warmup.
- **Warmup.** Every kernel runs for at least 1.5 s and 64 calls. C# also
  waits until nothing has been JIT-compiled for 0.5 s (the cap is 30 s).
  Before the first kernel, the C# worker runs its own timing code until
  nothing new is compiled for 1 s. It formats no output until every kernel
  has been timed.
- **Timing.** 11 rounds of 32 calls. Buffers a kernel writes are reset
  before each round, outside the timer. Every round must give the same
  outputs.
- **CPUs and order.** Every process runs under `taskset -c 2,3`. There are
  7 repeats, and the order of the arms rotates each repeat.
- **Checks.**
  - Each process's outputs are compared with the independent Python
    references of tools/benchmark_cpu_jit.py: integers exactly, floats to
    a relative 1e-12.
  - Also checked: indexed_memory's memory hash, short_circuit's counters,
    and the set of kernels.
  - Any difference stops the run.
- **Drop rule for C#.** A C# kernel sample is dropped, and counted, if:
  - anything was JIT-compiled on any thread while it was timed;
  - its warmup hit the 30 s cap; or
  - in a tiered arm, the JIT log (`DOTNET_JitStdOutFile` with
    `DOTNET_JitDisasmSummary=1`) does not show its final code as full Tier1.
- **Order check.** scripts/controls/order_check.py also checks that each
  kernel's last compile in the log comes before the first compile of the
  next kernel. That rules out a Tier1 compile that started during timing
  and finished after it.
- **Statistics.**
  - Per process: the median of the 11 round means.
  - Tables: the median over the 7 processes.
  - Paired ratio: C# / Y within each repeat, given as the median and the
    lowest and highest of the 7. These ranges are not confidence intervals.

## Results (run 2: 2026-12-21 18:53-19:16 +03:00, no game running, 0 samples dropped)

Median ms per call:

| kernel | y_default | y_pgo | cs10_pgo | cs10_nopgo | cs11_pgo | cs8_old |
|---|---:|---:|---:|---:|---:|---:|
| integer_branch | 0.5862 | 0.5841 | 1.0235 | 1.0312 | 1.0213 | 1.0102 |
| recursive_fib | 0.1561 | 0.1536 | 0.2895 | 0.2898 | 0.2898 | 0.2922 |
| float_recurrence | 2.0593 | 1.0814 | 1.0779 | 1.0813 | 1.0810 | 1.0812 |
| indexed_memory | 0.1065 | 0.1063 | 0.1255 | 0.1258 | 0.1261 | 0.1629 |
| unsigned_mix | 0.4500 | 0.4495 | 0.4499 | 0.4503 | 0.4499 | 0.4509 |
| float_dot | 0.0952 | 0.0949 | 0.0954 | 0.0953 | 0.0953 | 0.0953 |
| short_circuit | 1.7915 | 1.7896 | 1.7778 | 1.7694 | 1.7642 | 1.7776 |
| binary_search | 1.4596 | 1.4187 | 1.4140 | 1.4518 | 1.4097 | 1.4080 |
| string_scan | 0.0360 | 0.0368 | 0.0901 | 0.0869 | 0.0900 | 0.0873 |
| vec_scan_append | 0.0604 | 0.0632 | 0.0917 | 0.0880 | 0.0896 | 0.0919 |
| vec_dynamic_byte | 0.0625 | 0.0631 | 0.0901 | 0.0899 | 0.0841 | 0.0896 |
| vec_dynamic_i64 | 0.0371 | 0.0391 | 0.0658 | 0.0638 | 0.0646 | 0.0639 |
| string_bulk_append | 0.0313 | 0.0288 | 0.0752 | 0.0834 | 0.0755 | 0.0884 |
| string_scan_helper | 0.0369 | 0.0359 | 0.0859 | 0.0897 | 0.0906 | 0.0879 |
| vec_scan_append_helper | 0.0603 | 0.0604 | 0.0882 | 0.0900 | 0.0855 | 0.0866 |
| string_scan_stringbuilder | | | 0.2519 | 0.2508 | 0.1301 | 0.2542 |
| string_bulk_append_stringbuilder | | | 0.2372 | 0.2501 | 0.1309 | 0.2538 |
| string_scan_helper_stringbuilder | | | 0.2497 | 0.2650 | 0.1306 | 0.2555 |

Paired C# / Y: the median (lowest-highest pair, pairs Y won). Above 1 means
Y is faster.

| kernel | both PGO: cs10_pgo / y_pgo | neither: cs10_nopgo / y_default | each default: cs10_pgo / y_default | .NET 11: cs11_pgo / y_pgo |
|---|---:|---:|---:|---:|
| integer_branch | 1.75 (1.74-1.78, 7/7) | 1.77 (1.72-1.83, 7/7) | 1.75 (1.73-1.77, 7/7) | 1.75 (1.74-1.80, 7/7) |
| recursive_fib | 1.88 (1.85-2.13, 7/7) | 1.86 (1.85-1.88, 7/7) | 1.86 (1.85-2.04, 7/7) | 1.87 (1.86-1.95, 7/7) |
| float_recurrence | 1.00 (0.99-1.00, 5/7) | **0.53** (0.52-0.54, 0/7) | **0.52** (0.52-0.53, 0/7) | 1.00 (0.99-1.02, 3/7) |
| indexed_memory | 1.18 (1.16-1.19, 7/7) | 1.18 (1.16-1.19, 7/7) | 1.17 (1.16-1.18, 7/7) | 1.18 (1.17-1.56, 7/7) |
| unsigned_mix | 1.00 (1.00-1.00, 6/7) | 1.00 (0.98-1.03, 4/7) | 1.00 (0.98-1.00, 2/7) | 1.00 (1.00-1.02, 6/7) |
| float_dot | 1.01 (1.00-1.02, 6/7) | 1.00 (1.00-1.02, 6/7) | 1.00 (1.00-1.02, 6/7) | 1.00 (1.00-1.01, 5/7) |
| short_circuit | 1.00 (0.99-1.03, 3/7) | 0.99 (0.98-1.00, 2/7) | 1.00 (0.98-1.01, 2/7) | 0.99 (0.98-1.01, 3/7) |
| binary_search | 0.99 (0.97-1.08, 3/7) | 0.99 (0.99-1.02, 3/7) | 0.97 (0.95-1.06, 2/7) | 0.99 (0.98-1.02, 3/7) |
| string_scan | 2.45 (2.28-2.55, 7/7) | 2.42 (2.37-2.62, 7/7) | 2.52 (2.34-2.60, 7/7) | 2.45 (2.13-2.50, 7/7) |
| vec_scan_append | 1.45 (1.35-1.47, 7/7) | 1.46 (1.45-1.48, 7/7) | 1.51 (1.42-1.54, 7/7) | 1.43 (1.36-1.52, 7/7) |
| vec_dynamic_byte | 1.42 (1.39-1.69, 7/7) | 1.45 (1.43-1.45, 7/7) | 1.44 (1.39-1.72, 7/7) | 1.34 (1.30-1.44, 7/7) |
| vec_dynamic_i64 | 1.68 (1.62-1.72, 7/7) | 1.72 (1.70-1.81, 7/7) | 1.77 (1.71-1.80, 7/7) | 1.65 (1.64-1.76, 7/7) |
| string_bulk_append | 2.61 (2.58-3.46, 7/7) | 2.67 (2.62-2.74, 7/7) | 2.38 (2.35-3.19, 7/7) | 2.64 (2.48-3.40, 7/7) |
| string_scan_helper | 2.38 (2.35-2.62, 7/7) | 2.43 (2.28-2.59, 7/7) | 2.31 (2.30-2.56, 7/7) | 2.48 (2.29-2.55, 7/7) |
| vec_scan_append_helper | 1.46 (1.44-1.52, 7/7) | 1.49 (1.47-1.55, 7/7) | 1.46 (1.44-1.52, 7/7) | 1.41 (1.39-1.59, 7/7) |

Counts: "Y" means all 7 pairs are above 1.02, "C#" means all 7 are below
0.98, and anything else is level.

| comparison | Y faster | level | C# faster |
|---|---:|---:|---:|
| both PGO (cs10_pgo / y_pgo) | 10 | 5 | 0 |
| neither (cs10_nopgo / y_default) | 10 | 4 | 1 (float_recurrence) |
| each as it runs by default (cs10_pgo / y_default) | 10 | 4 | 1 (float_recurrence) |
| .NET 11 (cs11_pgo / y_pgo) | 10 | 5 | 0 |
| old C# settings, today (cs8_old / y_pgo) | 10 | 5 | 0 |

The 5 level kernels are float_recurrence, unsigned_mix, float_dot,
short_circuit and binary_search. Their paired medians lie between 0.99
and 1.01.

## The old ratios against the fair ones

| kernel | published 2026-10-08, RyuJIT / Y | fair, cs10_pgo / y_pgo | old C# settings today, cs8_old / y_pgo |
|---|---:|---:|---:|
| integer_branch | 1.85 | 1.75 | 1.73 |
| recursive_fib | 2.48 | 1.88 | 1.87 |
| float_recurrence | 1.01 | 1.00 | 1.00 |
| indexed_memory | 1.57 | 1.18 | 1.53 |
| unsigned_mix | 1.00 | 1.00 | 1.00 |
| float_dot | 0.98 | 1.01 | 1.00 |
| short_circuit | 1.10 | 1.00 | 1.00 |
| binary_search | 0.96 | 0.99 | 0.99 |
| string_scan | 9.21 | 2.45 | 2.36 |
| vec_scan_append | 1.48 | 1.45 | 1.45 |
| vec_dynamic_byte | 1.62 | 1.42 | 1.42 |
| vec_dynamic_i64 | 2.73 | 1.68 | 1.64 |
| string_bulk_append | 12.22 | 2.61 | 3.07 |
| string_scan_helper | 9.71 | 2.38 | 2.40 |
| vec_scan_append_helper | 1.54 | 1.46 | 1.44 |

The published column divides separate medians, from
docs/cpu_jit_vs_ryujit_all_workloads_2026-10-08.md. Its string rows used the
StringBuilder kernels, and the last column uses the `ToString()` ones.

The StringBuilder rows against Y with PGO, as the old reports compared them:
- string_scan: 6.9x on .NET 8, 6.9x on .NET 10 and 3.5x on .NET 11.
- string_bulk_append: 8.8x, 8.3x and 4.5x.
- string_scan_helper: 7.1x, 7.0x and 3.6x.

The 9.13x bulk-String figure in docs/cpu_jit.md and NOTEBOOK.md came from a
StringBuilder kernel on .NET 8 with one CPU. The fair figure is 2.61x.

## Why Y loses float_recurrence without a profile

```
while i < n { x = x * 1.000001 + 0.0000003; if x > 2.0 { x = x - 1.9999; } i = i + 1; }
```

The `if` is almost never taken, and each step depends on the step before it.
- **Without a profile**, LLVM turns the `if` into a `select`
  (raw/float_ir/float_recurrence_ir.txt). On x86 that becomes a compare and a
  masked move (raw/float_ir/float_recurrence_default.s). So each step waits
  for a multiply, an add, then a subtract and compare and a masked move.
- **With the profile**, the `if` stays a branch, marked rarely taken
  (`!prof`). Each step waits only for the multiply and the add; the branch is
  predicted (float_recurrence_pgo.s).
- At about 5.5 GHz, 2.06 ns per step is about 11 cycles, and 1.08 ns about 6.
- C#'s RyuJIT keeps a plain branch both with tiering off and at Tier1 with
  dynamic PGO (raw/float_ir/csharp_float_recurrence_net10_*.txt). Its times
  are 1.081 and 1.078 ms.

LLVM's SelectOptimize pass is meant for this case. With it turned on
(`llc -disable-select-optimize=false`), it does not change this loop on x86:
float_recurrence_default_selopt.s still has the compare and masked move.

The assembly is an `llc -O3 -mcpu=native` rebuild of the JIT's optimized IR
(scripts/float_ir_probe.rs), not the live code. The IR is the JIT's own.
Fixing this is the next stage; nothing here changes the compiler.

## What Y's profile changes

y_default / y_pgo (above 1: the profile helps):
- float_recurrence 1.90; string_bulk_append 1.09; binary_search 1.03;
  string_scan_helper 1.03; recursive_fib 1.02.
- The profile makes three kernels slower: vec_scan_append 0.955,
  vec_dynamic_i64 0.950 and string_scan 0.978.
- The rest are within 1%.

## Run 1, and why it dropped 56 samples

Run 1 (18:25-18:45, no game running) used an earlier C# harness:
scripts/csharp/Program.run1.cs, with the difference in run1_to_run2.diff.
- That harness formatted each kernel's JSON right after timing it, and did
  not run its own timing code before the first kernel.
- Its kernels, runner and Y worker are the same as run 2's.
- The file was rebuilt by replaying this session's recorded edits. Replaying
  the later edits on it gives today's Program.cs byte for byte.

Run 1 dropped 56 C# samples:
- Which: integer_branch, recursive_fib, float_recurrence and unsigned_mix,
  in all 7 cs10_pgo and all 7 cs11_pgo processes.
- Why: 1 to 5 JIT compiles while timed.
- What the logs show: the compiles were harness code (`Int64.Equals`,
  number formatting, LINQ) moving up tiers on .NET's background thread.
  The kernels were already at Tier1.
- So the guard worked as meant. It could not tell harness code from kernel
  code, so the harness was fixed instead. Run 2 dropped nothing.

The two runs agree. Of the 82 arm and kernel cells valid in both:
- Y's medians differ by at most 1.5%;
- C#'s by at most 7.2%, at cs10_pgo string_scan_helper.

## Checks that the guards can fail

- **Tampering** (scripts/controls/tamper_check.py, raw/controls/tamper_check.out).
  - The 42 untouched run-2 records still pass with no drops.
  - 12 broken copies were each refused or dropped:
    - an integer output + 1, on Y and C#;
    - a StringBuilder row's output, checked against its `ToString()`
      twin's reference;
    - a float output times 1 + 1e-11, and times 1 - 1e-11;
    - a changed memory hash, and changed counters;
    - a missing kernel, and a missing output;
    - one JIT compile while timed, and a capped warmup;
    - a tiered process whose last JIT log entry is Tier1-OSR.
- **Order check** (raw/controls/order_check_*.out). All 238 kernel pairs of
  run 2 are in order. A copy of one log with IntegerBranch's Tier1 line
  moved to the end is reported.
- **Warmup that does not wait** (scripts/controls/short_warmup_mutant.diff,
  raw/controls/short_warmup/). The C# worker was rebuilt without the 0.5 s
  quiet window and run with a 0.01 s warmup on .NET 10 (tiered).
  - All 18 kernels were dropped.
  - Some had JIT compiles while timed; the rest ended at Tier0 or
    Tier1-OSR code.
- **One CPU** (raw/controls/one_cpu/). The real worker on .NET 10, tiered,
  under `taskset -c 2`.
  - 16 of 18 kernels were dropped: 15 left at Tier0 or Tier1-OSR, and
    binary_search with 8 compiles while timed.
  - The other two, float_recurrence and short_circuit, reached full Tier1
    with nothing compiled while timed.
  - The quiet window alone did not catch this. On one CPU, .NET waits about
    1 s before counting calls, longer than the 0.5 s window, so the warmups
    ended after 1.2-2.4 s. The final-tier check caught it.

## The probe (earlier the same day, 18:07-18:16, no game running)

Before the runner existed, a probe ran 3 rounds of {old setting, default} x
{.NET 8, 10, 11} on CPUs 2-3 (scripts/probe/, raw/probe/). It found:
- the StringBuilder cost;
- that dynamic PGO changes little;
- the one-CPU tiering problem (raw/probe/tiers_1cpu_vs_2cpu/).

It is exploratory:
- Its kernels printed a check value, but the probe did not compare those
  values with references.
- Its "estimated C# / Y" column divides by the published Y numbers of
  2026-10-08. That is the cross-day mixing this record warns against, and
  those estimates are not results.

## Limits

- **What is timed.** Warm steady state only. Compile time is not compared:
  Y compiles each module from source (instrumented, trained and compiled
  again for y_pgo), and .NET tiers from IL in the background. The older
  reports measured preparation, with their own limits.
- **Different runtimes.**
  - Y keeps strings as bytes and frees inside the timed call. C# uses UTF-16
    strings, `List<T>` and its garbage collector.
  - The C# allocation and collections during the timed rounds are kept in
    raw/run2/raw/*.json and summed in raw/controls/analysis.txt, part 5.
  - For example, vec_dynamic_i64 allocates about 262 KB per call, on the
    large object heap. Over 7 processes it saw 99 gen-2 collections.
- **Calls.** The C# kernels are `NoInlining`, as before. Y's are called
  through function pointers.
- **Sample size.** One machine, one day, 7 processes per arm. The ranges are
  the lowest and highest pair.
- **Frequency.** The CPU frequency was not fixed. The CPUs used the
  amd-pstate-epp driver, the powersave governor, balance_performance and
  boost on.
- **.NET 11** is a short-term release.

## Machine and software

- **Hardware:** AMD Ryzen 9 9950X, 16 cores and 32 threads. Every process
  ran on logical CPUs 2 and 3.
- **System:** Linux 7.3.6-2-cachyos.
- **Y side:** rustc 1.97.1 and LLVM 23.1.5.
- **C# side:** the SDKs are listed in raw/dotnet_sdks.txt, each with the
  SHA-512 that matched Microsoft's releases.json.
- **Code:** commit 948f409, with one tracked change. That change is
  .ysu_exact_gemm, a tile-choice file read only by the Python exact GEMV
  code; the CPU JIT does not read it. The new runner and workers were not
  yet committed; scripts/ holds the exact copies.
- **Load:** no game ran during either run or the controls (Sober and Steam
  were checked at every step; see when.txt).

## Suites

The suites of the build instructions, all except zk, ran from
`scripts/suites.sh`. The zk suite runs once, after the last stage; the user
said to leave it for now.
- **Where:** a git worktree of 948f409 holding only this change, its
  `proofs/lean/.lake` a copy.
- **Settings:** the GPU visible, Gappa on the `PATH`, `Y_REQUIRE_LEAN=1` and
  `Y_REQUIRE_GAPPA=1`, new files marked with `git add -N` first.
- **When:** 2026-12-21 19:30:24 to 20:09:35, with no game running.

Results (raw/suites/):
- cargo test: 1666 passed, 1 failed, 30 ignored;
- y-gpu: 8 passed, 1 ignored;
- python/tests: 268 OK;
- python/y_lang/tests: 204 OK.

The one failure was `tests/generated_files_are_ignored.rs`
`no_tracked_file_is_ignored`. It is older than this change: commit 948f409
broke it.
- 948f409 force-added three small certificates of its record,
  `solver/check/interval_prove_2026-12-20/raw/long_numbers/*.ycert`, which
  `.gitignore`'s `*.ycert` matches.
- Its own suites ran before the commit, while those files were untracked,
  so the test could not see them.

The fix is a `.gitignore` exception for that one folder; `*.ycert` is still
ignored everywhere else, checked with `git check-ignore`. With it, and no
other file changed, the test passed 2 of 2 in the same worktree
(raw/suites/reruns.txt). So every test has passed on the final code.

After the suites, only this section, raw/suites/ and SHA256 were written.

## Files

- `scripts/`
  - `benchmark_cpu_jit_fair.py`, `cpu_jit_fair_bench.rs`: copies of the
    runner and the Y worker.
  - `csharp/`: the C# worker, plus run 1's Program.cs and the diff between
    the two.
  - `controls/`: the tamper, order and analysis scripts, the control runner
    and the short-warmup diff.
  - `probe/`: the probe.
  - `float_ir_probe.rs`: the probe for float_recurrence's code.
  - `commands.txt`: every command.
  - `suites.sh`: the suites.
- `raw/`
  - `run2/`, `run1/`: per process, the JSON (`raw/`) and the .NET JIT log
    (`jit/`). Also `when.txt` (times and games), `summary.json`,
    `summary.md`, and `run.log` with local paths masked.
  - `controls/`: the two control runs, the checks' outputs and
    `analysis.txt`.
  - `probe/`: the probe's outputs and summary.
  - `float_ir/`: float_recurrence's IR, its rebuilt assembly with and
    without a profile, and C#'s code for it on .NET 10.
  - `dotnet_sdks.txt`
  - `suites/`: the suites' results.
- `SHA256`: a hash of every other file. Check it with `sha256sum -c SHA256`
  from this folder.

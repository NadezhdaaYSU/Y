# The same bits everywhere: `@reproducible` and run records, 2026-12-16 to 2026-12-19

A scientist who publishes a number computed by a program should be able to
say: run this, on any machine, and you get these bits. Before this change
Y could not promise that. A float operation could round differently on the
CPU and the GPU (the LLVM backend computed an `F32` operation beside a
literal in `F64`; the PTX backend fused `a * b + c` into one `fma` and
divided `F32` with `div.approx`), a NaN had different bits on each, and a
kernel's result could depend on the launch shape. Now `@reproducible` on a
function or a kernel asks for the same bits on every backend, GPU, launch
shape and run: the compiler accepts only what it can make so, refuses
anything else by name, and checks at run time what it cannot decide at
compile time. `--record` writes what ran and what it gave; `--rerun`, on
any machine, runs it again and compares the bits. The manual (20.12) is for
users; this record says how it was built, what was tested, what was broken
on purpose, what it costs, and what three machines gave.

Machine: AMD Ryzen 9 9950X (16 cores, 32 threads), 46 GB, RTX 4070 Ti SUPER
(sm_89, driver 620.73.04), Linux 7.3.6-2-cachyos, glibc 2.44, rustc 1.97.1,
clang 23.1.5, ptxas from CUDA 13.5 (and CUDA 12.8's, from Triton, for
sm_60 to sm_72, which CUDA 13 dropped), Python 3.14.10. Two other machines: a
Kaggle notebook with a Tesla T4 (sm_75) and an Intel Xeon CPU, and a Modal
container with an H100 (sm_90) (their section below). Each raw file with times says whether Sober (Roblox) or Steam was
running; neither was at any measurement here.

## What was asked, and decided

Decided with the user on 2026-12-16:

- the flags are `--record=FILE` and `--rerun FILE`, not subcommands;
- a NaN that leaves a `@reproducible` function (its return value, a store,
  `f32_to_bits`/`f64_to_bits`) becomes one fixed quiet NaN on every
  backend (0x7FC00000, 0x7FF8000000000000) and the program goes on;
- the scope: scalar `@reproducible` functions on the native, JIT and GPU
  backends; kernels where each thread writes only its own element; and
  exact grid sums (`@ZeroDrift` with `drift_add_to`) in `@reproducible`
  kernels. No local arrays in this stage.

Decided while building it (each explained where it is described):

- An allow-list: `src/reproducible.rs` accepts a short list of forms and
  refuses everything else, naming it, so a construct it does not know is
  refused rather than assumed safe.
- The compiler reads back the code it emitted (LLVM and PTX) and refuses
  the program if it holds an instruction whose result could differ.
- In a `@reproducible` kernel the `@ZeroDrift` representation is chosen by
  a fixed rule, not by this machine's measured costs (another GPU could
  measure another order, and representations round terms and stop on
  overflow differently), and the `@ZeroDrift` checks are Y stops that say
  why, not a bare `trap`.
- A launch-wide check that fails is reported by one thread; the others
  leave without writing (found by the deliberate-break run: below).
- On the CPU, a `@reproducible` function that computes with floats checks
  MXCSR where it is entered from outside `@reproducible` code, not in every
  call: it is emitted as an entry `f` that checks and calls its body
  `f.rp`, which `@reproducible` callers call directly. With a check in
  every function a loop of small functions ran 20 times slower than its
  plain twin (Cost, below). Under `-g` each function stays one definition
  that checks on entry, so the debug information describes the function
  as written.
- A float literal is the `F64` nearest its decimal, as everywhere in Y,
  and beside an `F32` that `F64`'s nearest `F32`. For a literal of more
  than 17 digits just beside a point halfway between two `F32` values this
  is not the `F32` nearest the decimal (1.00000005960464477539062500000000000001
  becomes 1.0, not 1 + 2^-23). Every backend does the same, so results
  agree; the manual first said "its nearest value", which was not exact,
  and now states the rule.
- Float `!=` in every PTX kernel is `setp.neu`, true for a NaN as on the
  CPU; a float function that ends without `return` gives 0.0 in valid LLVM
  (`ret float 0` was refused by clang).

## Every difference found

Found while building and testing this stage, each fixed unless it says
otherwise:

1. **Float `!=` on the GPU** (every kernel, not only `@reproducible`):
   `setp.ne.f32` is false when either side is a NaN, so `x != x` was false
   for a NaN on the GPU and true on the CPU. Now `setp.neu`. No tracked
   kernel used a float `!=` (the sweep below).
2. **A float function falling off its end** gave `ret float 0`, which clang
   refuses ("integer/byte constant must have integer/byte type"), checked
   with f61383b's compiler. Now `ret float 0.0`.
3. **No kernel that can stop assembled below sm_80** (from f61383b, the
   previous stage). Its stops are `.noreturn` functions, which ptxas takes
   from PTX ISA 6.4 on; sm_70 and sm_75 declared 6.3 and sm_60 to sm_72
   less, and ptxas said "Feature '.noreturn' requires PTX ISA .version 6.4
   or later". Found when PTX for the Kaggle T4 would not assemble. Of the
   532 tracked programs, 8 kernels failed at sm_75 and at sm_61: exact
   decode attention (in `tests/` and in `python/y_lang/exact/`), five NTT
   kernels and `tests/ptx_integer_ops.ysu` (`raw/arch/`). A module that can
   stop now declares at least 6.4; one that cannot keeps its card's floor.
4. **A CUDA driver crash.** When each of 2^31 + 1024 threads printed and
   stopped (`__assertfail`), the driver's event thread sometimes crashed
   the process (SIGSEGV in libcuda.so.1 in `cuCtxSynchronize`, driver
   620.73.04, core dumps read with `coredumpctl`), when other processes
   used the GPU. It failed `a_kernel_stops_on_what_would_make_its_result_differ`
   in 48 of the 86 breaks of the first run. The launch-wide checks (launch
   shape, `@min_len` range, overlapping buffers) now print and stop from
   thread 0 of block 0 only; every other thread leaves with `exit`. No
   core dump since (`coredumpctl`, from 19:50), in 5 runs of the test file
   alone, the 45 breaks of runs 2 to 4 and every run after. A kernel whose every thread fails an index check could
   still meet it; the launch then ends with a signal, not with wrong bits.
5. **The MXCSR check in every call** made a loop of small `@reproducible`
   host functions 20.46 times slower than its plain twin (14 `stmxcsr` in
   the binary). Now it is made where `@reproducible` code is entered, and
   the same loop is 1.34 times its twin with one `stmxcsr`.
6. **The manual's literal rule** (above): text corrected, behaviour pinned
   by a test.
7. **A rerun left out what it could not record.** "What differs" listed
   only the facts the rerun recorded, so a fact recorded then and not now
   disappeared instead of being named. Found on the H100, whose sandbox
   hides the NVIDIA driver: the two driver lines were missing from its
   reports. Now each such fact is listed as `-> (not recorded)` (a JIT
   rerun of a native record names the clang it did not use). Fixed after
   the suites; the tests that read it were run again (Suites, below).

Noticed and not changed: when the native build cannot find the Y runtime
(`c_src/runtime.c`) the compiler exits 1 with the error, and then still
prints "Compilation Successful!". The exit status is right; the last line
is not. It is older than this stage and outside it.

## Tests

`tests/reproducible.rs`, 18 tests and one run only on request
(`write_bundle`, which writes the cross-machine bundle). The functions it
computes (`FUNCS`): an `F32` and an `F64` polynomial with a literal
(`x * 0.1 + y`, squared, minus `3.0 * x`), a quotient, a six-step Horner
loop, an integer-float conversion, and the six comparisons, on inputs made
from a counter by a 64-bit mix with every eighth or so a special value (0,
-0, infinities, a NaN with a payload, the least subnormal, the largest
finite). `tests/reproducible_oracle.py` computes the same functions in
Python, one numpy operation at a time, from their Y text and nothing the
compiler emits.

- `refusals_name_what_is_not_reproducible_next_to_accepted_twins`: 28
  programs, each refused with its own message next to a twin that differs
  only in the refused form and is accepted (a loop counting in `U32`,
  recursion direct and mutual, an untyped float `let`, a call of a plain
  function, an operation on two literals, an integer literal beside a
  float, a `const`, `@error_bound`, a struct parameter, `main` returning a
  float, `@ZeroDrift` in a function, a module, printing in code a kernel
  runs, `block_idx_x` and `thread_idx_x`, a thread index held in an
  `I64`, a store to `drift_add_to`'s output, a store or a read at another
  thread's element, a buffer without `@min_len`, an assigned `@min_len`
  parameter, an atomic, a barrier, a `U8` buffer, a `Bool` parameter, a
  `@min_len` above 2^48, an accumulator shorter than 3).
- `backends_that_do_not_compile_reproducible_code_refuse_it_by_name`:
  `--emit-native`, `--emit-cpu`, `--emit-coprocessor`, `--emit-zk-ptx`,
  `--target=r1cs`, the C API's `y_interpret_kernel` and the library's
  `NativeEmitter` (called without the command line's checks) refuse a
  `@reproducible` function, naming it; the same program without the
  attribute is not refused for it.
- `every_backend_gives_the_oracles_bits`: 2,000 inputs, nine results each,
  natively at `-O0` to `-O3`, under the JIT at `-O0` and `-O3`, and on the
  GPU, the functions called from a kernel, at three launch shapes (two
  with spare threads): every result the oracle's bits. The inputs reach NaN, infinite and subnormal results in both types.
- `the_same_code_without_reproducible_gives_other_bits`: the negative
  twin. The functions written into one `@reproducible` kernel give the
  oracle's bits too; without the attribute the host differs from the oracle
  (a literal is an `F64`) and the GPU differs from both (`fma`,
  `div.approx`), so the inputs can see what the attribute removes.
- `a_nan_leaving_reproducible_code_has_one_bit_pattern`: +NaN and -NaN with
  payloads, `F32` and `F64`, through a return, a store and a bit
  conversion of a NaN made inside the function, natively, under the JIT
  and on the GPU: one NaN each; plain code keeps the payload on the CPU and
  gives another NaN on the GPU.
- `a_function_that_ends_without_return_gives_0_everywhere`.
- `a_float_literal_is_its_f64_then_the_operands_type_on_every_backend`:
  `x * 1.00000005960464477539062500000000000001` with `x = 1.0` gives 1.0
  in `F32` natively, under the JIT and on the GPU (and 1 + 2^-24 in
  `F64`); `x * 1.0000001` gives 1 + 2^-23.
- `a_cpu_mode_that_changes_float_results_stops_the_function`: FTZ, DAZ and
  the three other rounding modes each stop a `@reproducible` function with
  the MXCSR message, entered from C, from a plain Y function and from
  another `@reproducible` function (which stops on its own line); the
  plain twin returns a flushed product. The emitted LLVM has one check per
  entry and none in the bodies or between `@reproducible` functions; under
  `-g` one definition each, each checking.
- `the_exact_sums_representation_does_not_follow_measured_costs`: the same
  `@reproducible` kernel compiled with a profile where Q16.16 measures
  cheapest and with one where it measures dearest is the same PTX; the
  plain twin follows the measurements.
- `the_exact_grid_sum_is_the_same_for_every_launch_shape`: 10,000 terms
  summed by `drift_add_to` at five launch shapes give the oracle's exact
  total each time; the same terms summed in `F32` by 16, 80, 400 and 1,000
  threads give totals that differ from each other and from the exact one.
- `a_kernel_stops_on_what_would_make_its_result_differ`: an index past the
  `@min_len`, one thread past the end, index -1 into a read buffer (and
  the same buffer read backwards, accepted), a two- or three-dimensional
  launch, 2^31 + 1024 threads (2^31 accepted), buffers that share memory
  (and adjacent ones, accepted; a buffer whose `@min_len` is 0, a
  parameter or the literal, inside another, accepted; two read buffers
  sharing memory, accepted), a `@min_len` of -1 and of 2^48 + 1; each
  launch-wide failure prints exactly one line. Exact sums: a total outside
  the `@bounds` stops at the `drift_add_to` line, a term outside them is
  summed exactly when the total is inside, a NaN term or one of 2^31 or
  more (which Q32.32 cannot hold) stops at the `+=` line, and an
  accumulator that was not zero stops with its own message.
- `a_host_record_reruns_with_the_same_bits_on_every_backend`: a record of
  300 inputs holds the oracle's output hash, no host name or user name;
  it reruns with the same bits natively at each `-O`, under the JIT, and a
  JIT record natively, each rerun saying where it ran; the record names
  the commit and whether the sources differed from it, as git says; a
  changed result is a difference (exit 2) and a changed source cannot be
  rerun (exit 1); a fact recorded then and not now (the clang of a native
  record under the JIT, the LLVM of a JIT record natively, a GPU driver
  added to a host record) is named as `-> (not recorded)`; a `main`
  without `@reproducible` and an unknown option are refused by name.
- `a_kernel_record_reruns_with_the_same_bits_at_other_block_sizes`: the
  recorded buffer is what Rust computes from the same terms; reruns at
  other block sizes give the same bits; fewer threads than elements is a
  difference; a changed input cannot be rerun; a buffer shorter than its
  `@min_len` is refused; a kernel that stops is recorded as stopped and
  reruns the same; an accumulator must start at zero.
- `the_ptx_reader_refuses_instructions_that_could_change_a_result` and
  `the_llvm_reader_refuses_instructions_that_could_change_a_result`: the
  emitted code passes its reader; each instruction that could change a
  result, swapped in or added (`.approx`, `.ftz`, `.full`, fast-math
  flags, `fma`, `trap`, inline assembly, a call of an unknown function or
  of an unknown body `NAME.rp`, ...), is refused, and a qualifier or
  inline assembly is named.
- `a_float_not_equal_is_true_for_a_nan_on_the_gpu_as_on_the_cpu`.
- `only_a_y_stop_is_taken_as_the_runs_result`: the launch child that
  `--record` uses exits 3 with the message for a Y stop, 4 for any other
  launch failure (a hand-written `trap`), 0 otherwise.
- `a_record_with_unusual_file_names_reruns`: a path with non-ASCII
  characters, a quote and a control character.
- Two unit tests in `src/mini_json.rs` (strings read back as written,
  broken escapes refused).

`tests/ptx_target_features.rs`, `a_kernel_that_can_stop_assembles_on_every_old_target`:
`tests/ptx_integer_ops.ysu` and a `@reproducible` kernel, both of which can
stop, compiled for sm_60, 61, 62, 70, 72, 75, 80, 86, 89 and 90, declare
the card's floor or 6.4, whichever is higher, and assemble; the same
module with 6.3 fails on `.noreturn`; a kernel that cannot stop keeps the
floor (6.0, 6.3, ...). It fails with f61383b's emitter.

## Deliberate breaks

`scripts/breaks.py` breaks the code one piece at a time (a text
replacement in the source), rebuilds, runs `tests/reproducible.rs`,
`tests/zero_drift_grid_sum.rs`, `tests/ptx_let_bound_rounding.rs` and,
from the third run, `tests/ptx_target_features.rs`, puts the source back
(a fresh write, so the next build sees it), and records whether a test
failed, with a limit of 1,800 s per break and memory capped. 109 breaks in
five runs (132 break runs), 103 caught. `raw/breaks/table.md` lists each:
what it breaks, the tests that failed and the run that decided it;
`raw/breaks/run1/` to `run5/` hold each run's results and log.

- Run 1 (86 breaks, 2026-12-19 18:47 to 19:47): 75 caught. 48 had
  `a_kernel_stops_on_what_would_make_its_result_differ` failing from the
  driver crash (difference 4); for 12 it was the only failing test, so
  those were run again after the fix.
- Run 2 (31, 19:53 to 20:15): those 12, the 11 misses of run 1 with new tests,
  and 11 new breaks of the changes made since. Of the 12, 7 were caught
  again; RP5, PX24 and NX1 were not, and got tests (a store to
  `drift_add_to`'s output refused; a buffer of literal length 0 inside
  another accepted; the library's `NativeEmitter` refusing on its own).
- Run 3 (7, 20:17 to 20:23): RP5, PX24, NX1 again, three breaks of the PTX
  version fix (VR1: no raise; VR2: raise to 6.3; VR3: every sm_75 module
  declares 6.4, even one that cannot stop) and LT1 (a literal halfway
  between two `F32` values rounds up): all caught.
- Run 4 (7, 20:39 to 20:44): breaks of the MXCSR entry (SP1 `@reproducible`
  callers call the checking entry; SP2 plain callers call the body; SP3
  the entry does not check; SP4 the reader refuses a body call; SP5 the
  reader accepts any `NAME.rp`; SP6 the split under `-g` too; SP7 the body
  an external symbol): all caught.
- Run 5 (1, 2026-12-20 00:28 to 00:29): NR1, the fix of difference 7 taken out: caught.

Misses of run 1 closed by new tests: RP1 (`thread_idx_x` no longer
named), RP16 (a loop in any integer type), RL4 (inline assembly passes the
LLVM reader), RQ1 (`.approx`/`.ftz`/`.full` pass the PTX reader), LX3
(`f32_to_bits` of a NaN keeps its bits), PX17 (the exact sum's
representation follows measured costs) and RR14 (any launch failure taken
as a stop).

The six not caught:

- **RP13** (a thread index in any integer type): the check it broke could
  never fire, because the type check of `global_thread_id()` refuses any
  declared type but `I32` first, and its message offered `I64` wrongly.
  The dead check was removed; `thread_index_of_another_type` tests the
  refusal that does fire.
- **PX19** did not build (a borrow error); **PX19b**, the same break
  written so it builds, was caught.
- **PX25** is a control (a type annotation only) and changes nothing.
- **PX18** (a `@reproducible` kernel's `F32` literals written in decimal
  for ptxas to round, instead of as exact bits): it changes the PTX text
  of 3 of 5 programs and the machine code of none. ptxas reads the decimal
  (Rust's shortest form of the literal's `F64`) back as that `F64` and
  rounds it to `F32` to nearest, as `as f32` does; `raw/breaks/px18_sass.txt`
  compares the SASS of kinline, kvalues, scale, sum_big and a kernel with
  the long literal above, compiled with and without the break
  (`scripts/px18_sass.sh`): identical. Exact bits are kept so the code
  reader and any other assembler need not be trusted to round the same.
- **LX8** and **PX20** switch off the read-back of the emitted code (the
  LLVM and PTX readers). With the emitters right, the readers refuse
  nothing, so no test of a correct program can see them go; their own
  tests feed them broken code directly.

## Every tracked program, before and after

Every `.ysu` file tracked at f61383b (532), compiled four ways
(`--emit-guarantees`, the LLVM module, the module with `-g`, and PTX with
a pinned sm_80 profile) by f61383b's compiler and by this one, the GPU
hidden, 2026-12-19 20:45:11 to 20:45:31 (`raw/sweep/`, `scripts/sweep.sh`,
`scripts/sweep_one.sh`, `scripts/sweep_timing.sh`): 431 compile at least
one way; 471 give the same output or the same refusal in all four ways;
the other 61 the same once the prover's printed time is masked, and their
92 certificates are the same byte for byte. None differs otherwise. No
tracked program uses `@reproducible`, and none has a float `!=` in a
kernel or a float function without a `return`.

The PTX version fix shows only on older cards (`raw/arch/`,
`scripts/arch_sweep.py`): every tracked program compiled for sm_75 and for
sm_61 by both compilers and assembled (ptxas 13.5 for sm_75, 12.8 for
sm_61), 2026-12-19 20:19:26 to 20:22:00. sm_75: 73 emit PTX; the 8 that
can stop fail to assemble with f61383b's compiler (all on `.noreturn`) and
assemble with this one (6.4); the other 65 declare the same version with
both and assemble. sm_61: 71 emit, the same 8 fail and now assemble, the
other 63 are unchanged. `scripts/arch_check.py` compiles five bundle kernels
and `ptx_integer_ops` for 13 targets from sm_60 to sm_120 with this stage's
compiler before and after the fix (`raw/arch/arch_check.txt`): 30 failures
before (each kernel that can stop, at each target below sm_80), none
after.

## Three machines

`write_bundle` writes seven programs and their inputs: `values.ysu` (the
nine functions over 100,000 inputs, printed: 12,633,036 bytes), `kvalues`
(the same as a kernel of 1,000,000 threads), `kinline` (written into one
kernel, 200,000 elements), `scale` (`(x * 0.1 + 2.5) / 2.5` over 1,000,000
terms), `sum` and `sum_big` (an exact grid sum of 1,000,000 terms, with
`@bounds` of 10^6, which the total passes, so it stops, and of 10^9),
plain twins of three of them, and the test's launcher. The inputs are not
kept here (9.6 MB); `write_bundle` writes them again byte for byte (the
bundle written for the final compiler was identical to the one before),
and each record holds their SHA-256.

**Here** (2026-12-19 20:47:19 to 20:47:21, `raw/machines/local/`): the
seven recorded with the compiler built for Kaggle (glibc 2.28, binary
SHA-256 09772a9c...; the same sources as the one tested), each the oracle's
bits (`scripts/oracle_hashes.py`, `scripts/compare_with_oracle.py`;
`sum.ysu` stopped at line 10, as it must). `run_here.py` then reran every
record: the host records natively at `-O0`, `-O2`, `-O3`, under the JIT at
`-O0` and `-O3`, the JIT record natively; each kernel record at its own
block size and at 128, 1,024, 33 and 1: 32 reruns, each "the same bits"
(the stopping `sum` stopped the same way each time). The plain twins were
run as controls, their output hashes kept.

**On a second machine** (Kaggle, 2026-12-19 18:18 to 18:20 UTC,
`raw/machines/kaggle/`): a Tesla T4 (sm_75, driver 580.178.04, CUDA
13.0) and an Intel Xeon at 2.00 GHz, Linux 6.18, glibc 2.39, clang 21.1.8
(`scripts/make_repro_job.py` writes the notebook; the Kaggle dataset
holds `bundle/`, the inputs and the compiler). The notebook ran the same
`run_here.py` over the records made here, with the compiler compiling each
program again for that machine's CPU and GPU: all 32 reruns gave the same
bits, each listing what differed (CPU maker, GPU generation, driver,
clang, glibc, kernel, grid and block), and `sum` stopped at line 10 with
the same message.

**On a third machine** (Modal, 2026-12-19 21:12 to 21:13 UTC,
`raw/machines/h100/`): an NVIDIA H100 80GB HBM3 (sm_90, driver
620.70.10) in a gVisor sandbox, Debian 13, glibc 2.41, clang 21.1.8
(`scripts/modal_repro_rerun.py`, the same bundle and `run_here.py`; USD
0.068). All 32 reruns gave the same bits, and `sum` stopped the same way.
The sandbox hides the CPU's model (Y records `unknown`) and the NVIDIA
driver; the reports first left the driver out, which is difference 7.

The controls did not tell the machines apart: the plain twins gave the
same bits on all three (`local/controls.json`, `kaggle/out/controls.json`
and `h100/out/controls.json` are the same). The three GPUs (sm_75, sm_89,
sm_90) computed the plain twins' `div.approx.f32` and fused multiply-adds
alike on these inputs, and the three CPUs the plain host code. So these
runs show that a record carries what is needed to rerun it on another
machine and get the same bits; they do not show plain code changing
between these machines. What `@reproducible` adds is that the bits are
the ones the rules of the manual fix, which the oracle computes from exact
rationals without the compiler, and that what could change them (an
approximate instruction, a fused operation, the order of a sum) is refused
or not emitted; a plain program's bits are whatever its compiler, flags
and GPU give, and machines that agree do not show that another will.

## Cost

Measured with no game running, the `@reproducible` program against its
plain twin (`raw/cost/`, with the host programs in `raw/cost/programs/`;
`scripts/cost_host.sh`, `scripts/cost_gpu.sh`, `scripts/cost_gpu_big.sh`
with its inputs from `scripts/make_big_inputs.py`, `scripts/time_launch.c`,
`scripts/cost_summary.py`, `scripts/cost_host_summary.py`). Ratios are of
the minimums over interleaved rounds; the medians of per-round ratios are
in the summaries.

| program | `@reproducible` | plain | ratio |
| --- | --- | --- | --- |
| host loop, 20,000,000 steps of the nine functions (30 rounds, one core) | 0.0744 s | 0.0556 s | 1.34 |
| the same before the MXCSR entry (10 rounds) | 1.1299 s | 0.0552 s | 20.46 |
| kinline, 200,000 elements (16 MB, inside the L2; 30 rounds of 50 launches) | 37.89 us | 25.89 us | 1.46 |
| scale, 1,000,000 elements (8 MB) | 5.88 us | 4.24 us | 1.39 |
| exact sum, 1,000,000 terms (4 MB) | 21.52 us | 20.58 us | 1.05 |
| kinline, 4,000,000 elements (320 MB; 30 rounds of 20) | 549.2 us | 548.8 us | 1.00 |
| scale, 32,000,000 elements (256 MB) | 419.5 us | 418.9 us | 1.00 |
| exact sum, 32,000,000 terms (128 MB) | 629.7 us | 612.8 us | 1.03 |

The host loop computes the same values as plain code except where the
rules differ (one rounding in `F32` instead of `F64`, one NaN), and pays for
the NaN selects and the lost widening. On the GPU, while the data fits in
the 48 MB L2, the cost is that of `div.rn` against `div.approx` and of an
unfused multiply and add; once the data comes from memory it is hidden.
The exact sum pays for its checks at every size. The plain twins compute
other bits (the outputs' hashes, printed by `time_launch`, differ, except
the exact sums', which are exact either way).

## Suites

The suites of the build instructions except the zk one (from this stage
on it runs once, after the last stage): `scripts/suites.sh`, with
`Y_REQUIRE_LEAN=1` and `Y_REQUIRE_GAPPA=1`, the GPU visible and the new
files marked with `git add -N` first, in a git worktree of f61383b holding
only this stage's changes (its `proofs/lean/.lake` a symbolic link to the
main checkout's built Mathlib). Steam was running during both runs, Sober
was not; nothing was measured during them. `raw/suites/run1/` and `run2/`
hold when each suite ran and its result lines.

- **First run**, 2026-12-19 23:45:02 to 2026-12-20 00:26:18: cargo test
  1606 passed, 3 failed, 30 ignored; `-p y-gpu` 8 passed, 1 ignored;
  python/tests 268 OK; python/y_lang/tests 204 OK. Two failures were the
  known flaky tests of known_issues.md: zero_drift_scatter
  `every_launch_shape_gives_the_exact_totals` (CUresult 719, with Xid 109
  CTX SWITCH TIMEOUT in the kernel log) and the ThreadSanitizer canary.
  The third, generated_files_are_ignored `every_generated_path_is_ignored`,
  came from the worktree: git will not check a path beyond a symbolic link,
  which the worktree's `.lake` is and the main checkout's is not.
- The H100 run then found difference 7, fixed in `src/run_record.rs` with
  its test, its break (NR1), the manual's example and the docs' third
  machine. Code had changed, so every suite was run again.
- **Second run**, on the final code, 2026-12-20 00:29:47 to 01:09:46:
  cargo test 1608 passed, 1 failed, 30 ignored (both flaky tests passed);
  `-p y-gpu` 8 passed, 1 ignored; python/tests 268 OK;
  python/y_lang/tests 204 OK. The failure was generated_files_are_ignored
  again; with the symbolic link moved aside it passed, 2 of 2, at 01:10
  (`raw/suites/run2/generated_files_without_symlink.txt`).

The ignored tests are those of the earlier records and `write_bundle`
(tests/reproducible.rs, which writes the cross-machine bundle on request).
After the second run only this README, the suite results and `SHA256` were
written.

## Files

- `raw/breaks/`: `table.md`; `run1/` to `run5/` (`results.json`, `log.txt`,
  the ids asked for); `px18_sass.txt` and `px18_literal_kernel.ysu`.
- `raw/sweep/`: `programs.txt`, `results.csv`, `counts.txt`,
  `timing_masked.csv`, `when`.
- `raw/arch/`: `sm75.csv`, `sm61.csv`, `arch_check.txt`, when.
- `raw/cost/`: each run's raw output and summary.
- `raw/machines/`: the bundle's programs, records and scripts
  (`bundle/`), the oracle's hashes, the local reruns and controls
  (`local/`), the Kaggle notebook and its output (`kaggle/`), and the
  H100's machine, log and output (`h100/`).
- `raw/suites/`: `run1/` and `run2/`, when each suite ran and its result
  lines, and the generated-files test without the symbolic link.
- `scripts/`: every script named above.
- `SHA256`: of every file here.

No PTX is kept (it is written again by the compiler from the programs),
and no file holds a local path, a host name or a user name.

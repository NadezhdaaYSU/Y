# Every backend does what the proofs say: integer arithmetic, 2026-12-15

Before this change only the LLVM backend and the JIT computed integer
arithmetic the way the type checker and z3 model it, and only they stopped
on a divisor of 0, the least value of a signed type divided by -1 and a
shift amount outside the width (since 41ceb05). PTX, `--emit-cpu` and
`--emit-native` went on with whatever their target gives, and 8- and 16-bit
arithmetic differed between backends. Now there is one rule, written once in
`src/int_rules.rs`, and every backend follows it or refuses the construct
by name. The manual (20.1) states the rule for users; this record says how
each backend does it, what was tested, what was broken on purpose, what it
costs, and every difference found between the backends.

Machine: AMD Ryzen 9 9950X (16 cores, 32 threads), 46 GB, RTX 4070 Ti SUPER
(driver 620.73.04), Linux 7.3.6-2-cachyos, rustc 1.97.1, clang 23.1.5,
ptxas from CUDA 13.5, Python 3.14.10, PyTorch 2.13.0+cu130. Each raw file
with times says whether Sober (Roblox) or Steam was running.

## The rule

For `a OP b` with two integer operands (`src/int_rules.rs`,
`operation_type`):

1. A literal on its own is an `I32` if it fits, else an `I64`. A negated
   literal has the literal's type.
2. Not for shifts: an unsigned operand of at most 32 bits beside a literal
   (an integer literal as written) from 0 to its maximum keeps its type.
3. Otherwise the width is the wider operand's. A shift takes the left
   operand's signedness. Any other operator is unsigned when both operands
   are, or when the unsigned one is at least as wide as the other.
4. Each operand is extended to that type by its own signedness, then the
   operation wraps at its width. A `let` or an assignment wraps to its type;
   `-x` wraps in `x`'s type.
5. Stops: a `/` or `%` whose divisor is not a literal above 0 stops on 0,
   and on the signed least value divided by -1; a shift whose amount is not
   a literal from 0 to the width - 1 converts the amount to the operation's
   type and stops when it is, read unsigned, the width or more. Messages:
   `Y: line L: division by zero`, `Y: line L: -2147483648 / -1 does not fit
   in 32 bits`, `Y: line L: shift amount A is outside 0 to 31`, where A is
   the right operand's value read as an `I64`.

This is the LLVM backend's rule (it had been since 2026-12-11 and 41ceb05);
the type checker and z3 use it too. Nothing in the LLVM backend changed.

## How each backend follows it

- **PTX** (`src/ptx_emitter.rs`, `emit_int_binary`). Both operands are
  converted to the rule's type before the instruction; a division gets
  `setp` tests for 0 and (signed) for all-ones beside the least value, a
  shift an unsigned `setp.ge` of the amount against the width, each
  branching around a call. A stop is a `.noreturn` function that prints the
  host's exact text with the driver's `vprintf` and calls `__assertfail`
  (then `trap`), so the launch ends with CUDA_ERROR_ASSERT (710) and the
  driver writes `Y program:LINE: kernel: block [...] Assertion ...` on
  standard error. A module gets only the helper pieces it calls
  (`runtime_piece`, each written once, after the pieces it uses).
  `print_int(x)` (as an `I64`) and `println("text")` now print in a kernel,
  so a kernel's output can be compared with the host's. `&&` and `||`
  branch around their right side when it can stop or read memory
  (`may_stop_or_read`), as the host does; otherwise they keep the old
  branch-free form. An integer literal above `I32` negated is built in a
  64-bit register. 8- and 16-bit kernel parameters are refused by name, as
  8- and 16-bit kernel values already were: PTX has no register that
  narrow, and the old code computed them in 32 bits with no wrap.
- **`--emit-cpu`** (`src/cpu_emitter.rs`, `int_binary`). Each operation is
  written as `T::wrapping_*` in the rule's type, with operands converted by
  `as`; a division or shift that can stop becomes a block that calls
  `y_stop(message)` (print, flush, exit 1). A literal is written with its
  type's suffix (`2i32`), and a literal stored into a narrower type is
  written as its wrapped value. Y's `main` is written as `__y_main` and a
  Rust `fn main` exits with its result, because Rust's `main` cannot return
  `i32` (rustc refused every program with an integer `main` before).
  `print_int` takes an `i64` and prints with no newline, as the runtime
  does.
- **`--emit-native`** (`src/native_emitter.rs`, `I32` only, no `print`).
  Before `idiv`: `test ecx, ecx; je` and `cmp ecx, -1; jne; cmp eax,
  0x80000000; je` to out-of-line stubs; before `shl`/`sar`: `cmp ecx, 32;
  jae`. Each stub loads its message and jumps to a routine that writes it
  (a shift's routine also writes the amount in decimal) and exits with
  status 1. The byte sequences were assembled with clang and are written in
  the source next to their assembly.
- **The type checker** (`src/type_checker.rs`). It types an operation from
  its context (a literal takes the type the context expects), which is not
  the rule: `5 * w` beside a `U64` was a `U64` there. `print_int` refuses a
  `U64`, so it refused three of 1,000 random programs that are valid under
  the rule. `print_int`'s argument is now checked at the rule's type
  (`rule_int_type`), so `v9 * v1` (`I64 * U64`, a `U64`) is refused and
  `(5 * v9) << v1` (an `I64`) accepted. The checker's own types are not
  used to compute anything, so elsewhere they can only accept or refuse.

## Decisions made while building it

- **A GPU stop is `__assertfail`, not a bare `trap`.** A bare trap ends the
  launch with CUDA_ERROR_ILLEGAL_INSTRUCTION, which other faults give too;
  `__assertfail` gives CUDA_ERROR_ASSERT (710), which only an assertion
  gives, so a test can tell a Y stop from a crash. Either way the CUDA
  context is lost, so every GPU run in the tests is a child process
  (`tests/common/one_thread_launch.rs`).
- **8- and 16-bit kernel values are refused, not emulated.** Emulating
  them would mean a mask or sign-extension after every operation; nothing
  in the tree computes in them (buffers of those types are loaded into 32
  bits, which is unchanged).
- **The checks stay where they cost time.** Two shift amounts in exact
  decode attention are always in range (1 to 61 and 2 to 62), but showing
  that needs facts about floating-point bits that the compiler does not
  have. They are checked, at a measured cost (below). `.noreturn` on the
  stop functions, which is true, lowered it.
- **`break` in a kernel stays refused.** The PTX backend refuses `break` by
  name ("this backend keeps no loop-exit label stack"), so the random
  programs that run on the GPU have none. This is a difference between
  backends that is refused, not computed wrongly, and it is not fixed here.

## Tests

The expected output of every case is written by hand from the rule (the
manual's 20.1), or computed by an interpreter in the test file that shares
no code with the compiler. Every GPU run is a child process
(`tests/common/one_thread_launch.rs`: one thread, exit 3 on
CUDA_ERROR_ASSERT, the status a Y stop gives, 4 on any other error).

- `tests/integer_stops_every_backend.rs` (5 tests):
  - `every_backend_prints_and_stops_as_the_rule_says`: 53 small programs,
    natively, under `--jit` and through `--emit-cpu` built by rustc; the 41
    with only 32- and 64-bit values also as a kernel on the GPU. 19 stop:
    division by zero (`/`, `%`, a literal 0, `U32`, `U64`), MIN / -1 at 8,
    32 and 64 bits (`/` and `%`), shift amounts of 32, -1, 64, a `U32`
    amount of 4294967295 beside an `I64`, an `I32` amount of -1 beside a
    `U32`, a literal 40, 16 at 16 bits, and a division and a shift that `&&`
    and `||` do not guard. Each stop sits next to a twin, the same code with
    an operand that does not stop, which prints the rule's value; the other
    cases cover the widths (`I8 + 1` in `I32`, a `let` that wraps, `U8`
    beside a literal, `I16 * I16`, `I8 + U8`, `-` of `I8`'s least value),
    literals beyond `I32`, a `U32` beside the parser's one negative literal
    (`-9223372036854775808`), `I64` and `I32` against `U32`, and `&&` / `||`
    that guard a division and a shift.
  - `emit_native_stops_like_the_llvm_backend`: 18 `--emit-native` programs
    (`I32` only, the result is the exit status), 10 stops and 8 twins.
  - `ptx_refuses_a_narrow_kernel_parameter_by_name`: a `U8`, `I8`, `U16` and
    `I16` kernel parameter each refused by name with no PTX written, next to
    the same kernel with `U32` or `I32`, which compiles.
  - `print_int_checks_the_type_the_rule_gives`: `I64 * U64` and `U64 >> I64`
    refused (the rule makes them `U64`), their twins with a cast,
    `(5 * v9) << v1` and its negation accepted and run.
  - `a_kernel_prints_text_as_the_host_does`: `println` with `%`, `%d`, `%s`
    and `%%` in its text and `print_int` of 42 and -7 print the same bytes
    natively and on the GPU.
- `tests/proof_fuzz.rs`, `every_backend_prints_and_stops_alike`: the
  cross-backend differential (below), 200 programs in every `cargo test`,
  each stop kind required at least once.
- `src/int_rules.rs`, unit test `the_rule_on_the_cases_the_manual_names`:
  the type of each example in the manual.
- Changed tests: six tests that run `--emit-cpu`'s `main`
  (`bit_reinterpretation`, `bounds_runtime_check`, `cpu_emitter_types`,
  `for_header_semantics`, `integer_dot`, `numeric_casts`) remove the new
  Rust `fn main` and rename `__y_main`, as they renamed `main` before;
  `cpu_emitter_lowering` expects `if (i > 2i32)` and
  `acc = i32::wrapping_sub(acc, 1i32);`, the typed forms.
- `crates/y-gpu/ptx/bn254_ntt_stage.ptx` is rebuilt from its source;
  `committed_ptx_artifacts` (`the_shipped_gpu_kernels_match_their_sources`)
  requires the shipped file to be what the compiler emits.
- `python/y_lang/tests/test_interpreter.py` (the CPU interpreter of PTX,
  `python/y_lang/interpreter.py`, which refused every kernel with a stop
  until it modelled `.param` calls, `vprintf` and `__assertfail`; found by
  the first suite run, below), four new tests:
  `test_a_y_check_stops_with_its_message_and_line` (eight cases, four
  stopping: a divisor of 0, `MIN / -1`, shift amounts 32 and -3, each next
  to a twin that prints and stores its value),
  `test_every_thread_that_reaches_a_stop_prints_it` (64 threads, two
  stopping), `test_a_vprintf_it_does_not_model_is_refused` (`%llx`), and,
  on the GPU, `test_prints_and_stops_match_the_gpu` (the same eight cases,
  each in a child process: the same printed bytes, the launch failing with
  an assert where the interpreter stops) and
  `test_vprintf_reads_the_buffer_of_the_function_that_made_it` (hand-written
  PTX: two functions with local buffers, a `.param` result, `vprintf`'s
  return value and `%%`; the same text and values on the GPU; a store to an
  undeclared `.param` refused).

On the older compilers (`XB_Y` names the compiler; this tree's tests;
`raw/new_tests_on_old_compilers/`, 2026-12-15 23:24:29 to 23:24:43,
neither Sober nor Steam running): HEAD's compiler fails all five tests: 53
cases on `--emit-cpu` (rustc refuses its `main`), 41 on PTX (no printing in a
kernel), the four narrow parameters compile, `print_int(v9 * v1)`
compiles, the kernel's `println` does not, and the first `--emit-native`
case (`7 / 0`) is killed by a signal. Compiler A (below) fails four of the
five: 24 cases on `--emit-cpu` and 19 on the GPU give a wrong value or no
stop, the narrow parameters and `print_int(v9 * v1)` compile, and `7 / 0`
under `--emit-native` is killed by a signal; its kernels print, as this
change's do.

## Deliberate breaks

`scripts/breaks.py` made 63 breaks of the new code, one at a time, in a
copy of the tree: each replaces a piece of text, rebuilds, runs the 14 test
files the change touches or adds (and the `int_rules` unit test for a break
of `src/int_rules.rs`), and writes the text back. Every break built.
2026-12-15 22:18:54 to 23:20:47 (the first job stopped during PX17 and was
not running at 22:43, for a reason not recorded; PX17 was found still
applied in the copy, written back, and run again from there), neither Sober nor Steam running at each start
(`raw/breaks/when`); the differential and the sweep ran on the same machine
part of the time.

The first run caught 60 of 63. Two misses were real gaps, closed by new
cases, and both breaks were run again on 2026-12-15 at 23:22:16 and caught:

- **IR2** (rule 2 also for a negative literal) looked unreachable, since
  `-1` is a negation of the literal 1, but the parser makes one negative
  literal, `-9223372036854775808`, and beside it an unsigned value of at
  most 32 bits keeps its type under the break. New case
  `u32_plus_least_i64_literal`: `a + -9223372036854775808` with
  `a: U32 = 255` prints -9223372036854775553 on every backend, and fails
  under the break.
- **TX3** (the checker gives `-x` no rule type, so `print_int` falls back
  to the context's type): no case negated an operation. New case
  `print_int(-((5 * v9) << v1))`, accepted and printing -480; under the
  break the checker falls back to the context's type and refuses it.

Now 62 of 63 are caught. The one miss, and two caught only by text:

- **CX6** (`--emit-cpu`'s stop does not flush standard output): changes no
  output. Rust's standard output is line-buffered whether or not it is a
  terminal, and every stop message ends with a newline, so the message and
  everything printed before it are written before `exit`. The flush stays,
  so that nothing depends on that.
- **PX18** (`__y_stop` returns after `__assertfail` instead of trapping)
  and **PX21** (the stops not marked `.noreturn`) are caught only by
  `the_shipped_gpu_kernels_match_their_sources`, because the shipped NTT
  stage's text changes. Neither changes what a kernel does: `__assertfail`
  does not return (the launch ends with CUDA_ERROR_ASSERT either way), and
  `.noreturn` only lets ptxas drop the code after the call (its cost is
  measured below).

Also caught by one test only: IR3 (rule 2 for a literal one above the
maximum) and CX11 (a literal stored into a narrower type written as
itself), by the differential's 200 fixed seeds; PX23 (a `%` in
`println`'s text read as a format) by the kernel printing test; and the
breaks each written case targets.

| id | break | caught by |
| --- | --- | --- |
| IR1 | rule 2 gone: an unsigned type beside a literal no longer keeps its type | differential, rule cases, shipped NTT text, unit test |
| IR2 | rule 2 also for a negative literal | rule cases |
| IR3 | rule 2 also for a literal one above the type's maximum | differential |
| IR4 | every literal is an I32 | differential, rule cases, 1 other test, unit test |
| IR5 | unsigned left, signed right of the same width: signed | differential, 1 other test, unit test |
| IR6 | signed left, unsigned right of the same width: signed | differential, print_int typing, rule cases |
| IR7 | a shift takes the amount's signedness | differential, print_int typing, rule cases, 2 other tests, unit test |
| IR8 | a shift computes in the left operand's width | differential, unit test |
| IR9 | MIN / -1 message names the maximum | differential, native cases, rule cases |
| IR10 | a signed type's least value doubled | differential, native cases, rule cases |
| PX1 | PTX: no stop on a divisor of 0 | differential, rule cases, shipped NTT text |
| PX2 | PTX: no stop on MIN / -1 | rule cases, shipped NTT text |
| PX3 | PTX: MIN / 1 stops instead of MIN / -1 | rule cases, shipped NTT text |
| PX4 | PTX: I64's least value written as I32's | rule cases |
| PX5 | PTX: the MIN / -1 stop on unsigned types instead of signed | rule cases, shipped NTT text |
| PX6 | PTX: shift amount compared signed (a negative amount passes) | differential, rule cases |
| PX7 | PTX: a shift by exactly the width passes | rule cases |
| PX8 | PTX: a negative 32-bit amount printed as unsigned | differential, rule cases |
| PX9 | PTX: no check for any literal amount | differential, rule cases |
| PX10 | PTX: no check for any literal divisor | rule cases |
| PX11 | PTX: && and || evaluate both sides | rule cases |
| PX12 | PTX: && and || skip the right side on the wrong left value | differential, rule cases |
| PX13 | PTX: a division not seen as able to stop (both sides run) | rule cases |
| PX14 | PTX: a shift not seen as able to stop (both sides run) | rule cases |
| PX15 | PTX: division-by-zero stop names the next line | differential, rule cases, shipped NTT text |
| PX16 | PTX: MIN / -1 message arguments in the wrong places | rule cases, shipped NTT text |
| PX17 | PTX: a stop prints and traps without __assertfail | differential, rule cases, shipped NTT text |
| PX18 | PTX: __y_stop returns after __assertfail instead of trapping | shipped NTT text |
| PX19 | PTX: the shift stop's format not written into the module | differential, rule cases, 1 other test |
| PX20 | PTX: a helper written once per use | differential, kernel printing, rule cases, shipped NTT text, 1 other test |
| PX21 | PTX: the stops not marked .noreturn | shipped NTT text |
| PX22 | PTX: println without its newline | differential, kernel printing, rule cases |
| PX23 | PTX: a % in println's text read as a format | kernel printing |
| PX24 | PTX: 8- and 16-bit kernel parameters accepted | narrow refusal |
| PX25 | PTX: -3000000000 negated in 32 bits | differential, rule cases |
| PX26 | PTX: + - * & | ^ and comparisons without the rule's conversions | differential, rule cases, shipped NTT text |
| PX27 | PTX: a 32-bit amount compared as a 64-bit one | differential, rule cases |
| PX28 | PTX: the shift amount printed as a 32-bit int | differential, rule cases |
| PX29 | PTX: print_int cuts a signed value to 32 bits | differential, kernel printing, rule cases |
| CX1 | --emit-cpu: no stop on a divisor of 0 | differential, rule cases |
| CX2 | --emit-cpu: no stop on MIN / -1 | differential, rule cases |
| CX3 | --emit-cpu: a shift by exactly the width passes | rule cases |
| CX4 | --emit-cpu: a negative amount printed as unsigned | differential, rule cases |
| CX5 | --emit-cpu: a stop exits with status 2 | differential, rule cases |
| CX6 | --emit-cpu: a stop does not flush standard output | **missed** |
| CX7 | --emit-cpu: + does not wrap (Rust's +) | differential, rule cases, 4 other tests |
| CX8 | --emit-cpu: an operation with a literal operand not under the rule | differential, rule cases, 1 other test |
| CX9 | --emit-cpu: -x is Rust's - (does not wrap) | differential, rule cases |
| CX10 | --emit-cpu: main's result is not the exit status | 6 other tests |
| CX11 | --emit-cpu: a literal stored into a narrower type is written as itself | differential |
| NX1 | --emit-native: no stop on a divisor of 0 | native cases |
| NX2 | --emit-native: no stop on MIN / -1 | native cases |
| NX3 | --emit-native: the MIN / -1 test jumps one byte short | native cases, 1 other test |
| NX4 | --emit-native: shift amount compared signed (jge, not jae) | native cases |
| NX5 | --emit-native: a shift by 32 passes | native cases |
| NX6 | --emit-native: a stop exits with status 0 | native cases |
| NX7 | --emit-native: a negative amount's digits from its unsigned value | native cases |
| NX8 | --emit-native: each message one byte short | native cases |
| NX9 | --emit-native: no check for any literal amount | native cases |
| NX10 | --emit-native: no check for any literal divisor | native cases |
| TX1 | print_int checks the type from the context again | print_int typing |
| TX2 | the checker types a shift like + (the wider operand) | differential, print_int typing |
| TX3 | the checker gives -x no rule type | print_int typing |

Test names: rule cases = `every_backend_prints_and_stops_as_the_rule_says`, differential = `every_backend_prints_and_stops_alike`, native cases = `emit_native_stops_like_the_llvm_backend`, shipped NTT text = `the_shipped_gpu_kernels_match_their_sources`; "other" tests are listed in `raw/breaks/breaks.csv`. Raw: `raw/breaks/results.json`, `raw/breaks/log.txt`.

Two more pieces of code were written after the first suite run (below), and
broken the same way:

- The CPU interpreter's `.param` calls, `vprintf` and `__assertfail`:
  `scripts/interpreter_breaks.py`, 8 breaks, each in a copy of `python/`,
  running the six interpreter tests that cover them; a copy with no break
  passes. 2026-12-16 19:11:58 to 19:13:21, neither Sober nor Steam running
  (`raw/interpreter_breaks/`). All 8 are caught: I1 (`%d` printed
  unsigned), I2 (`__assertfail` returns), I3 (arguments not aligned to
  their size), I4 (`%%` printed as `%%`), I5 (`.param` arguments not
  passed), I6 (`vprintf` reads the newest frame's buffer, not the one that
  made the address), I7 (a store to an undeclared `.param` accepted), I8 (a
  store to a function's `.param` result refused). I6 and I7 were first
  missed: in the PTX Y writes, only one function on the stack makes a local
  address and no undeclared `.param` is stored to, so they change nothing
  there; the hand-written test
  `test_vprintf_reads_the_buffer_of_the_function_that_made_it` was added for
  them, and I8 with it.
- The type checker's mask: the old line put back makes
  `operands_that_reach_the_top_bit_have_a_bound` fail (the debug compiler
  stops at that line); the other two tests in that file pass.

## Every tracked program, before and after

`scripts/sweep.sh` compiled each of the 532 `.ysu` files tracked at
18e8355 (`raw/sweep/programs.txt`, from a `git archive` copy, so that
certificates land in the copy) with HEAD's compiler and with this one, each
in a fresh folder with the pinned profile (`scripts/profile`, sm_80), four
ways: `--emit-guarantees`, `--emit-llvm`, `--emit-llvm -g` and
`--emit-ptx --no-autotune`, comparing exit code, output and log (folder
paths masked). 2026-12-15 22:44:43 to 22:45:10, neither Sober nor Steam
running (`raw/sweep/when`); the deliberate breaks ran at the same time.

First pass (`raw/sweep/counts.txt`): 72 programs differ somewhere.
`scripts/sweep_timing.sh` compared those again with the printed prover and
error-bound times masked, and compiled each once more with each compiler
to compare its certificates (`raw/sweep/timing_masked.csv`):

- 61 are the same in all four ways once the time is masked, and their 92
  certificates are the same byte for byte.
- 11 differ, in PTX only; their guarantees table, LLVM module and `-g`
  module are the same:

| program | PTX change |
| --- | --- |
| `tests/bn254_ntt_stage.ysu`, `tests/bn254_ntt4_stage.ysu`, `tests/bn254_ntt4_fused_high2.ysu`, `..._high3.ysu`, `..._high4.ysu` | the signed `gid / Half` and `gid % Half` by a parameter: 2 division-by-zero and 2 MIN / -1 stops each |
| `tests/exact_decode_attention.ysu`, `python/y_lang/exact/exact_decode_attention.ysu` | 2 shift-amount stops in the per-key loop |
| `tests/ptx_integer_ops.ysu` | 2 division-by-zero and 2 shift-amount stops (unsigned divisions, so no MIN / -1) |
| `solver/check/proof_fuzz_2026-12-11/raw/probes/kernel_i32_wide_literal.ysu` | `x + 3000000000 > 0` computed in 64 bits (`add.s64`, `setp.gt.s64`; was `add.u32`, `setp.gt.u32`) |
| `.../probes/kernel_u8_literal.ysu`, `.../probes/kernel_u8_sum.ysu` | refused by name: a `U8` kernel parameter (each compiled before; the refusal is followed by one "undefined name" line per use of the parameter) |

In the eight programs that gain stops no instruction of a kernel body is
removed or changed in number except by the checks (opcodes counted in each
`.entry`): the NTT kernels gain 6 `setp.eq.b32`, 2 `and.pred`, 4 `bra` and
4 `call`, exact decode attention 2 `setp.ge.u64`, 2 `bra` and 2 `call`,
`ptx_integer_ops` 2 `setp.eq.b32`, 2 `setp.ge.u32`, 4 `bra`, 4 `call` and 2
`cvt.u64.u32` (a shift amount widened for its message), each with the
`mov` and `st.param` of the calls' arguments; the stop functions are new,
and the registers are renumbered. The committed `tests/*.ptx` of
these programs were not rebuilt (Not done, below).

After the first suite run the type checker's `|` / `^` bound was fixed (see
the suites, below). The same sweep, the compiler above against the final
one, 2026-12-16 19:10:57 to 19:11:32, neither Sober nor Steam running
(`raw/sweep_final/`): 471 programs the same in all four ways, the other 61
the same once the time is masked, with their 92 certificates the same byte
for byte, and none different. In a release build the old mask wrapped to
the value the new one computes, so no output was expected to change.

## What the checks cost on the GPU

Both measured on the RTX 4070 Ti SUPER with neither Sober nor Steam
running, each arm the same operands in one process, the output bits
compared.

- **The shipped NTT stage** (`crates/y-gpu/ptx/bn254_ntt_stage.ptx`, whose
  `gid / Half` and `gid % Half` are now checked): a whole radix-2 transform
  of 2^22 elements (22 launches), 21 shuffled rounds, minimum
  9.982 ms before and 9.954 ms after, the same output bits
  (`scripts/time_ntt.py`, `raw/ntt_timing/final.csv`, 2026-12-15 20:54:58;
  an earlier run of the build without `.noreturn` gave 9.962 and 9.959 ms,
  `raw/ntt_timing/before_noreturn.csv`).
- **Exact decode attention** (`python/y_lang/exact/exact_decode_attention.ysu`,
  two shift checks in the per-key loop): timed as
  `docs/benchmarks/exact_attention_staging_2026-11-11/attn_ab.py` times
  builds (CUDA graphs, 15 shuffled rounds, minimum, L2-hot and cold, with
  and without a mask, 0.5B and 7B shapes, 32 to 300 keys), with the PTX of
  HEAD's compiler, of this compiler without `.noreturn`, and of this
  compiler (`scripts/attn_shift_ab.py`). Over the 32 conditions this
  compiler is 0.6% to 5.3% slower than HEAD's (median 2.3%; 0.5B median
  3.4%, 7B 1.9%), and without `.noreturn` 1.2% to 8.1% (median 3.2%).
  The output bits are the same in every condition
  (`raw/attention_timing/old_new_noreturn.csv`, 2026-12-15 20:53:55 to
  20:54:13; a first run of two arms, 1.5% to 6.0%,
  `raw/attention_timing/old_vs_new_without_noreturn.csv`). In the SASS each
  check is two compares, a move and a branch; the kernel's stack frame
  grows by 24 bytes and its registers stay at 124.
- Not timed: the radix-4 NTT stages and fused NTT kernels, whose divisions
  by parameters are now checked once per thread (they are not shipped in
  `crates/y-gpu`), and `tests/ptx_integer_ops.ysu`, a test kernel.

## The cross-backend differential

`tests/proof_fuzz.rs`, `every_backend_prints_and_stops_alike`: a random
program (one body: `let mut` values of the eight integer types, `=`,
`+=`, `-=`, `*=`, `/=`, every integer operator, casts, negation, literals
at the edges of each type, `if`/`else` on comparisons joined by `&&` and
`||`, counted `while` loops, `break`, `print_int` and `println`) runs
natively (the LLVM backend), under `--jit`, through `--emit-cpu` built by
`rustc -O` and, when the seed is odd (32- and 64-bit values only, no
`break`), as a one-thread kernel on the GPU in a child process. Each must
print the same bytes as `xb_run`, an interpreter in the test file written
from the manual's rule, and stop with the same message at the same line:
exit 1 on the host, exit 3 (CUDA_ERROR_ASSERT) from the launcher. Seven in
ten divisors and shift amounts are literals the checks skip; the rest can
be 0, -1 or outside the width, and 8 statements in 100 set a signed value
to its least value, so that `/ -1` can meet it. `scripts/differential.sh`
runs it; `XB_Y` swaps the compiler, keeping this tree's generator and
interpreter.

| compiler | seeds | programs run by every backend | on the GPU too | stopped (division by zero / MIN / -1 / shift) | refused | differences |
| --- | --- | ---: | ---: | --- | ---: | --- |
| this change | 1 to 10,000 | 10,000 | 5,000 | 3,711 (615 / 178 / 2,918) | 0 | 0 |
| HEAD (18e8355) | 1 to 1,000 | 497 | 0 | 205 (37 / 6 / 162) | 503 programs | 995 (`--emit-cpu`) |
| compiler A | 1 to 1,000 | 995 | 498 | 394 (67 / 16 / 311) | 5 programs | 1,209 (970 `--emit-cpu`, 239 GPU) |

Compiler A is this change's plumbing (kernel printing, the `__y_main`
wrapper) on the old arithmetic: built from the tree before the arithmetic,
the short-circuit, the `--emit-native` stops and the checker change, so the
old arithmetic can be compared where HEAD's compiler cannot run at all.

- **This change**: 2026-12-15 22:47:02 to 23:02:32
  (`raw/differential/final_seeds_1_10000.txt`), Sober not running at the
  start and running at the end, Steam not running; the deliberate breaks
  ran on the same machine at the same time.
- **HEAD**: native and `--jit` gave the interpreter's output on all 995
  programs they built. All 995 `--emit-cpu` programs were refused by rustc
  (`` `main` has invalid return type `i32` ``). PTX refused every kernel:
  498 for `println` and 2 for `print_int`'s type. The type checker refused
  5 programs that are valid under the rule (`print_int` of an operation it
  types `U64` from the context), on every backend
  (`raw/differential/head_18e8355_seeds_1_1000.txt`, 23:03:09 to
  23:04:06, Sober running).
- **Compiler A**: native and `--jit` 0 differences; the same 5 refusals.
  `--emit-cpu`: rustc refused 967 programs (798 unary `-` of an unsigned
  value, as E0600 or E0277; 59 a literal outside `i32`; 47 an overflow it
  could see; 42 a division by 0 or MIN / -1 it could see; 21 mismatched
  types), and of the 3 it built, 2 printed a value where the rule stops on
  a shift amount (seeds 123 and 875) and 1 panicked (exit 101) at
  `-2147483648 % -1` (seed 597). GPU, 239 of 498: 174 printed a value and
  exited 0 where the rule stops (137 shift amount, 28 division by zero, 9
  MIN / -1), and 65 printed a wrong value before any stop, from the old
  conversions: in seed 3 `v1 / ((v4 + v3) | 1)` with `v4: U32 = 8`,
  `v3: I64 = -12`, `v1: I64 = -2` was a `div.u64` (quotient 1) where the
  rule's sum is a signed `I64` (quotient 0; `div.s64` now)
  (`raw/differential/compiler_A_seeds_1_1000.txt`, 23:04:22 to 23:05:47,
  Sober running).

## Every difference found

Found by the tests above, by the differential on the compilers built while
the work went on, by reading PTX, and by the first suite run. All fixed
unless marked.

| backend | difference | how found | now |
| --- | --- | --- | --- |
| PTX | no stop: `7 / 0` gave -1 (`U32` 4294967295), `MIN / -1` gave MIN (32 and 64 bits), `MIN % -1` 0, `1 << 32` 0, `-8 >> -1` and `-1 >> 64` -1 | new tests on compiler A (19 GPU cases), differential (174 programs) | stops |
| PTX | mixed operands converted its own way: `U32 + I64` divided unsigned, `I64 < U32` compared unsigned, `-3000000000` was 1294967296 | new tests on compiler A, differential (65 programs) | the rule's conversions |
| PTX | `x + 3000000000 > 0` with `x: I32` added and compared in 32 bits (`add.u32`, `setp.gt.u32`) | read from HEAD's PTX (`kernel_i32_wide_literal`) | 64 bits |
| PTX | `&&` and `||` computed both sides, so `d != 0 && n / d > 1` would stop once divisions stop | the new tests on a build with stops and without short-circuit (break PX11) | branches around a right side that can stop or read |
| PTX | an 8- or 16-bit kernel parameter computed in 32 bits with no wrap (`y + y` with `y: U8` an `add.u32` of a `ld.param.u8`) | read from HEAD's PTX (`kernel_u8_sum`) | refused by name; **open**: computing them |
| PTX | no `print_int` or `println` in a kernel | HEAD refused 498 of 500 differential kernels | both print |
| PTX | `break` refused by name in a kernel ("keeps no loop-exit label stack") | an earlier generator put `break` in GPU programs (5 refusals in 60) | **not fixed**: a refusal, not a wrong value; the generator puts `break` only in host programs |
| `--emit-cpu` | `main` written as `pub fn main() -> i32`, which rustc refuses | HEAD: 995 of 995 | `__y_main` and a Rust `fn main` |
| `--emit-cpu` | unary `-` of an unsigned value, a literal outside `i32`, an overflow or division by 0 rustc could see, mismatched types | compiler A: 967 of 970 | `wrapping_*` in the rule's type, typed literals |
| `--emit-cpu` | `I8 + 1` computed in `i8` (127 + 1 printed -128; `I16` 32767 + 1 printed -32768) | new tests on compiler A | the rule's type |
| `--emit-cpu` | no Y stop: `MIN % -1` panicked (exit 101), a shift amount outside the width printed a value | compiler A: 3 programs | `y_stop` |
| `--emit-native` | a divisor of 0 killed the program with a signal (SIGFPE, exit 136 from a shell on 2026-12-12), and `shl` masked the amount to 5 bits (`7 << 33` returned 14, 2026-12-12) | new tests on HEAD | stubs that write the line and exit 1 |
| type checker | `print_int`'s argument typed from its context: 5 of 1,000 programs valid under the rule refused | differential on HEAD and A | typed by the rule; **open** elsewhere (it can still refuse or accept by its own typing; the backends compute with the rule's types) |
| type checker (since 87ba047, 2026-11-05) | `x | y` or `x ^ y` with an operand whose bound reaches 2^62 stopped a debug build of the compiler ("attempt to subtract with overflow": the mask of every bit up to the top one was `(1i64 << 63) - 1`); a release build wrapped to i64::MAX, the right mask, so no release answer was wrong | the differential run as a debug build after the first suite run (6 of 2,000 programs, all at that line) | the mask computed as `u64::MAX >> leading_zeros`; `tests/bitwise_index_bounds.rs` |
| `tests/proof_fuzz.rs` (the differential's own interpreter) | `U64 * U64` multiplied in i128 and overflowed it; a debug build of the test stopped, a release build wrapped, and the low 64 bits it keeps were right | the first suite run (`cargo test` builds tests in debug) | `wrapping_mul` |
| CPU interpreter of PTX (`python/y_lang/interpreter.py`) | refused every kernel with a stop or a print (`.param` calls, `vprintf` and `__assertfail` were not modelled) | the first suite run (`test_interpreter.py`) | modelled, compared with the GPU |

## Not done, and open

- PTX refuses 8- and 16-bit kernel values and parameters instead of
  computing them. After refusing a parameter it also reports each use of
  it as an undefined name.
- The committed `tests/*.ptx` of the five NTT kernels and of
  `ptx_integer_ops` were not rebuilt: they are an earlier compiler's
  output, without the new checks. They are the translation validator's
  fixed subjects (`tools/ptxas_tval/build_corpus.sh` copies them byte for
  byte, and its scripts look for exact pieces of `ptx_integer_ops`), and
  nothing loads them to run, so the validator's inputs did not change and
  its gates were not run. The shipped `crates/y-gpu/ptx/bn254_ntt_stage.ptx`
  was rebuilt, and `committed_ptx_artifacts` requires it to match its
  source.
- `--emit-native` computes `I32` only and has no `print`, so the random
  differential cannot run it; its stops are checked by 18 written cases.
- The checks cost 0.6% to 5.3% in exact decode attention; no range analysis
  in the PTX backend removes a check that cannot fail.
- The random programs have integer locals of the eight types, `+ - * / % &
  | ^ << >>`, `-x`, casts, comparisons, `&&`, `||`, `if`, counted `while`
  loops, `break` (host programs only), `print_int` and `println`; no
  arrays, functions, floats or structs, and one GPU thread.
- The type checker still types operations from their context outside
  `print_int`'s argument.

## Suites

Both runs used `scripts/suites.sh` (with `Y_REQUIRE_LEAN=1` and
`Y_REQUIRE_GAPPA=1`, Lean and Gappa 1.6.0 on the PATH), the GPU visible,
new files marked with `git add -N` first. Neither Sober nor Steam was
running at any check.

**First run**, 2026-12-16 17:40:10 to 18:46:02 (`raw/suites_first_run/`):

- `cargo test`: 1586 passed, 1 failed, 29 ignored.
- `cargo test --features zk`: 1843 passed, 2 failed, 53 ignored.
- `cargo test -p y-gpu`: 8 passed, 0 failed, 1 ignored.
- `python/tests`: 268 OK. `python/y_lang/tests`: 199 run, 1 error.

Three failures:

- `every_backend_prints_and_stops_alike` (`tests/proof_fuzz.rs`), in both
  cargo suites: the differential's own interpreter multiplied two `U64`
  values in i128 and overflowed it. `cargo test` builds tests in debug,
  which stops on overflow. It now uses `wrapping_mul` (the low 64 bits it
  keeps were already right). `cargo test` builds the compiler in debug
  too, so the differential was then run as a debug build. Seeds 1 to 2,000
  (18:59:51 to 19:02:12) stopped the debug compiler on 6 programs (seeds
  599, 856, 901, 1265, 1351, 1356), in the type checker's bound for `|`
  and `^` (Every difference found, above). After the fix, seeds 1 to 4,000
  (19:04:14 to 19:08:53, no game): 4,000 programs by every backend, 2,000
  on the GPU too, 1,490 stopped (60 `MIN / -1`, 256 division by zero,
  1,174 shift amount), 0 refused, 0 differences
  (`raw/debug_differential/`). `tests/bitwise_index_bounds.rs` gained
  `operands_that_reach_the_top_bit_have_a_bound`.
- `test_integer_arithmetic` (`python/y_lang/tests/test_interpreter.py`):
  the CPU interpreter refused the kernel ("directive `.param .b64 __y_v0`
  is not modelled"), because a kernel that can stop now calls a stop
  function with `.param` arguments. The interpreter now models `.param`
  calls, `vprintf` and `__assertfail`, with five new tests that compare it
  with the GPU (Tests, above).
- `the_sanitizer_reports_a_race_when_there_is_one`
  (`tests/exact_gemm_thread_sanitizer.rs`), in the zk suite only:
  ThreadSanitizer did not report the test's deliberate race. This is the
  flaky check listed in `docs/known_issues.md`; see the final run.

**Final run**, on the final tree, 2026-12-16 19:13:51 to 20:20:42
(`raw/suites/`). Nothing else of mine ran beside it.

- `cargo test`: 1587 passed, 1 failed, 29 ignored.
- `cargo test --features zk`: 1844 passed, 2 failed, 53 ignored.
- `cargo test -p y-gpu`: 8 passed, 0 failed, 1 ignored.
- `python/tests`: 268 OK. `python/y_lang/tests`: 204 OK.

Both failures are known flaky tests listed in `docs/known_issues.md`:

- `every_launch_shape_gives_the_exact_totals`
  (`tests/zero_drift_scatter.rs`), in both cargo suites: "cuCtxSynchronize
  failed (CUresult 719)" at shape 13 and at shape 0. The kernel log has
  Xid 109 (CTX SWITCH TIMEOUT) for `every_launch_sh` at 19:39:30 and
  20:05:45: the driver ended the test's long one-thread launch because the
  desktop could not get the GPU back.
- `the_sanitizer_reports_a_race_when_there_is_one`, in the zk suite again.
  In both runs of this stage it failed in the zk suite and passed in the
  `cargo test` suite; in the `prove` record it was the other way round.

Each was rerun alone after the suites, 2026-12-16 20:21:25 to 20:22:27, no
game (`raw/flake_reruns/`): the sanitizer file in the zk build passed 10
times out of 10 (5 of 5 tests each time), and the scatter file passed on
its first rerun (5 of 5). The sanitizer test builds exact-GEMM code through
the LLVM backend; this change does not touch `src/llvm_emitter.rs`, and the
sweep found every LLVM module the same.

The ignored tests are those of the earlier records, plus
`print_one_differential` (`tests/proof_fuzz.rs`, which prints one seed's
programs on request) in both cargo suites. `python/y_lang/tests` has the
five new interpreter tests (199 to 204).

After the suites only this README, the suite results, the reruns and
`SHA256` were written.

## Files

Changed in the repository:

- `src/int_rules.rs` (new, the rule and its unit test), `src/lib.rs`,
  `src/ptx_emitter.rs`, `src/cpu_emitter.rs`, `src/native_emitter.rs`,
  `src/type_checker.rs`.
- `crates/y-gpu/ptx/bn254_ntt_stage.ptx`, rebuilt from its source.
- `tests/integer_stops_every_backend.rs` and
  `tests/common/one_thread_launch.rs` (new); `tests/proof_fuzz.rs` (the
  differential); `tests/bit_reinterpretation.rs`,
  `tests/bounds_runtime_check.rs`, `tests/cpu_emitter_lowering.rs`,
  `tests/cpu_emitter_types.rs`, `tests/for_header_semantics.rs`,
  `tests/integer_dot.rs`, `tests/numeric_casts.rs` (the `__y_main` wrapper
  and typed literals); `tests/llvm_operand_widths.rs` (two comments that
  pointed to known issues now fixed).
- `tests/bitwise_index_bounds.rs` (`operands_that_reach_the_top_bit_have_a_bound`,
  for the type checker's `|` / `^` bound).
- `python/y_lang/interpreter.py` (`.param` calls, `vprintf`,
  `__assertfail`) and `python/y_lang/tests/test_interpreter.py`.
- `docs/y_language_documentation.md` (20.1, 20.5, 8.4, the `@bounds`
  paragraph, 34.4 on the CPU interpreter), `docs/known_issues.md`, `README.md`.

In this folder:

- `scripts/`: `breaks.py` (the 63 breaks), `sweep.sh`, `sweep_one.sh`,
  `sweep_timing.sh` and `profile` (the program sweep), `differential.sh`,
  `time_ntt.py` (NTT timing), `attn_shift_ab.py` (attention timing, run
  with `docs/benchmarks/exact_attention_staging_2026-11-11/attn_ab.py`),
  `stop_sites.py` (each stop call in a PTX file with the line it names),
  `interpreter_breaks.py` (the interpreter's 8 breaks), `suites.sh`.
- `raw/breaks/`: `results.json`, `log.txt`, `breaks.csv`, `when`.
- `raw/interpreter_breaks/`: `log.txt`, `when`.
- `raw/debug_differential/`: the differential as a debug build, its result
  lines and `when`.
- `raw/sweep/`: `programs.txt`, `results.csv`, `counts.txt`,
  `timing_masked.csv`, `when`.
- `raw/sweep_final/`: the same for the final compiler against that one
  (the same `programs.txt`).
- `raw/differential/`: the three runs.
- `raw/new_tests_on_old_compilers/`: HEAD's compiler and compiler A on the
  final `tests/integer_stops_every_backend.rs`.
- `raw/ntt_timing/`, `raw/attention_timing/`: the CSVs and `when.txt`.
- `raw/suites_first_run/`, `raw/suites/`: each suite's result lines and
  `when`, for the first and the final run.
- `raw/flake_reruns/`: the two flaky tests rerun alone, and `when`.
- `SHA256`: the checksum of every other file here.

No `.ptx`, `.ll` or compiled file is kept; local paths are replaced by
`LOCAL` or a compiler's name.

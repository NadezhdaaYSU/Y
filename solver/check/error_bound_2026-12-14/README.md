# Proved rounding-error bounds: `@error_bound`, 2026-12-14

`@error_bound(abs = E)` and `@error_bound(rel = R)` on an `F32` or `F64`
function with `@bounds` on every parameter state how far the computed
result may be from the exact one. The compiler proves the bound for the
instructions each backend emits, or refuses to build for that backend:

```ysu
@error_bound(abs = 3e-13)
fn doppler(@bounds(-100, 100) u: F64, @bounds(20, 20000) v: F64, @bounds(-30, 50) t: F64) -> F64 {
    let t1: F64 = 331.4 + 0.6 * t;
    return (-t1 * v) / ((t1 + u) * (t1 + u));
}
```

The manual (20.11) describes the attribute for users. This record says how
it works, what was tested and broken, how it compares with FPTaylor and
Gappa on FPBench, and what is left.

Machine: AMD Ryzen 9 9950X (16 cores, 32 threads), 46 GB, RTX 4070 Ti SUPER
(driver 620.73.04), Linux 7.3.6-2-cachyos, Python 3.14.10, rustc 1.97.1,
clang 23.1.5, ptxas from CUDA 13.5. Each raw file with times says whether
Sober (Roblox) or Steam was running.

## Other tools

- **FPTaylor**, github.com/soarlab/FPTaylor at b5a77cae348400f21f83512210d9f43c4bffb381
  (2024-09-01), built with OCaml 5.5.0 and the `num` library 1.6 (opam).
  OCaml 5 has no `Pervasives`, so five lines of `lib.ml` and `log.ml` were
  changed to `Stdlib` (`raw/tools/fptaylor_ocaml5.patch`); nothing else.
  It ran with its own `default.cfg`.
- **Gappa** 1.6.0 (gappa-1.6.0.tar.gz, SHA-256
  68d86dd13b6ffa0cd2f5e2f3bb83d08ad44aff340df5043860e12343677dc483), built
  with GCC 16.2.1, MPFR 4.2.2, GMP 6.3.0 and the headers of Boost 1.87.0
  (boost_1_87_0.tar.bz2, SHA-256
  af57be25cb4c4f4b413ed692fe378affb4352ea50fbe294a11ef548f4d527d89), from
  `./configure CPPFLAGS=-I<boost headers> --prefix=<dir>`.
- **FPBench**: the seven benchmark files of the prove-block record
  (`solver/check/prove_2026-12-13/problems/fpbench/sources.txt` gives their
  origin and SHA-256), unchanged.

## How it works

The code is `src/error_bound.rs`; the parser, type checker, both emitters
and `main.rs` call it.

**The subset.** Typed lets and a final `return` over the parameters,
earlier lets, float literals, `+ - * /`, unary `-` and `as F32` / `as F64`.
Everything else is refused by name: integer literals, calls, `if`, loops,
assignments, `%`, untyped lets, a name defined twice, an operation on two
literals, a cast of a literal, methods, functions in modules, a second
`@error_bound`, keys other than `abs` and `rel`, a bound of 0 or less. The
type checker runs the model for both backends, so a function outside the
subset is refused before any code is emitted; the backends check again.

**The model of each backend.** `model(f, backend)` builds the graph of
instructions the backend should emit: `Input`, `Const` (the float bits, and
the decimal the source wrote), `Neg`, `Ext` (F32 to F64, exact), `Trunc`
(F64 to F32, rounded), `Add`/`Sub`/`Mul`/`Div` with their precision,
`DivApprox` (`div.approx.f32`) and `Fma`. The LLVM backend makes a literal an
`F64` and runs an operation in the wider type of its operands, converting at
each `let` and the `return`. The PTX backend gives a literal the other
operand's type (an `F32` literal is the `F32` nearest its `F64`), fuses
`a * b + c`, `c + a * b`, `a * b - c` and `c - a * b` into `fma.rn` (the
multiply must be a direct operand), and makes an `F32` `/` a
`div.approx.f32`.

**Reading the emitted code back.** `read_llvm` reads the emitted LLVM
function (straight-line, `alloca`/`store`/`load`, `fadd`/`fsub`/`fmul`/`fdiv`
with no flags, `fneg`, `fpext`, `fptrunc`); `read_ptx` reads the PTX between
the markers `// [Y ERROR BOUND] begin NAME regs` and `... end NAME reg` that
the PTX backend writes around each inlined call (`add`/`sub` with or without
`.rn`, `mul.rn`, `fma.rn`, `div.rn`, `div.approx.f32`, `neg`, `cvt.f64.f32`,
`cvt.rn.f32.f64`, `mov` of a register or of an exact `0f`/`0d` constant). Any
other instruction, a flag, a branch other than the checks below, or a
decimal PTX constant refuses the bound. `same` compares the model's graph
with the emitted one node by node from the result. Only then is anything
proved, so the proof is about the emitted instructions; a change to a
backend's lowering refuses the bound until the model follows it.

**The run-time checks are part of what is read back.** The proof holds only
for arguments inside `@bounds` and with round-to-nearest arithmetic. The
LLVM function starts with `call void @__y_eb_check_fpenv(i32 line)` (MXCSR
& 0xE040 must be 0: no flush to zero, no denormals-are-zero, rounding to
nearest) and, per parameter, `fcmp oge` with the least float at or above the
low end, `fcmp ole` with the greatest float at or below the high end, `and`,
and a branch that goes on only when both hold (a NaN fails both) and
otherwise to a block that calls `@__y_eb_bounds_fail` and is `unreachable`.
In PTX each argument goes into a fresh register and is checked with
`setp.ltu` / `setp.gtu` against the exact float ends (unordered, so a NaN
traps), each followed by `@%p trap;`. The readers require these checks, with
those exact constants, the branch the right way round, and the MXCSR call
before the `ret`; otherwise the bound is refused.

**The statement.** For each node `k`, `statement` writes the exact value
`v_k` and an error bound `e_k` as expressions of the parameters, with `u` =
2^-24 or 2^-53 and `eta` = 2^-150 or 2^-1075:

- a literal: the exact difference between its float and its decimal
  (`abs_decimal_diff`, computed exactly, then rounded once by the prover);
- `a +- b`: `p = e_a + e_b`, `e = p + u (|v| + p) + eta`;
- `a * b`: `p = |v_a| e_b + |v_b| e_a + e_a e_b`, then as for `+`;
- `a / b`: `p = (e_a |v_b| + |v_a| e_b) / (|v_b| (|v_b| - e_b))`, with the
  condition `|v_b| - e_b >= 2^-1074`, then as for `+`;
- `fma(a, b, c)`: `p` of the product plus `e_c`, then one rounding;
- a rounding to `F32`: `p = e_a`, then one rounding;
- `div.approx.f32`: `p` of the quotient, then
  `e = p + 3 * 2^-23 (|v| + p) + 3 * 2^-149`, with the conditions
  `|v_b| - e_b >= 2^-126`, `|v_b| + e_b <= 2^126` and `|v| + p <= 2^127`.

Each rounding also gets the condition `|v| + p <= ` the largest finite float
of its type (no overflow). The bound is `e_root <= E`, or
`e_root <= R |v_root|`. The statement `max(bound, conditions...) <= 0` over
the box of the `@bounds` goes to the prover of `prove` blocks
(`crate::prove`, interval arithmetic with box splitting), on CPU threads,
with the `--prove-depth/boxes/seconds/threads/split` options of the compile.
When it is not proved, each term is tried alone (at most 200,000 pieces and
10 s each) and the message names the ones that fail.

**The PTX ISA's figure for `div.approx.f32`.** PTX ISA 9.5, section 9.7.3.8,
`div`: "For `|b|` in [2^-126, 2^126], the maximum `ulp` error is 2." and
"For 2^126 < `|b|` < 2^128, if `a` is infinity, `div.approx.f32` returns
`NaN`, otherwise it returns a sign-preserving zero." For `|b|` below 2^-126
it gives no figure. The ISA does not say whether the 2 ulp is measured
from the exact quotient or its rounding, nor in the ulp of the quotient or
of the result. Measured from the rounded quotient, in the ulp of the larger,
2 ulp is at most 2.5 ulp of the exact quotient plus a little, so Y takes
3 * 2^-23 relative and 3 * 2^-149 absolute, which covers every reading, and
requires the divisor to stay in [2^-126, 2^126]. No other approximate
instruction is emitted for a function in the subset, and one that appeared
would not match the model.

**Contraction.** Each unfused multiply's error term includes 0, so the bound
still holds if clang or `ptxas` fuses a multiply and an add into one
rounding (the fused error is at most the unfused one's bound). The LLVM
module has no `contract` flags.

**The Gappa script.** With `--emit-gappa`, each proved bound writes
`<program>.<function>.<llvm|ptx>.g`: `@r64 = float<ieee_64, ne>;
@r32 = float<ieee_32, ne>;`, each parameter `xI = rP(in_NAME)`, each
computed value `nK = rP(...)` and its exact value `mK` (each literal as its
decimal; a name reused for an expression written before, since Gappa warns
when two names have one definition), the `@bounds` as hypotheses, and the
goal `|n - m| <= E` or `(n - m) / m in [-R, R]`. A `div.approx.f32` is
`qK = a / b; nK = qK + qK * dK + fK;` with the hypotheses
`dK in [-3b-23, 3b-23]` and `fK in [-3b-149, 3b-149]` and a rewriting hint
`nK - mK -> (qK - mK) + qK * dK + fK { b <> 0, ... }`. A splitting hint
(`$ x1 in 32, x0 in 32;`, the last parameter first) splits the box into at
most 4,096 pieces: 256, 32, 16 and 8 parts for one to four parameters (of
three forms tried on the tests' functions, this one proved all of them
fastest: 0.115 s for 14 scripts), and from five parameters the most parts
`p` with `p^n <= 4,096` (at least 2; past 12 parameters only the last 12 are
split). Gappa's formats have no largest value; Y proves the absence of
overflow itself. The hint rule for five or more parameters was changed
after the breaks and the sweep (it had been 4 parts each, 262,144 pieces for
nine parameters); it changes only `--emit-gappa` output.

## Decisions made while building it

- **A literal's error, exactly.** At first a literal's error was the
  difference of two long decimals, each rounded outward by the prover: loose.
  It is now computed exactly as a decimal (`abs_decimal_diff`) and rounded
  once. doppler's least proved bound on LLVM went from 2.46e-13 to
  1.81e-13, and `x * 0.1` on [1, 2] became provable at 3.34e-17.
- **The checks are read back.** The run-time checks are emitted by the
  backends but proved present by the readers, with the exact float ends, so
  a backend that drops or weakens one cannot pass (breaks B1 to B10, R1 to
  R4, R9, R10, R12 below).
- **Exact `F32` constants in PTX.** The ISA does not say how `ptxas` rounds a
  decimal constant to `F32`, so inside an inlined function the PTX backend
  writes each `F32` constant as its bits (`0f3DCCCCCD`), and the reader
  refuses a decimal constant.
- **Below the least `F64`.** The prover's interval ends are `F64`s, so a bound
  below about 4.9e-324 cannot be resolved: `tiny64` (subnormal products) uses
  `abs = 1e-322`; the least bound Y proves for it is 1e-323 on both backends.
- **`--prove-on=` and `--prove-lean`** are refused for a program whose only
  proofs are error bounds; the other `--prove-` options apply.
- **Found by the tests and fixed:** Gappa warned "renaming identifier" when a
  `div.approx.f32`'s quotient and the exact value were the same expression
  (`tinydiv32` on PTX, the first test with a subnormal `div.approx.f32`
  quotient); the script now reuses the quotient's name.

## Tests: `tests/error_bound.rs` (14) and a unit test

`raw/tests/` holds the final runs (2026-12-15 17:29:04 to 17:30:22, no game running, beside the third breaks run; 14 passed and 1 ignored, 3 passed, 15 passed): `error_bound.txt`
(`cargo test --release --test error_bound -- --nocapture --test-threads=1`,
with Gappa on the PATH and `Y_REQUIRE_GAPPA=1`), `lib.txt` (the module's
unit tests) and `prove.txt` (`tests/prove.rs`, which shares the prover).

**Ten functions** (`FUNCS`), each with its bound and points chosen for it:
`doppler` (FPBench's, a small denominator), `rigid` (cancelling products),
`poly32` (near its three roots), `ratio32` (an `F32` quotient), `mixed`
(`x * y - 0.1 * x`, which cancels at y = 0.1, with an `F32` literal),
`relfma` (`rel = 1e-15` on `a * b + c`, fused on PTX), `tiny32` and
`tiny64` (subnormal products), `chain` (a cancellation whose error flows
through an `fma` factor), `tinydiv32` (subnormal `F32` quotients, by
`div.approx.f32` on PTX).

**The oracle** (`tests/error_bound_oracle.py`, Python `fractions`, written
separately and sharing nothing with the compiler) reads each case's
inputs and result, computes the exact value from its own copy of each
body with each literal its exact decimal, and fails any result further
from it than the bound, any NaN, a missing result and an input outside
`@bounds`. Its own test fails a result one bound away and passes the
correctly rounded one.

- `every_function_is_within_its_bound_natively`, `..._under_the_jit`,
  `..._on_the_gpu`: each function on 2,000 random inputs plus its chosen
  points and the ends of its bounds and their neighbours, through the
  emitted LLVM linked with a C harness at -O0 and at -O2, under the CPU JIT,
  and from a kernel on the RTX 4070 Ti SUPER. No result is above its bound.
  Then, per backend, the bound set to 0.99999 of the largest measured
  error must be refused. The largest errors and the least bounds Y proves:

| function | bound | largest error: native (-O0, -O2), JIT | GPU | least bound Y proves: LLVM | PTX |
|---|---|---|---|---|---|
| doppler | abs = 3e-13 | 5.343e-14 | 5.343e-14 | 1.813e-13 | 1.781e-13 |
| rigid | abs = 1e-12 | 1.208e-13 | 1.043e-13 | 3.587e-13 | 3.338e-13 |
| poly32 | abs = 1e-5 | 4.608e-7 | 4.580e-7 | 1.263e-6 | 1.263e-6 |
| ratio32 | abs = 1e-5 | 4.768e-7 | 7.030e-7 | 6.612e-7 | 5.328e-6 |
| mixed | abs = 2e-6 | 8.222e-7 | 4.851e-7 | 1.473e-6 | 7.708e-7 |
| relfma | rel = 1e-15 | rel 1.635e-16 | rel 1.110e-16 | rel 2.017e-16 | rel 1.155e-16 |
| tiny32 | abs = 1e-45 | 7.006e-46 | 7.006e-46 | 7.105e-46 | 7.105e-46 |
| tiny64 | abs = 1e-322 | 2.470e-324 | 2.470e-324 | 1e-323 | 1e-323 |
| chain | abs = 2e-16 | 1.111e-16 | 1.111e-16 | 1.145e-16 | 1.125e-16 |
| tinydiv32 | abs = 5e-45 | 7.006e-46 | 7.006e-46 | 7.037e-46 | 4.253e-45 |

About 2,004 to 2,016 results per function and run (`raw/tests/error_bound.txt`);
-O0, -O2 and the JIT gave the same largest errors. The least bounds come
from `the_least_bound_y_proves_is_one_gappa_proves` (within 2%; Gappa
proves each). The closest are `tinydiv32` on LLVM (error 0.996 of the
least bound), `chain` on PTX (0.988) and `tiny32` (0.986). The GPU's
`ratio32` error (7.0e-7) is above the LLVM least bound because PTX divides
with `div.approx.f32`, whose bound (5.3e-6) is the one that applies there.

- `misuses_are_refused_by_name_next_to_the_accepted_form`: 21 misuses
  (an integer literal, an untyped let, a parameter with no `@bounds`, `if`,
  a call, an `I32` parameter, an operation on two literals, an `I32`
  return, an empty range, an assignment, a bound of 0 or below, the
  attribute or a key given twice, an unknown key, a bound that is not a
  number, `%`, a name defined twice, a function in a module, a method, a
  kernel), each refused naming what is wrong, next to the accepted form.
- `unprovable_bounds_are_refused_next_to_provable_twins`: seven pairs, each
  refused naming the failing term next to a twin that is proved: a divisor
  that can reach 0, an `F32` and an `F64` product that can overflow, a
  bound below the result's own rounding, and for `div.approx.f32` a divisor
  below 2^-126 (1e-38 against 1.2e-38), above 2^126 (1e38 against 5e37) and
  a quotient that can reach 2^127.
- `backends_without_error_bounds_refuse_them_by_name`: `--emit-cpu`,
  `--emit-native`, `--target=r1cs`, `--emit-zk-ptx`, `--emit-coprocessor`,
  the C API's `y_interpret_kernel` and the library's `NativeEmitter`; the
  same program without the attribute is not refused for it.
- `arguments_outside_the_bounds_and_a_wrong_mxcsr_stop_the_program`: for
  `h(x: F32 in [-1.5, 2], y: F64 in [0.1, 3])` linked at -O0 and -O2, a
  point inside and both corners run; the float just outside each end of
  each parameter (for `y`, the `F64` below the `F64` nearest 0.1, which is
  above 0.1) and NaN in each stop the program naming the argument, with no
  result printed; FTZ, DAZ and each of the three other rounding modes stop
  it naming the line. `an_argument_outside_the_bounds_traps_on_the_gpu`: the same on
  the GPU traps (in a child process, `gpu_trap_child`, the one ignored
  test, since a trap ends the process's CUDA context).
- `code_that_differs_from_the_model_is_refused`: 14 LLVM mutants of the
  emitted code (another operation, swapped operands, 0.1 one ulp up, an
  `fma` call, the result negated, a fast-math flag, a check's end moved, a
  check's branch reversed or made unconditional, the wrong divisor, a stop
  block that goes on, the MXCSR check removed) and a branch around code;
  9 PTX mutants (`div.approx`, `.ftz`, `mad`, a decimal constant,
  `rcp.approx`, a check's end moved, a trap removed, an ordered compare);
  and every trap removed from a function that computes nothing. All
  refused.
- `gappa_checks_every_proved_bound_and_rejects_broken_twins`: Gappa proves
  every script Y writes for the ten functions on both backends (exit 0 and
  no warning), and each script's `div.approx.f32` assumptions are exactly
  Y's reading of the ISA. Two twins of each script must be rejected: the
  first rounded operation rounding to an 8-bit format (or, in a script
  whose only operation is a `div.approx.f32`, its absolute term 2^10
  wider), and a bound of 0. `--emit-gappa` with no `@error_bound` is
  refused.
- `the_least_bound_y_proves_is_one_gappa_proves`: Y's least bound for each
  function and backend, found by search to within 2%, is proved by Gappa
  too. Gappa cannot prove a bound below the largest error, so a change
  that makes Y claim too little error fails here even where the fixed
  bounds stay far above the error.
- `the_gappa_script_carries_a_literals_rounding`: for `x * 0.1` on [1, 2]
  Gappa rejects 2e-17 with the `F64` nearest 0.1 as Y wrote it and proves
  it once the constant is made the exact 0.1.
- `each_error_formula_covers_its_worst_case_operands` (a unit test in
  `src/error_bound.rs`, added after the second breaks run): for `+`, `-`,
  `*`, `/`, the fused multiply-add, the rounding to `F32` and
  `div.approx.f32`, on operands whose error bounds are a large part of
  their values, Y's formula for the error before rounding must be at least
  the largest error found by trying each operand at both ends of its
  error, and the rounding's bound at least `p + rel (|v| + p)`. The values
  are dyadic, so the comparison is exact in `F64`. It is the only test that
  sees the second-order terms.
- `prove_options_set_the_limits_of_an_error_bound`: on `doppler`, one
  thread and all threads split the box into the same pieces;
  `--prove-boxes=10` and `--prove-depth=1` leave the bound not proved,
  naming the limit; `--prove-on=gpu`, `--prove-lean` and an unknown
  `--prove-` option are refused.

## Deliberate breaks: 78, 72 caught

`scripts/breaks.py` makes each break in a copy of the tree with its own
build folder, rebuilds, runs `tests/error_bound.rs` (and `tests/prove.rs`
for a break of `main.rs`, and the module's unit tests for a break of
`src/error_bound.rs` that no other test caught), then restores the file.
Gappa was required (`Y_REQUIRE_GAPPA=1`). All 78 builds succeeded.

The **first run** (`raw/breaks/run1/`, on the tests as they were) caught 59.
Ten of the misses were gaps in the tests, each closed by a new test:

| break | what it did | test added |
|---|---|---|
| M9 | `fma` dropped its product's first-order error | `chain`, a function whose cancelling `y - s` makes an operand's error most of the error |
| M10, M11 | `+` and `-` dropped the right operand's error | `chain` |
| M14 | `div.approx.f32`'s least divisor 2^-127 | the twin pair now sits either side of 2^-126 (1.2e-38 and 1e-38) |
| R5 | a stop block need not end in `unreachable` | a mutant whose stop block goes on |
| R12 | the PTX end marker did not require the checks | `id`, a function with no instructions, with each trap removed |
| B11 | the CPU emitter did not refuse (the C API reaches it without the command line's check) | `y_interpret_kernel` must refuse |
| B12 | the native emitter did not refuse | the library's `NativeEmitter` must refuse |
| F5 | `@error_bound` given twice was accepted | a misuse case |
| G3 | the Gappa script's `div.approx.f32` assumption narrowed | the script's assumptions must be exactly the ISA reading |

The check that a bound below the measured error is refused was also
tightened: it had asked for 80% of the measured error; it now asks for
0.99999 of it (the oracle prints errors rounded up to 7 digits, so this is
below the error itself), and it runs after the JIT run too.

The **second run** (`raw/breaks/run2/`, the tests then, before the unit test
below, 2026-12-14 21:27:53
to 22:26:01, no game running) caught 69 and missed nine:

| break | what it did | why no test fails |
|---|---|---|
| M4 | `F64`'s subnormal term 2^-1076, not 2^-1075 | both are below the least positive `F64`, so the prover's upper ends round up to 2^-1074 either way: no verdict can change |
| M7 | `*` drops `e_a e_b` | second order: on every test function it changes the bound by about 2^-52 of itself, far inside the 2% of the least-bound search and the margin of every measured error; seeing it needs a box where an operand's error is about as large as the operand everywhere |
| M13 | `/` uses `|v_b| + e_b` in the denominator | second order, as M7 |
| M20 | a rounding's relative term from `|v|`, not `|v| + p` | second order, as M7 |
| R8 | `same` does not compare an operation's precision | the reader requires each operation's operands to have its precision, and the leaves (parameters, constants) are compared with their precision, so a different precision always shows at a leaf |
| R11 | PTX: the checks not required before the body | the end marker requires them, and a check after the body's first instruction is not an instruction the reader accepts there |
| R15 | PTX: a check's predicate may guard two traps | a predicate stands for one end of one parameter; a second trap on it checks that end again and cannot make the other end look checked |
| B9 | PTX: a bound proved once per call, not once per function | the same proof is repeated; nothing a test can see changes |
| F11 | the prover may use the GPU | the CPU and the GPU give the same bits (the prove-block record), and by default the GPU starts only after 0.5 s and for rounds of 16,384 pieces, which no test's proof reaches |

M7, M13 and M20 would make the analysis unsound, so they called for a test
that sees them. `each_error_formula_covers_its_worst_case_operands` checks
each formula on operands whose errors are a large part of their values. The
**third run** (`raw/breaks/run3/`, the nine missed breaks on the final
code and tests, 2026-12-15 17:26:41 to 17:35:33, no game running) caught M7,
M13 and M20, each by that test, and missed the other six for the reasons
above. In all: 72 of 78 caught.

## Every tracked program: the same output as before

`scripts/sweep.sh` compiled the 454 `.ysu` files tracked at 1dc7ca5 with
1dc7ca5's compiler and with this one (built before the Gappa hint change,
which no way below uses), four ways each (`--emit-guarantees`,
`--emit-llvm`, `--emit-llvm -g`, `--emit-ptx --no-autotune`), each from a
fresh folder with the pinned profile, from a copy of the commit;
2026-12-14 21:28:08 to 21:28:37, 8 at a time, no game running, beside the
second breaks run (`raw/sweep/`).

- The 395 programs without a prove block: guarantees 370 the same and 25
  the same refusal; LLVM 304 the same and 91 the same refusal, with `-g` the
  same counts; PTX 216 the same and 179 the same refusal. These are the
  counts of the Lean-bridge record.
- The 59 programs with a prove block differed only in the prover's measured
  time. `scripts/sweep_timing.sh` masks it: 46 the same and 13 the same
  refusal for each of the three host ways, PTX 59 the same refusal; compiled
  once more with each compiler, 92 certificates each, all 92 the same byte
  for byte (`raw/sweep/timing_masked.csv`).
- No tracked program uses `@error_bound`.

Control (`raw/sweep/control/`): doppler with `abs = 3e-13`, a host file and
a kernel file. 1dc7ca5's compiler refuses both four ways (`Unexpected
top-level item`); this one writes the guarantees table with the
`error_bound` fact, proves the bound for LLVM (25 pieces) and PTX (19
pieces), and the native program prints 2749585 (`-r * 10^6` truncated; the
exact value is 2749585.32...).

## FPBench: Y against FPTaylor and Gappa

**What was run.** `scripts/fpbench_to_eb.py` reads the seven FPBench files
and keeps a benchmark when it fits the subset: a box precondition on every
variable, and only `+ - * /`, unary `-`, `let`/`let*` and literals. 38 of 90
fit (34 binary64, 4 binary32; 1 to 9 variables). Skipped (`raw/fpbench/benchmarks.csv`
names the reason for each): 19 with a precondition that is not a box, 7 with
no precondition or a variable without a range, and the rest for an
operation outside the subset (`sqrt` 7, `exp` 6, `sin` 4, `if` 3, `while`
2, `atan`, `cos`, `cast`, `log` 1 each). Each kept benchmark becomes a Y
function with `@error_bound(abs = E)` (one file for the LLVM backend, one
with a kernel calling it for PTX) and an FPTaylor input with the same
expression, ranges and precision (`rnd64` or `rnd32` on every operation).

- **Y**: `scripts/y_tightest.py` searches for the least `abs` that Y proves,
  by powers of 10 and then halving the gap in log scale until the bound
  proved and the bound refused are within 1%. Y's default limits, and
  again with `--prove-threads=1`. The time is one compile's wall time at
  the least bound (parsing, the proof and emitting the code).
- **FPTaylor**: `Absolute error (exact)` with its own `default.cfg`, the
  wall time of one run.
- **Gappa**: `scripts/gappa_bound.py` compiles each benchmark at Y's least
  bound with `--emit-gappa`, runs Gappa on the script as written (does it
  prove Y's bound?) and on the same script with the goal replaced by
  `n - m in ?`, so Gappa computes its own enclosure of the error with the
  same splitting hint. Each Gappa run is stopped after 300 s.

FPTaylor and both Y runs: 2026-12-14 23:56:43 to 2026-12-15 00:41:53 in one
folder with a pinned profile, Sober (Roblox) running throughout, Steam not;
the Y compiler is the one built from this commit's sources. A first
attempt (22:27:03, no game) was stopped by hand during the Y step at the
user's request; its FPTaylor bounds were the same as the second run's and
its first 54 Y rows the same bounds and piece counts. The Gappa step of the
second run was stopped after 7 rows when the machine was turned off and
was run again alone, 2026-12-15 16:42:01 to 17:25:51, no game running (`raw/fpbench/when`).

**Y proves a bound for all 38 benchmarks on both backends.**

**Tightness, the same computation: binary64 on the LLVM backend against
FPTaylor.** Both round every operation of the same expression to nearest
in binary64 and fuse nothing, so the bounds are for one computation.
FPTaylor is tighter on 29 of the 34, by 1.24x to 1.99x (median 1.56x). Y is
tighter on 5, and on each FPTaylor's own output reports that its
optimizer stopped far from the maximum (`subopt` of its exact bound):

| benchmark | FPTaylor | Y LLVM | FPTaylor / Y | FPTaylor's `subopt` |
|---|---|---|---|---|
| test04_dqmom9 | 1.73e-5 | 1.21e-9 | 14,300 | 100.0% |
| test05_nonlin1_r4 | 2.21e-9 | 2.79e-12 | 791 | 99.9% |
| extra_nonlin2, sec4_example (the same expression) | 3.73e-13 | 6.98e-14 | 5.35 | 96.2% |
| test03_nonlin2 | 3.47e-16 | 3.34e-16 | 1.04 | 20.1% |

Where FPTaylor's optimizer converged, it wins: its Taylor form keeps the
correlation between errors, and Y's first-order bound, a sum of each
rounding's worst case, does not. Y's bound was never more than 2x
FPTaylor's.

**Other computations, counted apart.** On PTX, `a * b + c` is one `fma.rn`,
so the binary64 PTX bound is for different code: FPTaylor is tighter on 27
of 34 (1.05x to 1.99x), Y on 7 (the five above, `extra_delta4` 1.20x and
`real2float_kepler0` 1.13x, where the fused operations remove roundings).
For binary32, the LLVM backend computes an operation with a literal in
`F64` and PTX divides with `div.approx.f32`, so neither is FPTaylor's
`rnd32` computation; FPTaylor's bound is lower on all 4 (LLVM 1.13x to
1.40x; PTX 1.13x to 1.40x, and 4.48x for `x_by_xy`, a quotient whose error
is the ISA's 2 ulp read as 3 * 2^-23).

**Gappa on Y's own scripts** (the same computation, both backends).
Checking Y's least bound with the script as written, Gappa proved it on
59 of 76 rows (LLVM 30 of 38, PTX 29 of 38), in a median 0.05 s (0.003 to
156 s). On the other 17 (kepler1, test03_nonlin2, dqmom9, jetengine,
turbine1 to 3 and sine on both backends, and kepler0 on PTX) Gappa stopped
with "some properties were not satisfied", and the best bound it printed
was above Y's every time, from 1.12x (kepler0 on PTX, 5.81e-14 against
5.19e-14) to about 4 * 10^17 times (jetengine, 6.6e6 against 1.7e-11).
There Gappa's method is weaker than Y's and the check says nothing either
way; the sampling check below found no error above Y's bound on any of
them. Asked for its own enclosure (`n - m in ?`, the same splitting hint),
Gappa gave one for 36 of the 38 benchmarks on each backend (none in 300 s
for `extra_delta` and `kepler2`, 6 variables each, where checking Y's bound
took 0.4 to 0.6 s and passed), in a median 5.5 s (0.15 to 124 s). That
bound is tighter than Y's on 24 of 36 on LLVM (22 on PTX), by 1.07x to
2.06x (median 1.40x; PTX up to 2.43x), and Y's is tighter on 12 (PTX 14):
the four expressions where FPTaylor's optimizer stopped early,
`kepler1`, `jetengine`, `turbine1` to 3, `sine` and `bspline3` (and on PTX
`delta4` and `kepler0`). Gappa's own enclosure can be much looser than
what it proves when given a goal: for `bspline3` it encloses the error in
9.9e-9 but proves Y's 5.6e-17 in 0.26 s. The queries print many "maximum
number of iterations reached" warnings (up to 6,784 per script); Gappa
still exits 0, and an enclosure it prints is proved.

**The three tools together** (binary64 on LLVM, the 34 where all compute
the same thing): the least bound, counting bounds within 1% of it as tied,
is FPTaylor's alone on 16, FPTaylor's and Gappa's on 8, Gappa's alone on 5
and Y's alone on 5.

**Time** (wall seconds of one run; sums over the 38). FPTaylor: median
0.102, 0.009 to 45.3, sum 63.8. Y: LLVM median 0.146, 0.048 to 1.06, sum
9.5; PTX median 0.133, 0.048 to 0.92, sum 8.0. By number of variables, the
medians: with 1 or 2 variables FPTaylor is faster (0.015 and 0.012 s
against Y's 0.093 and 0.096 s; Y faster on none of 17), with 3 or more Y
is faster on 15 of 21 (3 variables 0.146 s against 0.215 s; 8 and 9
variables 0.10 and 0.33 s against 3.1 and 7.0 s; dqmom9 1.03 s against
45.3 s). Y's floor of about 0.05 s is the compile itself. With
`--prove-threads=1` Y found the same least bound on all 76 rows in the
same time and with the same number of pieces (LLVM median 0.143 s, PTX
0.132 s): these proofs take 1 to 224,929 pieces (median 277), too few for
threads to pay.

**Sampling check** (`scripts/fpbench_sample.py`, 2026-12-15 17:27:49 to
17:28:06, beside the third breaks run). Each binary64 benchmark is
evaluated on every corner of its box and 20,000 random points (uniform,
log-uniform, the ends and their neighbours, 0), 682,178 points in all, by a
parser and evaluator written for it: as the LLVM backend computes (Python
floats, no fusing), as the PTX backend computes (the same with the
backend's fusing rule, Python's correctly rounded `math.fma`), and exactly
(`fractions`). No error is above Y's bound on either backend: the largest
is 0.74 of Y's LLVM bound (median 0.39) and 0.74 of its PTX bound (median
0.41); on the 8 benchmarks Gappa could not confirm, the largest is 0.18
(`jetengine`) to 0.47 (`test03_nonlin2`) of Y's bound. FPTaylor's bounds
hold too, at up to 0.99 of the bound (median 0.54). The fused computation
gave a different result from the unfused one somewhere in the sample on 21
of the 34. A sample is not a proof; it can only find a bound that fails.

**Who wins where.** For bound tightness, FPTaylor, wherever its optimizer
converges (33 of 38; Y within 2x); Y where FPTaylor's optimizer stops far
from the maximum (5, by up to 14,300x). For speed, FPTaylor with one or two
variables, Y with three or more. Gappa, asked for its own bound, is tighter than Y on
about two thirds of the benchmarks it answers, and takes seconds where Y
and FPTaylor take tenths; checking a given bound, it is the fastest of the
three (median 0.05 s) but confirms only 59 of Y's 76. Only Y proves the bound
for the instructions a backend emits (FPTaylor and Gappa take the
expression as given), and only Y refuses the build when the bound fails.

## Not done, and open

- **The error formulas are proved on paper, not in Lean.** Gappa can check
  a proved bound independently (`--emit-gappa`), except Y's reading of the
  `div.approx.f32` figure, which the script states as an assumption, and the
  absence of overflow, which Gappa's formats cannot express. No Lean
  certificate is written.
- **Gappa does not confirm every bound.** On FPBench it confirmed 59 of Y's 76 least bounds; on each of the other 17 its best bound was above Y's, and sampling found no error above Y's (FPBench
  section).
- **The subset is small.** No `sqrt`, no calls, no branches or loops: 38 of
  FPBench's 90 benchmarks fit, against 44 for `prove` blocks.
- **First-order analysis.** Each error is followed through the computation
  with no correlation between errors, so the bound can be loose where
  values cancel (doppler: Y 1.81e-13, FPTaylor 9.9e-14).
- **`F32` on the LLVM backend** computes an operation with a literal in
  `F64`, so its bound is for a different computation than a tool that rounds
  every operation to `F32` (FPTaylor's `rnd32`).
- `--emit-guarantees` proves nothing; each build that emits code proves the
  bound again.
- A function is proved for PTX only where a kernel calls it (the inlined
  code is what is read back).

## Suites

**Run on this tree:** `scripts/suites.sh` (with `Y_REQUIRE_LEAN=1` and
`Y_REQUIRE_GAPPA=1`, Gappa 1.6.0 on the PATH) on 2026-12-15 from 17:37:40 to
18:47:25, the GPU visible, new files marked with `git add -N` first. No game
at the start; Steam started during `cargo test` and ran to the end, Sober did
not run (`raw/suites/when`).

- `cargo test`: 1578 passed, 2 failed, 28 ignored.
- `cargo test --features zk`: 1836 passed, 2 failed, 52 ignored.
- `cargo test -p y-gpu`: 8 passed, 0 failed, 1 ignored.
- `python/tests`: 268 OK. `python/y_lang/tests`: 199 OK.

**The two failures were the same in both cargo suites, and both were census
tests doing their job.** `every_backend_honours_or_refuses_a_cache_policy`
(`tests/host_cache_directives.rs`) and
`every_backend_checks_or_refuses_a_parameter_fact`
(`tests/param_facts_every_backend.rs`) read the compiler's own list of
`--emit-` flags and fail on any flag they do not know: "the CLI knows backend
flags this census does not classify: ["--emit-gappa"]". `--emit-gappa`
selects no backend. It builds with the default LLVM backend, writes the Gappa
script of each proved `@error_bound` beside the program, and refuses a program
with none. So each census now has a class for it, which compiles that
census's own programs with an `@error_bound` function added. The control must
build, run (exit 9, or `g(3)` returning 3) and write its script;
`@cache_policy` must be refused by name; `g(40)` must stop the program at
line 6. Both tests then passed in both builds (2026-12-15 18:49:27 to
18:49:34, Steam running; `raw/suites/census_fix/`): the cache census counted
11 refusals without zk and 15 with it, the parameter census 6 checks. A break
of `main.rs` that never writes the script fails each census with "wrote no
Gappa script" (`break.results.txt`, `break2.results.txt`); `main.rs` was then
restored and checked against its hash.

Nothing else changed after the suites. The compiler is the one they ran, and
no other test file changed, so every test of every suite has passed on the
final code.

The ignored tests are those of the earlier records, plus `gpu_trap_child` in
`tests/error_bound.rs`, which runs only as a child process of its own test.
Against the full run on 1dc7ca5 (`solver/check/lean_bridge_2026-12-13/`),
`cargo test` has 17 more tests (14 in `tests/error_bound.rs`, 3 unit tests in
`src/error_bound.rs`) and one more ignored.

The census also showed one small thing. A function's Gappa script is written
as soon as its bound is proved, even when the build then stops for another
reason (here `@cache_policy`). The bound in that script is still proved.

## Files

- `README.md`: this file. `SHA256`: a hash of every other file here.
- `scripts/`: `breaks.py` (the 78 breaks), `sweep.sh`, `sweep_one.sh`,
  `sweep_timing.sh` and `profile` (the comparison with 1dc7ca5),
  `fpbench_to_eb.py` (FPBench to Y and FPTaylor), `y_tightest.py`,
  `fptaylor_run.py`, `gappa_bound.py` and `run_fpbench.sh` (the comparison),
  `fpbench_table.py` (the table and counts), `fpbench_sample.py` (the
  sampling check), `suites.sh` (the suites).
- `raw/tests/`: the test runs with their output.
- `raw/breaks/run1/`, `raw/breaks/run2/`, `raw/breaks/run3/`:
  `results.json` and `log.txt` per run; `when` for the second and third.
- `raw/sweep/`: `results.csv`, `counts.txt`, `timing_masked.csv`,
  `per_program/` (exit codes and hashes per way), `programs.txt`,
  `compilers.txt`, `when`; `control/`.
- `raw/fpbench/`: `benchmarks.csv` (all 90 benchmarks, kept or skipped and
  why), `inputs/` (each kept benchmark as Y source for each backend and as
  FPTaylor input), `fptaylor.csv` and `fptaylor_out/` (FPTaylor's output
  per benchmark), `y_default.csv`, `y_threads1.csv` and their logs,
  `gappa.csv` and `gappa_out/` (each Gappa script Y wrote, its query twin
  and Gappa's output; not the emitted code), `table.csv`, `table.md` and
  `summary.txt` (`scripts/fpbench_table.py`), `sample.csv`
  (`scripts/fpbench_sample.py`), `when`, `compiler.sha256` (the Y compiler
  and the pinned profile used), and `first_attempt/` (the stopped first
  run: its FPTaylor results, Y rows and `when`).
- `raw/tools/fptaylor_ocaml5.patch`.
- `raw/suites/`: `when` (start and end of each suite, its exit status and
  whether Sober or Steam ran), and per suite the result lines and totals
  (`root.results.txt`, `zk.results.txt`, `ygpu.results.txt`,
  `py1.results.txt`, `py2.results.txt`); `census_fix/`: the two census
  tests after the fix, in both builds, with `census:` counts, and the
  break of `main.rs` against each (`break.results.txt`,
  `break2.results.txt`), with `when`.

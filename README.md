# Y

Y is a systems language and compiler for hardware-aware numerical code. One
Rust compiler (`src/`) takes `.ysu` programs to native x86-64 code through
LLVM, to NVIDIA PTX, to an in-process CPU JIT, and to R1CS circuits for
zero-knowledge proofs. A Python package (`y_lang`) launches Y kernels on
PyTorch tensors and carries a reproducible-inference path for Hugging Face
Qwen2 models.

The project is single-developer research software. Every claim below links
to the record it comes from, with the hardware, the raw data and the
conditions. What does not work is listed as carefully as what does.

## What it is for

| Use | State | Where |
|---|---|---|
| **Reproducible LLM inference.** The same tokens on a CPU and a GPU, and whatever else is in the batch. Every reduction whose order can change is done in integers. | A PyTorch + Triton path; the linear layers and p·V can run on Y's own kernels. Qwen2.5 0.5B and 7B gave the same tokens on a CPU and an RTX 4070 Ti SUPER (0 of 5 cases changed; stock bf16 changed 5 of 5), 0.5B also on a Tesla T4, and the same tokens in 16 batch compositions (stock changed 16 of 16). | [bit-identical decode](docs/bit_identical_decode.md), [Tesla T4 record](docs/benchmarks/exact_cross_gpu_t4_2026-11-11/README.md) |
| **A machine-checked proof of that inference path.** Coq theorems: every valid execution of a decode step gives the same next token and cache rows, for Qwen2.5 0.5B to 7B; and a row of a ragged (left-padded) batch decodes as its prompt alone. | Proved, conditional on a stated trust boundary (for ragged batches, also on the run's values being finite). The model, each prefill row included, is checked against the code bit for bit on a Zen 5 CPU, a Xeon and a Tesla T4. | [what is proved and assumed](docs/exact_decode_theorem.md) |
| **GPU kernels at vendor-library speed.** Tensor-core GEMMs written in Y. | Measured on one RTX 4070 Ti SUPER: FP32 0.96–1.20x cuBLAS, bit-identical to an in-order `fmaf` reference (on a Tesla T4 0.96–1.20x where its tiles fill the SMs, 0.23–2.6x where they do not); FP16 0.99–1.50x; BF16 0.93–1.51x; int8 1.03x cuBLASLt at 4096³. Where Y loses is measured too. | [GPU backend](NOTEBOOK.md#gpu-nvidia-ptx-backend), [where it loses](NOTEBOOK.md#where-the-gpu-backend-loses) |
| **Kernels with proofs.** Coq proofs of what a kernel's schedule and value are, tied to the emitted code; a PTX-to-SASS translation validator. | 83 proof files, none admitted, checked in the test suite. Two theorems are about the emitted PTX text itself, on every launch that meets a stated contract and in every order of the threads: `exact_pv` and an int8 GEMM. Each proof says what it does not cover. | [proof inventory](docs/exact_decode_proof_inventory.md), [proof-carrying kernels](docs/proof_carrying_kernels.md), [translation validation](docs/ptxas_translation_validation.md) |
| **Safety checks at compile time.** `@safe` blocks, `@invariant`s discharged by Z3, interval arithmetic, exactly-once async tokens, `@ZeroDrift` exact accumulation. | Real; a check that cannot be discharged is an error, and a proof that would pass whatever it said is reported, with the lines to blame ([below](#proofs-that-check-nothing)). | [safety and verification](NOTEBOOK.md#safety-and-verification) |
| **Interval arithmetic.** Floating-point results that are guaranteed bounds: an `Interval` holds the true real result of every operation. | Since 2026-12-12, on the CPU (LLVM, JIT; needs AVX-512) and in GPU kernels. 121,914 results per run, natively, under the JIT and on the GPU, match an exact-rational oracle bit for bit. On a degree-8 polynomial, 1.8x faster than Boost.Interval at its fastest setting (CPU); on the GPU 1.9x faster than CUDA C computing all eight products, 1.08x slower than CUDA C that picks two by sign and checks nothing. `sin`, `cos`, `tan`, `log`, `exp`, `pi()` and infinite sums with a checked bound since 2026-12-20. | [below](#interval-arithmetic), [manual 20.8](docs/y_language_documentation.md#208-interval-arithmetic-interval-and-tribool) |
| **Statements proved over a box.** `prove p: forall x in [a, b], ... { lhs > rhs }` is proved at compile time by splitting the box until interval evaluation decides each piece, with a certificate that a separate exact-rational checker reads. | Since 2026-12-13, on CPU threads and the GPU. Polynomial problems from the literature (Flyspeck 4717061266, heart, caprasse, magnetism, six-hump camel) proved in 0.046 to 0.084 s each with the faster split rule (prover time); 88 of 88 FPBench-derived bounds proved; a false statement is reported false, never proved. Since 2026-12-20 also with `exp`, `log`, `sin`, `cos`, `tan` and `pi()`, which the checker bounds itself in exact integer arithmetic: 21 of 22 more FPBench bounds proved, the 22nd (a sampled bound of Hartmann 6) correctly found false, and Hartmann 6 proved above -3.33, just under its least value. Plain interval evaluation only: a statement that touches its bound is not proved; the Lean bridge refuses the functions by name. | [below](#proving-statements-over-a-box), [manual 20.9](docs/y_language_documentation.md#209-proving-a-statement-over-a-box-prove-blocks) |
| **Proofs Lean checks.** A proved `prove` block becomes a Lean 4 theorem over the reals, and an UNSAT answer of Y's SAT solver the theorem that its CNF has no satisfying assignment, each checked by Lean's kernel with a checker proved correct once in Lean. | Since 2026-12-13. No `native_decide`; a gate builds each file next to its own statement and allows only the three standard axioms. Checked with a 12 GB cap: Flyspeck 4717061266 (26,590 leaves) in 269 s; up to 172,374 leaves and 3.4 MB LRAT proofs; bigger ones were killed at the cap. An UNSAT theorem is about the CNF, not yet about the QF_BV problem. | [below](#proofs-lean-checks), [manual 20.10](docs/y_language_documentation.md#2010-proofs-that-lean-checks) |
| **Proved rounding-error bounds.** `@error_bound(abs = E)` or `(rel = R)` on an `F32`/`F64` function with `@bounds` inputs is proved for the instructions each backend emits (LLVM: round to nearest; PTX: `fma.rn` and `div.approx.f32` with the PTX ISA's 2 ulp), or the build is refused for that backend. | Since 2026-12-14. Measured errors on about 2,000 inputs per function, natively, under the JIT and on the GPU, never above the proved bound, and a bound set just below a measured error is refused. `--emit-gappa` writes a script Gappa can check (it confirmed 59 of Y's 76 FPBench bounds). FPBench: a bound proved for all 38 benchmarks that fit; FPTaylor's is tighter on 29 of the 34 binary64 ones (by at most 1.99x), Y's on 5 (up to 14,300x, where FPTaylor's optimizer stopped early). | [below](#proved-error-bounds), [manual 20.11](docs/y_language_documentation.md#2011-proved-rounding-error-bounds-error_bound) |
| **The same bits everywhere.** `@reproducible` on a function or a kernel: the same result bits natively, under the JIT, on NVIDIA GPUs at any launch shape, or the program is refused by name or stops. `--record` writes what ran and what it gave; `--rerun` runs it again anywhere and compares the bits. | Since 2026-12-19. Scalar code only; x86-64 and NVIDIA. Costs 1.34x on the CPU, 1.00-1.46x on the GPU. | [below](#reproducible-results), [manual 20.12](docs/y_language_documentation.md#2012-the-same-bits-everywhere-reproducible-and-run-records) |
| **Zero-knowledge circuits.** R1CS and Groth16, interoperating with circom and snarkjs, plus a circom 2.x front end. | Compiles circomlib 31/31 and circom-ecdsa 17/17. Needs `--features zk`. | [ZK backend](NOTEBOOK.md#zero-knowledge-backend-r1cs--groth16), [circom front end](docs/circom_frontend.md) |
| **A CPU JIT** for ordinary Y host functions, embeddable from Rust, C and Python. | Real on Linux x86-64, through LLVM ORC. | [CPU JIT](docs/cpu_jit.md) |
| **Source-level debugging** of host programs in gdb and of GPU kernels in cuda-gdb, with a `verify` command that says what is proved on each line. | Real. | [below](#debugging), [debugging](NOTEBOOK.md#debugging-y-programs) |

Y is not a general-purpose replacement for CUDA C++ or PyTorch. It runs on
Linux on x86-64; the GPU results above were measured on NVIDIA sm_89 and
sm_75 cards. Open defects are in [known issues](docs/known_issues.md).

## Quick start

Requirements: a Rust toolchain and `clang`. `z3` is needed by any program
with an `@invariant` (the compiler refuses one it cannot check). `coqc`,
`ptxas` and a CUDA driver enable the proof and GPU gates.

```bash
cargo build --release
./target/release/Y tests/hello.ysu                   # native binary, through LLVM
./target/release/Y tests/hello.ysu --emit-cpu        # prints host Rust; compiles nothing; refuses GPU kernels
./target/release/Y tests/paged_decode_attention_128_32_8_16.ysu --emit-ptx
```

The Python package, as a wheel that carries the compiler library:

```bash
python3 -m pip wheel ./python --no-deps -w dist
python3 -m pip install dist/y_lang-*.whl transformers
```

```python
from y_lang.exact import load, generate

model, tokenizer = load("Qwen/Qwen2.5-0.5B-Instruct", device="cuda")
tokens = generate(model, tokenizer, "The capital of France is", max_new_tokens=32)
```

The model is quantised (int8 weights; quantised activations and K/V cache),
so its tokens are not the bf16 model's: the claim is "deterministic", not
"identical to bf16". Accuracy is measured in
[bit-identical decode](docs/bit_identical_decode.md). More in
[`python/README.md`](python/README.md).

## Debugging

`tools/ydb/ydb` builds a program with `-g` and runs it under gdb with
commands that speak Y. Everything gdb does still works. A session, abridged,
from [the notebook](NOTEBOOK.md#ydb-y-aware-commands-over-gdb):

```text
$ python3 tools/ydb/ydb prog.ysu
(ydb) break prog:28
(ydb) run
Breakpoint 1, main () at prog.ysu:28
28	        print_int(a);
(ydb) locals
a: I32 = 9
p: Point = {x = 5, y = 1.25}
v: [F32; 6] = {0, 1.5, 0, 0, -2, 0}
(ydb) tensor v
v: 6 x F32 at 0x405fffd0
  [0] 0  [1] 1.5  [2] 0  [3] 0  [4] -2  [5] 0
  min -2, max 1.5, mean -0.0833333333, zeros 4, NaN 0, inf 0
```

- `verify` says what covers the current line: what the compiler proved there
  and how (PROVED, CHECKED, RUN-TIME, TRUSTED, NOT CHECKED, EMPTY PROOF), what
  each proof took on trust, and, on a kernel's line, what checks the PTX and
  SASS the line became.
- `asm --ptx 14` and `asm --sass 14` show the code a kernel's line became.
- GPU kernels stop on the GPU. `Y k.ysu --emit-ptx -g` writes PTX that
  cuda-gdb debugs as Y, and `ydb --gpu` runs one launch under cuda-gdb, with
  no host program to write:
  `python3 tools/ydb/ydb saxpy.ysu --gpu 'saxpy<<<1, 32>>>(arange(32), ones(32), 20)'`.
  There `lanes x` prints `x` in every thread of a warp, and `--check memcheck`
  (or `racecheck`, `initcheck`, `synccheck`) reports each compute-sanitizer
  error at its Y line, with the buffer element it touched.
- A value the optimiser dropped prints as `<optimized out>`, never as a wrong
  value: `tests/debug_info.rs` and `tests/ptx_debug_info.rs` check this
  against real gdb and cuda-gdb. On the GPU, `-g` changes no PTX instruction.

For safe mode, the debugger is the next section: it finds proofs that would
pass whatever they said, and the lines to blame.

## Proofs that check nothing

A proof can pass for the wrong reason. If the facts it starts from
contradict each other, Z3 accepts it whatever the invariant says:
`@invariant(i == 99)` would pass too. After every proof Z3 accepts, the
compiler checks for this and names the lines that clash:

```ysu
fn main() -> I64 {
    let mut i: I64 = 20;
    @invariant(i >= 20)
    while i < 10 {        // never runs: i starts at 20
        i = i + 1;
    }
    return i;
}
```

```text
$ ./target/release/Y loop.ysu --explain-proofs
[Warning] Line 4: `@invariant(i >= 20)`: z3 accepted it, but the proof that each iteration keeps it is empty (the facts that clash: line 3: the invariant, at the start of an iteration; line 4: the loop's condition): ...
main, line 4: @invariant(i >= 20): EMPTY PROOF
  on entry: proved from: what is known of `i` here: 20 <= i <= 20
  each iteration: EMPTY: the facts that clash: line 3: the invariant, at the start of an iteration; line 4: the loop's condition
```

- `--explain-proofs` lists, for every invariant, the lines each proof used.
- `ydb verify` and `--emit-guarantees` mark such a proof EMPTY PROOF, not
  PROVED. An invariant true for every value (`@invariant(true)`) gets a note
  that it says nothing about its loop.
- A range no value lies in, such as `@bounds(5, 1)`, is refused where it is
  written.
- An index whose range holds no value (`v[i]` inside `for i in 20..2`) is not
  counted as proved: it is marked empty and keeps its run-time check. Adding
  this found a real bug, fixed on 2026-12-11: a `for` loop's variable could get
  a range it does not have (a negative step in `@unsafe` code, a step that
  wraps, a `U32` bound of 2^31 or more), and an index proved from it read
  outside its array with no check ([known issues](docs/known_issues.md#fixed)).
- A fuzzer, `tests/proof_fuzz.rs`, builds random programs next to twins whose
  indexes the checker cannot see, so the twin checks every index when it
  runs: a twin stopping where its program ran on is a proof that was wrong.
  It finds the bug above, and found four more in the LLVM backend, all fixed.
  The worst two: `a[x]` with `x: U8 = 200` read element -56 in strict code,
  and an unsigned value plus a literal was made in the literal's wider type
  (`1 + 4294967295` as `U32`s was 4294967296; `255 + 1` as `U8`s was 256).
  On the fixed compiler, 20,000 random programs, with 703,455 proved indexes
  among them, found nothing more.
- Since 2026-12-12 an integer divisor of 0, `MIN / -1` and a shift amount
  outside the width stop the program with the line, on the LLVM backend and
  the JIT. They were undefined in LLVM: `7 / 0` printed whatever the
  optimizer left (4194304 in one program) and the program went on. The
  fuzzer now tries such values too: 20,000 programs, no difference.
- Since 2026-12-15 every backend computes integer arithmetic by the same
  rule as the type checker and z3, and stops on those three faults with the
  same message (manual 20.1). On the GPU a stop prints the line and ends
  the launch with CUDA_ERROR_ASSERT. Before, the GPU gave -1 for `7 / 0`
  and 0 for `1 << 32`, with no stop; `--emit-cpu`'s Rust did not build when
  `main` returned an integer; `--emit-native` died of SIGFPE. A second
  fuzzer runs one random program natively, under `--jit`, through
  `--emit-cpu` built by rustc and, for half of them, on the GPU: on 10,000
  programs (3,711 of them stopping) every backend printed the same bytes
  and stopped at the same line. 8- and 16-bit kernel values are refused by
  name on the GPU.
- It does not see the conditions of `if`s around a loop: they are not facts
  of the loop's proofs.

On the SAT solver in [`solver/`](solver/README.md), none of its 389
invariant proofs is empty. Details: [the manual, 9.11](docs/y_language_documentation.md#911-invariant),
[the record](solver/check/empty_proofs_2026-12-10/README.md).

## Interval arithmetic

An `Interval` is a pair of `F64` ends. Every operation rounds the low end
down and the high end up, so the true real result is always inside.
Comparisons give a `Tribool` (true, false or unknown), and `if` on one is
refused: write `certainly(c)` or `possibly(c)`.

```ysu
// Bisection that cannot lose the root of x * x - 2.
let f: Interval = square(interval(a, m)) - 2;
if possibly(contains(f, 0.0)) {
    b = m;            // the root can be in [a, m]
} else {
    a = m;            // surely not: f is never 0 on [a, m]
}
```

- On the CPU each end is one AVX-512 instruction with its own rounding mode
  (`vmulsd {rd-sae}`); on the GPU, `mul.rm.f64` and `mul.rp.f64`. The tests
  read the optimized x86 assembly and the GPU's SASS to see that no rounding
  was lost and nothing was fused.
- `tests/interval.rs` checks 26 operations on 4,689 operand pairs (subnormals,
  ±0, infinities, NaNs, near overflow, random) natively, under `--jit` and on
  the GPU against an exact-rational oracle written separately: every end is
  the tightest `F64`, 0 differences in 121,914 results per run.
- `sin`, `cos`, `tan`, `log`, `exp` and `pi()` on intervals (2026-12-20):
  each result holds the true range, at most 11 (sin), 14 (cos), 22 (tan),
  5 (log) and 2 (exp) `F64`s wider than the tightest in 100,623 random cases,
  checked by three separate oracles (mpmath, Arb, MPFI) with the same bits on
  all four backends; about 133 to 203 ns a call on one CPU core, 6 to 14 times
  faster than MPFI. `series(k, n, first, ratio)` sums an infinite series with
  a checked bound on the rest (NaI when the ratio test fails). Other C library
  functions are refused on an interval, and the other backends
  (`--emit-cpu`, `--emit-native`, ...) refuse intervals, by name.
- Speed, least of 21 rounds (2026-12-13): a degree-8 polynomial took 23.4 ns
  per element on one Ryzen 9 9950X core (Boost.Interval's fastest setting
  42.7 ns, MPFI 540 ns) and 0.204 ns on an RTX 4070 Ti SUPER (CUDA C with all
  eight products 0.391 ns, picking two by sign 0.189 ns). `+ - * /`, `-x`,
  `sqrt` and `square` take a fast path for ordinary operands and the full
  operation for the others, with the same bits either way.

Details: [the manual, 20.8](docs/y_language_documentation.md#208-interval-arithmetic-interval-and-tribool),
[known issues](docs/known_issues.md#interval-arithmetic),
[the record](solver/check/interval_2026-12-12/README.md),
[the speed record](solver/check/interval_speed_2026-12-13/README.md),
[the functions record](solver/check/interval_functions_2026-12-20/README.md).

## Proving statements over a box

A `prove` block states that a relation holds at every point of a box. The
compiler proves it before compiling anything else, or stops:

```ysu
// sqrt(2) is above 1.4142135: x * x - 2 < 0 up to there.
prove below_root: forall x in [1, 1.4142135] { x * x - 2 < 0 }
```

- It evaluates `lhs - rhs` with interval arithmetic and splits the box until
  every piece is decided. A piece whose bound shows the relation fails
  everywhere makes the statement false; a piece still undecided at a limit
  (depth, pieces, seconds) stops the compile, naming the piece and its bound.
  A statement that is not proved is never assumed.
- Each proved statement writes a certificate (`<program>.<name>.ycert`): the
  statement, the split tree with exact dyadic split points, and each leaf's
  bound. `tools/ycert_check.py`, which shares no code with the compiler,
  checks it in exact rational arithmetic: the leaves tile the domain as
  written, and each leaf's bound holds. Tampered certificates (a bound, a
  dropped leaf, a gap, the expression) are rejected in `tests/prove.rs`.
- Measured (2026-12-13, Ryzen 9 9950X): Flyspeck 4717061266 (6 variables)
  57,543 pieces in 0.055 s, caprasse 399,423 in 0.084 s, heart 92,513 in
  0.073 s; Goldstein-Price `> 2.999`, the Motzkin polynomial `>= 0` and
  Rump's expression were not proved. Of 88 bounds on FPBench expressions, 86
  were proved by each split rule and all 88 by one or the other. The GPU did
  not help on these problems (the work between rounds runs on one thread).
- `exp`, `log`, `sin`, `cos`, `tan` and `pi()` (2026-12-20): such a statement
  writes a version 2 certificate that also stores each function's bound on
  each leaf. The checker computes its own enclosures of each function in
  exact integer arithmetic (64 bits, then more, up to 16,384) and rejects a
  bound it cannot confirm. 11 more FPBench benchmarks fit: 21 of their 22
  sampled bounds were proved by both split rules, and the 22nd, Hartmann 6's
  lower bound, was found false (sampling had missed the minimum, -3.32237).
  Hartmann 6 `> -3.33` was proved: 405,873 leaves in 0.50 s, an 88 MB
  certificate checked in 212 s. `--prove-lean` refuses these functions by
  name.

Details: [the manual, 20.9](docs/y_language_documentation.md#209-proving-a-statement-over-a-box-prove-blocks)
and Example 23, [known issues](docs/known_issues.md#prove-blocks),
[the record](solver/check/prove_2026-12-13/README.md),
[the functions record](solver/check/interval_prove_2026-12-20/README.md).

## Proofs Lean checks

A proved `prove` block can become a Lean 4 theorem, and an UNSAT answer of
`solver/cdcl.ysu` the theorem that its CNF has no satisfying assignment.
Lean's kernel checks each one without trusting Y, the C compiler or
`native_decide`:

```sh
Y prog.ysu --prove-lean                  # writes prog.NAME.lean per proved block
python3 tools/lean_gate.py prog.ysu NAME prog.NAME.lean
python3 tools/lrat_to_lean.py f.cnf f.lrat f.lean
python3 tools/lean_gate.py --cnf f.cnf f.lean
```

- The theorem is stated over the reals, with the expression from the Y
  source: `theorem pos : ∀ x ∈ Set.Icc (-1 : ℝ) 2, ∀ y ∈ Set.Icc (0 : ℝ) 1,
  let t := x * y; ((x * x) - t) + (1 : ℝ) > (0 : ℝ)`. The proof runs a checker in
  Lean's kernel (`decide +kernel`), in exact rational interval arithmetic for
  a box proof and by unit propagation for an LRAT proof; each checker is
  proved correct once in `proofs/lean/YCert/` (Lean 4.36.0, Mathlib
  v4.36.0).
- `tools/lean_gate.py` writes the statement itself from the program (or the
  DIMACS file), requires Lean to accept that the file proves exactly it,
  requires `#print axioms` to list only `propext`, `Classical.choice` and
  `Quot.sound`, refuses `sorry`, `native_decide`, `axiom` and anything else
  Y does not write, and replays the proof with `leanchecker`.
  `tests/lean_bridge.rs` plants each cheat and a proof of a weaker or
  different statement, and the gate rejects each.
- An UNSAT theorem is about the CNF: the bit-blaster `solver/bvblast.ysu` is
  not proved, so it is not yet a theorem about the original QF_BV problem.
- Measured (2026-12-13, Ryzen 9 9950X, 12 GB cap per check): Flyspeck
  4717061266 (26,590 leaves) in 269 s and 4.2 GiB; 172,374 leaves in 1,299 s;
  php8's LRAT proof (907 KB) in 239 s; a 3.4 MB LRAT proof in 946 s. A
  303,216-leaf certificate and an 8.2 MB LRAT proof were killed at the cap.
- Speed: Lean is much slower than Y. Flyspeck 4717061266: Y proves it in
  0.06 s, the Python checker reads its certificate in 2.4 s, Lean checks it
  in 269 s. Every file costs 7 to 13 s to load Lean and Mathlib; then about
  3.4 to 10 ms per leaf, or about 270 s per MB of LRAT proof (cdcl solves
  php8 in 0.08 s; Lean checks its proof in 239 s). The checker runs in
  Lean's kernel, which interprets; each proof is checked twice (the build
  and `leanchecker`, about half the time each); and a file is one Lean
  process on one core. Checking the parts of a proof in parallel, as
  separate files, has not been tried.

Details: [the manual, 20.10](docs/y_language_documentation.md#2010-proofs-that-lean-checks),
[known issues](docs/known_issues.md#lean-bridge),
[the record](solver/check/lean_bridge_2026-12-13/README.md).

## Proved error bounds

`@error_bound` on a float function states how far its computed result may
be from the exact one, and the compiler proves it for the code each backend
emits:

```ysu
@error_bound(abs = 3e-13)
fn doppler(@bounds(-100, 100) u: F64, @bounds(20, 20000) v: F64, @bounds(-30, 50) t: F64) -> F64 {
    let t1: F64 = 331.4 + 0.6 * t;
    return (-t1 * v) / ((t1 + u) * (t1 + u));
}
```

- The exact value reads the body over the reals (`0.6` is 6/10). The
  compiler models what each backend emits (on PTX `fma.rn` and
  `div.approx.f32`, whose 2 ulp comes from the PTX ISA), reads the same
  computation back from the emitted code, and proves the bound with the
  prover of `prove` blocks. Code that differs from the model, an
  instruction with no known error bound, or a bound not proved refuses the
  build for that backend.
- At run time the function checks its arguments against `@bounds` (and
  NaN) and, on the CPU, that MXCSR rounds to nearest without flushing
  subnormals; the code reader requires those checks.
- `--emit-gappa` writes each proved bound as a Gappa script, which Gappa
  1.6.0 can check with none of Y's code. It proved every test script at
  Y's least bound and 59 of Y's 76 least bounds on FPBench; where it fails,
  its own enclosure is wider than Y's bound.
- Tested (`tests/error_bound.rs`): ten functions, about 2,000 inputs each,
  natively at -O0 and -O2, under the JIT and on the GPU, against an exact
  rational oracle; a bound set below the largest measured error is
  refused; Gappa proves the least bound Y proves for each function and
  backend. 78 deliberate breaks, 72 caught, the rest explained in the
  record.
- FPBench, 38 of its 90 benchmarks (the rest need `sqrt`, `exp`, branches
  or a precondition that is not a box): Y proves a bound for every one on
  both backends. FPTaylor's bound is tighter on 29 of the 34 binary64
  ones, by 1.24x to 1.99x, because it keeps the correlation between
  errors and Y's first-order bound does not; Y's is tighter on the other 5,
  where FPTaylor's optimizer stopped far from the maximum (up to 14,300x).
  A compile took a median 0.15 s against FPTaylor's 0.10 s; FPTaylor is
  faster with one or two variables, Y with three or more. Gappa, asked
  for its own bound, is tighter than Y on 46 of 72 and Y on 26. On
  682,178 sampled points, evaluated exactly, no error was above Y's
  bound.

Details: [the manual, 20.11](docs/y_language_documentation.md#2011-proved-rounding-error-bounds-error_bound),
[known issues](docs/known_issues.md#error-bounds),
[the record](solver/check/error_bound_2026-12-14/README.md).

## Reproducible results

`@reproducible` asks for the same result bits on every backend, GPU,
launch shape and run:

```ysu
@reproducible
kernel scale(@min_len(n) X: GlobalMemory<F32>, @min_len(n) Y: GlobalMemory<F32>, n: I32) {
    let i = global_thread_id();
    if i < n {
        Y[i] = X[i] * 0.5 + 1.0;
    }
}
```

```sh
Y prog.ysu --record=run.yrun --kernel=scale --grid=3907 --block=256 --arg=x.bin --arg=zeros:1000000 --arg=1000000
Y --rerun run.yrun --block=128          # here or on another machine: "the same bits"
```

- Every float operation rounds once to nearest in its own type: the LLVM
  backend does not widen an `F32` operation to `F64`, the PTX backend does
  not fuse a multiply and an add or use `div.approx`, and the CPU's MXCSR
  is checked. A NaN leaving the function is one fixed NaN.
- A kernel thread knows its position only through `global_thread_id()`
  and writes only its own element; launch shape, lengths, overlapping
  buffers and indices are checked when it runs, and a failure stops it
  with a message. One exact grid sum per kernel (`@ZeroDrift` with
  `drift_add_to`) is allowed.
- Anything else (the math library, atomics, shared memory, block
  positions, ...) is refused by name, and the compiler reads back the code
  it emitted and refuses any instruction whose result could differ.
- A record holds the SHA-256 of each source and input, the compiler, the
  machine (no host name or GPU serial) and the result; `--rerun` checks
  the files, runs again (also on another backend, `-O` or launch shape)
  and compares: exit 0 the same bits, 2 different, 1 could not run.
- Measured on an AMD Ryzen 9 9950X and an RTX 4070 Ti SUPER: the bits of
  an independent oracle on every backend, and records that rerun with the
  same bits on the other backend, at other `-O` levels and block sizes,
  on a Tesla T4 with an Intel Xeon, and on an H100. A loop of small host
  functions costs 1.34x; GPU kernels 1.05x to 1.46x with the data in
  cache, 1.00x to 1.03x from memory.

Details: [the manual, 20.12](docs/y_language_documentation.md#2012-the-same-bits-everywhere-reproducible-and-run-records),
[known issues](docs/known_issues.md#reproducible-results),
[the record](solver/check/reproducible_2026-12-16/README.md).

## Backends

| Flag | Output | State |
|---|---|---|
| *(none)* | native executable, through LLVM IR and `clang` | the default |
| `--emit-llvm` | LLVM IR | real |
| `--emit-ptx` | NVIDIA PTX | real; gated on `ptxas` assembling it |
| `--jit` | runs host functions in the in-process CPU JIT | real; Linux x86-64 |
| `--target=r1cs` | R1CS; `--witness` and `--emit-verifier` add a witness and a Groth16 Solidity verifier | real; build with `--features zk` |
| `--emit-native` | standalone x86-64 ELF | a straight-line subset over `I32` and `bool`; refuses the rest by name |
| `--emit-cpu` | scalar host Rust for `fn` items, printed for you to compile | not a build step; emits no SIMD and refuses GPU `kernel` items |

Every flag, with its limits:
[the whole command-line surface](NOTEBOOK.md#the-whole-command-line-surface).

## Checking the claims

```bash
cargo test --release
cargo test --release -p y-gpu        # the GPU library's own tests
cargo test --release --features zk   # with the ZK backend
PYTHONPATH=python python3 -m unittest discover -s python/tests -p "test_*.py"
PYTHONPATH=python python3 -m unittest discover -s python/y_lang/tests -p "test_*.py"
python3 tools/verify.py              # SMT, Coq, translation and PTX gates, strictly
```

**A gate whose tool is missing skips and still reports `ok`.** A green run
without `coqc`, `z3`, `ptxas`, `clang` or a GPU has not run those checks; the
list of which gate needs what is in
[Building](NOTEBOOK.md#building). Benchmarks keep their raw outputs and
toolchain identities under `docs/benchmarks/` and `benchmarks/`; the
[benchmarks index](README_BENCHMARKS.md) lists them.

## Repository layout

```
src/                       Rust bootstrap compiler
  lexer.rs parser.rs ast.rs        front end
  type_checker.rs                  safety blocks, Z3 invariants, interval arithmetic
  linear_tracker.rs                async token single-consumption
  guarantees.rs                    what the front end proved, checked or trusted
  sentinel.rs ysu_gpu_probe.rs     hardware probe
  autotuner.rs empirical_autotune.rs cuda_runtime.rs
  bank_conflict.rs                 shared-memory swizzle solver
  llvm_emitter.rs                  LLVM IR (default backend)
  debug_info.rs                    DWARF for -g: debugging Y programs in gdb
  ptx_emitter.rs                   NVIDIA PTX
  cpu_emitter.rs cpu_gemm.rs       --emit-cpu, and the AVX-512 exact GEMM
  cpu_jit.rs                       in-process CPU JIT (LLVM ORC)
  native_emitter.rs                standalone ELF
  zero_drift.rs                    @ZeroDrift representation selection
  exact_gemm_certificate.rs        the .v a compilation emits with its kernel
  exact_attention_certificate.rs   the same, for the GPU attention kernel
  exact_pv_certificate.rs          the same, for exact_pv's PTX, bytes included
  ptx_coq.rs ptx_coq_block.rs      read PTX into a Coq term that prints it back
                                   (exact_pv; the int8 GEMM)
  exact_attention.rs fixed_exp.rs  exact int8 attention PTX + integer exp2
  zk_field.rs                      BN254 Fr, Montgomery form
  zk_emitter.rs zk_witness.rs      R1CS emission and witness solving
  zk_solidity.rs                   Groth16 on-chain verifier
  circom_{lexer,ast,parser,lower}.rs   circom 2.x front end
  c_api.rs                         C ABI; the crate also builds as a cdylib
  ir_grapher.rs coprocessor_scheduler.rs rt_core_emitter.rs
                                   a scheduling simulation, not a code path
  ypm.rs ysu_gpu_probe.rs          separate executables, not modules

crates/y-gpu/   GPU runtime library
self_hosted/    compiler phases rewritten in Y (.ysu); not the default build path
proofs/         Rocq (Coq) proofs; ExactGemmSchedule.v, AttentionSchedule.v and
                ExactDecodeConstants.v are GENERATED
tests/          test programs, benchmarks, PTX assembly gates
python/         the `y_lang` package: bindings to liby.so, torch interop,
                y_lang.exact (reproducible inference), and its tests
tools/          measurement and analysis harnesses, run by hand
  ptxas_tval/        PTX-vs-SASS translation validator
  ptx_coq/           the Coq PTX semantics against the GPU; certificate checker
  exact_gemm_bench/  the three-arm GEMM benchmark
  ydb/               Y-aware gdb commands and PTX/SASS line maps
circomlib/      vendored circomlib (upstream 2.0.5, GPL-3.0; see NOTICE)
docs/           the language manual, design notes, benchmark records
NOTEBOOK.md     the dated research notebook (the former README)
```

## Documentation

- [Language manual](docs/y_language_documentation.md)
- [Known issues](docs/known_issues.md): open defects, read before relying on a feature
- [NOTEBOOK.md](NOTEBOOK.md): the full dated record of results, failures and
  corrections, which this README summarises
- [Bit-identical decode](docs/bit_identical_decode.md) and
  [the decode-step theorem](docs/exact_decode_theorem.md)
- [The process: taking a kernel from fast to verified](docs/verified_kernel_process.md)
- [Adaptive GPU JIT](docs/adaptive_jit.md), [CPU JIT](docs/cpu_jit.md)

## Licence

Business Source License 1.1 ([LICENSE](LICENSE)). Personal, educational,
research and internal evaluation use is permitted. Use in a commercial
product or service, or as a hosted service, needs a commercial licence from
the licensor; contact details are in [LICENSE](LICENSE). On 2030-01-01 the
licence changes to Apache 2.0. Third-party files keep their own licences
([NOTICE](NOTICE)).

Author: Umut Korkmaz (YSU). Built with LLM assistance for implementation; the
architecture and design decisions are the author's.

# Known issues and limits

Reviewed against the working tree on 2026-10-10 after shortening `CLAUDE.md`,
and on 2026-10-11 against every report in the archived backlog.

## Open

Reviewed 2026-10-11 against every report in the archived backlog (kept locally, not published),
most reproduced against the compiler built from the tree rather than read from
source; each entry there now carries its status. What is still open:

### Executables for other machines

`--static`, `--portable` that covers every path, and libX11 only for a
program that draws arrived on 2026-12-20 (manual, options table; record
`solver/check/portable_2026-12-20/`). What is still open:

- `--static` links the C library of the machine that links, so the program
  runs only on CPUs that library was built for. CachyOS's glibc is built
  for x86_64_v4 and writes AVX-512 registers in `_IO_init`; a static program
  linked there faults at start-up on a CPU without AVX-512, `--portable` or
  not. The compiler cannot see this; `solver/package.sh` builds the SMT-COMP
  upload in the competition's own image and scans its instructions.
- `@require` on a CPU feature asks this machine even under `--portable`
  (`require.rs` reads the live CPU on purpose, and
  `tests/require_is_enforced.rs` pins that), so `@require(avx512 >= 1)`
  passes a `--portable` build on a machine with AVX-512. The build itself
  emits no AVX-512.
- The solver's `portfolio.sh` waits with `wait -n -p`, which needs bash 5.1;
  `bin/NamingFeltTooHard` refuses an older bash by name (AlmaLinux 8 has
  4.4). The SMT-COMP image has 5.3.
- The SMT-COMP command runs the portfolio with proofs off
  (`NTFH_PROOFS=off`), because a proof can grow by 84 MB a second in a
  folder that counts against the memory limit. Its unsat answers there come
  with no proof, so nothing checks them; a run with proofs on (the default
  of `portfolio.sh`) still writes one for `lrat_check`.
- `bvblast` has no memory bound of its own: on `brummayerbiere4/unconstrained09`
  it used up 6 GB in under 5 s, and the command printed `unknown`.

### Integer arithmetic

Every backend follows one rule for integer arithmetic and its stops since
2026-12-15 (manual 20.1; Fixed, below). What is still open:

- PTX refuses 8- and 16-bit kernel values and parameters by name instead of
  computing them (a PTX register holds 32 or 64 bits). Buffers of those
  types are loaded into 32 bits, as before. After refusing such a
  parameter, the backend also reports each use of it as an undefined name.
- `--emit-native` computes `I32` only and has no `print`, so the random
  cross-backend differential does not run it; its stops are checked by 18
  written cases (`tests/integer_stops_every_backend.rs`).
- The checks cost 0.6% to 5.3% (median 2.3%) in exact decode attention,
  where two shift amounts are always in range (1 to 61 and 2 to 62) but the
  PTX backend has no range analysis that shows it; the shipped NTT stage
  showed no cost (9.982 ms before, 9.954 ms after).
- The random programs of the differential have integer locals of the eight
  types, every integer operator, casts, comparisons, `&&`, `||`, `if`,
  counted `while` loops, `break` (in host programs only: the generator
  dates from when the PTX backend refused `break`, which it lowers since
  2026-12-24), `print_int` and `println`; no arrays, functions, floats or
  structs, and one GPU thread.
- The committed `tests/*.ptx` of five NTT kernels (`bn254_ntt_stage`,
  `bn254_ntt4_stage`, `bn254_ntt4_fused_high2` to `4`) and of
  `ptx_integer_ops` are an earlier compiler's output, without the checks
  the compiler now emits for their divisions and shifts. They are the
  translation validator's fixed subjects (`tools/ptxas_tval/build_corpus.sh`
  copies them byte for byte), and nothing loads them to run; the shipped
  `crates/y-gpu/ptx/bn254_ntt_stage.ptx` is rebuilt and must match its
  source (`committed_ptx_artifacts`).
- The type checker types an integer operation by the rule when each
  operand is a name, a literal, a cast, a negation, a call with a declared
  or built-in integer result, a shuffle, an element of a fixed-size array,
  a `Vec<T>` or a `BlockTile`, a struct field, or such an operation (since
  2026-12-20; before, `a + b` had `a`'s type, so with `a: U32` and
  `b: U64` the valid `f64_from_bits(a + b)` was refused:
  `tests/checker_types_operations_by_the_rule.rs`). Any other operand
  still takes the type its context expects, an element of a
  `GlobalMemory<T>` among them (the checker gives that type `Unknown`). So
  the checker can still refuse a valid program or accept one the rule
  types differently; the backends compute values with the rule's types,
  not the checker's.

### Interval arithmetic

`Interval` and `Tribool` arrived on 2026-12-12 (manual 20.8, record
`solver/check/interval_2026-12-12/`). What they do not do yet:

- On the CPU they need AVX-512, whose instructions carry their own rounding
  mode. A host without it, and `--portable`, refuse intervals by name; there
  is no fallback that switches the rounding mode.
- The control-register check (MXCSR flushing subnormals or not rounding to
  nearest stops the program) is tested in native binaries at `-O0` and `-O2`.
  The JIT runs the same emitted code, but no test changes MXCSR under `--jit`.
- Speed (2026-12-13, record `solver/check/interval_speed_2026-12-13/`): on a
  Ryzen 9 9950X core a degree-8 polynomial takes 23.4 ns per element, 1.8x
  faster than Boost.Interval's fastest setting, but `*` alone is still 1.29x
  slower than Boost and `+` 1.15x (Boost picks products with branches, always
  predicted right in that benchmark). On an RTX 4070 Ti SUPER the polynomial
  takes 1.08x the time of CUDA C that picks two products by sign and checks
  nothing. Only `+ - * /`, `-x`, `sqrt` and `square` have a fast path; the
  other operations are as slow as before. No test measures speed: a change
  that sends ordinary operands to the full operation passes every test (one
  of the deliberate breaks did).
- Only `+ - * /`, unary `-`, `sqrt`, `abs`, `square`, `pow`, `min`, `max`,
  `hull`, `intersect`, and since 2026-12-20 `sin`, `cos`, `tan`, `log`, `exp`
  and `pi()` (record `solver/check/interval_functions_2026-12-20/`). `atan`,
  `exp2`, `log10`, `sinh`, `erf` and the other C library functions are refused
  on an interval by name. `pow` holds the true power but is not always the
  tightest interval, and neither do the five functions: a result can be a few
  `F64`s wider than the tightest on a side (the most measured: sin 11, cos 14,
  tan 22, log 5, exp 2).
- Speed of the functions (2026-12-20): 133 to 203 ns a call on a CPU core
  and 1.6 to 2.7 ns per element on an RTX 4070 Ti SUPER, 22 to 102 times
  (CPU) and 23 to 33 times (GPU) a plain `double` call. `log` is the slowest:
  it takes the power of two out by 20 compare-and-scale steps, since the
  shared code has no access to an `F64`'s exponent bits.
- `sin`, `cos` of an operand with an end beyond `2^50` are `[-1, 1]` and `tan`
  NaI, even for a single point, where the true value has a narrower range.
- `log` of an interval that only touches 0 (`[0, 1]`) is NaI, not
  `[-inf, 0]`.
- Since 2026-12-20 (stage T2, record
  `solver/check/interval_prove_2026-12-20/`) `prove` blocks accept `sin`,
  `cos`, `tan`, `log`, `exp` and `pi()` and `tools/ycert_check.py` checks
  their bounds; the Lean bridge (`--prove-lean`) still refuses a statement
  using one, by name: `proofs/lean/YCert` has no bounds for them.
- `series(k, n, first, ratio)` bounds the rest only by the ratio test, with
  the ratio evaluated as an interval over `k = [n, +inf]`: a sum whose ratio
  tends to 1 is NaI for every `n`, a ratio that names `k` more than once may
  be NaI where the true ratio is small (the dependency problem; manual 20.8),
  and a sum whose terms grow large before they shrink loses its digits to
  cancellation. `series` must be the whole value of a `let`, an assignment or
  a `return`.
- Some guards in the functions cannot be reached by any input (a reduced
  argument outside its series' range); and the bound on the terms each series
  leaves out is below `2^-60` of the result, so leaving it out would change no
  result any test can see. Both are argued in `src/interval/elementary.rs`
  and checked by deliberate breaks that no test catches (record).
- An interval lives only in a local, a parameter or a result. A struct field,
  an array element, a `GlobalMemory<Interval>` and a kernel parameter are
  refused by name; a kernel builds its intervals from `F64` values and stores
  their ends.
- The SASS check (each `DADD`/`DMUL` still `.RM`/`.RP`, nothing fused into a
  round-to-nearest `DFMA`) was run for sm_89 only.

### Prove blocks

`prove` blocks arrived on 2026-12-13 (manual 20.9, record
`solver/check/prove_2026-12-13/`). What they do not do yet:

- Plain interval evaluation only: no Taylor models, no derivatives, no
  Bernstein bounds. A statement that holds with no room at some point is
  never proved (`x * x > 0` on `[-1, 1]`; the Motzkin polynomial `>= 0`), and
  some with a little room are not proved within 20,000,000 pieces
  (Goldstein-Price `> 2.999`; with one split rule or the other, magnetism,
  and two FPBench lower bounds and both bounds of `test04_dqmom9`).
- `F64` ends only: a statement that needs more precision, such as Rump's
  expression at one point, is not proved.
- The domain is a box. Preconditions such as `a + b > c` (19 FPBench
  benchmarks) cannot be written. Since 2026-12-20 `exp`, `log`, `sin`, `cos`,
  `tan` and `pi()` are accepted (11 more FPBench benchmarks convert); `atan`,
  `if`, `while` and casts are still refused (9 benchmarks).
- The checker settles each comparison of a function's stored bound by
  raising its precision from 64 bits; one still open at 16,384 bits (a
  bound closer to the true value than that) rejects the certificate, and
  `sin`, `cos` or `tan` of an argument beyond `2^16384` or nearer 0 than
  `2^-16384` is refused by name. That is safe, but a true statement can be
  refused by the checker. In the 22 certificates of the
  FPBench and Hartmann 6 runs, all 54,320 comparisons were settled at the
  first step, 64 bits. Function bounds are slow to check in Python: a
  Hartmann 6 certificate of 405,873 leaves with four `exp` bounds each took
  212 s, about 0.13 ms per bound with the leaf's own arithmetic.
- `--prove-lean` refuses statements that use `exp`, `log`, `sin`, `cos`, `tan`
  or `pi()` by name; only `tools/ycert_check.py` checks those certificates.
- The GPU does not help on the measured problems: `--prove-on=gpu` and
  `both` were slower than 32 CPU threads, and the default never started the
  GPU. 32 threads were only 1.1 to 1.6 times faster than one: the work
  between rounds (building halves, choosing splits) runs on one thread.
- The time limit (`--prove-seconds=`, 60 by default) depends on the
  machine, so a statement proved near it here may stop at it elsewhere.
- Certificates can be large and the Python checker slow: up to 482 MB, and
  632 s to check 6.9 million leaves.
- Library entry points (the CPU JIT's source API, the C API) refuse a
  program with a prove block rather than prove it.
- The split point's fallback (the `F64` after the low end, when
  `l / 2 + h / 2` is not strictly inside) was never reached in a search of
  8,772,708 pairs, so no test covers it.

### Lean bridge

`--prove-lean`, `tools/lrat_to_lean.py` and `tools/lean_gate.py` arrived on
2026-12-13 (manual 20.10, record `solver/check/lean_bridge_2026-12-13/`).
What they do not do yet:

- **An UNSAT theorem is about the CNF.** `solver/bvblast.ysu` is not proved,
  so a CNF it wrote for a QF_BV problem gives no theorem about that problem.
- **Size.** With a 12 GB memory cap, Lean checked interval certificates of
  up to 172,374 leaves (a 7.4 MB Lean file, 1,299 s) and LRAT proofs of up
  to 3.4 MB (946 s); 303,216 leaves and an 8.2 MB LRAT proof were killed at
  the cap. Time and memory grow about linearly with the size, and each
  proof is checked twice (the build and `leanchecker`).
- **Speed.** Lean is far slower than Y and than the Python checker:
  Flyspeck 4717061266 takes 0.06 s to prove, 2.4 s for `tools/ycert_check.py`
  and 269 s for the gate. Each file costs 7 to 13 s to load Lean and
  Mathlib, then about 3.4 to 10 ms per leaf or 30 to 42 ms per LRAT lemma.
  One Lean process checks a whole file on one core; checking parts in
  parallel as separate files has not been tried.
- RUP steps only: an LRAT proof with a RAT step is refused by the converter
  (cdcl writes none).
- `tools/lean_gate.py --cnf` writes the formula as one list, and Lean stops
  with "maximum recursion depth has been reached" on a CNF of about 3,000
  clauses (found 2026-12-25). No wrong acceptance: the gate refuses.
  `tools/rado_lean/build.py` raises `maxRecDepth` in the two files the gate
  writes, which is enough.
- The gate's statement comes from its own reading of the program (the parser
  of `tools/ycert_check.py`) and of the DIMACS file; those readers, Python,
  Lean's kernel and Mathlib's definitions of the reals are trusted.
- `#print axioms` sees only what a theorem uses. A `native_decide` elsewhere
  in a file is caught by the gate's text check alone, which refuses the word
  anywhere outside comments.
- Lean must be set up (`cd proofs/lean && lake exe cache get && lake build`;
  about 10 GB with the toolchain). Without it the tests that run Lean print
  SKIPPED and pass, unless `Y_REQUIRE_LEAN=1`.

### Error bounds

`@error_bound` arrived on 2026-12-14 (manual 20.11, record
`solver/check/error_bound_2026-12-14/`). What it does not do yet:

- **The error formulas are proved on paper, not in Lean.** With
  `--emit-gappa` Gappa can check a proved bound independently, except two
  things it cannot: Y's reading of the PTX ISA's 2 ulp for
  `div.approx.f32` (3 * 2^-23 of the exact quotient plus 3 * 2^-149, stated
  in the script as an assumption) and the absence of overflow (Gappa's
  formats have no largest value; Y proves it itself).
- **Gappa does not always confirm a bound.** It proved every test script
  at Y's least bound, but on FPBench it confirmed 59 of Y's 76 least
  bounds (record, FPBench section). Where it fails it prints its own best
  enclosure, which there was wider than Y's bound, so the check says
  nothing either way.
- **A small subset.** Typed lets, `+ - * /`, unary `-`, casts and float
  literals only: no `sqrt`, calls, branches or loops. 38 of FPBench's 90
  benchmarks fit.
- **First-order analysis**, with no correlation between errors, so the
  bound can be loose where values cancel. On the 34 binary64 FPBench
  benchmarks that fit, FPTaylor's bound is tighter than Y's on 29, by
  1.24x to 1.99x (the record's FPBench section).
- **Resolution.** The prover's ends are `F64`s, so a bound below about
  4.9e-324 cannot be proved (the least Y proves for subnormal `F64` products
  is 1e-323).
- **`F32` on the LLVM backend** runs an operation with a literal in `F64`,
  so its bound is for that computation, not for one that rounds every
  operation to `F32`.
- The bound is proved again at every build that emits code, and only for
  PTX where a kernel calls the function; `--emit-guarantees` proves nothing.
- Six of 78 deliberate breaks change no test's verdict, each explained in
  the record (for example `F64`'s subnormal term halved, which is below the
  least `F64` the prover can tell apart).

### Reproducible results

`@reproducible` and run records arrived on 2026-12-19 (manual 20.12, record
`solver/check/reproducible_2026-12-16/`). What they do not do yet:

- **Scalars and small integer arrays.** Local arrays hold `I32`, `U32`,
  `I64` or `U64`, start as `{}` and have a literal length from 1 to 4096
  (since 2026-12-24); no other arrays, no fixed-point (`Q`) or vector
  types, and no `min`, `max` or `abs` (write them with `if`). Of the math
  library only `sqrt`, `fma`, `exp`, `log`, `sin`, `cos` and `pow` on `F32`
  and `F64` (since 2026-12-25). A kernel writes each buffer only at its own
  `global_thread_id()` and may add one exact grid sum; shared memory,
  shuffles, barriers and atomics are refused.
- **Two kinds of machine.** x86-64 CPUs (the LLVM backend reads MXCSR) and
  NVIDIA GPUs. Records were made on an AMD Ryzen 9 9950X with an RTX 4070
  Ti SUPER and rerun there, on a Tesla T4 with an Intel Xeon (Kaggle) and
  on an H100 (Modal), all with the same bits. The plain twins also gave
  the same bits on all three, so these machines do not show plain code
  changing; no GPU older than sm_75 and no operating system but Linux has
  been tried.
- **A record is per compiler.** A rerun with another build of Y compares
  the bits and lists the difference under "what differs", but the rules
  are what one compiler guarantees. `sources_differ_from_commit` looks
  only at `src`, `crates`, `c_src`, `Cargo.toml`, `Cargo.lock` and
  `build.rs`.
- **One program or one kernel per record.** `--record` runs `main` on the
  host, or one kernel with its arguments; a host program that launches
  kernels is not recorded as one run.
- **The checks cost time.** A loop of small `@reproducible` host functions
  takes 1.34 times as long as its plain twin (one rounding in `F32` instead
  of a widening to `F64`, and the NaN check on every float leaving a
  function). On the GPU, with the data in L2, 1.05 to 1.46 times (`div.rn`
  instead of `div.approx`, no `fma`); with the data in memory, 1.00 to 1.03
  times. MXCSR is read where `@reproducible` code is entered, not in each
  call inside it (in every call the host loop took 20 times as long).
- **A driver crash, worked around.** When each of 2^31 + 1024 threads
  printed and stopped, the CUDA driver's event thread sometimes crashed
  the process (SIGSEGV in libcuda, driver 620.73.04, while other processes
  used the GPU). The launch-wide checks now print from one thread. A
  kernel whose every thread fails an index check could still meet it; the
  launch then ends with a signal, not with wrong bits.
- **What the tests cannot see.** Switching off the read-back of the
  emitted code (the LLVM or PTX reader) changes nothing that a test of a
  correct program can see: the readers refuse nothing while the emitters
  are right, and their own tests give them broken code. Of 108 deliberate
  breaks, 102 were caught; the record explains the other six.

### Float functions and printing

`sqrt`, `fma`, `exp`, `log`, `sin`, `cos` and `pow` on `F32` and `F64`, and
`print_f64` and `print_f32`, arrived on 2026-12-25 (manual 8.5 and 8.6,
record `docs/verification/float_math_2026-12-24/`). What is still open:

- **Seven functions.** `tan` is only for an `Interval`; `atan`, `exp2`,
  `log2`, `log10`, `sinh`, `tanh`, `erf` and the rest have no version for
  floats. `F16`, `BF16` and `E4M3` values need `as` first. There are no
  versions for `v4` vectors.
- **The error bounds are not checked by a proof assistant.** That a fast
  path's result is right whenever it decides rests on bounds derived with
  exact fractions (`tools/float_math/constants.py`, which a test runs), on
  paper analysis of the rounding in the code, and on tests. `tests/float_math.rs`
  and the record hold the tests.
- **A call could stop the program.** When 320 bits do not decide how to round,
  the program stops and says so. No argument that does this is known, and
  none is proved not to exist (for `F32`, all 2^32 arguments of the functions
  of one argument were run, and none does).
- **They cost more than functions that may round wrongly.** On one core of a
  Ryzen 9 9950X `exp` takes 21 ns against glibc's 1.1, `sin` 14 against 6 and
  `pow` 45 against 5; the `F32` ones 8 to 47 ns against 1.1 to 2.2. On an RTX
  4070 Ti SUPER the `F32` ones take 8 to 20 times as long as CUDA's, while the
  `F64` ones take 0.41 to 0.79 times as long; on a GPU with full-rate `F64`
  units CUDA's should win there too (not measured). There is no faster, less
  exact version to choose. `pow` of an `F32` runs the `F64` path.
- **On an x86-64 CPU without FMA instructions** (a `--portable` build on an
  old CPU) `fma` is the C library's function, right but slow, and it trusts
  that library.
- **Printing has one form**, the shortest text that reads back: no choice of
  digits, width or exponent. In a kernel, a launch keeps its last 1 MiB of
  text.
- **Literals.** A float literal has no exponent form (`1e300` is a syntax
  error; write the digits). It is read as the nearest `F64`; as an `F32` that
  value is rounded again, so one within an `F64` rounding of the middle of two
  `F32` values can become the other neighbour (`1.0000000596046448` is 1),
  the same on every backend.

### Generic functions

Generic functions arrived on 2026-12-25 (manual §4, `tests/generics.rs`):
one copy for each list of types a function is called with. What is still
open:

- **Only functions.** Generic structs, enums, `impl` blocks and methods are
  refused by name (`struct Boxed<T>`: "generic structs are not
  implemented"), as is a generic function inside a `module`. `impl<T> S`
  does not parse.
- **A generic function nothing calls is not checked**, since no copy of it
  exists. There are no trait bounds either: a body is checked for each list
  of types it is called with, so a library's generic function can hide an
  error until someone calls it with a type that shows it.
- **Messages name copies.** The type checker says `in `neg<P>`, the copy of a
  generic function for these types`, and the PTX backend names a copy a
  kernel cannot call as written (`pick<I32>`); other backends' messages use
  the copy's own name (`id__arr4_I32`).
- **Not tested:** `F16`, `BF16`, `E4M3` and Q formats as type arguments
  (they are accepted; a host program can hardly use them, since `as` does
  not convert them). On `--target=r1cs` a copy is compiled as any function
  (the same `.r1cs` bytes as the plain program, tested with `--features
  zk`), and a `Field` argument is refused, since the type checker gives it
  no type.
- A generic call inside an `@invariant` condition is refused (the checker does
  not type those calls, so no copy is made).

### Function values

Function values arrived on 2026-12-25 (manual §4.7,
`tests/function_values.rs`): `fn(I32) -> I32` parameters, `let`s and
results, and calls through them. What is still open:

- **No closures.** A function value is a function's address and captures
  nothing.
- **Numbers and `bool` only, in three places.** A function type's parameters
  and result are numbers or `bool`, and a function type is a parameter's, a
  `let`'s or a result's type: not an array's element, a `Vec`'s, a
  reference's, a struct field's, a constant's or another function type's
  parameter. Each is refused by name.
- **No comparisons** (`f == g`), and a call's result is not called at once
  (`pick(true)(3)`); both are refused by name.
- **Host only.** Kernel code, `@reproducible` functions, `--emit-native` and
  `--target=r1cs` refuse function values by name. On r1cs, a function read
  as a value under a name the same function also binds elsewhere is refused
  as "Undefined variable ... in circuit expression", not by that name.
- **The JIT's API cannot pass one.** `CpuJit::call` and Python's `CPUJit`
  refuse a function that takes a function value; `function_address` still
  gives its address, and then the caller must pass a valid function's
  address.
- **Speed not measured.** A call through a value is an indirect call, which
  LLVM inlines only when it can see the target.

### Vectors of structs

`Vec<P>` of a struct arrived on 2026-12-25 (manual 8.3,
`tests/vec_structs.rs`). What is still open:

- **Plain structs only.** An element struct's fields are numbers, `bool` or
  such structs. A `String`, array, enum or reference field, a vector of
  vectors and a vector as a struct field are refused by name.
- **No `Vec::filled` of a struct, no `@elems` on one**; both are refused by
  name.
- **The prover knows a field read only by its type** (`v[i].f` is any value
  of `f`'s type, each read its own), as for a vector of numbers.
- **Host only.** Kernel code, `--emit-cpu`, `--emit-native` and
  `--target=r1cs` refuse a `Vec` of any element type by name.
- **Speed not measured.** An element is loaded and stored whole, without the
  scalar elements' alias tag.

### Hash maps

`HashMap<K, V>` arrived on 2026-12-26 (manual 8.3, `tests/hash_map.rs`).
What is still open:

- **Integer keys only**, and values a `Vec` could hold; other types, a map
  as a struct field and a map of maps are refused by name.
- **No iteration but `keys()`**, which copies the keys into a new vector in
  the table's order (not sorted).
- **No shrinking**: `remove` leaves the table its size; `clear` keeps the
  slots, `free` returns them.
- **The prover knows nothing of the keys**: `get` is any value of V, and a
  map declared inside a proved loop's body is not known as one there (its
  `&m` is then refused as a reference the prover cannot follow).
- **Host only.** Kernel code, `--emit-cpu`, `--emit-native` and
  `--target=r1cs` refuse a map by name.
- **Speed not measured.**

### Checked by name only

- The type checker's barrier check (`verify_kernel_coherence`,
  `src/type_checker/coherence.rs`) looks for a read and a write of one
  buffer that no barrier orders, per buffer, not per address. Since
  2026-12-20 it follows control flow: the two sides of a branch are joined,
  a loop is run until nothing changes (so the accesses after a loop's
  barrier meet the next pass's accesses before it), and `break` and
  `return` are followed. It refuses a race on a kernel parameter typed
  `ptr`, `[T; N]` or `SmemLayout`, also when each thread reads and rewrites
  only its own element. It also follows `shared_alloc_u32` handles,
  `GlobalMemory<T>` and `SharedMemory<T>` values and `SharedMemory::alloc`
  results through copies, offsets, branches and loops, but a race on one of
  those is only a warning naming both lines, because it cannot see that each
  thread touches its own elements: the fused NTT kernels, `bn254_fr_mul`
  and the NTT stages update their words in place and print one. What it
  does not see: two writes of one buffer are never paired; a read and a
  write on one line are not paired; for global memory a barrier orders only
  one block's threads and other blocks are not modelled; a call it does not
  know (a Y function, `vec_add_v4`, `rmsnorm_*`, `drift_*`) reads its
  arguments and writes none, while the stores, `cp_async`'s destination,
  `atomic_add` and `atomic_max` write their first argument; a buffer
  reached any other way than by name, copy or offset (a struct field, an
  address built from an integer) is not followed; a barrier inside an
  expression (a `match` arm) is not taken as one, nor is `pipe.wait`; and
  every loop is taken to run any number of times, so a loop that runs once
  can be warned about. A barrier is called redundant only when no write
  comes before it since the previous barrier and, without it, no access
  before it would meet one after it.
- The self-hosted type checker (`self_hosted/type_checker.ysu`) still checks
  `@divergence(uniform)` by looking for an identifier named `threadIdx` or
  `laneId`. The Rust compiler's check was replaced on 2026-11-05 (below).

### Benchmarks

- The CPU JIT without a profile (`JitOptions::default()`) turns a rarely-taken
  `if` on a loop's dependency chain into a select: float_recurrence runs 1.9x
  slower than C# on .NET 10 (2.06 against 1.08 ms), while with a profile it
  is level (`docs/benchmarks/cpu_jit_vs_csharp_2026-12-21/`). LLVM's
  SelectOptimize, turned on in `llc`, does not change the loop on x86.
  Performance, not correctness.
- The CPU JIT reports of 2026-10-06 to 2026-10-08 (`docs/cpu_jit_benchmarks*.md`,
  `docs/cpu_jit_vs_ryujit_all_workloads_2026-10-08.md`) compared against C# on
  .NET 8 with tiering off, one CPU and `StringBuilder` reads; each now carries a
  note, and their C# ratios are superseded by that record.
- `python/examples/benchmark_3d_block_ptr.py` has been run only on a busy GPU
  since its rewrite (2026-10-11); no figure from it is published.
- A Y launch from Python costs 1.72 us of CPU time per call through the
  native launcher, against PyTorch's 2.02 and Triton's 5.6
  (`docs/benchmarks/launch_2026-10-17/`); it was 6.6, then 2.9, which is
  still the cost where the launcher cannot be compiled (no C compiler or no
  `Python.h`; `launcher_status()` says). Performance, not correctness.
- `python/examples/kernels/flash_attention.ysu` does not compile (`Pipeline` is
  not a type); the scripts report that rather than stop.
- The head-to-head's Triton FP8 kernel (`tl.dot` on e4m3) chains its K loop
  in the tensor core's accumulator, as Y's FP8 GEMM did until 2026-10-18: a
  median relative error of 6.6% on positive inputs at K = 4096, where Y's
  FP8 GEMMs give 6.5e-5 and `_scaled_mm` 5.7e-4. Its inputs are small
  integers, exact either way, so the comparison is of time at unequal
  precision.

### Precision

- `@ZeroDrift` makes ONE accumulator order-independent. Reading it rounds the
  exact fixed-point total to the declared type (an f32 for an `F32`
  accumulator), so partial sums from several threads combined through that
  read are not exact: a tree reduction across threads is order-dependent again
  at the combine. `drift_add_to` (2026-10-27) adds the partials exactly into
  one total per kernel, and `drift_add_at` / `drift_finish` (2026-10-28) into
  many, on the GPU only; the host backends refuse them.
- Exact forces cost 1.97x f32 atomics, 1.10x f64 atomics and 1.09x
  fixed-point atomics without checks on 262,144 atoms with `drift_close` and a
  second kernel's `drift_convert`, and 3.28x f32 with `drift_finish`, whose
  last block converts every total alone on one SM
  (`docs/benchmarks/zero_drift_layout_2026-10-31/`). On that input
  f64 atomics are order-independent too, because every sum fits 53 bits; on
  denser lattices they are not, but rounded to f32 they still agreed.
- A `@ZeroDrift` row sum takes 1.64x a plain f32 one where only a few threads
  hide latency (4,096 rows), against 0.98x where memory bandwidth limits it.
  The rest is the conversion of each term (1.47x with no checks at all). Its
  checks stop the program at the loop's end only in a `for` with step 1 that
  nothing outside the thread can see; any other loop, one that stores for
  example, still traps at the term, and ptxas does not unroll it
  (`docs/benchmarks/zero_drift_stop_point_2026-10-28/`).
- `drift_add_to` takes 1.16x `torch.sum` over 256 MB when the loop tests
  `if i < n` in every round, and 1.08x with the full rounds in a loop of their
  own: with the conversion inside, the test stays a branch, and the loop's
  loads go out one at a time. The manual shows the second form; the compiler
  does not rewrite the first.
- The PTX validator (`tools/ptxas_tval`) does not model `or.pred`, which a
  deferring loop uses; `tests/train_spec.ptx` gains it as an unmodelled
  opcode (it was outside the validator already).
- The `@ZeroDrift` cost probe times the accumulate (`add.s64` and the like)
  only, not the conversion of each term into the representation, which was
  the dominant cost on the GPU until 2026-10-27 (see Fixed). For a float
  accumulator it decides nothing: an `F32` or `F16` one has Q32.32 as its
  only viable representation.

- The F16 GEMM (`@tile`, f16 in, f32 out) chains its K loop in the tensor
  core's accumulator above 32 rows. That accumulator adds with less than
  float32 rounding, truncating, so same-sign results land below float64 by
  about 1.2e-5 per 1024 of K. Exactness tests on small integers cannot see it
  (`docs/benchmarks/f16_xbar_2026-10-18/precision/`).

  Measured on 2026-10-20 over nine input distributions and eleven shapes
  (`docs/benchmarks/f16_accuracy_2026-10-20/`). The metrics are the relative
  Frobenius error, the maximum absolute error, and the maximum error over
  S_ij = sum_k |a_ik| |b_kj|. Where cuBLAS and Triton also chain (256^3 to
  4096^3, 512 x 512 x 1024), the three give the same bits. Elsewhere cuBLAS is
  more accurate than the chain on every distribution and metric:
  - 8192^3: about 3x.
  - 512 x 512 x 4096 to 65536: 2-8x, and up to 70x in relative Frobenius
    error on the long-K cancellation case. cuBLAS splits K at 16384 and
    65536.
  - 64 x 4096 x 4096: 2-9x.

  **Status (2026-10-25): fixed where the block sums fit.** From K = 4096 the
  sum is blocked by default (`docs/benchmarks/f16_blocked_2026-10-25/`):
  chained 256 of K at a time into a block sum added in float32. Its relative Frobenius and maximum
  normalized errors are below cuBLAS's in all 117 cases where it differs from
  the chain, at all three shapes above and at 512 x 4096 x 14336 among
  others. Tiles holding 128 accumulators a thread (64 x 64 warp tiles, such
  as 4096^3's) keep the chain, whose bits are cuBLAS's at the shapes measured
  with them. Per output it is still farther from R than cuBLAS on up to 27%
  of the outputs under cancellation. It costs 0-4% of the chain's speed
  (median 1% over 22 LLM layer shapes); at 512 x 512 x 16384 that is
  0.97-0.985x cuBLAS's speed where the chain was 1.01x, and at 65536
  0.91-0.94x (the blocked split-K kernel runs at 1.01-1.04x).

  A kernel named `<name>_splitk<S>` splits K (2026-10-20,
  `docs/benchmarks/f16_splitk_2026-10-20/`), each split in float32, the
  partials added in order. It is below cuBLAS in Frobenius error in 27 of
  27 cases at 512 x 512 x 4096 to 65536, and faster at 4096 and 16384, but
  at 65536 it takes 404-412 us against cuBLAS's 401-404. Chained
  (`Y_F16_ACCUMULATE=mma`) it takes 388-398 us and is half as accurate as
  cuBLAS. cuBLAS's own bits there are Y's chained split 8, and at 4096
  chained split 2. Since 2026-10-25 a split of more than 32 rows longer
  than a block sums blocks by default: in 4 splits it is below cuBLAS in
  all 18 cases at 16384 and 65536 and runs at 1.01-1.04x cuBLAS's speed
  (`docs/benchmarks/f16_blocked_2026-10-25/`).

  Since 2026-10-25 a kernel named `<name>_splitk` chooses the split itself
  (opt-in, `docs/benchmarks/f16_auto_splitk_2026-10-25/`): 2 splits on 64x128
  tiles at 512 x 512 x 16384 and 65536, 1.02-1.07x and 0.96-1.06x cuBLAS's
  speed (with A and B in the L2 or from DRAM), below cuBLAS's error in all 18
  cases there (and in the 9 of its third split, 256 x 256 x 16384). Most of
  the gap at 512 x 512, though, was the unsplit kernel's tile: the profile
  holds no measurement of these shapes, and on the tile `--autotune` measures
  (64x64x64 4x2) the unsplit kernel runs 1.02-1.06x cuBLAS at K = 16384 and
  0.94-0.99x at 65536, where a split adds 0-2% and 3-5% (`tuned_unsplit/` in
  the record). Still open:
  - A plain three-parameter GEMM is not split: its hosts launch it with no
    workspace on a z = 1 grid. The compiler names the split it would take;
    the adaptive JIT, which owns its launches and buffers, is where a default
    could apply it.
  - Near the DRAM balance the rule takes too few CTAs. At 256 x 256 x 16384
    with A and B streamed from DRAM its 4 splits run at 0.93-0.96x cuBLAS,
    where 8 (2048 deep, below the rule's bound) run at 1.01-1.04x; with A
    and B in the L2 the 4 are 1.7% ahead. At 256 x 384 x 32768 its pick is
    0.77x the fastest measured (8 splits on 64x64, about three CTAs an SM),
    while at 512 x 512 more CTAs an SM lose 4-8%: no variant of the CTA
    count fits both (the record's follow-up). The measured choice
    (`--autotune`) takes the fastest at both; at 256 x 256 x 16384 it keeps
    the 4 splits, its probe streaming B but not A.
  - The measured choice compares the splits with the unsplit kernel on the
    tile the tile tuner picks, and that tuner's tie-break (four warps first)
    can pick a slower tile when a run's noise band is wide: at
    512 x 512 x 16384 one run's band was 7%, the tuner took 64x64x64 2x2 (5%
    slower than 4x2), and the choice then split. Either is within 2% of the
    other there, but the tile tuner's tie-break is the weaker link.
  - Decode splits at N = 14336 ran 1.04-1.08x faster from DRAM. The rule does
    not take them: a split of at most 32 rows adds in plain float32, not the
    compensated sum, and its accuracy against cuBLAS is unmeasured.
  - Under cancellation up to 25% of the splits' outputs are still farther
    from R than cuBLAS's. `Y_F16_ACCUMULATE=blocked_kahan` with
    `Y_F16_BLOCK_K=64` takes that to 5-11%, at 0.84-0.87x the speed.

  GEMMs of at most 32 rows add each mma's result in float32 instead,
  compensated by default since 2026-10-24 (below). `Y_F16_ACCUMULATE=f32`
  selects the plain float32 adds everywhere; on square shapes they take
  1.03-1.09x the time.
  - Against cuBLAS it has the lower Frobenius error in 97 of 99 cases. It is
    not more accurate everywhere.
  - At M = 1, cuBLAS's GEMV (float32 FMAs, no tensor cores) is 5-7% lower in
    Frobenius error on same-sign inputs, and its output is the closer one on
    47-48% of the outputs.
  - On the paired cancellation case at K = 16384 and 65536, cuBLAS's split K
    has the lower maximum normalized error.
  - Each mma still truncates its 16 products: a bias of -7.0e-8 to -8.0e-8
    on same-sign inputs at any K, which float32 FMAs (cuBLAS SGEMM) do not
    have. SGEMM has the lower Frobenius error in 18 of the 22 same-sign
    cases.

  The compensated adds, once per K-tile, are the default at M <= 32 outside
  split K since 2026-10-24, and `Y_F16_ACCUMULATE=kahan` selects them
  everywhere (`docs/benchmarks/f16_kahan_2026-10-20/`). Their Frobenius and
  maximum normalized errors are below cuBLAS's and SGEMM's in all 63 cases
  measured, M = 1 included. At M <= 32 and N = K = 4096 they cost nothing
  measurable when B streams from DRAM and 1.06-1.20x the plain adds' time
  when B is L2-resident, still 0.39-0.92x cuBLAS's. At M = 32 with K = 11008
  or 14336 they take 1.02-1.03x the plain adds' time from DRAM, and at
  32 x 4096 x 14336 that is 0.99x cuBLAS where the plain adds were 1.01x
  (`docs/benchmarks/f16_kahan_default_2026-10-24/`). On 512 x 512 tiles they run at
  0.72-0.75x cuBLAS, so split K keeps the plain adds. The bias stays, and
  per output the result is still farther from R than cuBLAS's GEMV on 6-21%
  of the outputs at M = 1.

### GPU MSM dispatch threshold

- `zk_gpu_msm::the_dispatch_thresholds_are_still_true` fails about one run in
  three on the RTX 4070 Ti SUPER (2026-11-05; it fails with or without
  `--features zk`): at n = 224,000, four times `MSM_GPU_MIN_COLD`, the cold
  GPU MSM took 72-80 ms against the CPU's 69.6 ms. The cold GPU time is
  BIMODAL - about 30 ms or about 60-80 ms at the same n, consistent across one
  size's five repetitions and flipping between neighbouring sizes in either
  order (224,000: 31.7 ms ascending, 63.7 ms descending; 262,144: 35.0 vs
  80.7 ms). Fast, it beats the CPU 2.2x from about 200,000 terms; slow, it
  ties. `where_the_gpu_starts_winning` now reads cold 0.57x at 65,536 and
  0.91x at 131,072, where the threshold was set (2026-08-11) from 0.81x at
  32,768 and 1.07x at 65,536. So the dispatcher sends MSMs of 56,000 to
  roughly 150,000 terms to the slower backend. The kernel's PTX is unchanged;
  the cause - something in the cold path's host side, by the bimodality - is
  not found, and the constant is not changed until it is.

### FP32 GEMM limits

- **Below sm_80 the FP32 GEMM spilled at a K tail or a ragged M**
  (2026-11-12; fixed in the code 2026-11-15, the T4's speed not yet
  re-measured). There is no `cp.async` there, so a copy is a load into a
  register and a shared store, and a guarded copy (k past K, a row past M)
  is a predicated load and a zero fill. The K loop guarded every copy
  whenever the shape had a K tail or a ragged M, though one iteration at
  most loads the partial K tile, and that spilled 280-2084 bytes at 255
  registers on sm_61, sm_70 and sm_75. Built for sm_75 and run on the RTX
  4070 Ti SUPER, 1023 x 1025 x 1027 ran at 0.29x cuBLAS (5.2 against 17.9
  TFLOPS) where 1024^3 ran at 1.21x; on a Tesla T4 0.22x, against
  0.70-0.96x at the other shapes measured
  (`docs/benchmarks/f32_gemm_sm75_2026-11-12/`). The bits were unaffected.
  This entry first blamed N = 1 mod 4 (the narrow B copies): every N = 1
  mod 4 shape measured or tested also had a K tail, and N odd alone (1024
  x 1025 x 1024) never spilled.
  Below sm_80 the K loop's copies now take no guards: the short K tile is
  the first, and a ragged last row of tiles slides back to end at row M-1
  (`short_first`, `slide_m` in `src/ptx_emitter/f32_simt_gemm.rs`). 1023 x
  1025 x 1027 is 128 registers without a spill on sm_75 (141 on sm_70, 127
  on sm_61), and the sm_80 and sm_89 kernels are unchanged byte for byte.
  `python/tests/test_f32_gemm_below_sm80.py` runs the sm_75 kernels in the
  CPU interpreter against an in-order fma oracle, and five planted errors
  in the change were each caught by it. The sm_75 build on the RTX 4070 Ti
  SUPER now runs 1023 x 1025 x 1027 at 0.84-0.95x cuBLAS (0.28-0.29x before)
  and 1024 x 1024 x 1027 at 1.19-1.20x (0.35x)
  (`docs/benchmarks/f32_gemm_sm75_guards_2026-11-15/`). Since then the K
  loop also issues the next tile's loads first and their shared stores after
  the FMAs (except on the large tile, Volta's, at the register cap without
  it). That took the shapes with few tiles from 0.57-0.63x to 0.87-1.05x on
  the same card, the rest 1.00-1.09x, and the 4-52-byte spills left at two
  or three K tiles. On a Tesla T4 the guarded shapes went from 0.94-1.18 to
  3.21-3.99 TFLOPS (1023 x 1025 x 1027 0.25x -> 0.86x cuBLAS, 4096 x 4096 x
  4100 0.34x -> 1.05x). Still open:
  - at aligned shapes the T4 is at 0.91-1.11x cuBLAS, the mid tile at two
    stages since (one CTA an SM at three): medians of 45 paired rounds. The
    large tile, which fits a T4 at 2 stages, is taken there where its waves
    are more than 80% full: 1.04-1.20x (2560^3 to 8192 x 8192 x 512), only
    at N a multiple of 4 and M of 128. The mid tile is now taken on Turing
    wherever the small tile would put two CTAs on an SM (more than half a
    wave of mid tiles; until 2026-11-17 from 60%): 512^3 0.68x -> 0.92x, 448
    x 512 x 512 0.86x -> 1.00x, 1024 x 256 x 1024 0.68x -> 0.94x, 192 x 896
    x 896 0.60x -> 0.72x, 64 x 2816 x 1024 0.75x -> 0.92x; with `W`, up to 1.3 small tiles an SM, the small tile
    split in order instead (384 x 512 x 1024 0.74-0.82x, against 0.70x on
    the mid tile). Where the small tile leaves SMs idle, 32-row tiles
    (32 x 64, 32 x 32) now give more CTAs: 64 x 512 x 1024 0.33x -> 0.56x,
    128 x 512 x 2048 0.44x -> 0.54x, 160 x 256 x 4096 0.35x -> 0.53x. Still
    behind: the shapes one wave of small tiles covers (512 x 256 x 512
    0.83x), the few-tile shapes with a long K, where cuBLAS splits K and an
    in-order chain cannot (0.23-0.70x; K = 8192 at 128-384 columns
    0.23-0.25x, even with 16 x 32 tiles in place of 32 x 32 ones where those
    fill half a wave or less: 32 x 256 x 8192 0.19x -> 0.23x, 64 x 256 x
    4096 0.31x -> 0.37x), and few columns at 9 to 16 rows with a long K (16
    x 896 x 4864 0.50x; 16 x 256 x 4096 0.29x -> 0.58x on 8 x 16 tiles). One to 4
    rows now run an in-order GEMV (1 x 1024 x 1024 0.21x -> 0.48x, 1 x 4096
    x 4096 0.80x -> 1.17x, 4 x 11008 x 4096 0.83x -> 1.00x), except at N
    even where the 8 x 256 tile has three waves (1 x 30522 x 768 1.03x
    there). Few columns at one to 16 rows now run on few-column tiles (4 x
    32, 8 x 16, 16 x 32, one to 8 outputs a thread) wherever no skinny tile
    is taken and, up to 4 rows, until the GEMV's blocks would fill the SMs:
    8 x 896 x 896 0.37x -> 0.73x, 6 x 512 x 512 0.51x -> 1.56x, 4 x 896 x
    4864 0.37x -> 0.84x, 13 x 999 x 1001 0.45x -> 0.86x, 16 x 896 x 4864
    0.29x -> 0.50x. Up to 16 rows now run on
    8- and 16-row tiles instead of 32-row strips: 1 x 30522 x 768 0.60x ->
    1.01x, 8 x 4096 x 4096 0.93x -> 1.48x, 1 x 50257 x 768 0.46x -> 0.59x,
    16 x 50257 x 768 0.70x -> 0.93x. Below
    sm_80 `W` now splits K only where M and K are whole tiles (at 1000^3 a
    split's guarded copies ran at 0.84x against 1.02x unsplit). K tiles of 32 instead of 16 were slower
    on the T4 at every shape tried, though faster on the RTX 4070 Ti SUPER
    (`docs/benchmarks/f32_gemm_sm75_guards_2026-11-15/`);
  - neither change is measured on Volta or Pascal (ptxas only).

- The `@tile` FP32 GEMM (2026-11-05) takes any M, N and K below 2^22. It
  needed sm_80 (`cp.async`) until 2026-11-12, and older targets were
  refused by `check_target_features`; below sm_80 it now copies with plain
  loads (above), so Turing, Volta and Pascal (the GTX 1050 Ti, sm_61) have
  it. Its sm_75 build is checked on this GPU; it has not yet run on an
  sm_61 or sm_70 card.
- Where cuBLAS splits K, the three-parameter form is behind: 0.81-0.87x at
  768^3. The workspace form (`W: GlobalMemory<U64>`, 2026-11-06) splits K
  in order and is ahead there (1.24-1.25x). Neither form is ahead on
  K-heavy shapes whose tiles already fill the SMs: 0.94-0.98x at 1024 x
  1024 x 4096 and 256 x 4096 x 4096, where cuBLAS's split adds parallelism
  that an in-order chain cannot. With `W`, 512 x 768 x 768 is still
  0.92-0.94x (a second small CTA on an SM adds only 8%) and 2048 x 768 x
  3072 0.97-0.98x. By kernel time, 256^3 is about 0.92x.
- The workspace form's limits:
  - only for N % 4 == 0, and since 2026-11-07 for N odd on the 128- and
    64-column tiles where the model gives at least 1.25x; otherwise `W` is
    unused. That bar leaves wins below it: of 14 odd-N shapes under it, 6
    ran faster split and 7 slower, and the model does not tell them apart
    (`docs/benchmarks/f32_gemm_2026-11-05/odd_n_streamk/`);
  - it assumes every CTA of the grid is resident at once. On the desktop
    GPU, while other programs drew, 1024 x 1028 x 1024 with `W` measured
    94.6-516 us across runs, where the three-parameter form held steady.
    Its speedups are measured on an idle card;
  - a grid larger than the CTAs that fit at once relies on CTAs starting
    in index order (it held on this card at 2P+5, 4P and 1000 CTAs), and
    a wait over 30 s traps instead of hanging;
  - one launch at a time per `W`;
  - a grid of 2^32 CTAs or more traps (its CTA counts are 32-bit);
  - the plan's per-SM rates were measured on this card only.
- The three-parameter form's CTA counts are 32-bit too, and nothing
  refuses a grid of 2^32 CTAs or more: its stride wraps, and at an exact
  multiple of 2^32 it is 0 and the kernel would never finish. Such a grid
  is billions of CTAs; the header's grid is one CTA per tile.
- With N % 4 != 0, B rows that are not 16-byte aligned are copied 8 or 4
  bytes at a time. Each row takes its own widest width only with K a
  multiple of 16, no ragged column edge, and (for N odd) a 256-column tile.
  Otherwise one width is used, because the guards spilled registers and
  odd N measured slower on the narrower tiles. N = 2 mod 4 is 0.79-1.02x.
  At N odd C was also stored 4 bytes at a time, five times C's sectors in
  L2 writes. Since 2026-11-07 the 256-column tiles store each float4 in its
  widest aligned pieces, and GPT-2's 1024 x 50257 x 768 went from 0.85x to
  0.96-0.99x, 4095 x 4097 x 512 from 0.77x to 0.92x
  (`docs/benchmarks/f32_gemm_2026-11-05/odd_n_stores/`). The 128-column
  tile keeps 4-byte stores, where the pieces measured 1.02-1.09x slower.
  There 1023 x 1025 x 1027 went from 0.80x to 0.89-0.90x on 2026-11-07,
  when B chunks past N stopped being copied from one address, and with
  `W` to 0.98-1.00x (`docs/benchmarks/f32_gemm_2026-11-05/odd_n_streamk/`).
  Left at N odd: B's 4-byte rows and C's 4-byte stores on the 128- and
  64-column tiles (about 12% within one wave: 1024 x 897 x 1024 against
  N = 900), 2.8x C's sectors in L2 writes on the large tile, and a second
  wave without `W` where a one-column remainder follows a full wave
  (1025^3: 0.73-0.75x). 1024 x 897 x 1024 lost 2-3% to the B change
  (1.03x to 1.00x cuBLAS), and zero-filling those copies instead measured
  the same; the cause is not known.
- Remainder tiles take a leftover of at most half a tile on a side of at
  most 50 tiles. Leftovers past that stay in ragged whole tiles, which can
  still add a mostly empty wave. Three whole-tile sizes do not fit every
  shape; cuBLAS has dozens.
- Below 128 rows a 64-row tile still computes all 64. That ties cuBLAS's
  memory-bound GEMV at one row (0.93-0.97x), but there is no GEMV kernel.
- Nothing in `python/y_lang` calls it yet; it runs through the generic
  launch path (the header states block, grid and dynamic shared memory).
- All in `docs/benchmarks/f32_gemm_2026-11-05/`.

### BF16 limits

- `BF16` (2026-11-07) is a `GlobalMemory` element type and the operand type of
  the F16 tile GEMM's plain, bias and split-K shapes. There is no BF16 form of:
  - the fused SwiGLU GEMM;
  - `block_ptr2d_load_v4` / `block_ptr2d_store_v4`;
  - the LLVM and `--emit-cpu` backends (the LLVM refusal is its generic
    unknown-element message);
  - a `BF16` value or parameter.
- The CPU interpreter (`Y_INTERPRETER`, `Y_DEBUG`) runs a BF16 load but
  refuses the store's `cvt.rn.bf16.f32` by name.
- The BF16 GEMM takes the F16 GEMM's tiles, which the autotuner measures as
  F16 and labels "(F16)" in its messages. The two kernels differ only in the
  `mma` type, so the measurements carry over; they are not re-measured.
- Against cuBLAS (`docs/benchmarks/bf16_gemm_2026-11-07/`) the GEMM loses
  2-7% at:
  - 4096³ and 4000³ (0.98x);
  - the ragged 1000³ (0.93-0.96x);
  - 128 rows against N = 11008 or 14336 with K = 4096 (0.95-0.99x);
  - 512 rows against K = 11008 or 14336 (0.95-0.98x).

  At 8192³ its largest error was 3x cuBLAS's, because the tile it was
  given had no room for block sums, so it chained. Since 2026-11-07 the
  compiler widens such a tile from K = 8192. It is now 9x below cuBLAS's,
  at 1.01–1.02x cuBLAS's speed
  (`docs/benchmarks/f16_block_sums_2026-11-07/`).
- This machine's `.ysu_hw_profile` predates the 2026-10-20 re-tune: 9 of
  its 13 F16 tile lines are older ones. The BF16 table was measured
  against it. `--autotune-force` re-measures them.
- sm_90's direct conversions (`cvt.f32.bf16`, `cvt.rn.bf16.f64`) are not
  used. Every target goes through f32: exactly for loads, and with round to
  odd for f64 and integer stores.

### int8 GEMM limits

- The staged int8 GEMM (2026-11-06) changed the launch contract. A host
  written for the old kernel has to change:
  - the block must be the header's (128 threads), and any other block traps
    (it was 32);
  - `gridDim.z = 1` now overwrites `C`, where it used to add into a zeroed
    `C`. Only `gridDim.z > 1` reduces, and it still needs `C` zeroed;
  - any grid still gives the same matrix.

  The scaled form ignores `gridDim.z`: each of its CTAs walks the whole K
  and stores.
- From Python the plain form is `y_lang.int8_gemm.int8_mm(a, b)` (since
  2026-11-07), and `tools/exact_model.py` runs it with `Y_EXACT_GEMM=y`.
  Compiled, Qwen2.5-0.5B decodes at 1.01-1.04x the default Triton path's
  speed in that mode (batch 32; 0.87-0.91x while the op was a
  `torch.library.custom_op`, whose call cost 9.1 us of host time against
  5.8 us now). The 7B model in Y mode is not measured.
  The op compiles one kernel per row bucket and shape: rows are zero-padded
  to a multiple of 16 up to 128 rows and of 128 above, up to 127 rows of
  wasted work per call. Nothing calls the scaled form from Python.
- A and B must be 16-byte aligned (`cp.async.cg` 16-byte copies; K % 32 == 0
  keeps every row aligned), and `C` 8-byte aligned (`st.global.v2`). Nothing
  checks either at run time.
- Losses against cuBLASLt (`torch._int_mm`):
  - 0.93-0.95x where K % 64 == 32: every second row starts 32 bytes into a
    64-byte segment;
  - 0.91-0.94x at 128 x 4096 x 11008 and x 14336 with B from DRAM, where
    the 64x64 tile gives 0.99x but loses 17-24% when B is in L2;
  - 0.97-0.98x at 512 x 11008 x 4096;
  - 0.93x at 512 x 1024 x 4096 from DRAM;
  - 0.97-1.00x at 8192^3.
- The tile is one of three, chosen from M and N by a fixed rule tuned on this
  card. It does not consider K or whether B is L2-resident, and it does not
  split K by itself. `Y_INT8_TILE` pins another tile.
- Trusted, not proved: `ldmatrix`'s lane layout, `mma.sync`'s fragment layout
  (both pinned on the device by `tests/ptx_int8_mma_layout.rs`), and the
  ordering `cp.async.wait_group` plus `bar.sync` gives, which
  `compute-sanitizer` racecheck checks on ten runs.
- The translation validator refuses both int8 GEMMs on the `cp.async` in
  their K loop, so the staging widened the validator gap. `docgate.py`
  fails the same 17 checks it failed before the change. The change moved the measured value of three of them: liftgap 88 -> 86,
  MATCHED 25 -> 26, REFUSED 17 -> 16 (`docs/ptxas_translation_validation.md`).
- All in `docs/benchmarks/int8_gemm_2026-11-06/`.

### Exact inference (`y_lang.exact`)

- By default (and with `Y_EXACT_KV_PACK=1`) the decode cache grows by
  transformers' `DynamicLayer`, which concatenates the whole cache with each
  new row: an O(T) copy every step, 5.5-8.5 us a layer (two kernels, rough)
  at 7B's shapes, batch 32 and about 32 keys, growing with T.
  `Y_EXACT_KV_PACK=inplace` (opt-in) appends packed rows in place
  (`kv.AppendCache`): compiled 0.5B, the same tokens, a CPU == GPU record
  of 0 of 5 cases, and 523 kernels a decode step to cat's 571. It is not
  yet priced at 7B. Part of what it saves moves into attention: Y's
  kernel took 284 us a 0.5B step reading the in-place rows against 235
  after the cat (rough). Measured alone, that is the rows' cache level, not
  their layout: from DRAM 1.22-1.33x the time from L2, contiguous or as
  views alike (the cat leaves them in L2). The kernel now waits on memory
  once a chunk, not once a row, and takes 0.64-0.94x its old time either
  way; DRAM still costs it 1.16-1.29x
  (`docs/benchmarks/exact_attention_staging_2026-11-11/`).
- `ExactRMSNorm.forward`'s float64 path (`model.py`, the CPU and the
  default) rests on "sqrt ... correctly rounded on every IEEE device".
  PyTorch's CPU float64 `torch.sqrt` is not, on this repository's AVX-512
  build (torch 2.13.0): 226 of 20,000 inputs in [0.01, 10] differ from
  `math.sqrt`, and each of 200 checked exactly was the CPU's error; CUDA's
  matched all 20,000 (2026-11-21, found by `y_lang.exact.train_lm`'s CPU ==
  GPU test). The norm casts its float64 quotient to float32 at once, which
  hides a one-ulp float64 difference unless it straddles a float32 rounding
  boundary, so no CPU == GPU record has shown a changed token, but the
  stated reason does not hold. **Fixed 2026-12-01:** the norm divides by
  `model.ieee_sqrt`, which is CUDA's `torch.sqrt` on a GPU (IEEE's) and
  Python's `math.sqrt` per row elsewhere, so the value is the correctly
  rounded one on every device and a GPU's is unchanged
  (`python/tests/test_exact_norm_sqrt.py`: on rows where the CPU's
  `torch.sqrt` is wrong, 2,546 of 200,000 values in [1e-6, 1e4] there, the
  norm's float64 quotient is x / IEEE sqrt; two mutants restoring
  `torch.sqrt` fail it). Found again by the training-step audit, which
  lists a step's float operations.
  Also measured there: PyTorch's CUDA divide by a Python scalar multiplies
  by its reciprocal (65% of float64 quotients differ from the CPU's), so a
  constant divisor must be a multiply by a reciprocal computed once; the
  exact path's `divisor()` already exists for that reason.
- The fix for Inductor's store-then-reload race (`model._barrier_before_reloads`,
  2026-11-21, see Fixed) wraps `TritonKernel.load`, an Inductor internal:
  a torch upgrade that renames it fails at import, but one that loads a
  stored buffer through another path (a template or combo kernel's own
  `load`, which none of the exact training or decode graphs was seen to
  use) would not get the barrier. `test_exact_train_lm`'s static check of
  the generated source finds an unguarded reload in the training step's
  kernels, and finds one with the fix removed; nothing checks the decode
  graphs' source the same way. Re-run that test and a width-512 CPU == GPU
  step after any torch or Triton upgrade.
- Not checked: whether the inference path's activation quantizers refuse a
  NaN or an inf, as `train_lm`'s now do (a NaN converts to the integer 0 on
  CUDA and to a different integer on the CPU).

### Python packaging

The wheel builds and installs outside the repository since e94e29a
(2026-11-07; it used to refuse `readme = "../README.md"`, and then carried no
`liby.so`). Open:
- **The CPU JIT does not run on AlmaLinux 8's LLVM 17** (`llvm-compat-libs`
  17.0.6): the library loads, then creating the JIT fails with `Symbols not
  found: [ llvm_orc_registerEHFrameSectionWrapper ]`. LLVM's EH-frame
  registration looks that symbol up in the process, and `liby.so` opens
  LLVM without `RTLD_GLOBAL`. LLVM 21 (AlmaLinux 8) and 23 (the development
  machine) run it. The loader, its error message and `tests/cpu_jit_loader.rs`
  still say 17+; 18 to 20 are untested (2026-11-08,
  `tools/wheel_glibc228/`).
- The wheel is tagged `linux_x86_64`, not `manylinux`: nothing runs
  `auditwheel`. `tools/wheel_glibc228/build.sh` builds the binaries on glibc
  2.28 (they then need no glibc symbol newer than 2.17) and tests the wheel
  there; only 2.28 has been tested.

### `y_lang.ops`

- Only `int8_mm` runs a kernel the Y compiler emitted (since 2026-11-07, see
  "int8 GEMM limits"); the rest does not. `fp8_gemm`'s CUDA C++
  path (`tests/y_tensor_core_gemm.cu` through CuPy) cannot run with CuPy 14:
  NVRTC cannot find `crt/mma.h` through the pip CUDA headers, and
  `Stream.from_external` no longer takes a raw pointer. It raises on 1- and
  2-byte CUDA operands now. If it is made to run, the kernel has never been
  checked against a reference.
- `int4_weight_only_gemm` takes unpacked values (one per byte), not the packed
  layout its name suggests; `paged_attention` is a Python loop with a host
  sync per block. The other helpers are single PyTorch calls.

### Refused loudly, not implemented

- The CPU interpreter (`y_lang.interpreter`) does not model the tensor-core
  instructions (`mma`, `ldmatrix`, `wmma`), the packed FP8/FP16 conversions,
  `vote`, `.param`-space calls, `bar.sync` with a thread count, `bar.arrive`,
  `barrier.sync` without `.aligned`, or any modifier outside its per-instruction
  list (`.relu`, `.xorsign`, `.shared::cluster` ...). It refuses each by name,
  so the GEMM and attention kernels built on them are refused there. Its
  `.approx` functions match the GPU's only within the GPU's documented error,
  not bit for bit; every other modelled instruction form matches bit for bit
  (`python/y_lang/tests/test_interpreter_ops.py`).

- No conversion between integers and floats (§20.4); no type aliases (a `type`
  in a function parses, and the LLVM backend refuses it); no generic structs,
  enums or `impl` blocks (generic functions arrived on 2026-12-25, §4); `@ghost let` does not parse, and a `@ghost` block is emitted, not
  stripped (§9.13); `@require` on a `fn` and `&&`/`||` inside it are refused;
  `@align` is refused (§9.4).
- Calling a module's function is refused (`m::f(a)`: "Unknown function
  `m_f`"; the LLVM backend emits no function of a `module`), and a method
  call's result has no type (`print_int(q.sum())` is refused; `Point_sum(q)`
  works). Found 2026-12-25 while testing generic functions.
- `--emit-cpu` refuses struct literals, zero-initialised arrays and the string
  built-ins; `--emit-native` is a straight-line `I32`/`bool` subset.
- On the LLVM backend and the JIT, an enum payload read from a value that
  is in no variable (`mkf().data.X._0`) is refused by name: bind the value
  to a `let` first. An enum's `tag` and a field of a struct literal or of a
  call's result are read since 2026-12-20 (see Fixed).
- `--emit-cpu` does not lower GPU kernels; it now refuses every `kernel` item
  by name before writing a blob. The prior path wrapped the body in an unsafe
  Rust function, mapped each `GlobalMemory<T>` to `*mut f32`, and emitted
  pointer arithmetic where reads and stores were required. See Fixed below.

### Documentation not yet audited

- The §9 directive fragments, §13's 22 migration-guide rows, §20.5's claim that
  `TF32` is a fragment type, and the profile-key table (it names
  `TENSOR_F16_LATENCY` and `WARP_SHUFFLE_LATENCY`, which the profile does not
  contain, and its "how it affects codegen" column is unverified). Three §9
  passages were wrong when checked on 2026-10-11 (§9.3, §9.4, §9.12).

### Autotuning

- The autotuner's in-process tile cache (`AUTOTUNE_CACHE` in
  `src/autotuner.rs`) is keyed by M, N and K alone. Within one process the
  first compile of a shape decides the tile of every later one, whatever its
  precision, GPU or `.ysu_hw_profile` (whose measured tiles, and whose
  shared-memory limit, are read from the working directory). The tile is a
  performance choice, but the emitted PTX then depends on what the process
  compiled first. `python/y_lang/tests/test_launch.py` pins its tiles with
  `Y_CTA_OVERRIDE` and its profile with a temporary one for this reason.
- A shape with no measured tile borrows the nearest measured one
  (`load_persisted_nearest`), whatever the grid size then does. At
  1280x1024x1024, 1024^3's 3-stage tile measured 6.4% slower than its
  2-stage tile (`docs/benchmarks/f16_tiles_2026-10-17/`). By shared memory,
  the 3-stage tile (41,472 bytes) fits 2 CTAs per SM, so that shape's 160
  CTAs take two waves; the 2-stage tile (27,648 bytes) fits 3, one wave. The
  committed artifact at that shape (`gemm_f16_uneven_grid`) now has a tile
  measured for it.

### Test-suite hygiene

- About 37 test files run the compiler in the repository directory. Where the
  repository has no `.ysu_hw_profile` they probe and write one there (atomically
  now), and their output depends on this machine's CPU probes (archive 2214
  (a)-(d), 2437 (a)).
- Without z3 the tests whose programs carry an `@invariant` fail, by design: an
  invariant that cannot be checked fails the build (archive 2214 (f)).
- `exact_gemm_thread_sanitizer`'s `the_sanitizer_reports_a_race_when_there_is_one`
  is flaky on a loaded machine: ThreadSanitizer sometimes does not report the
  test's deliberate race (eight threads writing one global after a barrier).
  Measured 2026-12-13: it failed once in a `cargo test` run while other jobs
  were running and 1 of 20 times beside 32 busy loops, and passed 4 of 4
  times otherwise (record `solver/check/prove_2026-12-13/`, Suites).
- `python/tests/test_exact_lora.py`'s `Recompiles`
  `test_padding_compiles_once_for_every_length` failed twice on 2026-12-22
  (torch 2.13.0 counted two compiled graphs where the test expects one): once in
  the `python/tests` suite and once in the file alone right after. It then
  passed 21 of 21 runs of the whole file, a run of five of its classes and 59
  of 59 runs alone, with cold and warm caches and 48 fixed hash seeds. The
  cause is unknown: neither failing run had `TORCH_LOGS=recompiles` set, which
  names the reason for a second graph (record
  `docs/verification/exact_pv_all_inputs_2026-12-22/`, Suites).

### Debugger

- A float kernel argument past float32's range raises `OverflowError` when
  launched on the GPU, and becomes inf under the CPU interpreter
  (`Y_INTERPRETER=1`), which converts it with numpy.
- The runtime has no
  debug information, by design; a breakpoint in a kernel the LLVM backend
  replaces with the packed GEMM is hit only on the fallback path.
- `ydb verify`: an invariant proof's listed assumptions are a superset; the
  default build substitutes the exact GEMM but writes no certificate (only
  `--emit-llvm` does); standing validation results are not re-run;
  `GlobalMemory<T>` resolves to `Unknown` in its messages (archive 2420).

### Performance, the proof programme and the translation validator

- Exact GEMM: no hybrid M-then-K split for short-M, short-K shapes (archive
  1515); about 30% of its ISA ceiling against OpenBLAS's ~63%, and nothing stops
  a caller asking for 32 threads on a 16-core part (archive 1566).
- A `/` or `%` by a literal in a kernel's own source (`a / 8` on `U32`)
  still reaches `ptxas` as a division by a register holding the literal
  (`mov.u32 %r13, 8; div.u32 %r15, %r10, %r13`). The pass that rewrites the
  emitter's own divisions by constants (2026-10-19) sees immediates only,
  so `ptxas` still divides these at run time with a reciprocal sequence.
  Performance, not correctness (`docs/benchmarks/const_div_2026-10-19/`).
- `ptxas` puts three dead `@!PT LDS RZ, [RZ]` before a `cp.async` that
  follows a `bar.sync`, and after nothing else probed. The F16 GEMM's K loop
  issues the next tile's copies after its barrier every K-tile: at 512^3 that
  is 48 dead loads a warp, 7.9% of the 311K instructions it executes
  (`docs/benchmarks/const_div_2026-10-19/probes/`). Every form of the copy
  probed gets them, from `ptxas` 12.8 and 13.4, on sm_80 to sm_89
  (`docs/benchmarks/smem_swizzle_2026-10-20/probes_dead_lds/`).
- The F16 GEMM's and the fused SwiGLU kernel's A and B tiles are swizzled
  since 2026-10-20 because the padded rows made every `cp.async` copy read
  1.5 times the L2 sectors it needs (`docs/benchmarks/smem_swizzle_2026-10-20/`).
  The FP8 GEMM (f32 inputs) copies raw f32 K-tiles into dense stages, and
  Nsight Compute puts its copies at the ideal 16 sectors an instruction at
  1024^3 and 4096^3 (`docs/benchmarks/retune_2026-10-20/fp8_sectors/`); the
  e4m3-input GEMM was written with a chunk swizzle. The int8 GEMM was not
  measured; since 2026-11-06 it copies with the e4m3 GEMM's chunk swizzle
  (see "int8 GEMM limits").
- The committed F16 GEMM tiles were re-tuned on 2026-10-20 after the
  swizzle, but not by the autotuner alone: `--autotune-force`, which times
  with B streamed from DRAM, picked tiles that were 0.4-0.9% slower than the
  current ones at 1024^3 and 4096^3 in both regimes, and 4 stages where an
  L2-resident sweep found 3 faster from 4096^3 up. The profile they are
  generated from takes the autotuner's tiles where they won in both, the
  sweep's at 4096^3-16384^3, and 1024^3's as it was
  (`docs/benchmarks/retune_2026-10-20/`). Those runs shared the GPU with
  Discord's GPU process; effects under 1% there are within its noise.
- The validator and proof-scope items in archive entries 587-2049 are research
  queue, not wrong answers: 923 of the 925 emitted `mma.sync` are floating point
  and carry no proof (counted before 2026-11-06, when the staged int8 GEMM
  took the committed artifacts' `s8` count from 2 to 32); the f16 GEMMs carry no exactness argument; validation is
  at `-O1`, not the shipped `-O3` (unroll matching); the multi-back-edge lift;
  `cvt.rn.f16.f32` unmodelled; `FMUL`/`FMIN` commutativity unassumed; the solver
  wall on carry chains (`bn254_fr_mul_fast`); `mutgate` covers 3 of 14
  harnesses; `barregion.muls` counts no division. Their counts were not
  re-measured here; the current state is in
  [the validator documentation](ptxas_translation_validation.md) and Codex's
  2026-10-08 review.
- `python3 tools/ptxas_tval/docgate.py` reports 15 figures in the validator
  documentation and the README that disagree with its measurement (checked
  2026-10-17 at `ff3526f`): the loop census's buckets and its
  `loopval`/`nestval` split; the multi-back-edge kernels (33 of 48 published,
  29 measured) and liftgap's levels (115 published; 95 measured on 5e391da,
  87 since the fused SwiGLU kernel's 64x64 tile took two loop levels from
  each of its four kernels, and 84 since the F16 GEMM tiles were re-tuned,
  both 2026-10-20); the
  unroll
  census (24 `MATCHED` and 18 `REFUSED` published, 27 and 15 measured); and the
  `-O1` and `-O3` frontier censuses, stamped on an older tree
  (`python3 frontier.py`, minutes, restamps them). The F16 GEMM K-loop change
  moved the unroll census to 25 and 17: `ptxas` now unrolls the whole K loop
  of `gemm_f16_512` and `gemm_f16_bias_relu_512`, and `unroll.py` refuses a
  PTX loop it cannot pair with a SASS one. The FP8 GEMM's float32
  accumulation (2026-10-18) moved it to 26 `MATCHED`, and its "no loop"
  bucket from the 21 published to 20, the fourteenth figure: `ptxas` no
  longer unrolls the whole K loop of `gemm_fp8_256`. The paged decode
  attention KV loop (2026-10-18) added a fifteenth: the loop census's bucket
  for the SASS branch form `BRA.DIV ~URZ` (1 published) is now measured by no
  kernel, because `paged_decode_attention_128_32_8_16`, refused there before,
  is now refused as "PTX loop body has more than one branch" (6 measured
  before and 7 now, 2 published): the lazy rescale is a branch inside the
  loop. The kernel was refused before and is refused now. The unroll census
  and `gap.py` give the attention kernels the verdicts they gave before; the
  unroll census's reason now names an irreducible SASS nest of 3 levels
  rather than 2. The F16 GEMM's barrier between a K-tile's last two steps
  (2026-10-18) moves no gated figure, and `gap.py` gives every changed kernel
  the opcode gap it gave before, but `ptxas` now issues the copies of
  `gemm_f16_1024`, `gemm_f16_bias_relu_1024` and the four decode kernels as
  `LDGSTS.E.BYPASS.LTC128B.128`, so the validator documentation's opcode
  list for all 23 F16 GEMMs and its `gemm_f16_1024` row, which name
  `LDGSTS.E.BYPASS.128`, hold for 17 of them. The fused RMSNorm's unrolled groups
  (2026-10-19) take `rmsnorm_residual_4096` out of the loop census, and
  docgate reports 18. Three figures newly disagree: "48 kernels / 0
  validated" (47 measured), the loop census's bucket of 1 for "PTX loop
  cross-thread effect: st.shared.v4.f32" (measured by no kernel now), and
  liftgap's "SEQUENTIAL depth 1" (25 published, 24 measured). The unroll
  census's "no loop" figure (21 published) now matches. The figures that
  already disagreed move by one or two: nestval answers 29, the
  multi-back-edge kernels are 28 of 47, liftgap 28 kernels / 95 levels, and
  the unroll census 25 `MATCHED`. **docgate's own control fails too:**
  `perturbed_unroll('rmsnorm_residual_4096')` doubles that kernel's SASS loop
  body and expects `UNROLLED`, and the kernel has no loop left to double, so
  the control reads `None`. It needs another subject in
  `tools/ptxas_tval/docgate.py`; `naive_gemm_f32`, `gemm_f16_4096` and
  `gemm_f16_decode_m4` each read `UNROLLED` under the same perturbation
  (checked 2026-10-19 by calling `perturbed_unroll` on the rebuilt corpus).
- The RoPE kernels' launch guards and 64-bit row index (2026-10-19) move no
  gated figure: `build_corpus.sh`, `regress.sh`, `fpgate.py` and `unroll.py`
  give what they gave on 532338f, and docgate's 48 failures differ only in
  their tree stamps. They do widen the gap. `gap.py`'s first refusal for
  `rope_64/128/256` is now `trap` in PTX and `BPT.TRAP` in SASS, with 6 PTX
  and 15-16 SASS opcodes in its gap (were 4 and 10-11). `depth.py` counts
  25, 25 and 23 unknown ops on each side (were 16, 18 and 16 in PTX, 15, 17
  and 15 in SASS). So the validator documentation's "16-18 unknown PTX ops
  each" for these kernels (*A first-refusal census names one opcode*) no
  longer holds.

## Fixed

| Issue | Fix and regression gate |
| --- | --- |
| **Circuits: a variable was looked up by its name alone when its value was a constant**, in one table for the whole program, before the scopes. With `let v = 5` in the caller, `h(a)` of `fn h(v: I32) { return v + 1; }` was 6 for every `a`; a `let v = 9` in a called function changed the caller's `v`; `g(g(194))` gave the inner call's answer. The witness satisfied the constraints, so the wrong answer would prove. Found by random circuits whose functions share names. Found 2026-12-29 | The table is gone: a constant is a binding of its scope like any other. The 7 programs of this repository that compile to a circuit give the same `.r1cs` bytes as before. `tests/bugs_2026_12_29.rs` `functions_that_share_a_name_do_not_share_its_value`. |
| **Circuits: a comparison counted as checking a hint.** After `let ok: bool = c == a;`, `@zk_safe` took the `@hint` value `c` as verified, though nothing requires the comparison to be true: the prover chose the output. Found 2026-12-29 | `Z0042` refuses it. A circuit has no assertion yet, so no hint value can be checked (manual §27, status). `tests/bugs_2026_12_29.rs` `a_comparison_does_not_check_a_hint`. |
| Circuits: the bits of a value merged by an `if` and `a && b` in a condition had no witness; an `if` that changes two variables gave another wire order at each compile; `let mut acc: Field = 0;` was refused. Found 2026-12-29 | All work, and a program is one circuit. `!x` and `-x` are still refused in a circuit, now shown as written and not as the compiler's own tree. `tests/bugs_2026_12_29.rs` `circuits`. |
| A generic call beside a method call took the narrower type: `id(a + m.get(1))` with `a: I32` and an `I64` map cut the value to 32 bits. Copies of one generic function shared the array lengths of the last one checked, so an index of 6 into 4 elements passed. Found 2026-12-29 | The type is the whole operand's (manual 20.1), and each copy has its own positions. `tests/bugs_2026_12_29.rs` (2 tests). |
| `v[0].x = f(&mut v)` stored into the vector's old memory when `f` made it grow, and `&mut v[0].x` was accepted where `&mut v[0]` is refused. Found 2026-12-29 | The address is taken after the value; the reference is refused. `tests/bugs_2026_12_29.rs` (2 tests). |
| Strict code could make a null handle, and crash on it: `let v: Vec<I32> = {};`, the same for a map, a reference, a function value or a struct holding a reference, and a function returning one that ends without `return`. It could also return a reference to its own local, or store one in the caller's struct. Found 2026-12-29 | Each is refused by name (`src/type_checker/live_values.rs`). `tests/bugs_2026_12_29.rs` `an_empty_literal_is_no_handle_and_no_reference`, `a_reference_to_a_local_stays_in_its_function`. |
| `ystr_eq_cstr(s, "ab")` was false for every `s` in a native program and right in the JIT: a literal reaches the C runtime as a string handle, which it read as text. Found 2026-12-29 | The runtime takes a handle, a `&String` or a C text. `tests/bugs_2026_12_29.rs` `texts_compare_by_what_they_say`. |
| `==` of two `String`s or two vectors compared addresses, and `==` of two enum values the variants alone (`E::A(3) == E::A(4)` was true); a `match` on a `String` never took a text's arm; a `match` cut its literals to the value's type, so a `U8` of 44 took the arm `300`. `==` of structs or arrays, and patterns of another type, were invalid IR. Found 2026-12-29 | Refused by name (`src/type_checker/equality.rs`). What `==` of two `String`s should mean is open. `-4 =>` and `'a' =>` are patterns now. `tests/bugs_2026_12_29.rs` `texts_compare_by_what_they_say`, `a_match_compares_whole_values`. |
| `yfile_read_to_string` crashed on a directory and on a pipe, read a `/proc` file as empty and stopped at a 0 byte (native; the JIT was right); `str_to_i64("12abc")` was 12 natively and 0 in the JIT. Found 2026-12-29 | The file is read to its end; both read the number a text starts with. `tests/bugs_2026_12_29.rs` `files_and_numbers_are_read_alike_natively_and_in_the_jit`. |
| `const N: I32 = 4;` outside a function was read and checked, and no backend had a value for it: a function that used `N` ended in clang's "use of undefined value", and kernels and circuits refused the name. Found 2026-12-29 | Each body that names a constant gets it as its first statement (`src/constants.rs`), on every backend. Assigning to one is refused, and so is a value that is not made of literals, operators and other constants. An array length, a parameter's `@bounds` and a `@static_assert` do not read constants yet, and `@reproducible` code refuses them by name, as before. `tests/bugs_2026_12_29.rs` `a_constant_has_its_value_everywhere`. |
| `ypm test` compiled the files in `tests/` and never ran them, so a test whose `main` returned 1 passed; it also left the programs in `tests/` and gave the tests no path to `src/` or to the dependencies. Found 2026-12-29 | It runs each (`target/tests/`), and one passes if it exits with 0. `tests/bugs_2026_12_29.rs` `ypm_test_runs_the_tests`. |
| `import lib::a;`, the manual's form, was a syntax error (`import lib.a;` worked). Seven syntax errors ("Expected param name") gave no line. `f({})` with a struct or array parameter, `return {};` of a struct, `mk().a[1]` and `h.r.a` through a reference field were invalid IR. Found 2026-12-29 | All fixed. `tests/bugs_2026_12_29.rs`. |
| `fn id<T>(x: T) -> T` was a syntax error ("Expected '(' but found Lt"), though manual §4 said that structs, `impl` blocks and functions were generic and the compiler monomorphised them | Generic functions, by monomorphisation (`src/generics.rs`): before anything else reads the program, one copy for each list of types a function is called with, which every backend compiles as a plain function; the types come from the arguments or are written (`id<I64>(5)`), a bare number does not fix one. Generic structs, enums and `impl` blocks are refused by name, and §4 says what exists. Manual §4; `tests/generics.rs` (10 tests: the same text natively, in the JIT, through `--emit-cpu` and rustc and in a kernel on the GPU; the same `.r1cs` bytes as the plain program, with `--features zk`; 23 refusals with their lines, each also in the JIT; the C API and the JIT's API; every backend refuses a program that was not expanded). All 23 planted bugs fail a test |
| Functions could not be passed: a function's name was not a value and `fn(I32) -> I32` was not a type | Function values (manual §4.7): a parameter, `let` or result of a function type, holding numbers and `bool`; a call through one is an indirect call (`call i32 %f(...)` in LLVM IR, an `unsafe fn` pointer in `--emit-cpu`'s Rust). Kernel code, `@reproducible` functions, `--emit-native` and `--target=r1cs` refuse them by name, as do function types inside other types, comparisons, and generic functions, built-ins and kernels used as values. `tests/function_values.rs` (6 tests, one of them with `--features zk`: one program natively, in the JIT and through `--emit-cpu` and rustc, compared with what Rust prints for the same calls; 18 refusals with their lines, each also in the JIT, and 5 places a function type may not be; kernels and `@reproducible` code; `--emit-native`; the JIT's API; r1cs with `--features zk`), and a Python test of the JIT's API. All 40 planted bugs fail a test; 6 survived the first version of the tests (one was a broken mutant), and one of the tests added for them showed a needed fix (a parameter named like a function hid it for the call's type too: `let v = 0.1 + scale(x);` had been refused). One is caught only by the IR's text: a function with no result called as one returning `i32` prints the same on x86-64 |
| The standard library had no map; the manual's §8 named none | `HashMap<K, V>` (manual 8.3): K an integer type, V a number, `bool` or a struct a `Vec` holds; `insert`, `get` (a missing key stops the program with its line), `get_or`, `contains`, `remove`, `len`, `keys`, `clear`, `free`; open addressing in LLVM IR helpers; `&m`, `&mut m` and generic functions over maps; the prover reads a map by its types. Other types, indexing, a one-type `HashMap<K>` and wrong arguments are refused by name, as is a map in kernel code, `--emit-cpu`, `--emit-native` and `--target=r1cs`. `tests/hash_map.rs` (7 tests, one with `--features zk`: four random programs of up to 200,000 steps print what Rust's `HashMap` gives, natively and in the JIT; the order of `keys()`; 17 refusals with their lines, each also in the JIT; the prover; the other backends). All 42 planted bugs fail a test; one survived the first tests (a generic function given a whole map, `fn size<M>(m: &M)`, which no test called; one does now). Not planted: changes that only slow the table (a constant hash) or change nothing a program can see, and changes that make a probe loop forever (a test would hang, not fail) |
| A struct with a `Vec` field compiled, and `h.v.push(3)` crashed (a segmentation fault): the field's memory starts as zeros, which is no vector. Found 2026-12-26 while adding maps | A `Vec` or `HashMap` field is refused by name. `tests/hash_map.rs` `wrong_uses_are_refused_by_name`. |
| `Vec<T>` held numbers and `bool` only: a vector of structs was refused | `Vec<P>` of a struct whose fields are numbers, `bool` or such structs (manual 8.3): `push`, `pop`, `v[i]` (a copy), `v[i] = p`, `v[i].f = x`, `v[i].inner.f += x`, `&Vec<P>` and `&mut Vec<P>` parameters, generic functions over `&Vec<T>`, the index check. Other element types are refused by name with the reason, in a `let`, a parameter or a result; kernel code, `--emit-cpu`, `--emit-native` and `--target=r1cs` refuse a `Vec` by name (the circuit target used to say only "Invalid function call in circuit"). `tests/vec_structs.rs` (8 tests, one with `--features zk`: a 40-byte struct pushed 1,000 times prints the same natively, in the JIT and in Rust doing the same steps; 19 refusals with their lines, each also in the JIT; the index check; the prover; the other backends; the LLVM backend called alone). Of 31 planted bugs, 2 survived the first tests: one because no test ran the LLVM backend without the type checker before it (a test does now), and one changed a line that never mattered (a `>>` split where a generic call's arguments close: the inner type has split it already), which is back to what it was. With that test, all 30 that still apply fail a test |
| `p.z = 4`, for a struct `P` with no field `z`, compiled and stored 4 into `P`'s first field (in any struct, through a vector element too, where it wrote an `i32` into a `U8` field). Found 2026-12-25 while testing vectors of structs | Refused: "struct `P` has no field `z`". `tests/vec_structs.rs` `wrong_uses_are_refused_by_name` (3 cases). |
| A type whose generic arguments end in `>>` did not parse: `fn f(v: &Vec<Vec<I32>>)` was "Expected '>' but found GtGt", and `id<Vec<I32>>(w)` was read as comparisons ("Undefined variable `id`"). Found 2026-12-25 | The parser splits `>>` into two `>` where a type's arguments close, and puts it back when it backtracks, so `x < y >> 1` is still a shift. `tests/vec_structs.rs` `shift_right_still_shifts_where_nested_generics_close`. |
| `solver/cdcl.ysu` read a lone `-` as the number 0 and `1-2` as two numbers, and answered formulas that `lrat_check` refuses as malformed. Found 2026-12-25 | A number must have digits and end at a blank; the formula is refused otherwise. `tests/cdcl.rs` `malformed_formulas_are_refused` (two new cases). |
| With Cargo 1.100, 105 tests in 20 files failed with "run Y: No such file or directory": they looked for the compiler beside a folder called `deps`, and test programs are elsewhere now | They use `env!("CARGO_BIN_EXE_Y")`, as the other test files did. |
| `for i in 0..n - 1`, `0..v.len()`, `0..s.n` and `-3..3` were syntax errors, though the manual's grammar has an expression on both sides of `..`. Found 2026-12-25 | The header reads an expression. An `@invariant` over a bound the verifier does not model, such as a field, is still refused by the verifier. `tests/for_headers_take_expressions.rs` (2 tests, both fail without the change). |
| `*p` of a whole array or vector gave a wrong value: `*p = *q` over `[I32; 2]` copied one element, `(*v).len()` was 0 for a vector of one, and other uses made IR clang refuses. Found 2026-12-25 | The LLVM backend refuses it and says what to write (`p[i]`, `v.len()`, a loop for a copy). Supporting the copy would need the array's length kept behind a reference. `tests/whole_values_through_a_reference.rs` (2 tests, 1 fails without the change). |
| A loop that built structs or enums ran out of stack: the LLVM backend wrote each temporary's `alloca` in the loop's body, so `t = s` on a 328-byte struct ended in a segmentation fault after about 25,000 iterations, at `-O2` too. Found 2026-12-25 | The temporaries' slots go into the function's entry block, as `let`s already did. `tests/loop_temporaries_do_not_grow_the_stack.rs` crashes without the change. |
| A `U16` of 65535 put in an `I64` field by a struct literal read back as -1: the LLVM backend sign-extended it (`s.f = x` was right). Found 2026-12-25 by random programs run against an interpreter written from the manual | The literal widens by the value's signedness (`emit_coerce_from`). `tests/struct_literal_widening.rs`. |
| A struct literal was not compared with its struct: an unknown field was stored in the first one, a missing one was never written and read back as whatever was there, a field given twice and a `true` or `1.5` for an `I32` passed, all in strict code. Found 2026-12-25 | Refused by name: an unknown field, a field given twice, a missing field, a value of the wrong type. A literal naming a struct that does not exist is still not refused. `tests/struct_literals_match_their_struct.rs` (2 tests, 1 fails without the change). |
| `&mut y` with `y: I32` was accepted for `p: &mut I64`: the callee wrote 8 bytes over 4, which at `-O0` overwrote the variable beside `y` and at `-O2` dropped the store. Found 2026-12-25 | Behind a reference two different scalar types are not compatible ("argument 1 mismatch"). `tests/reference_scalars_keep_their_width.rs` (3 tests; 2 fail without the change, the third holds what must keep compiling). |
| In a loop, a variable changed only through `&mut i` kept its range from before the loop, so an index by it was "proved" and wrote past the array with no check in `@unsafe` code; and `i = 100` passed for a `@bounds(0, 3)` variable in strict code, because dropping the range dropped the declared bounds with it. Found 2026-12-25 | A body or condition that takes a reference forgets every range the reference can reach; the declared bounds stay on the symbol and a value of known range is compared with them. A value of unknown range (`acc += 3`) still passes in a loop, so there the declared range is not proved; no index proof rests on it. `tests/loops_forget_what_a_reference_changes.rs` (3 tests, all fail without the change). |
| A fact the checker proved was keyed by line and column with no file, so an expression of an imported file at the line and column of one in the main file shared its entry: an `@unsafe` library's index lost its run-time check, and a strict program's `@bounds` check compared with the other file's range and let `v[4]` of a 4-element array be written. Found 2026-12-25 | An imported file's tokens carry the file's number in the high bits of the column (`lexer::mark_file`), masked wherever a column is shown. `tests/imported_positions_are_their_own.rs` (3 tests, all fail without the change). |
| No float function took a float: `sqrt`, `exp`, `log`, `sin`, `cos` and `pow` accepted only an `Interval`, `fma` did not exist, and `math_sqrt` and `sqrtf` refused an `F64` ("Type mismatch"), so a program could not take the square root of an `F64` | `sqrt`, `fma`, `exp`, `log`, `sin`, `cos` and `pow` on `F32` and `F64` in every backend that has floats (LLVM, `--jit`, PTX, `--emit-cpu`), each result the exact one rounded once, so the CPU and the GPU give the same bits; allowed in `@reproducible` code, whose read-back accepts `fma` only where the program wrote it. `sqrt` and `fma` are the machine's instructions; the other five are Y functions that use integers only (`src/stdlib/math.ysu`): a 128-bit path with a derived error bound, 320 bits where that does not decide (about 1 call in 300,000), and a stop where that does not either. Wrong calls are refused by name, with a line (an `F32` beside an `F64`, an integer literal, an `F16`, arithmetic on literals alone); `--emit-native` and `--target=r1cs` refuse all of them. Manual 8.5; `tests/float_math.rs` (8,429 results from mpmath, in three native builds, the JIT, the printed Rust and the GPU; 52 of the arguments are ones the 128-bit path alone rounds wrongly; the stop itself, natively and on the GPU), `python/tests/test_float_math_tables.py` (the constants and the bounds), record `docs/verification/float_math_2026-12-24/` (every `F32` argument on the CPU and the GPU, 1.04 billion `F64` calls against MPFR). Of 57 planted bugs 56 fail a test; the other changes no text that can be printed |
| No program could print a float (`print_float` was unknown, and only `print_int`, `print` and `println` existed) | `print_f64` and `print_f32` print the shortest digits that read back as the same number, exactly the text of Rust's `{}`, in every backend that prints, a kernel included (one `vprintf` a call); an argument of another type is refused with a hint. Manual 8.6; `tests/print_floats.rs` (3,000 values of each type against Rust natively, through `--emit-cpu` and, 1,200 of each, on the GPU; the texts of 1,000 threads come out whole), the record (all 2^32 `F32` values and 522 million `F64` values against Rust) |
| **Wrong answer:** a kernel that calls a function of the program named like a built-in got the built-in: with `fn popcount_u32(x: U32) -> U32 { return x + 1000; }` a kernel's `popcount_u32(3)` was 2, where the host backends gave 1003 (a `@reproducible` function of the name was called, as it should be) | A kernel can call only `@reproducible` and `@error_bound` functions; a call of any other function of the program is refused by name and line, whatever its name. `tests/float_math.rs` (`a_kernel_calls_the_program_s_own_function_or_refuses`: five names refused, and the same functions marked `@reproducible` give their own results on the GPU) |
| `--emit-cpu` rounded some `F32` literals differently from every other backend: `let x: F32 = 1.0000000596046448;` was 1.0000001 in the printed Rust, which rounds the text once, and 1 elsewhere, where the literal is its nearest `F64` and that is rounded to `F32` | Where the two differ the printed Rust holds all the digits of the `F64`. `tests/print_floats.rs` (two such literals) |
| A literal in front of longer arithmetic was an `F32` unless something said otherwise: with `x` an `F64`, `let v = 1.0 + x * x;` and `(1.0 + x * x) as F64` were refused ("expected F32, got F64"), while `1.0 + x` was accepted | The literal takes the type of the first float the arithmetic beside it names. In a float function or print of a kernel's buffer element (`exp(-0.5 * A[i])`), whose type only the backend knows, the backend decides. `tests/float_math.rs` (seven expressions in both types, natively and on the GPU, give the bits of the same expression with every literal bound to a typed `let`; a wrong element type and a wrong result type stay refused) |
| In a kernel, `let i: I32 = thread_idx_x();` left `i` without a recorded type, so `i as F64` was refused | The `let`'s type is recorded, with the same instructions. `tests/print_floats.rs` (`texts_of_many_threads_come_out_whole` casts such an `i`) |
| GPU code had no arrays: the PTX backend had no local storage and refused every array `let` by name, and `@reproducible` code refused arrays on every backend, so a search that keeps a small table per thread (`tools/golay/golay_elim.ysu`, Gaussian elimination over GF(2) in two `[U64; 64]`) ran on the CPU only | A kernel, or a `@reproducible` function inlined into one, holds arrays of `I32`, `U32`, `I64` or `U64` of a literal length from 1 to 4096 in the thread's own `.local` memory, every element zeroed where the `let` runs; `@reproducible` functions take `&[T; N]` and `&mut [T; N]` parameters (inlined, they name the caller's array); every index is checked and one outside the array stops the program (`Y: line L: index I of `a` is outside 0 to N-1`, CUDA_ERROR_ASSERT), as the host stops; the PTX read-back of `@reproducible` code accepts local loads and stores, the LLVM one the `memset` that zeroes an array. Other element types and lengths, other starts, an array used as a value or assigned whole, a store through `&`, and an array or its element given to a memory built-in are refused by name. Manual 20.6 and 20.12; `tests/gpu_local_arrays.rs` (eight `@reproducible` functions and a kernel's own array against a Rust model on 512 words, on the GPU, one in a `@reproducible` kernel, and through `--emit-llvm` at -O0 and -O2; the emitted code that zeroes an array run by a small interpreter at nine sizes, each byte written once and none outside; an index outside its array stops on the GPU and the host; 17 refusals, each beside a control), `tests/ptx_expression_coverage.rs` (`an_aggregate_zero_initialiser_is_refused_by_name`: an `[I32; 5]` is zeroed word by word, an `[F32; 5]` and a struct are refused), `tests/reproducible.rs` (local loads and stores pass the read-back, shared ones do not). Of 19 planted bugs 17 fail these tests; one emits the same code (a signed index widened to `U64` is sign-extended either way, by Y's rule) and one no program reaches (a scalar `let` hiding an array of its name: the compiler renames a shadowing name first) |
| A `break` outside a loop crashed the compiler: the checker let it through and the LLVM backend panicked ("'break' statement outside of loop", exit 101, no output); the PTX backend refused it and `--emit-cpu` printed it for rustc to refuse | The checker refuses it by line ("`break` outside a loop."). Found 2026-12-24 checking that an inlined function's `break` cannot reach its caller's loop. `tests/ptx_break_and_not.rs` `a_break_outside_a_loop_is_refused` (three programs, three backends, exit 1 and no panic, with a control). |
| `!` of a number gave different answers on different backends: the LLVM backend flipped bit 0 (`xor 1`), `--emit-cpu` printed Rust's `!`, which flips every bit, so `!x` of 6 was 7 natively and -7 in the emitted Rust; the checker accepted it though the manual (22) calls `!` logical NOT | The checker refuses `!` of an integer or a float by name ("`!` is logical NOT and takes a `Bool`"); Y has no bitwise NOT (write `x ^ m`). Found 2026-12-24 while lowering `!` in PTX. `tests/ptx_break_and_not.rs` `not_of_a_number_is_refused_on_every_backend` (LLVM, PTX and `--emit-cpu`, with a control). |
| GPU code had no `!`, no `break` and no population count: the PTX backend refused `!` and `break` by name though manual 20.12 listed both for `@reproducible` code, and a popcount written as the usual bit trick was inlined as about 94 PTX lines with a 64-bit multiply (Golay record `docs/verification/golay_rebuild_2026-12-23/`) | Since 2026-12-24: `break` branches to the innermost loop's exit label, and the threads that take it count as leaving the loop at iterations of their own (`src/uniformity.rs`: what the loop assigns can differ afterwards, and its later iterations are divergent, so a barrier or shuffle there is refused); `!b` is `setp.eq.u32` and `selp`; `popcount_u32` / `popcount_u64` are built-ins on every backend that lowers built-ins (`popc.b32` / `popc.b64`, `llvm.ctpop`, Rust's `count_ones`; `--emit-native` refuses them by name). A `for` counter in a kernel is now recorded as `I32`, so `i as I64` is no longer refused. `tests/popcount.rs`, `tests/ptx_break_and_not.rs`, the unit tests in `src/uniformity.rs`; manual 20.4 and 20.12. |
| The LLVM backend let a program's own function named like a C library function (`sin`, `exp`, `pow`, ...) be taken for the library's: from `-O1` LLVM folded a call with a constant argument to the library's value, so `fn sin(x: F64) -> F64 { return x + 1.0; }` gave `sin(2.0)` = 0.909 and the program exited 0 instead of 3. Found 2026-12-20 while adding interval functions, reproduced with 0530a4a's compiler, older than that | Every call of a function the program defines is written `nobuiltin` (`OWN_CALL` and `own_call` in `src/llvm_emitter.rs`). On the call, not the definition: `nobuiltin` on a definition also stops LLVM from inferring its attributes, which changed the `-O2` object code of 348 of 366 tracked programs; on the calls the objects of all 366 are the same at `-O0` and `-O2`. `tests/interval_functions.rs` `a_programs_own_sin_and_series_are_its_own` builds a program with its own `sin`, `exp` and `series` at `-O0` to `-O3` and under `--jit` and expects its own answers (it fails without `nobuiltin`). Record `solver/check/interval_functions_2026-12-20/` |
| The kernel barrier check did not follow a `GlobalMemory<T>` or `SharedMemory<T>` value or a `SharedMemory::alloc` result, so no race on one was reported; it walked a kernel once from top to bottom, so in a loop the accesses after its barrier were not compared with the next pass's before it, and a barrier on one side of an `if` ordered both sides; it took only `store` and `shared_store_v4` as writes (`store_v4`, `GlobalMemory::store_v4`, the block-pointer stores, `cp_async`'s destination, atomics and `x[i] += v` were reads or nothing); and it called a barrier after reads "redundant" although it orders them before the writes after it. Found 2026-12-20; 7b96d76's compiler does the same | `src/type_checker/coherence.rs` replaces the walk: the open accesses since the last barrier on some path reach each point, branches are joined, loops run to a fixed point (a kernel whose loops do not settle in 64 passes is refused), `break` and `return` are followed, the new buffers are followed by name, copy and offset (one chosen by a branch is either), and the pairs of one region (every read and write of an in-place update) give one message naming one pair and how many more. A race on a newly followed buffer is a warning; on a typed parameter it is refused as before. A barrier is called redundant only when no write is open at it and, without it, nothing before it meets anything after it. `tests/barrier_check_follows_buffers.rs` (17, each beside a twin the check stays quiet on), all failing with 0486ebb's code; of the 561 tracked programs 14 changed and no exit code did: warnings in 12 (three of them probes of these bugs) and the LLVM output of the two backend probes below (record `solver/check/barrier_check_2026-12-20/`) |
| The LLVM backend wrote IR clang refused for an enum's `tag` (`e.tag` of an enum with no payload, a `getelementptr` into `%E`, a type never defined), a field of a struct literal or of a call's result (`P { lo: 9, hi: 2 }.lo`, `mk().lo`, taking the address of a value that has none) and a field of a call returning a reference (`mkr(&p).lo`, loaded once more); the type checker accepted them. Found 2026-12-20; 7b96d76's compiler does the same | An enum with no payload is its `i32` tag; a field of a value in no variable is read with `extractvalue`; a call returning a reference is the address; an enum payload read from a value is refused by name (bind it to a `let`). `tests/llvm_fields_of_values.rs` (15 forms natively at -O0 and -O2 and under `--jit`, against values worked out by hand; the refusal and its `let` twin), and `tests/checker_types_operations_by_the_rule.rs` now runs `f64_from_bits(e.tag + w)` and a literal's field |
| `--emit-cpu` emitted a plausible Rust function for a GPU kernel while dropping the grid and mislowering `GlobalMemory<T>` reads and stores | It refuses any `kernel` item by name before printing or writing output, and so does the C API's `y_interpret_kernel`, which runs the same emitter; host `fn` items still emit Rust. `tests/cpu_emitter_kernel_refusal.rs` checks the refusal, missing artifact, and a compiling host-only control; `tests/cpu_emitter_output_compiles.rs` and `tests/emit_cpu_claims_no_simd.rs` now count host-only blobs rather than empty kernel shells. Six tests that sent a kernel to `--emit-cpu` (`tests/ptx_bf16.rs`, `tests/ptx_e4m3.rs`, `tests/ptx_builtin_arity.rs`, `tests/zero_drift_grid_sum.rs`, `tests/zero_drift_scatter.rs`, `tests/test_high_priority_features.rs`) expect this refusal, and the first five also send the same form in a host `fn`, which keeps its own refusal (BF16 and E4M3 buffers, `store`, the `drift_` calls). Record `solver/check/checker_fixes_2026-12-20/`. |
| The kernel barrier check could not see `shared_store_v4` / `shared_load_v4` accesses through the `U64` returned by `shared_alloc_u32`: it reported no race on such a buffer and called a needed barrier after its stores "redundant" (both of `tests/exact_decode_attention.ysu`'s, a warning printed since before 2026-11-11) | It follows each allocation through copies, branches and loops (a handle that differs between paths may be any buffer) and warns of a read and a write of one such buffer between two barriers, naming both lines; it does not refuse, because it checks per buffer and the fused NTT kernels rewrite their own words in place (a first version refused them). It chooses the write to report in a fixed order, the same buffer first, where it took whichever the map gave first. It also reads the value of a three-argument `store(p, i, v)`, which it skipped for every buffer: `store(Y, t, load(X, 63 - t))` after a store to `X` was not reported, while the same race written with a `let` was refused. `tests/shared_memory_coherence.rs` (a race, a barrier, a copy, an offset, two buffers, an `if`, a `for` and a `while`, the in-place update, one line, a shadowing `let`, a read inside a stored value, two typed races still refused, the four NTT kernels compiled to PTX); `tests/shared_memory_surface.rs` checks that the false "redundant" warning is gone. The four lost "redundant" warnings and the NTT warnings are the only changes in the 545 tracked programs' outputs (record `solver/check/checker_fixes_2026-12-20/`) |
| From f61383b (2026-12-16), no kernel that can stop assembled for a card older than sm_80: the stops are `.noreturn` functions, which ptxas takes from PTX ISA 6.4 on, and sm_70 and sm_75 declared 6.3, sm_60 to sm_72 less ("Feature '.noreturn' requires PTX ISA .version 6.4 or later"). Of the 532 tracked programs, 8 kernels failed at sm_75 (a T4 or an RTX 20xx) and at sm_61 (a GTX 10xx): exact decode attention (`tests/` and the copy in `python/y_lang/exact/`), five NTT kernels and `tests/ptx_integer_ops.ysu` | A module that can stop declares at least 6.4; one that cannot keeps its card's floor (`tests/ptx_target_features.rs`, `a_kernel_that_can_stop_assembles_on_every_old_target`, which also checks that the same module fails at 6.3 on `.noreturn`). With the fix the 8 assemble at both, and the other 65 kernels at sm_75 and 63 at sm_61 keep their version (record `solver/check/reproducible_2026-12-16/`, `raw/arch/`) |
| A float `!=` in a PTX kernel was `setp.ne`, which is false when either side is a NaN, so `x != x` was false for a NaN on the GPU and true on the CPU. A float function that ended without `return` gave clang `ret float 0`, which clang refused ("integer/byte constant must have integer/byte type") | `!=` on floats is `setp.neu` in every kernel (`tests/reproducible.rs`, `a_float_not_equal_is_true_for_a_nan_on_the_gpu_as_on_the_cpu`); the missing return is `ret float 0.0` (`a_function_that_ends_without_return_gives_0_everywhere`). No tracked program used either (the 532-program sweep of record `solver/check/reproducible_2026-12-16/` found no change) |
| A debug build of the compiler stopped on `x | y` or `x ^ y` when an operand's proved bound reached 2^62 ("attempt to subtract with overflow" in `eval_interval`, since 2026-11-05); a release build wrapped to the right value, so no release answer was wrong. The CPU interpreter of PTX refused every kernel that can stop or print | The mask of every bit up to the operand's top bit is computed without overflow (`tests/bitwise_index_bounds.rs`, which a debug build failed; found by running the cross-backend differential as a debug build: 6 of 2,000 programs). The interpreter models `.param` calls, `vprintf` and `__assertfail`; `python/y_lang/tests/test_interpreter.py` compares what it prints and where it stops with the GPU (manual 34.4). Record `solver/check/integer_stops_2026-12-15/` |
| Integer arithmetic and its stops differed between backends. PTX, `--emit-cpu` and `--emit-native` did not stop on a divisor of 0, `MIN / -1` or a shift amount outside the width: on the GPU `7 / 0` printed -1, `MIN / -1` MIN, `MIN % -1` 0 and `1 << 32` 0; `--emit-cpu`'s Rust panicked (exit 101) or masked the amount; `--emit-native` died of SIGFPE and masked shift amounts to 5 bits. PTX also converted mixed operands its own way (`U32 + I64` divided as unsigned, `I64 < U32` compared unsigned, `-3000000000` was 1294967296), ran both sides of `&&` and `||`, and computed 8- and 16-bit kernel parameters in 32 bits with no wrap. `--emit-cpu` computed `I8 + 1` in `i8` (127 + 1 printed -128); its Rust did not build when `main` returned an integer (995 of 1,000 random programs), and rustc refused it for unary minus of an unsigned value, a literal outside `i32` and overflow it could see. The type checker typed `print_int`'s argument from its context and refused 5 of 1,000 random programs that are valid under the rule | One rule, `src/int_rules.rs`, followed by every backend (manual 20.1). PTX converts both operands to the rule's type and tests each division and shift that can stop, branching to a `.noreturn` stop that prints the line with `vprintf` and calls `__assertfail` (CUDA_ERROR_ASSERT, 710); `&&` and `||` branch around a right side that can stop or read memory; 8- and 16-bit kernel parameters are refused by name; a kernel can `print_int` and `println`. `--emit-cpu` writes `wrapping_*` in the rule's type, typed literals and `y_stop` blocks, and a Rust `fn main` around `__y_main`. `--emit-native` jumps to stubs that write the line and exit 1. The checker types `print_int`'s argument by the rule. `tests/integer_stops_every_backend.rs`: 53 cases natively, under `--jit` and through `--emit-cpu`, 41 also on the GPU in a child process, each stop next to a twin that does not stop; 18 `--emit-native` cases; the refusal; `print_int`'s typing; kernel printing. HEAD's compiler fails all five tests. `tests/proof_fuzz.rs` (`every_backend_prints_and_stops_alike`): on 10,000 random programs every backend printed the same bytes and stopped at the same line, where on 1,000 HEAD's compiler differed on 995 (`--emit-cpu`) and a build with the new printing but the old arithmetic on 970 (`--emit-cpu`) and 239 of 498 (GPU). Of 63 deliberate breaks, 62 are caught; the one miss changes no output (explained in the record). Record `solver/check/integer_stops_2026-12-15/` |
| An integer divisor of 0, the least value of a signed type divided by -1 (`/`, `%` and `/=`, at every width) and a shift by an amount outside 0 to the width - 1 were not checked on the LLVM backend or the JIT. Each is undefined in LLVM, and the program went on with whatever the optimizer left and exited 0, in strict code too: `7 / d` with `d = 0` printed 4194304 in one program, 3 in another, and under `--jit` a 14-digit number that changed from run to run; `7 << s` with `s = 33` printed 1105199008 in one run and other numbers in others. No proof used these cases: z3 requires a divisor other than 0 and not MIN / -1, and a shift amount that can reach the width gives no range | Each such operator stops the program with its line (`emit_int_op_guard`): `Y: line N: division by zero`, `Y: line N: -2147483648 / -1 does not fit in 32 bits`, `Y: line N: shift amount 33 is outside 0 to 31`. A literal divisor other than 0 and a literal amount inside the width are not checked; LLVM removes the other checks where it can show they never fail (`a / (k \| 1)` keeps only the MIN / -1 check, `a >> (k & 31)` none; the solver's `cdcl` builds to the same bytes as before). `tests/llvm_arith_checks.rs`: 13 cases in strict and `@unsafe` code, `I16` to `I64` and `U8` to `U32`, natively and under `--jit`, each next to the same operation on defined values; all four tests fail on the old compiler. `tests/proof_fuzz.rs` makes one divisor or shift amount in ten any value: on 2,000 programs the old compiler gave 97 differences between a program and its twin, the new one none, and none on 20,000 more (2,564 calls stopped at a division by 0 and 4,801 at a shift amount, P and its twin at the same line). Record `solver/check/arith_checks_2026-12-12/` |
| An 8- or 16-bit array index went into `getelementptr` unwidened on the LLVM backend and the JIT, and LLVM reads an `i8` index as signed: `a[x]` with `x: U8 = 200` into 256 elements read element -56 in strict code, where the index is proved in bounds and has no check (it printed 4194304 for a 7); where the index was checked, the check compared an `i8` as an `i64` and clang refused the program | The index is widened to 64 bits by its own signedness before the check and the address. `tests/llvm_operand_widths.rs` (`a_narrow_index_is_widened_by_its_signedness`): `U8` 200 and 255 and `U16` 40000, proved, read their elements natively and under `--jit`; checked, they read them and an `I16` -3 stops at index -3. Found 2026-12-11 by `tests/proof_fuzz.rs` |
| An unsigned operand beside an integer literal of a wider type was computed in the literal's type on the LLVM backend and the JIT, though the type checker, z3 (`smt_operand_types`) and `--emit-cpu` take the pair in the unsigned type: `one + 4294967295` with `one: U32 = 1` was 4294967296, and `y + 1` with `y: U8 = 255` was 256, wherever they were not stored straight into their type - printed, compared (`== 0` false), cast to `I64`, or used as an array or vector index (`v[(p ^ 0) * p]` with `p: U8 = 127` stopped at index 16129, not 1) | A literal that fits the unsigned type (`U8`, `U16`, `U32`) is that operand's: the operator computes in that type, unsigned, and wraps there (`unsigned_beside_literal`); PTX already did for `U32`. A shift keeps the wider type (`y << 8` would be poison in 8 bits), as does a literal outside the type. `tests/llvm_operand_widths.rs` (`a_u32_beside_a_wide_literal_wraps_at_32_bits`, `a_narrow_unsigned_beside_a_literal_wraps_in_its_type`), natively and under `--jit`, next to an `I64` and an `I8` beside a literal, a literal outside `U8` and a shift, unchanged. Found 2026-12-11 by `tests/proof_fuzz.rs` |
| `i as I64` of a `for` loop's variable was refused by the LLVM backend ("cannot name the type of the operand"): it did not record the variable's Y type, which `as` reads | It records `I32`. `tests/llvm_operand_widths.rs` (`a_loop_variable_can_be_cast`), with a loop from -2 so the variable is read as signed. Found 2026-12-11 by `tests/proof_fuzz.rs` |
| A `U32` array index that stopped the program (LLVM backend, JIT) was named as signed: `a[u]` with `u = 3000000000` said "index -1294967296", where the same index into a vector said 3000000000. The check itself was right (an unsigned comparison) | The message extends a 32-bit index by its own signedness. `tests/llvm_operand_widths.rs` (`a_u32_index_that_stops_is_named_unsigned`), next to an `I32` of -1, still named -1. Found 2026-12-11 by `tests/proof_fuzz.rs` (a twin stopping at -2147483648 where its program stopped at 2147483648) |
| A `for` loop's variable was given the range `start..end - 1` of its header values as written, which holds only for a positive step that does not wrap and values inside `I32`; an index proved from it lost its run-time check, and its fact said proved. Four ways it failed, each a read outside the array with no check: `@unsafe` code with `step k` and `k = -1` (an array and a `@min_len` vector, native and `--jit`), `@unsafe` `for i in 7..8 step 2147483641` (`i` = -2147483648), `let st: U32 = 3000000000; for i in st..8` in checked code too (the range [3000000000, 7] holds no value, so the invariant's proof was empty, and `i` ran from -1294967296), and an `I64` start or end cut to 32 bits; also under `Y_ALLOW_UNVERIFIED_INVARIANTS`, a step the skipped proof would have refused. Found 2026-12-11 while extending the empty-proof check to indexes; on the U32 loop the invariant's empty-proof warning fired while the loop ran | The header values are read as the loop reads them (`loop_header_i32`, the twin of the z3 model's `smt_loop_bound`), and `i`'s lower bound is `start` only where the invariant's proof requires a positive step that does not wrap or the step's range shows it. An index whose range, or a name's in it, holds no value is not proved either: its fact is `empty`, a warning names it, and it keeps its check; the vector facts take such a range as no range. `tests/for_loop_ranges.rs` (each case stops at the bad index or is refused, next to the same loop proved and run), `tests/empty_proofs.rs` (`an_index_from_a_range_no_value_lies_in_keeps_its_check`, `a_tile_index_...`). The repository's 292 programs compile to the same tables and modules as before; record `solver/check/for_loop_ranges_2026-12-11/`. |
| A parameter's `@bounds` (23c083a) was dropped by `--emit-cpu` and `--emit-native`, and a program whose only facts were integer parameters' did not build | With `fn g(@bounds(0, 9) m: I32)`, `g(40)` returned 40 under `--emit-native` and `--emit-cpu`'s Rust had no check; the circuit and co-processor backends had no code for the facts either. On the LLVM backend the check calls `@__y_fact_fail`, which was defined only when the program used a vector, so clang refused the module (`use of undefined value`); every test program of 23c083a used a vector. Found on 2026-12-10 while testing empty-range refusals. Now the range check asks for the helper, and every backend that does not check a parameter fact refuses it by name. `tests/param_facts_every_backend.rs`: every backend flag the CLI knows stops `g(40)`, refuses the fact next to the same program without it, or compiles no such function. |
| Inductor (torch 2.13.0, Triton 3.7.1) wrote a Triton kernel with a data race: it stored a buffer in one loop and loaded it back in a later loop with no barrier, assuming the storing thread is the loading one, while Triton gave the store layout [1, 2] per thread and the load [1, 4]. Exact training compiled at width 512 lost the CPU's bits after one step (786,357 of 2,097,152 values of one gradient wrong), every check passing; found 2026-11-21 | `y_lang.exact.model` makes Inductor emit `tl.debug_barrier()` before any load of a buffer the same kernel stored (361 such loads in the width-512 training step), and adds a tag to Inductor's cache key so a graph compiled without it is not reused. `python/tests/test_exact_train_lm.py`: the compiled step's generated source has no unguarded reload and has one with the fix removed (the control); a width-512 compiled step has the CPU's weights, target probabilities and Adam state, and with the fix removed it does not. The 5000-step T2 record, compiled and graphed, matches the CPU record at every checkpoint and step (`docs/benchmarks/exact_train_lm_2026-11-21/fast/`). |
| `train_lm`'s quantizers and `det_sqrt` took a NaN or inf without error (`det_sqrt(NaN)` gave 0 on CUDA, which converts NaN to the integer 0), and its digit split gave two digits to 14- and 15-bit values, which two digits cannot hold (refused at run time, not wrong) | The quantizers work on the floats' bits and refuse an exponent field of all ones; `ndigits` counts what the digits reach. Tests: `test_non_finite_values_are_refused`, `test_digits_rebuild_the_value` (8 to 22 bits). |
| `y_lang.exact` could not run on a GPU older than sm_80: on a Tesla T4 (sm_75, Kaggle, 2026-11-11) Triton 3.7 failed to build `w8a8_gemv`'s int8 `tl.dot`, which the exact path picked on every CUDA device, and the model died before its first token | `378dc9f`: `convert` asks `triton_int8_dot_ok(device)`; below sm_80 the layers take `torch._int_mm` (or float64), which give the same bits, and a `Y_EXACT_GEMM=triton` named explicitly is refused there. `python/y_lang/tests/test_exact_gemm_choice.py` (sm_89 and a patched sm_75 on the same card, logits equal bit for bit; 6 of 6 mutants fail it). On the T4 the exact path then gave the CPU's tokens (`docs/benchmarks/exact_cross_gpu_t4_2026-11-11/`). |
| The wheel did not bring Z3, and a `z3` pip installed was found only in an activated environment, so outside one (a Kaggle notebook) the compiler refused `y_lang.exact`'s `@invariant` kernels as unverifiable | `84a4429`: the wheel depends on `z3-solver`, and `y_lang` sets `Y_Z3_PATH` to the interpreter's scripts directory's `z3` when nothing names one and none is on `PATH`; without any Z3 the kernels are still refused. `python/tests/test_solver_lookup.py` (a stub found and run there, the refusal without it, a preset `Y_Z3_PATH` kept). |
| `w8a8_gemv._quant_rows` (the quantiser of `w8a8_linear`: benchmarks and `exact_selftest`) divided the scale with Triton's approximate `/` and the values with `libdevice.div_rn`, which Triton compiles with flush-to-zero; and its self-test compared it with torch's `amax / 127.0`, itself a reciprocal multiply on CUDA, not the model's tensor divide. The scale differed from the model's (`model._q_per_row`) in 112 of 2048 rows of randn, and a row whose largest \|x\| is below 127 * 2^-126 got scale 1 and all-zero integers | Both divides are `tl.div_rn` (2026-11-10): correctly rounded, subnormals kept. `python/y_lang/tests/test_exact_quant_rows.py` compares it with `_q_per_row` bit for bit at volume and on subnormal scales and values, and checks the PTX's divides are `div.rn.f32` (no `.ftz`, no approximate divide); the old kernel fails all three tests, and 4 of 4 mutants fail it. `check_quantiser_at_volume` now compares with `_q_per_row`. |
| `ExactRMSNorm`'s float64 sum of squares rounded in each device's order (a CPU loop, Inductor's tree, `norm_kernel`'s tree), so CPU == GPU held only where the sums' last-bit difference did not cross a float32 rounding midpoint: measured on every record, not proved | `model.sum_of_squares` (2026-11-10) puts each square on a fixed grid, 2^-32 of the row's largest square's unit, adds them as integers (exact, so any order gives the same sum) and rounds once; `norm_kernel` computes the same integers. Not `math.fsum`'s correctly rounded sum: the grid drops less than 2^-66 of the largest square at H = 3584. Rows of more than 8192 values are refused. `python/y_lang/tests/test_exact_sum_of_squares.py` checks the torch path on the CPU, on CUDA, compiled, and the Triton kernel against a Python-integer oracle, on rows as given and permuted (a float64 sum of the same rows changes bits under permutation, the control); 19 mutants fail it and the 4 that pass change nothing (a shift boundary no exponent reaches, a maximum zeros cannot raise). 0.5B records: CPU, GPU compiled with the default norm and with every Y switch, digest `30eec169d2f38da4`, 0 of 5 cases differ. |
| An index computed with `%`, `\|`, `^`, `<<` or `>>` was refused as unprovable (archive 1857) | `eval_interval` modelled only `+ - * /` and `x & c` with a constant mask, so `t[(x & 1023) % 8]` and `t[(x & 255) >> 5]` were refused in strict mode. It now bounds them where every backend computes the same value - non-negative operands, a divisor above 0, a shift amount inside the type's width, a signed type the result fits - and `x & m` where `m` is proved non-negative but is not a constant (archive 1857 (b)), with `x` anything; anything else still has no interval (2026-11-05). No corpus kernel's PTX changed. `type_checker::tests::bitwise_and_remainder_intervals_hold_every_value_they_cover` checks each decided interval against every operand pair of 196 small range pairs (each of nine mutants of the rules fails it); `tests/bitwise_index_bounds.rs` builds and runs a table lookup through each form and holds the refusals; `bounds_enforcement`'s unmodelled-operator test now uses `(i - 2) % 100`. |
| `@divergence(uniform)` was checked by name only | It looked for identifiers containing `threadIdx` or `laneId`, which no Y program spells, so `@divergence(uniform) if thread_idx_x() < 20` passed, as did any condition on a value computed from the thread index, and a `for`'s annotation was not looked at. In a kernel the condition (a `for`'s bounds) must now be warp-uniform by `crate::uniformity`, the analysis that refuses divergent collectives, and a refusal names what makes the lanes differ (2026-11-05). `tests/divergence_annotation.rs` (six refusals through both backends, five controls); each of four mutants fails it. |
| `rope_<head_dim>` wrote part of each row at a head_dim not a multiple of 64, and its README comparison with FlashInfer was of half FlashInfer's work | A row's lanes took whole pairs, with only a `debug_assert` on the width, which release builds drop: the parent's `rope_96` wrote 64 of each row's 96 elements and `rope_32` none (`docs/benchmarks/rope_2026-10-19/old_bugs/`). Such a head_dim is refused now. The kernel takes a fourth parameter, `Rows`, and puts 8 rows in a 256-thread CTA (16 at head_dim 64). It traps on a block of another size, on a grid that does not reach `Rows`, and on a negative `Rows`. The three-parameter form is refused, since unmatched it would compile as an empty kernel. The benchmark scripts gave `apply_rope_pos_ids` X as both q and k, where Y rotated X once, and timed Python launches, so the README's 1.85x and 1.92x were of launches and of unequal work. With the same work, in graph replays, that kernel took 1.47-2.49x FlashInfer's time at head_dim 128 inside the L2. `python/y_lang/tests/test_rope.py` (head_dim 64-512, partial CTAs, each trap in a child process, the refusals); each of nine mutants fails it. |
| `rmsnorm_residual_<d>` could not be built from hidden 12288 up, and wrote part of a row at a width not a multiple of 8 | It staged h through `d * 4` bytes of static shared memory, which `ptxas` refuses above 48 KB ("uses too much shared data"), and moved whole 16-byte groups of 8 f16 with no check of the width, so hidden 100 compiled and left the last 4 elements of every row unwritten. h now stays in registers (no shared memory but the 8-to-32-float cross-warp sum), a width that is not a multiple of 8 is refused, and a launch with another block size than the PTX header states traps; the warp count changed with it, from 8 to 16 at 4096 (`docs/benchmarks/rmsnorm_residual_2026-10-19/`). `python/y_lang/tests/test_rmsnorm_residual.py` (hidden 256-65536, the trap in a child process, the refusal); each of nine mutants fails it. |
| Y's FP8 GEMM summed in the tensor core's accumulator | The `@tile` FP8 GEMM chained every `mma.sync.m16n8k32` of its K loop in the mma's own accumulator, which on an RTX 4070 Ti SUPER adds an mma's products at about 11 bits, truncating: on positive inputs at K = 4096 the median relative error was 6.6% (`torch._scaled_mm`: 5.7e-4). Every FP8 test and benchmark used small integers, whose partial sums are exact, so none could see it. Each mma now starts from zero and is added into the accumulator with `add.rn.f32`: 6.5e-5, at no measured cost (`docs/benchmarks/fp8_e4m3_2026-10-18/`). The new e4m3-input GEMM does the same. `test_partial_sums_are_added_in_float32` in `test_fp8_gemm.py` and `test_fp8_e4m3.py`; each fails on the chained form (7.1e-2). |
| The CLI reported an F16 tile for every `@tile` kernel | It asked `Autotuner::autotune` for an F16 tile for the int8 and FP8 GEMMs too, which choose their own tiles, printed it as theirs, and under `--autotune` measured F16 candidates for them. It reports F16 kernels only now. `the_cli_reports_an_autotuned_tile_for_f16_only` (`tests/ptx_e4m3.rs`). |
| Y's F16 tile GEMMs could not run from Python; a missing kernel name ran `main` | `TorchKernel.launch` passed no dynamic shared memory, so every kernel staging through `.extern .shared` died with an illegal address; it now passes what the kernel's PTX states and raises the function's limit above 48 KB. The CPU interpreter still gave that array 0 bytes, under `Y_INTERPRETER=1` and in `debug_interpret`, so such a kernel stopped at its first store there, reported out of bounds; `CPUInterpreter.run` now takes the size from the PTX as well (`DynamicSharedMemory` in `test_interpreter.py`). A kernel name the module lacked fell back to an entry named `main`; it is refused. The launch path also went from 6.6 to 2.9 us of CPU time per call (Triton 5.7, PyTorch 2.0; `docs/benchmarks/launch_2026-10-12/`). `python/y_lang/tests/test_launch.py` (F16 GEMMs below and above 48 KB exact against float64, the current and an explicit stream on a non-blocking stream, the interpreter switch); each of seven mutants fails it. |
| Y's FP8 GEMM took 2.1-2.6x as long as Triton's | A fused Triton kernel doing the same work (f32 in, e4m3 tensor cores, f32 out) was 2.1-2.6x faster on 2026-10-11. Four changes: B staged transposed with a register prefetch and grouped CTAs (`docs/benchmarks/fp8_gemm_2026-10-12/`), `ldmatrix` fragments and a tile per shape (`fp8_gemm_tiles_2026-10-12/`), raw tiles copied with `cp.async` (`fp8_gemm_async_2026-10-12/`), and C written through shared memory with 16-byte stores, where a quarter of the kernel's time had gone on 4-byte stores (`fp8_gemm_epilogue_2026-10-13/`). Y takes 0.33-0.96x Triton's time at every size measured from 256 to 8192, 0.96x at 2048 the closest. `python/y_lang/tests/test_fp8_gemm.py` (every tile the rule picks, exact, ragged edges, scales whose product is not 1, compute-sanitizer memcheck). |
| A shuffle or a barrier only some threads reached was emitted | `warp_reduce_sum`, `warp_reduce_max` and `shfl_sync_bfly` emit `shfl.sync` over all 32 lanes, and `barrier_sync` emits `bar.sync` for the whole block, wherever they were written: `if t < 20 { warp_reduce_sum(x) }` compiled, and the GPU leaves it undefined (the shuffle reads lanes that are not there; a barrier may hang). The PTX backend now works out how far each variable is the same across threads (`src/uniformity.rs`: block-wide, per warp, or per thread; every memory read per thread) and refuses a collective instruction - any `shfl`/`vote`/`mma` and other `.sync` or `.aligned` form, or `bar`/`barrier` - under a branch, loop or earlier `return` the threads can disagree on, naming the line, the branch and the value that decides it. It refuses some correct kernels: a branch on a thread index divided by 32 is per warp only for some block shapes, and is refused. A `chisel` block's PTX is not checked, and one that branches counts as a `return` some threads take. `tests/ptx_divergent_collectives.rs` (19 refused forms; the rewrites run on the device and are exact), `uniformity`'s unit tests, `test_the_compiler_refuses_the_same_shuffle_written_with_a_builtin`. |
| The CPU interpreter interpreted nothing | `CPUInterpreter.run` printed its arguments and returned `SUCCESS`; with `Y_INTERPRETER=1` every `TorchKernel.launch` printed "Executed safely under software bounds validation" and wrote no output; `debug_interpret("dummy", ...)` succeeded with no kernel; the C entry point `y_interpret_kernel` only type-checked. It now runs the kernel's PTX on the CPU in SIMT lockstep and stops at out-of-bounds and misaligned accesses, `trap`, divergent barriers and shuffles, conflicting stores and unmodelled instructions, naming the thread and PTX line. Each of the 518 instruction forms it models agrees with the GPU bit for bit over its operands' edge values and random bits, NaN payloads and signed zeros included, except that `.approx` functions agree within the GPU's documented error. The first version got 142 of those forms wrong, 137 of them without an error: canonical and propagated NaNs, `.ftz` tininess, signed zeros in `min`/`max`/`.sat`, NaN-to-integer conversions, `cvt.rni.f32.f32`, `sub.sat`, signed carries, `div.approx` and `sin`/`cos.approx` argument reduction. It also read a `cp.async` source size held in a register as the full copy, which raised spurious out-of-bounds errors and copied data the GPU zero-fills, and zero-extended `ld.global.s32` into a 64-bit register. `python/y_lang/tests/test_interpreter.py` (22 tests) and `test_interpreter_ops.py`; each of 41 mutants of the interpreter, and one returning the debug-mode launch to a no-op, fails a test. |
| `benchmark_3d_block_ptr.py` compared unequal work | Y's kernel wrote 32,768 of the 8,388,608 elements it named and Triton's 524,288; neither output was checked, the script printed "FASTER" whatever the ratio, and it deleted `~/.ysu/cache` on import. Both kernels now cover the volume and must equal `2x + 1` exactly before they are timed; a busy GPU is reported. |
| The second-copy gate failed in a checkout holding evidence snapshots | `no_gated_document_has_a_second_copy` flagged Codex's frozen "before" copies of `README.md`. It now skips what git ignores (`build_artifacts/`, like `target/`) and a copy whose current SHA-256 an ancestor's `evidence-manifest.json` records; an edited, unrecorded or untracked copy still fails it. `only_sealed_or_ignored_copies_are_exempt`. |
| The parity tests never ran | `python/y_lang/tests/test_triton_parity_features.py` defined bare functions, which `unittest` discovery does not collect; a `TestCase` runs them now (the suite went from 26 to 30 tests, and a broken `block_sort` fails it). |
| `rmsnorm_v4` assumed a 1024-wide row, `eps = 1e-5` and 256 threads | The mean was `sum * 0.0009765625` and the second reduction read eight warp partials, whatever the kernel declared: at `eps = 0.5` the output was 2.7% off, a 512-wide row was scaled by `sqrt(2)`. It takes `(x, w, out, hidden_dim, eps)` now, reduces over every warp, and traps on a launch that is not one row per block in whole warps. `tests/ptx_rmsnorm_v4.rs` (five shapes against float64 on the device, three trapping launches, five mutants). |
| `rmsnorm_v4` could race inside a loop | Thread 0 handed the scale to the other warps through the shared word warp 0's partial for the next row goes to, so in a `for` or `while` a warp a row ahead could overwrite it before the others read it (not observed: it needs one warp a whole row ahead of another). Each warp now reduces the warp partials itself, bit for bit what thread 0 computed, with one barrier, and a second one inside a loop. `tests/ptx_rmsnorm_v4.rs` (rows through a `for` and a `while` on the device, the barrier counts); each of five mutants fails it. |
| The head-to-head benchmark measured something else in every Y column | Y's kernels were CUDA-graph replays and the others plain launches; the "Block Scan" Y column was `torch.cumsum`; the "FP8 GEMM" Y column was `y_lang.ops.fp8_gemm`, which on this machine was always `torch.mm` on FP16 copies (its CuPy path failed and the failure was swallowed), against FP16 matmuls; the elementwise launches wrote 352 floats past their buffers. The manual published these as 1.03x-6.75x speedups. The script now checks every column against a reference (exactly for addition and the FP8 GEMMs), times all three both ways, and records the toolchain and the GPU's state; the manual's tables are withdrawn (§33.8, §34.6). |
| `y_lang.ops` substituted or guessed | `fp8_gemm` raises when its CuPy path cannot run instead of returning `torch.mm`'s product; `sparse_24_gemm` (which ignored its 2:4 metadata) is refused; the docstrings and manual §34.2/§34.5 say what each helper runs. `python/y_lang/tests/test_ops_fail_closed.py`. |
| Exact attention's `KFix` was checked only by a host helper (archive 1639 (c)) | The accumulating entries took any `u32` temperature: `KFix = 0` launched and returned a uniform softmax, and `KFix >= 2^31`, which the signed `mul.wide.s32` reads negative, returned one where most keys weigh zero. `exact_attention::temperature_fixed_point` refused both, for callers that used it. `attn_accum` and `attn_accum_naive` now check the parameter as the multiply reads it and trap outside `1..2^31`; the certificate's item is checked rather than trusted. `tests/attention_kfix_is_checked_at_launch.rs` (both entries at `0`, `1`, `2^19 + 1`, `2^31 - 1`, `2^31`, `2^32 - 1` on the device, in-range weights against the host exp). |
| `exact_pv`'s licences on `T`, `D`, `Q` and the extents (archive 1692 (a)) | Fixed in `3e67cd9`; listed open here by mistake on 2026-10-11. `verified_exact_pv::ExactPvShape` refuses non-positive dimensions, element counts past `i32::MAX` and a contraction past the i64 accumulator licence; `check_launch_buffers` refuses null, misaligned, short and overlapping buffers; `proofs/ExactPvLaunchContract.v` derives the dot-product theorem's premises from the checked domain, and since 2026-12-22 `proofs/ExactPvPtxLaunch.v` proves the emitted PTX stores the source's sums for every launch in it. Launching the PTX through `load_ptx` claims none of this. `tests/exact_pv_launch_contract.rs`, the driver-spy tests in `src/cuda_runtime.rs`. |
| Python GPU PTX cache omitted compiler identity | The key holds a SHA-256 of the loaded `liby.so`, its path, the target, the hardware profile's hash and the `Y_`/`YSU_` environment. A rebuilt or re-pointed library refuses cache hits until Python restarts. The loaded mapping is matched by path and inode, not device: btrfs reports different devices to `stat()` and `/proc/self/maps`, and comparing devices refused every real library. `python/tests/test_ptx_cache.py`. |
| LLVM data-carrying enums | Constructors store each field in its own slot with its declared type, `match` tests the tag and binds typed payloads per arm, and `x.data.Variant._N` reads and writes a field. Payloads are scalars or references, at most 8; aggregate, generic and Q payloads and ambiguous constructor names are refused by name. `tests/llvm_enum_payloads.rs`. |
| Ordinary LLVM Q formats were computed as integers | `let x: Q16.16 = 1.5` stored 1 and `x > 1.0` was false. A Q value is `value * 2^frac` in 8/16/32/64-bit storage; literals, `*` and `/` round to nearest with ties away from zero; overflow and division by zero trap; struct fields keep the scale; arrays of a Q format, `match` on a Q value and Q arguments to built-ins are refused by name. Manual §20.3; `tests/llvm_fixed_point.rs` (independent oracle, four formats, -O0 and -O2). |
| C runtime widths disagreed with the LLVM declarations | Not only `ystr_len`: seven functions were declared to return `ptr`/`i64` and defined to return `int32_t` (the caller read a register half the callee never set), and four `i64` arguments were received as `int32_t`, so `print_int(5000000000)` printed 705032704. `c_src/runtime.c` now matches the declarations and the JIT's runtime. `tests/runtime_abi_agreement.rs` compares every declaration with clang's type of the definition; handle arguments stay `int32_t` (the pool is `MAP_32BIT`). |
| A name defined twice was not refused | Two `fn f`, two `Type::m`, or a function colliding with an enum constructor: the type checker kept the second; the default build failed inside clang with no reason and `--emit-llvm`/`--emit-cpu` wrote output that does not compile. The front end refuses it by name on every backend. `tests/duplicate_definitions.rs`. |
| `@cache_policy(..., reuse_count=N)` was silently dropped | No backend lowers a reuse count (`createpolicy` takes a fraction of the lines); it is refused by name now. `tests/ptx_cache_policy.rs`. |
| PTX let-bound multiply/add contraction (archived report, project lines 2143/2151) | Confirmed live: `let p: F32 = a * b; p + c` emitted `mul.f32` + `add.f32`, which `ptxas` assembled to ONE `FFMA` under PTX stating two roundings. An unfused float multiply is `mul.rn` now, which `ptxas` does not contract. All 66 corpus kernels emit byte-identical PTX before and after (no shipped kernel takes that path). `tests/ptx_let_bound_rounding.rs` checks the PTX, the SASS and the value on the device (0 rounded twice, 2^-24 fused). |
| Solver discovery depended on the working directory | The project-venv candidates (`venv/bin/z3`, `.venv/bin/z3`, `z3/build/z3`) resolved only against the working directory, so `Y` run elsewhere - or `liby.so` in a Python process started elsewhere - refused every invariant although the repository's own solver existed. They are also looked for beside the compiler's own file (found from the process's mappings, since `current_exe()` names the interpreter inside Python), in its directory and up to three parents. Missing solvers still fail invariant verification. `tests/safe_invariant_enforcement.rs` (a copy of `Y` at the deepest Cargo layout finds a stub solver; one level deeper it does not), `python/tests/test_solver_lookup.py`; tests that need no solver run a copy of the compiler with nothing beside it. |
| `for` headers were evaluated differently by each backend | `for i in 0..20 step k { k = k + 1; }` ran 5 iterations on the LLVM backend and the JIT (the step was re-read after every body) and 20 on the GPU. `--emit-cpu` replaced every non-literal step with 1, re-read the bound every iteration, and let Rust type the variable from a `U32` bound (3e9 ran 3e9 times where every other backend compares its bits as an I32 and runs none); `U8`/`U16`/`U32`/`I64`/`F64`/`bool` parameters were written under their Y names and did not compile. `step 0` was refused only by PTX. Now every backend evaluates `start`, `end`, `step` once, in that order, with an I32 variable compared in 32 bits; `step 0` is refused by the front end. Manual §13.10; `tests/for_header_semantics.rs` (LLVM, JIT, `--emit-cpu` through rustc, and a kernel on the device). |
| Unsigned integers were refused in invariant proofs | Every unsigned variable under an `@invariant`, and so every loop with a `U32` bound, failed with "does not have a supported signed integer type", from when the backends disagreed on unsigned operators (archive lines 2437, 2453). They agree now (`llvm_unsigned_ops`, `llvm_integer_widths`, `ptx_integer_datapath` on the GPU, `for_header_semantics`), and `src/type_checker.rs` models U8..U64 exactly in `0..=2^n-1` with an unsigned quotient. Where backends could read operands differently it is conservative: a literal beside an unsigned value must lie in its range, mixed signedness or unsigned widths are proved within `0..=2^31-1`-style agreement ranges (a `U32` 4294967295 and an `I32` -1 compare equal on the machine), negation of an unsigned value is refused, and a `U32` loop bound is read as the I32 its bits spell. I8/I16/U8/U16/U64 locals are now tracked by the loop proofs. `tests/smt_unsigned.rs`. |
| `@bounds` the compiler could not prove was taken on trust | `@bounds(0, 3) let i: I32 = get(1000000);` compiled, every proof using `i`'s range rested on the annotation, and the index it fed skipped its run-time check: `arr[i] = 42` wrote a million elements past a four-element array under `@safe` and exited 0. An exact-GEMM operand outside its `@bounds` overflowed the int32 accumulator into a wrong answer under a certificate claiming exactness. Now an unprovable range is checked when the program runs: LLVM and the JIT print the value and exit 1, PTX traps, `--emit-cpu` panics, `--emit-native` refuses; the exact GEMM scans both operands before computing; `ydb verify` reports `run-time` and no proof rests on the bound. `tests/bounds_runtime_check.rs`. |
| `@bounds` in a circuit ignored `min` and could not be proved | The R1CS backend decomposed the value into `bit_len(max)` bits: `min` was ignored (`@bounds(10, 20)` admitted 0..9), negative ranges refused their own values, a non-constant bound was skipped without a word, and the bit wires had no witness recipe, so no circuit carrying `@bounds` was provable for any input. Now `value - min` and `max - value` each decompose into `bit_len(max - min)` bits through `emit_num2bits` (witness recipes included), and a non-constant bound is refused. Manual §24.4; `tests/zk_bounds_constraint.rs`. |
| Exact forces took 1.49x f64 atomics, blamed on each hand-over waiting for its atomic's old value | The blame was wrong: without the old value at all a force kernel was 3% faster, and moving its checks out of the way or overlapping its six atomics changed nothing. L2 was the limit (98% of its peak), and `drift_add_at`'s atomics made 1.84x the L2 requests of the same scatter in 8-byte fixed point, because total i took words 2i and 2i + 1: 16 bytes, so a warp's hand-overs touched about twice the cache lines. Total i's low word is now word i and its high word word n + i; the header stays at 2n and `drift_add_to`'s single total is unchanged (its PTX is byte-identical). `drift_close` + `drift_convert` on 262,144 atoms: 1215 to 884 us, 1.51x to 1.10x f64 atomics; `drift_finish`: 1832 to 1467 us. Exact, bit for bit, in 9 of 9 configurations at both sizes with both compilers (`docs/benchmarks/zero_drift_layout_2026-10-31/`). `python/y_lang/tests/test_drift_scatter.py` reads ACC between the two kernels (low words, then high words) and gives the converter a crafted ACC whose high word only it can see. 15 mutants of the new addresses and stores all fail a test (`mutants.txt` there). |
| A `@ZeroDrift` row sum still took 3.71x a plain f32 one where few threads hide latency | This entry blamed the integer conversion. It was mostly the stop: each check ended in a trap branch after its term, ptxas does not unroll a loop with such an exit, so every term waited for its loads before the next term's were issued (hand-edited PTX: 1.63x with one trap after the loop, 1.47x with no checks). Inside a `for` with step 1 whose body has no store, call statement, `while`, `return` or `chisel`, and calls only built-ins that read the thread's position or multiply, a failed check now sets a flag and the program stops after the loop: the same inputs stop, and nothing after the loop runs. Any other loop stops at the term. 3.70x became 1.64x, 1.30x became 0.98x, and `drift_add_to` 1.19x `torch.sum` became 1.16x (1.08x written with full rounds; `docs/benchmarks/zero_drift_stop_point_2026-10-28/`). `tests/zero_drift_stop_point.rs`: which loops defer and which do not, nested loops sharing the flag, and on the GPU the same inputs stopping wherever the bad term is; `python/y_lang/tests/test_drift_stop_point.py`: under the interpreter, a loop that stores stores nothing from the bad term on, and a deferring loop nothing after it. 31 mutants of the new code: 30 fail a test, and the 31st, an inner loop's bounds left unchecked, is equivalent, since a loop's bounds can only be a name or a literal (`mutants.txt` there). |
| `@ZeroDrift` cost 3.72x a plain f32 sum on the GPU, more than an f64 accumulator | Each f32 term went through f64 (five f64 instructions, at 1/64 rate on GeForce cards). It is now converted with integer arithmetic on its bits. That gives the same value bit for bit (462,260 of 462,260 sums, and every exact tie), and round-half-away is kept so the GPU still agrees with the LLVM backend. Under bounds below 2^61 raw units the term traps at 2^62 and the overflow test, which can then never fire, is dropped; a program stops in exactly the cases it stopped before. The range is one unsigned compare. The read-back multiplies by 2^-32 instead of dividing. Result: 1.30x where bandwidth limits the sum, 3.71x (was 7.27x) where latency does (`docs/benchmarks/zero_drift_conversion_2026-10-27/`). The cost probe's `KahanF32` row timed a plain `add.f32` chain; it now compensates. `tests/zero_drift_f32_conversion.rs`: ties, neighbours, subnormals and zeros against the definition; opposite orders against an f32 control; 20 stop cases, which pass on the old compiler too. 14 of 15 mutants fail it; the 15th is equivalent. |
| `@ZeroDrift` accumulators wrapped, saturated and trusted their `@bounds` | The representation is chosen to hold the declared `@bounds`, and nothing tested it: 20 terms of 100 under `@bounds(-1024.0, 1024.0)` reached 2000 and carried on. The accumulate was a plain `add` (two I64 terms of 5e18 wrapped negative), LLVM's `fptosi` of an oversized term is poison (one term of 1e12 gave a total of 0, exit 0), and PTX's conversion saturates (a NaN became `i64::MIN`, measured). Now the term is tested before conversion, the accumulate is overflow-checked, and the declared range is tested after every store; each stops the program (exit 1 with a message on LLVM and the JIT, a trap on the GPU). The manual's §9.6 claimed Kahan compensation and §14.8 a compile-time `D0001` error; neither existed. `tests/zero_drift_runtime_checks.rs`. |
| `--emit-cpu` wrote untyped `let`s | Rust picked each local's type from how it was used: `let x: U8 = 200; x = x + 100; return x / 2;` gave 150 where the LLVM backend's `u8` wraps and gives 22, and `I64 + I32` did not compile. Now a numeric local carries its declared type; a `let`, assignment, `op=`, `return` or argument converts with `as` (a literal is written as one of the target type); a mixed operation computes in Y's common type (the wider, unsigned at equal width, a float over an integer); and typed integer `+ - *` are the wrapping operations, as Y's integers wrap on every backend (Rust's operators panic in a debug build and refuse a constant overflow). `tests/cpu_emitter_types.rs` runs each case on the LLVM backend and through rustc. |
| `y_inductor` kept a multiply apart from the add it feeds | The rule existed because ptxas contracted the pair; once the PTX emitter rounded a `let`-bound product first, the fused kernel matched eager bit for bit and the rule only cost kernels. Removed after measuring: fused took 0.38-0.87x of the separate kernels' time at 2^22 and 2^24 elements in every model and run (2^20 was noise-dominated). `benchmarks/inductor_fusion/`; `test_inductor.py` asserts the fusion and the bit-identity. |
| Void `ysu_main` exit status | The CLI's AOT builds give a `main` with no return type an `i32` return of 0; at `-O0` it exited with the last callee's `eax` (43 in the test). Library and JIT callers keep the source's `void`. `tests/llvm_void_main_status.rs`. |
| A host `fn main` was called without its parameters, and its float result was not read (archive 2243 (f)) | The C runtime calls `int32_t ysu_main(void)` and exits with its result; native `_start` calls `main` with no arguments. `fn main(x: I32) -> I32 { return x + 5; }` exited 5 on both (`x` was whatever its register held) and `fn main() -> F64 { return 7.0; }` exited 0 (the result sat in `xmm0`). Both are refused on the default build, `--emit-llvm` and `--emit-native`; an integer, `bool` or absent result still reaches the exit status. The JIT and circuits, whose `main` does take arguments, are unchanged. Manual §38.4; `tests/host_main_contract.rs`. |
| `Y` with no input file compiled a built-in program that no longer parsed (archive 2278 (iii)) | It printed a syntax error about source the user never wrote and exited 1. It is a usage error now (exit 2). `tests/unknown_flags_are_rejected.rs`. |
| `--emit-cpu` dropped struct-field attributes (archive 2151 (b), 1533 (e)) | A struct passed by reference was written with `pub a: i32` for `@atomic a: I32`; `@gpu_uncached` likewise. Refused by name now. Manual §9.3, §9.5; `tests/field_attributes_are_lowered_or_refused.rs`. |
| `@align(N)` claimed an alignment nothing provided | Found in this review. The LLVM backend put `align N` on every access of the field while the struct kept it at its natural offset (`%S = type { i32, i32, i32 }` put an `@align(64)` second field at offset 4) and its storage was an `alloca` at natural alignment - undefined behaviour - and the padding the manual promised was never emitted. Refused by the parser now; the two fixtures that used it already padded by hand. Manual §9.4; `tests/field_attributes_are_lowered_or_refused.rs`. |
| `@tile` on a loop or a `fn` changed nothing (archive 2151 (c)) | On a `for`, the LLVM and PTX backends wrote it into their output as a comment (the PTX one twice); on a `fn`, its one reader excluded the function from a helper analysis. Both refused now; `@tile(M, N, K)` on a `kernel` is unchanged. `tests/train_spec.ysu` lost the attribute and `tests/train_spec.ptx` was regenerated (only the two comment lines moved); `tests/tile_test.ysu`, a demo of both refused forms, was removed. Manual §9.12; `tests/directives_are_consumed_or_refused.rs`. |
| The GPU probe was not found from Python (archive parent 2170) | With no profile in the working directory the compiler probes and writes one there. It looked for `ysu_gpu_probe` beside `current_exe()`, which inside Python is the interpreter, so a `compile_to_ptx` outside the repository wrote `GPU_NAME=Unknown GPU`, `SM_VERSION=0.0` on a machine with an RTX 4070 Ti SUPER, and every later compile there read it. It is looked for beside the loaded `liby.so` now, as the solver is. `python/tests/test_gpu_probe_lookup.py`. |
| `.ysu_hw_profile` writes were not atomic (archive 2214 (b)) | The probe wrote it with `fs::write` (truncate, then write), so a compile starting in that window read a partial profile, which still EXISTS and so is not re-probed. The autotuner wrote-then-renamed through one fixed temp name that two writers share. Both use `sentinel::write_profile_atomically` now (a per-process, per-call temp name, then `rename`). Unit test `a_reader_never_sees_a_partial_profile`. |
| `--emit-llvm` and the default build chose `@ZeroDrift` representations from different inputs (archive 2198, 2214 (e)) | Only `--emit-llvm` loaded the profile's drift costs - GPU timings - so with `I64` recorded as cheapest it reported `acc: I32 -> I64` while the binary was built with `Q16.16`. Both LLVM paths take the narrowest sufficient representation now and both print the choice. `tests/zero_drift_llvm_paths_agree.rs`. |
| `--emit-cpu` struct-field arithmetic was untyped | A residual of the `--emit-cpu` typing fix above: a field's type was unknown, so `p.a + 100` on a `U8` field used Rust's `+` (a debug build panicked where Y wraps to 44), and `p.a + p.b` across widths did not compile. Fields of struct parameters are typed now. `tests/cpu_emitter_types.rs`. |
| The Python example benchmarks reported figures they had not measured (archive parent 2170) | `Benchmarks.py` wrote a "results" report from a fixed template - every figure, the GPU and the software versions were literals (a 0.18 µs cache lookup where this machine measures ~90 µs; a FlashAttention kernel "emitted" that does not compile). `benchmark_triton_parity_features.py` loaded `libY.so` (the library is `liby.so`), declared a four-argument function with three, and on failure appended a fixed "0.001 µs (cached)" as a result. Three scripts compiled `flash_attention.ysu` first and stopped there; `run_head_to_head_comparison.py` also compiled an unused kernel the PTX backend refuses, so it raised at import. Each reports what it measured now, a failure as a failure. |
| Chapter 10's gate counted IR clang rejects as compiling (archive 2266 (e)) | Example 17 put PTX's `nanosleep.u32` in a host `chisel` block; `--emit-llvm` wrote it out as x86 inline assembly, clang rejects it and the default build fails, and the example carried no note. The gate builds each host example's module with `clang -c` now, and Example 17 has its note. `tests/manual_examples.rs`. |
| The `@ghost` refusal said `@ghost let` works | Its hint named `@ghost let ..` as a working form; it is a syntax error (§9.13). Corrected. |

## Verification limits

`tools/ptxas_tval/README.md` states that licensed validation requires explicit
matching sm89 targets and that general unrolled-loop correspondence remains
unsupported. Assembly on another architecture is assembly evidence. Preserve
`UNPROVED`/refusal results; do not turn incomplete coverage into a correctness claim.


## Remaining reported issues

The archived backlog (kept locally, not published) indexes every line explicitly marked
unfixed in both original files, including duplicate and retracted reports. Each
entry retains its original snapshot line number and investigation context.
Its archive index covers other findings that did not
use those markers. Original text is preserved verbatim with recorded hashes.

Each entry there carries its status as of 2026-10-11 (fixed, with the test that
pins it; open, and listed above; retracted; or research). A status is a claim
about the tree it was checked against: before related changes, search the
backlog and source, reproduce when necessary, and record the result here.

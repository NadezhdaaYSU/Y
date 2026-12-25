# The int8 GEMM on every shape the compiler emits: what is proved (2026-12-24)

## In short

- **Asked:** one theorem that every launch of the int8 GEMM, for **every shape
  the compiler accepts**, runs to the end and gives the exact product, in every
  order of its threads.
- **Not proved, and why.** The compiler writes a different PTX program for
  each shape: it drops a bounds test where a tile is whole, and divides by
  tile counts with a magic number it computes from N. The proofs know a
  kernel only as its text. There is no Coq model of the generator
  (`src/ptx_emitter/int8_staged_gemm.rs`), so no Coq statement can say "the
  kernel the compiler emits for M, N, K". The theorem for every shape needs
  that model and a check that runs with M, N and K unknown (below, "What it
  would take").
- **Already proved before this record** (2026-12-23, and easy to miss in the
  first record's README, which says it is not done):
  `PtxBlockLaunch.a_checked_kernel_gives_the_product`. For **every kernel and
  shape** that the check `PtxBlockSym.check` accepts, on every launch that
  meets the contract, in every order: no fault, no getting stuck, an end, and
  C = the product in 32-bit arithmetic (plus C's old words when K is split).
  The successful order is constructed there (`one_order`); the composition with
  `every_order_gives_the_answer` is there (`one_good_order_decides`). What it
  needs per kernel is one run of the check.
- **New here, proved in Coq** (`proofs/Int8GemmShapes.v`, `Int8GemmShapesFamily.v`):
  1. `supported`, `tile_rule`: the compiler's accepted shapes and its tile
     rule, stated in Coq (read from the Rust; a test and the sweep compare them
     with what Y does).
  2. `supported_shapes_pass_the_shape_test`: for **every** supported shape
     except M in the top 128 rows below 2^32, the shape half of the check says
     yes. So the proof's conditions on the shape are not a narrower set than
     the compiler's, apart from that sliver.
  3. `the_top_rows_are_outside_it`: the sliver is real. M = 2^32 - 16, N = 8,
     K = 32 is supported, and the proof cannot cover it.
  4. `no_wrap_without_a_split`: for every supported shape, a launch that does
     not split K writes the exact sum, as a signed word.
  5. `a_supported_kernel_the_check_accepts_is_right`: the launch theorem in the
     user's M, N, K and the source's sum.
  6. `every_kernel_of_the_family_is_right`: for **nine emitted kernels**, all
     three tiles of the rule, the check run inside Coq: each is right on every
     launch, grid and input, in every order. A family theorem, not a theorem
     for every shape.
- **New here, checked but not proved:** the check, extracted from the proofs,
  accepts **1,054 of the 1,056 kernels** Y emitted in a sweep (LLM layers,
  every combination of edges of the small tile, the mid and large tiles at
  their edges, the compiler's limits). The two it refuses are exactly the
  top-rows shapes the Coq theorem says it must refuse. 100 small kernels were
  run by the semantics on 559 launches (split K or not, over C holding
  nonzero words, extreme and mixed bytes) and matched a product written in
  Python every time; six wrong specifications were each caught. 4,860
  one-step changes of mid- and large-tile kernels: 846 accepted by the check,
  every one of them right when run.
- The compiler and the PTX it emits are unchanged.

## 1. What is in the repository (audit)

| File | What it proves or does | Status before this record |
| --- | --- | --- |
| `proofs/PtxBlock.v` | the semantics: blocks of threads, shared memory, `cp.async` and its waits, barriers, `ldmatrix`, `mma.m16n8k32.s8`, `st.global.v2`, `red.global.add.s32`; a race is a fault; `run_launch` runs one order | trusted (compared with eleven GPUs) |
| `proofs/PtxBlockOrders.v` | `every_order_gives_the_answer`, `one_good_order_decides`: one good order decides every order | proved, any kernel |
| `proofs/PtxBlockSym.v` | `check`: runs a kernel with unknown grid, addresses, tile, K tile and bytes; `shape_ok` | not trusted (a wrong yes is caught by the proofs below) |
| `proofs/PtxBlockSymValues.v`, `PtxBlockSymRuns.v` | the check's rules are true of real values and real runs | proved |
| `proofs/PtxBlockLaunch.v` | `contract`, `a_checked_kernel_gives_the_product` | proved, any kernel the check accepts |
| `proofs/Int8GemmPtx.v`, `Int8GemmPtxLaunch.v` | the emitted 64x32x128 kernel (small tile), `every_launch_gives_the_product` | proved, one kernel, every launch |
| `proofs/Int8GemmPtxRuns.v` | three single launches of it | proved |
| `proofs/Int8GemmExact.v`, `Int8GemmSchedule.v` | the source formula, split-K over int32, a model of the schedule | proved (about a model) |
| `tools/ptx_coq/launch_checks.py` | the extracted check on 14 shapes; every one-step change of two small-tile kernels | checks |

The theorem `every_order_gives_the_answer` assumes `run_launch ... = Ok mE`:
one order ends well. It does not say that one does. `PtxBlockLaunch.v`
discharges that for every kernel the check accepts, by building the order:
the blocks one after another, each block's threads in the order the check
ran them, through every barrier, wait and K tile (`blocks_upto`,
`a_block_does_its_part`, `kloop`, `tiles_loop`).

## 2. The specification

`@tile(M, N, K) kernel f(A: GlobalMemory<I8>, B: GlobalMemory<I8>, C: GlobalMemory<I32>)`, sm_80 or later:

- **A** is M x K bytes, row-major (`A[r][x]` at `A + r*K + x`); **B** is N x K
  bytes, row-major (`B[c][x]` at `B + c*K + x`: B is the transpose of the
  usual K x N). Every byte is a **signed** int8 (`sbyte`: v < 128 ? v : v - 256).
- **C** is M x N 32-bit words, row-major, little-endian (`C[r][c]` at
  `C + 4*(r*N + c)`).
- **The value:** `S[r][c] = sum over x < K of A[r][x] * B[c][x]`, in the
  integers (`PtxBlockLaunch.product`).
- **What C holds at the end** (`gz` = the grid's z): `u32(S[r][c])` if
  `gz = 1` (stores), `u32(C_old[r][c] + S[r][c])` if `gz > 1` (each block adds
  its share with `red.global.add.s32`). `u32` is reduction mod 2^32: that is
  the hardware's 32-bit wrap, written out, not ordinary integer arithmetic.
- **No wrap without a split:** with K <= 131,040, |S| <= 131,040 * 128 * 128 <
  2^31, so read as signed the word is S itself (`no_wrap_without_a_split`).
  With a split, the word is C_old + S mod 2^32; it is exact as a signed
  number only if C_old + S fits, which the caller must see to (the compiler's
  own message says so).
- **Nothing else in global memory changes.**
- **Split-K:** block z of the grid takes K tiles z, z + gz, z + 2gz, ...; the
  shares add up to S (`shares_are_the_product`). Adding mod 2^32 is
  commutative and associative, so the order of the atomic adds does not matter
  (`PtxBlockOrders.prim_comm` for the machine: two adds to one word commute).

### Which shapes and launches ("supported")

| Restriction | Kind |
| --- | --- |
| M, N, K positive 32-bit literals | compiler-enforced (`tile_gemm_int8_operands`) |
| K <= 131,040 | compiler-enforced (exactness licence) |
| M % 16 = N % 8 = K % 32 = 0 | compiler-enforced (the mma is m16n8k32); M, N, K need NOT be multiples of the tile: cut tiles are guarded |
| ceil(M/cta_m) * ceil(N/cta_n) <= 2^32 - 1, 4N <= 2^32 - 1 | compiler-enforced (32-bit tile ids and row stride) |
| widest copy offset max(cta_m, cta_n) * K and store offset (cta_m/2 * N + cta_n/2) * 4 <= 2^31 - 1 | compiler-enforced (32-bit immediates) |
| sm_80 or later, no `Y_INT8_TILE`, the unscaled form | scope of this proof: the sm_75 form (no `cp.async`, `mma.m8n8k16`) and the scaled F32 form are outside `PtxBlock.v`'s subset; `Y_INT8_TILE` names any tile and is for sweeps |
| M not in the top 128 rows below 2^32 (exactly: ceil(M/cta_m) * cta_m < 2^32) | **proof-only assumption** (`shape_ok`'s `b_CM`); the compiler emits such shapes |
| grid gx, gy, gz positive, gx*gy <= 2^32 - 1, gz + K tiles < 2^32 | contract, runtime: unchecked by the kernel (any such grid is right) |
| block = (threads, 1, 1) | runtime-enforced: the kernel traps on any other |
| shared memory >= the header's, from a multiple of 16 | contract, runtime |
| A, B present and 16-aligned, C present and 8-aligned, all below 2^64 | contract, runtime (Y's `int8_mm` refuses unaligned A and B and makes C itself) |
| C shares no byte with A or B | contract, runtime |
| C zeroed by the caller to get S alone when gz > 1 | caller's choice (the theorem gives C_old + S either way); `int8_mm` zeroes C when it splits |

Tiles of the rule (`int8_staged_tile` for sm_80+): 128x128x64, 3 stages,
groups of 32 tile rows, if M >= 128, N >= 128 and it leaves 64 tiles; else
64x128x64, 3 stages, if M >= 64, N >= 128 and 64 tiles; else 64x64x64, 4
stages. All three: 2x2 warps, 128 threads.

## 3. How the pieces fit (proof architecture)

```
compiler (Rust, not in Coq) --emits--> PTX text --ptx_coq_block + print-back theorem--> kernel term kn
                                                                     |
          PtxBlockSym.check kn (shape_of M N K) = true  <------------+   (Coq: vm_compute, for 10 kernels;
                     |                                                    extracted OCaml, for the sweep)
                     v
  PtxBlockLaunch.a_checked_kernel_gives_the_product
     check_found -> one block's run (PtxBlockSymRuns) -> K tiles (kloop) -> tiles (tiles_loop)
     -> blocks (blocks_upto) -> one order that ends: one_order ; memory_after ; shares_are_the_product
     -> PtxBlockOrders.one_good_order_decides -> every order
                     |
                     v
  Int8GemmShapes.a_supported_kernel_the_check_accepts_is_right  (+ no_wrap_without_a_split)
                     |
                     v
  Int8GemmShapesFamily.every_kernel_of_the_family_is_right      (9 kernels: check run by Coq)
```

The arrow from the compiler to "check = true" is the one missing for every
shape.

## 4. New formal results

All in `proofs/Int8GemmShapes.v` unless named. Every `Print Assumptions` is
"Closed under the global context".

- `supported_shapes_pass_the_shape_test : forall m n k kn, supported m n k = true -> cdiv m (cta_m (tile_rule m n)) * cta_m (tile_rule m n) < two32 -> length (k_params kn) = 3 -> shape_ok kn (shape_of m n k) = true.`
  **All shapes** (with the stated sliver excluded). About the shape half of
  the check only.
- `low_rows_are_inside : forall m n, 0 < m -> m <= two32 - 128 -> cdiv m (cta_m (tile_rule m n)) * cta_m (tile_rule m n) < two32.`
- `the_top_rows_are_outside_it : forall kn, supported 4294967280 8 32 = true /\ shape_ok kn (shape_of 4294967280 8 32) = false.`
- `no_wrap_without_a_split : forall m n k L pb r c, supported m n k = true -> (memory holds bytes) -> signed32 (u32 (product (shape_of m n k) L pb r c)) = product (shape_of m n k) L pb r c.` **All shapes.**
- `a_supported_kernel_the_check_accepts_is_right : forall m n k kn, supported m n k = true -> accepted kn m n k = true -> forall L gx gy gz pb, contract (shape_of m n k) L gx gy gz pb -> exists steps, forall j mc, run_of kn L j (start kn L) mc -> (j <= steps) /\ (no step from mc faults) /\ (mc can reach an end) /\ (not ended -> some step moves) /\ (ended -> forall r < m, c < n, C[r][c] = u32((gz = 1 ? 0 : C_old[r][c]) + sum_{x<k} A[r][x] * B[c][x]) /\ (gz = 1 -> signed32 of it = the sum) /\ every byte outside C unchanged).`
  For **every supported shape and every kernel the check accepts**. Which
  kernel the compiler emits is not part of it.
- `Int8GemmShapesFamily.the_check_accepts_the_family : forallb passes_all family = true` (supported and accepted, run by Coq).
- `Int8GemmShapesFamily.every_kernel_of_the_family_is_right : forall m n k kn, In (m, n, k, kn) family -> forall L gx gy gz pb, contract ... -> (the same conclusion).`
  A **family**: nine kernels, each the text Y emits today (`Int8GemmAt_M_N_K.v`,
  each with a print-back theorem), on every launch, grid and input.

| Kind of theorem | What is proved |
| --- | --- |
| one concrete launch | `Int8GemmPtxRuns.v` (before) |
| one kernel, every launch | `Int8GemmPtxLaunch.v` (before) |
| a family of kernels, every launch | `Int8GemmShapesFamily.v`: 10 kernels with the one before, all three tiles |
| every shape the compiler accepts | **not proved**; true of the shape test and of the wrap, not of the kernel |

## 5. What stays trusted

- **The GPU does what `PtxBlock.v` says**, and a launch with none of its races
  behaves as if each instruction step were indivisible. Compared with eleven
  GPUs on 2026-12-22, not proved. No GPU was used for this record.
- **The PTX the compiler emits for a shape outside the family is accepted by
  the check.** Checked for the sweep's shapes by the check EXTRACTED to OCaml
  (trusting Coq's extraction, OCaml and zarith), not proved.
- **The mirrors:** `supported` and `tile_rule` are read from the Rust.
  `tests/int8_gemm_shapes.rs` compares them with Y on 22 shapes at every
  limit, and the sweep compares the tile on every emitted shape.
- **ptxas**, which turns PTX into machine code, is not looked at.
- **The launch:** that a launcher keeps the contract. Y's `int8_mm` does, from
  reading `python/y_lang/int8_gemm.py` (block and shared memory from the
  header, A and B 16-aligned or refused, C its own fresh tensor, zeroed when
  K is split); not proved.
- **The reader** is not trusted for the family: each `Int8GemmAt_*.v` proves
  Coq prints the kernel back to the emitted text, and the test checks that
  text by Coq's literal rule alone.

## 6. Validation

A passing check is not a proof; these look for a counterexample to the
formalization or to the mirrors.

**The sweep** (`tools/ptx_coq/shape_sweep.py`, `raw/sweep/`): for each shape,
Y emits the PTX (pinned sm_89 profile, its own tile rule), the tile in the
PTX header must be `tile_rule`'s, Y must refuse exactly what `supported`
refuses, and the extracted check runs on the kernel.

| Set | Shapes | Emitted | Accepted | Notes |
| --- | ---: | ---: | ---: | --- |
| `llm`: 6 token counts x 11 weight shapes of LLM layers | 66 | 66 | 66 | |
| `big`: the mid and large tiles at their edges; K = 131,040; the widest immediates; 2^24 x 2^20; M at the top of 32 bits | 419 | 419 | **417** | the 2 refused: M = 2^32 - 16 with N = 8 and with N = 128, the sliver of `the_top_rows_are_outside_it`; M = 2^32 - 64 and 2^32 - 128 (whole last tile) are accepted, as the theorem says |
| `box`: every combination of the small tile's edges: M cut after 16, 32, 48 rows or whole, 1 to 4 tile rows; N cut after 8 to 56 or whole; 1 to 6 K tiles, whole or half; tile rows past a group of 16 | 466 | 466 | 466 | |
| `runs` (also run, below) | 100 | 100 | 100 | |
| `controls` (also run, below) | 3 | 3 | 3 | |
| `refusals`: at and past each limit | 9 | 2 | 2 | the 7 refused by Y are the 7 `supported` refuses |

No tile disagreed with `tile_rule`; no refusal disagreed with `supported`.
`tests/int8_gemm_shapes.rs` asks the same of 22 shapes in the test suite.

**Runs against an independent product** (`--runs`, `raw/sweep/runs/`): 100
kernels (M in 16, 48, 64, 80, 128; N in 8, 24, 64, 72, 136; K in 32, 64, 96,
160), each launched by `PtxBlock.run_launch` (extracted) on 4 to 8 grids: one
block, one block per tile, one more block than tiles, K split over 2, over
as many blocks as K tiles and over one more, and a 2 x 2 x 3 grid. Bytes: all
-128, all 127 times -128 (the most negative products), mixed signs, random.
C held random words before the launch, and 16 bytes on each side of C must
not change. The product is written in Python integers and wrapped to 32 bits
once, at the end; it shares no code with the proofs or the OCaml driver.
**559 runs, 559 right.**

**Controls** (`--controls`, `raw/sweep/controls/`): the same runs against six
wrong specifications (bytes read as unsigned, B read at row r, a sum of K - 1
terms, C's old word never added, always added, C transposed or shifted): each
was caught by some run of each kernel, 12 of 12.

**Statements** (`scripts/statement_changes.py`, `raw/statements/`): seven
changes to the new files must stop the proof (the top-rows hypothesis
dropped, K up to 131,072, B read at row r, C's old word never added, the mid
tile said to be 64 x 64, a family kernel said to have another K, the large
kernel said to have the mid kernel's shape) and one comment change must not:
8 of 8 as they should be. As in the earlier records, a stop says the proof
uses the line, not that the theorem is false without it.

**Mutants** (`tools/ptx_coq/mutants_other_tiles.py`, `raw/mutants/`):
launch_checks.py had tried every one-step change of two small-tile kernels.
Here the same changes of the mid tile (64 x 128 x 128) and of a mid and a
large tile with every edge cut (80 x 136 x 96, 144 x 136 x 96), those tiles
forced onto small shapes with `Y_INT8_TILE` so that they can be run; a change
the check accepts is run on up to five grids.

| Kernel | Changes tried | Accepted | of these right when run | wrong |
| --- | ---: | ---: | ---: | ---: |
| m1: 64 x 128 x 128, mid tile, nothing cut | 3,529 (all) | 617 | 617 | **0** |
| m2: 80 x 136 x 96, mid tile, M, N and K cut | 879 (3/16 of all; the run was stopped there for time) | 152 | 152 | **0** |
| l1: 144 x 136 x 96, large tile, M, N and K cut | 452 (1/16 of all; its runs are slow) | 77 | 77 | **0** |

The changes the check refused were not run: only "accepted and wrong"
matters, and it never happened. A refused change says nothing either way
(the earlier record found the check also refuses some right kernels).

**Suites** (`raw/tests/`): `cargo test --release --test proofs_are_checked
--test int8_gemm_shapes --test ptx_coq_int8_gemm --test int8_gemm_every_launch`:
proofs_are_checked 8 passed (every proof in `proofs/` checks and rests on no
axiom), int8_gemm_shapes 2, ptx_coq_int8_gemm 4, int8_gemm_every_launch 1;
0 failed (`raw/tests/cargo_tests.txt`). `python/tests/test_proof_inventory.py`:
4 passed. The whole suite was not run. `tests/source_surface.rs` fails one
test on this machine, on `tests/train_spec.ysu` and `tests/y_cpu_matmul.ysu`,
files this branch does not touch; it was not looked into further.

No GPU was used: nothing here is a run on hardware.

## 7. What is not proved

- **The kernel for every supported shape.** See "What it would take".
- **The top 128 rows below 2^32.** The compiler emits M = 2^32 - 16; the proof
  cannot take it. At N = 8, K = 32, A and C are 2^37 - 512 bytes each (about
  275 GB together): beyond most GPUs, not all.
- **sm_75**, the **scaled F32** form, and tiles named with `Y_INT8_TILE`
  outside the rule (the sweep and the mutation runs use some, the theorems do
  not cover them).
- **K split over several launches** into one C: each launch is right mod 2^32;
  the sum of launches can wrap (the compiler refuses nothing here and says so).

## 8. Performance

None of this changes the compiler or the PTX: `git diff` touches `proofs/`,
`tests/`, `tools/ptx_coq/` and this record only. No speed is measured.

## 9. Reproduce

From the repository root, with Rocq 9.1.1 and Stdlib 9.0.0 (`coqc` naming
`rocq compile`; Stdlib 9.1 moved `FinFun.Injective_map_NoDup` and
`PtxBlockOrders.v` does not build with it), OCaml with ocamlfind and zarith:

```sh
cargo build --release --bin Y --example ptx_to_coq
sh docs/verification/int8_gemm_every_shape_2026-12-24/scripts/check.sh "$PWD" /tmp/coq_check   # about 3 minutes
python3 docs/verification/int8_gemm_every_shape_2026-12-24/scripts/statement_changes.py /tmp/coq_check
for s in llm big box refusals; do python3 tools/ptx_coq/shape_sweep.py /tmp/sweep_$s --set $s --jobs 4; done
python3 tools/ptx_coq/shape_sweep.py /tmp/sweep_runs --set runs --jobs 4 --runs
python3 tools/ptx_coq/shape_sweep.py /tmp/sweep_controls --set controls --jobs 2 --runs --controls
Y=$PWD/target/release/Y PTX_TO_COQ=$PWD/target/release/examples/ptx_to_coq \
  python3 tools/ptx_coq/mutants_other_tiles.py /tmp/mutants --kernels m1 --jobs 2
ulimit -s unlimited; cargo test --release --test proofs_are_checked --test int8_gemm_shapes \
  --test ptx_coq_int8_gemm --test int8_gemm_every_launch
```

`big` exits 1 by design: its two refusals are the top-rows shapes (named in
its summary). A large kernel's printed text overflows coqc's default 8 MB
stack: `check.sh` and the proof gate raise it; the older
`tests/int8_gemm_every_launch.rs` (its `g5`) needs `ulimit -s unlimited` on
this machine. Times: the family file 2 minutes; `box` about 45 minutes and
`big` about 20 on 4 cores (most of it compiling the extracted drivers).

## What it would take to prove every shape

1. **The generator in Coq.** A function `emit : tile -> Z -> Z -> Z -> kernel`
   written from `int8_staged_gemm.rs`, and a test that `print_kernel (emit t m n k)`
   is Y's PTX byte for byte on a sweep (or Y running the extracted `emit`, so
   they cannot differ).
2. **A check with the shape unknown.** Today `check` reads M, N, K, the tile
   counts and the magic numbers as constants. It would need them as variables
   with their range and divisibility facts, the guards as atoms over them,
   `once_each`'s count of words and the tile numbering symbolic. The emitter
   makes finitely many kinds of kernel per tile (M cut or whole, N cut or whole,
   K a half tile or not, one tile row or column, tile rows below or past a
   group), so a finite number of runs would cover every shape.
3. **Division by a constant for every divisor.** The kernel divides tile ids
   by `group_m * ceil(N / cta_n)` with `mul.hi` and a shift whose constants Y
   computes from N (`954437177` and 6 for 288 in the 1040 x 1032 kernel). The
   check verifies that for the constant it sees (`magic_divides`); for every N
   it needs the theorem that Y's magic-number algorithm is exact for every
   divisor in range.

A cheaper alternative gives a different guarantee: Y runs the extracted check
on each int8 GEMM it emits and refuses to write one the check does not accept.
Then every kernel Y writes is covered by the theorem, with the extraction
trusted. That changes the compiler (a few seconds per shape); it is not done
here.

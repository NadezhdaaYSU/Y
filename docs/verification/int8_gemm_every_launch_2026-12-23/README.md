# The emitted int8 GEMM gives the product on every launch (2026-12-23)

## In short

- The compiler turns `tests/int8_gemm.ysu` into PTX: C (64 x 32) = A (64 x 128)
  times B (32 x 128) transposed, signed bytes in, 32-bit words out, 128 threads
  that share memory.
- **Now proved, about that PTX text**: on **every launch** that meets a stated
  contract, whatever the grid, the addresses and the bytes of A, B and C, and in
  **every order** the threads can take their steps:
  - no step faults (no race, no missing wait, no bad address, ...);
  - the launch never gets stuck and it ends;
  - each word of C is the sum of A[r][k] * B[c][k] over k, in 32-bit arithmetic.
    If the launch splits K over several blocks, that sum is added to what C held;
  - no other byte of global memory changes.
- **The proof names no kernel and no shape.** A check inside Coq runs a kernel
  once with unknowns in place of all those numbers. What is proved is that a yes
  from the check is right. For another shape only the check runs again. It says
  yes to fourteen emitted shapes, up to 4096 x 4096 x 4096, in under 3 s each
  (as compiled code).
- **Still trusted**: that a GPU does what `PtxBlock.v` says
  ([compared with eleven GPUs](../ptx_semantics_on_other_gpus_2026-12-22/README.md),
  not proved); that a launch with none of its races behaves as if each step were
  one whole step; the launch itself; that the sum above is what the source means.
- **Not done**: there is no certificate beside this PTX yet (`exact_pv` has one);
  that a launcher keeps the contract is read, not proved (below); and ptxas,
  which turns the PTX into machine code, is not looked at for this kernel.

## What was built

| File | What it is |
| --- | --- |
| `proofs/PtxBlockSym.v` (new) | the check: a kernel run with unknowns. Not trusted |
| `proofs/PtxBlockSymValues.v` (new) | what the unknowns stand for, and that the check's arithmetic is true of them (70 lemmas) |
| `proofs/PtxBlockSymRuns.v` (new) | what the check runs, the machine can do, without a fault (116) |
| `proofs/PtxBlockLaunch.v` (new) | the contract and the theorem for every launch (58) |
| `proofs/Int8GemmPtxLaunch.v` (new) | the same for the emitted kernel, with its numbers (18) |
| `tools/ptx_coq/launch_checks.py`, `driver_launch.ml`, `ExtractLaunch.v` (new) | does the theorem say what it seems to? |
| `tests/int8_gemm_every_launch.rs` (new) | a short version of those checks in the test suite |

The headers of `PtxBlock.v`, `PtxBlockOrders.v`, `Int8GemmPtx.v` and
`Int8GemmPtxRuns.v` changed in their comments only. The compiler and the PTX it
emits are unchanged. No speed is measured.

## The theorem

```coq
Theorem every_launch_gives_the_product : forall L gx gy gz a b c, meets L gx gy gz a b c ->
  exists n, forall j m, run_of int8_gemm L j (start int8_gemm L) m ->
    (j <= n)%nat
    /\ (forall t w, act int8_gemm L t m <> Faults w)
    /\ (exists mE, msteps int8_gemm L m mE /\ ended mE = true)
    /\ (ended m = false -> exists t m', act int8_gemm L t m = Moved m')
    /\ (ended m = true ->
         (forall r n, (r < 64)%nat -> (n < 32)%nat ->
            word_at (final_byte L (gmem m)) (c_at c r n) = Some (should_be L gz a b c r n))
         /\ (forall x, x < c \/ c + 8192 <= x -> final_byte L (gmem m) x = l_mem L x)).
```

In words: `L` is a launch on a grid of `gx` x `gy` x `gz` blocks with A, B and C
at the addresses `a`, `b` and `c`. Take any `j` steps in any order from the
start, and call the place they reach `m`. Then `j` is at most `n`; no step from
`m` faults; the launch can go on to its end; if it is not over, some thread can
move; and if it is over, C holds what it should and nothing else changed.

`without_a_split_c_is_the_sum_itself`: with `gz` = 1 the word, read as signed, is
the sum itself. 128 products of two signed bytes cannot leave 32 bits.

`int8_gemm` is the emitted text: Coq prints it back to the file byte for byte
(`int8_gemm_prints_back`, 2026-12-22).

### The contract

| What | Why |
| --- | --- |
| `gx`, `gy`, `gz` positive; `gx * gy` at most 2^32 - 1; `gz` at most 2^32 - 3 | tile and K tile numbers are 32-bit |
| a block of 128 x 1 x 1 threads | the kernel traps on any other |
| three arguments: A, B, C | |
| at least 32,768 bytes of shared memory, from a multiple of 16, below 2^32 | |
| A (8,192 bytes), B (4,096) and C (8,192) are there and end by 2^64 | |
| A and B start at a multiple of 16, C at a multiple of 8 | copies of 16 bytes, stores of 8 |
| C shares no byte with A or B | A and B may overlap |

Any grid of up to 65,535 blocks a side is inside this. With `gz` above 1 the
caller must zero C first to get the product alone.

Y's own launcher, `int8_mm` in `python/y_lang/int8_gemm.py`, keeps all of this,
from reading it: it takes the block and the shared memory from the PTX's own
header, refuses operands of another shape or not aligned to 16 bytes, and makes
C itself, set to zero when it splits K. Nothing proves that.

`some_launches_meet_it` shows the contract is not empty: for every grid within
the limits there is such a launch. `each_condition_is_there_for_a_reason` runs 15
launches that break one condition each, and the machine refuses all 15. Four
things are not among them: a grid near 2^32 (too big to run), a buffer past
2^64, a negative address, and memory that holds something other than bytes. The
proof uses all four; that a launch goes wrong without them is not shown.

### How it is proved

1. **The check** (`check`) runs the kernel's 128 threads with unknowns. An
   accumulator is "the sum so far for row r, column n", a byte is "row r, K tile
   j, byte c of A". It runs the start, one pass of the K loop for each of the
   four stages, and every way out of the loop. It guesses what is true at the
   top of the loop, then checks the guess. An instruction or an address it has
   no rule for is a no.
2. **Its rules are true of real numbers**, wraps at 2^32 included
   (`PtxBlockSymValues.v`).
3. **What it runs, the machine can do** (`PtxBlockSymRuns.v`): so from any block's
   start, for real numbers, there is a run that does not fault and ends as the
   check says.
4. **Induction** over the K tiles, the block's tiles and the blocks
   (`PtxBlockLaunch.v`). Each tile has one number and each number one tile, so
   each word is written by one block, or by the `gz` blocks that split its K,
   whose shares add up to the whole sum.
5. That gives one order that ends well, and
   [one order decides every order](../ptx_every_order_2026-12-23/README.md).

Three gaps in the check were found by step 3, since the proof did not go through
with them, and closed: it did not ask that the register a shared address starts
from is itself inside shared memory; it looked at the guard of a warp-wide
instruction in thread 0 only; and it allowed a shape with no shared memory. No
emitted kernel is accepted because of any of these.

## Checks

Coq has checked the proof. What Coq cannot say is whether the words of the
theorem mean what they seem to, and whether the check is any use.
`tools/ptx_coq/launch_checks.py` asks that from outside. The check and the
machine of `PtxBlock.v` are extracted from the proofs to OCaml, and the matrix
product it compares with is written in OCaml.

**1. Is the check a yes for what Y emits?** Fourteen shapes and tiles, from
16 x 8 x 32 to 4096 x 4096 x 4096, 2 to 4 stages: 14 of 14 accepted, 1.0 to
2.6 s each (`shapes.tsv`). Only the check ran; no launch of the large ones.

**2. Is a wrong kernel ever accepted?** Every one-step change of two emitted
kernels: each line gone, twice, or swapped with the next; each register,
constant, operation, comparison, guard and special register changed; each branch
sent elsewhere; the header changed. Each changed kernel is judged twice: by the
check, and by running it on up to five grids and comparing C with the product.
A fault counts as wrong (`changes.tsv`):

| Kernel | Changes | Wrong | of these accepted | Right on these launches | of these accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 x 24 x 96, one tile of 64 x 64 | 3,337 | 2,124 | **0** | 1,213 | 643 |
| 80 x 72 x 96, four tiles of 64 x 64, K tiles of 32 | 2,776 | 1,979 | **0** | 797 | 533 |

The two kernels as they are: accepted, and right. The last two columns say how
strict the check is: it refuses some kernels that gave the right answer here.
Some of those are right and outside its rules; others are wrong on launches that
were not run. Nothing tells them apart, and a no claims nothing.

**3. Another shape.** The two kernels said to have 19 other shapes each, tiles
or stages included: 26 of the 38 are wrong, 0 of them accepted. Three of the
other 12 are accepted: they change the tile's rows or how tile rows are grouped,
and that kernel has one tile either way (`wrong.tsv`).

**4. Does the proof need what it says?** Each of the 25 conditions of the
contract dropped, and the theorem's words changed in 9 ways (bytes read as
unsigned, B read at the wrong row, one term fewer, C[r][c + 1] for C[r][c], what
C held always or never added, C's first word said not to change, one step fewer,
any kernel at all): the proof stops all 34 times. It does not stop when only a
comment changes, 2 of 2 (`contract.tsv`).

**5. Does the proof use the check's rules?** 31 rules of the check weakened one at
a time: the proof stops all 31 times (`rules.tsv`). This says that the proof uses
the rule. It does not say that the theorem is false without it: some stop only
because the proof spells the rule out.

`tests/int8_gemm_every_launch.rs` runs a part of all five in the test suite
(67 s), on kernels the compiler emits at that moment.

`scripts/check.sh`: `coqc` accepts every file, and every `Print Assumptions` is
"Closed under the global context" (`raw/coq/summary.txt`).

## Suites

All suites except zk (it runs once after the last stage; the user said to leave
it for now), in a worktree of 8cdd840 holding this change, with the GPU visible,
Gappa on the PATH and `Y_REQUIRE_LEAN=1 Y_REQUIRE_GAPPA=1`, new files marked with
`git add -N` first, no game running, 2026-12-23 19:18:06 to 20:06:02
(`raw/suites/when`):

| Suite | Result |
| --- | --- |
| `cargo test` | 1,689 passed, 0 failed, 30 ignored |
| `cargo test -p y-gpu` | 8 passed, 1 ignored |
| `python/tests` | 268 OK |
| `python/y_lang/tests` | 204 OK |

After the suites only this section, `raw/suites/` and `SHA256` were written. The
tests that read them passed again on the final files
(`raw/suites/reruns.txt`). `raw/suites/python_tests.txt` leaves out torch's
recompile log and says how many lines that is.

## Files

- `raw/coq/`: `coqc`'s whole output for the ten PTX files, and the times. Each
  was checked in an empty folder: Coq keeps solved arithmetic in a cache, and a
  file that takes 5 s with a cache once took 85 s without.
- `raw/checks/`: the five tables of `launch_checks.py` and its two summaries.
  The first three parts ran for 20 minutes, before a comment and some options of
  the script were added; the check and the judge are the same.
- `raw/suites/`: the suites' logs.
- `scripts/`: `check.sh`, and copies of the three tools.
- `SHA256`: hashes of all of these.

# One order of a launch decides every order (2026-12-23)

## In short

- A GPU launch is many threads taking steps. They can take them in more orders
  than anyone can run. `PtxBlock.v`'s `run_launch` runs one order.
- **Now proved: one order is enough.** If it gives an answer, then in **every**
  order no step faults, the launch is never stuck, it ends after the same number
  of steps, and every byte of global memory is the same.
- It holds for **every kernel** in `PtxBlock.v`'s subset (the instruction forms
  of an unscaled int8 GEMM: shared memory, `cp.async`, barriers, `ldmatrix`,
  `mma`, atomic adds) and every launch. It is not about one kernel.
- A race is a fault in that semantics. So the one order **finds every race**: if
  some order faults, the one order gives no answer.
- For the int8 GEMM that Y emits, on three launches: the matrix product comes
  out in every order.
- **Not done**: the product for every launch of the GEMM, whatever its size and
  inputs. For that, the one good order has to be shown for every launch. The
  step from there to every order is done here.
- **Still trusted**: that a GPU does what `PtxBlock.v` says
  ([compared with eleven GPUs](../ptx_semantics_on_other_gpus_2026-12-22/README.md),
  not proved), and that a launch with none of its races behaves as if each step
  were one whole step.

## What was built

| File | What it is |
| --- | --- |
| `proofs/PtxBlockOrders.v` (new) | the theorem, 176 theorems and lemmas |
| `proofs/Int8GemmPtxRuns.v` | three more theorems: the runs that were one order each now hold in every order |
| `tools/ptx_coq/breaks_orders.py` (new) | which of the semantics' rules does the proof need? |

`proofs/PtxBlock.v` changed in its header comment only. The compiler and the PTX
it emits are unchanged. No speed is measured.

## The theorem

```coq
Theorem every_order_gives_the_answer : forall fuel_rounds fuel k L mE,
  run_launch fuel_rounds fuel k L = Ok mE ->
  exists n, forall j m, run_of k L j (start k L) m ->
    (j <= n)%nat
    /\ (forall a w, act k L a m <> Faults w)
    /\ (exists mE', msteps k L m mE' /\ ended mE' = true)
    /\ (ended m = true -> j = n /\ forall a, final_byte L (gmem m) a = final_byte L (gmem mE) a)
    /\ (ended m = false -> exists a m', act k L a m = Moved m').
```

In words: `mE` is where the one order ends. Take any `j` steps, in any order,
from the start, and call the place they reach `m`. Then `j` is at most `n`; no
step from `m` faults; the launch can go on from `m` to its end; if it is not over
yet some thread can move; and if it is over, it took exactly `n` steps and each
global byte is the one in `mE`.

The one thing assumed is that `run_launch` gave an answer.

### How it is proved

1. **What an instruction does to memory is a list of single accesses**: read a
   shared byte, start to copy a byte, land the copies a wait covers, read or
   store a global byte, add to a global word. `exec_is_its_program`,
   `warp_is_its_program` and `an_action_is_its_program` prove that this list does
   what the semantics' own functions do.
2. **Two accesses of different threads change places** (`prim_comm`): both orders
   give the same values and the same memory, or both fault. This is where the
   race rules are used. For example, a load and another thread's store to one
   byte: whichever comes second is refused.
3. **So do two steps** (`two_steps_change_places`), and a step that faults still
   faults after another step (`a_fault_stays`).
4. **Copies in flight** need one more fact (`good`): their bytes are marked, and
   no byte is under two copies. Every step keeps this (`good_at_every_step`).
5. **Induction on the length of the one good run**: any other first step leads to
   a machine with a run one step shorter to the same end (`one_run_decides`).

### For the emitted GEMM

`Int8GemmPtxRuns.v` ran the emitted kernel (64 x 32 x 128) on whole launches
inside Coq. With the theorem, three of those runs are now statements about every
order:

| Theorem | Launch |
| --- | --- |
| `in_every_order_the_product_comes_out` | one block of 128 threads |
| `in_every_order_two_blocks_share_k` | K split over two blocks, C starts at zero |
| `in_every_order_a_split_launch_adds` | the same over a C that held values: they stay in the sum |

These are three launches with one pair of inputs. They are not a theorem for
every launch.

## Checks

- `scripts/check.sh`: `coqc` accepts every file. Every `Print Assumptions` is
  "Closed under the global context": 12 in `PtxBlockOrders.v`, 15 in
  `Int8GemmPtxRuns.v` (`raw/coq/`). `tests/proofs_are_checked.rs` runs this
  in the test suite and names the theorems that must be there.
- **Does the proof use the rules it should?** `breaks_orders.py` takes the 87
  changes to the semantics that `breaks_block.py` lists, makes each in a copy,
  and asks `coqc` again (`raw/breaks/breaks.tsv`):

| Change | Proof stops | Still proved |
| --- | ---: | ---: |
| nothing (control) | 0 | 1 |
| one of the 33 rules that refuse, weakened | 27 | 6 |
| one of 54 changes to what an instruction does | 13 | 41 |

- Every rule about races is among the 27: reading or copying over what another
  thread wrote, two copies on one byte, loads, stores and atomic adds that meet
  on one global byte.
- The six rules it does not need are about a thread on its own or about the start
  of a launch: a commit that closes nothing (R11), a division by 0 (R23), `trap`
  (R26), registers that start at 0 (R27), too few arguments (R31), a grid of no
  blocks (R32).
- **What this check does not show**: that the theorem is false under each of the
  27. Coq refusing a proof says that this proof no longer fits. Some of the 27,
  and most of the 13, stop it only because the proof spells the changed line out.
  In the other direction there is no doubt: the 41 and the 6 are proved.

## Suites

All suites except zk (it runs once after the last stage; the user said to leave
it for now), in a worktree of 19aeb4d holding this change, with the GPU visible,
Gappa on the PATH and `Y_REQUIRE_LEAN=1 Y_REQUIRE_GAPPA=1`, 2026-12-23 17:41:05
to 18:26:27. No game ran at the start; Sober (Roblox) was started some time
between 18:12 and 18:25 (`raw/suites/when`):

| Suite | Result |
| --- | --- |
| `cargo test` | 1,688 passed, 0 failed, 30 ignored |
| `cargo test -p y-gpu` | 8 passed, 1 ignored |
| `python/tests` | 268 OK |
| `python/y_lang/tests` | 204 OK |

After the suites only this section, `raw/suites/` and `SHA256` were written. The
tests that read them passed again on the final files
(`raw/suites/reruns.txt`). `raw/suites/python_tests.txt` leaves out torch's
recompile log and says how many lines that is.

## Files

- `raw/coq/`: `coqc`'s whole output for the four PTX files, and the summary.
- `raw/breaks/`: the table, the summary, and `coqc`'s output for each change.
- `raw/suites/`: the suites' logs.
- `scripts/`: `check.sh`, and copies of `breaks_orders.py` and `breaks_block.py`.
- `SHA256`: hashes of all of these.

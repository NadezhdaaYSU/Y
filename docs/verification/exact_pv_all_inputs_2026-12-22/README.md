# exact_pv's PTX, proved for every launch (2026-12-22)

## In short

- Coq now proves that the PTX text the compiler emits for
  `tests/exact_pv.ysu` computes the source's sums. The theorem covers **every
  launch that meets a stated contract** and **every order** in which the
  threads can take their steps: no thread faults, the launch ends, each output
  element is the exact sum, and no other byte of memory changes.
- Before this, `proofs/ExactPvExact.v` proved a model that a person wrote by
  reading the PTX, and a review pinned by a hash tied that model to the text.
  The review is no longer needed: the model's formulas are now a theorem about
  the text.
- The compiler writes the proof beside the PTX as a certificate
  (`<stem>_certificate.v`), and `tools/ptx_coq/check_certificate.py` checks a
  certificate against the PTX file without trusting the certificate's words.
- **474 deliberate breaks.** 446 change one thing in the kernel: 355 of them do
  something else when run, and the proof fails for all 355. 28 drop a condition
  or change the source formula, and a proof file fails for all 28. Three
  harmless changes still pass.
- Still trusted, not proved: that a GPU does what `PtxSubset.v` says each
  instruction does (compared with the device on 379 cases in
  [the stage before](../ptx_semantics_2026-12-21/README.md)), that a launch
  without races behaves as if each instruction were one whole step, that the
  launch is set up as the contract says, and that the sum in the theorem is
  what the source means.

## The theorem

`proofs/ExactPvPtxLaunch.v`, `exact_pv_computes_the_source_sums`. For every
kernel whose declared parameters and body are the emitted ones (so also for
another target or other header comments), and every launch `L` that meets
`contract`:

1. no thread faults, however far the launch has got, in any order;
2. no order has more than `thread_count * thread_steps` steps;
3. some order runs to the end;
4. at the end of any order, for all `0 <= b < B`, `0 <= q < Q`, `0 <= d < D`,
   the int64 at `Out + 8 * ((b*Q + q)*D + d)` is
   `sum over t < T of P[(b*Q+q)*T + t] * V[(b*T+t)*D + d]`,
   in whole numbers, with `P` read as uint32 and `V` as int8 from the memory
   the launch started with;
5. every byte outside the output is what it was.

The nine values of a launch go to the kernel's parameters by position, as the
driver does it (`by_position`), whatever the parameters are called.

`contract` has 12 fields: the shape checks the launchers already made
(positive sizes, `B*Q*T`, `B*T*D` and `B*Q*D` at most 2^31 - 1, and
`T * (2^32 - 1) * 128` at most 2^63 - 1), `P` and `Out` aligned, the three
buffers inside the 64-bit address space and present in memory, the output apart
from both inputs, and memory that holds bytes.

`Print Assumptions` says "Closed under the global context" for it and for every
other theorem the four new files print (`raw/coq/compile.txt`).

### How it is proved

| File | What it proves | Names the kernel? |
| --- | --- | --- |
| `proofs/PtxSteps.v` | counted steps; one lemma per instruction form; that, given its parameter values, a thread reads only the kernel's body; that a load after a store gives the value back | no |
| `proofs/PtxThreads.v` | if each thread, run alone, ends, and no thread stores to a byte another one touches, then every order gives the same memory, no order faults, and one finishes | no |
| `proofs/ExactPvPtxThread.v` | one thread: 41 + 40 steps per loop pass, which elements it loads, the one word it stores. For **any** nine parameters and coordinates, wraps and masks included: no contract is needed here | yes |
| `proofs/ExactPvPtxLaunch.v` | the launch: the contract gives every thread its own output element and keeps the wrapped arithmetic equal to the source's | yes |

`ExactPvPtxThread.one_thread` states the thread's result with
`ExactPvExact.v`'s own functions (`p_index`, `v_index`, `o_index`, `mload`,
`wacc`). That is what replaces the review: those formulas, read off the PTX by
a person in September, are now proved to be what the instructions compute.

### Why the contract is not empty, and not too weak

In the same file, by computation:
- `small_meets_the_contract` and `small_gives_the_source_sums_in_two_orders`:
  a launch of 8 threads that meets the contract, run in two orders, gives the
  source's eight sums;
- `output_over_the_weights_gives_two_answers`: with the output laid over `P`
  and nothing else wrong, two orders give two different answers, one wrong;
- `misaligned_weights_fault`: with `P` two bytes off, a thread faults;
- `parameters_in_another_order_give_another_answer`: the same body under a
  header that declares `P` and `V` the other way round gives 2,753,666,845 where
  the source means 226,282,259,229, on a launch that meets the contract.

What a wrapped index does is in `ExactPvPtxRuns.v` (the device's 1, 1, 6, 6).

## The certificate

`Y tests/exact_pv.ysu --emit-ptx` now also writes
`tests/exact_pv_certificate.v`. It holds the PTX file's own bytes as a string,
the kernel as a term, a proof that Coq prints the term back to those bytes, a
proof that its parameters and body are the proved ones, and the theorem for this
kernel. Its header lists eight things it does not prove, each with what checks
it, or with what would (`src/exact_pv_certificate.rs`; the list is held to the
one in `ExactPvPtxLaunch.v` by `tests/certificate_states_its_trust_boundary.rs`).

A kernel named `exact_pv` with any other body or parameters gets no certificate
and a line saying why. Other kernels get neither.

`tools/ptx_coq/check_certificate.py CERT.v FILE.ptx` accepts only if:
1. `coqc` accepts the certificate in a fresh folder that holds the
   repository's proofs;
2. `coqc` accepts a second file that the checker writes from the bytes of
   `FILE.ptx`, with the checker's **own copy** of the statement;
3. each of the three theorems in that file is closed: nothing assumed.

`tests/exact_pv_certificate.rs` has it refuse 13 certificates that are wrong or
forged: another register in the PTX, one changed comment, one more line feed, a
certificate whose term and text differ, one consistently about a wrong kernel,
one whose header has `P` and `V` exchanged (alone, and with the step admitted),
one with an admitted step, one with a weaker theorem under the same name, one
with its own empty contract, one that would replace a proof file, and one with a
byte outside ASCII. The untouched one is accepted (`raw/certificate.txt`).

## The launchers

`src/verified_exact_pv.rs` and `tools/ptxas_tval/exact_pv_launch.py` refuse a
launch that breaks the contract, and accept only a PTX file with a pinned hash.
Two things tie them to the theorem now:
- the pin is the hash of the text in `proofs/ExactPvPtx.v`, comments and spacing
  aside (`the_launchers_pin_is_the_hash_of_the_proved_text`);
- a unit test makes 400,000 launches, random and at the edges, and compares the
  Rust checks with the contract written out field by field. No launch that
  breaks the contract is accepted. The Rust checks are stricter in two places
  only: null pointers, and a buffer that ends exactly at 2^64. Each field that
  Rust can check was the only broken one more than 50 times.

This is a test, not a proof, of the Rust code. The test first checks that the
text of `contract`, `passed` and `checked_shape` in the proofs is the text it
was written against.

## Deliberate breaks

`tools/ptx_coq/proof_breaks.py` asks whether the proof would notice a wrong
kernel or a missing condition. All rows are in `raw/breaks/breaks.tsv`.

**The kernel.** Each of the 78 lines of the body was dropped, swapped with the
next, and had each operand, type, comparison, constant, guard and operation
changed, one at a time; and each of the nine declared parameters was dropped or
swapped with the next. Each broken kernel was judged twice, separately:
by Coq (do the two proof files still go through with it?) and by running it
beside the real one on 16 threads (inside the contract, with masks that cut,
with T = 0 and T = -3, and with indices that wrap).

| | line changed in place | line dropped or swapped | parameter dropped or swapped |
| --- | --- | --- | --- |
| does something else when run, not proved | **228** | **110** | **17** |
| does something else when run, **proved** (must be 0) | **0** | **0** | **0** |
| the same on all 16 runs, proved | 42 | 37 | 0 |
| the same on all 16 runs, not proved | 4 | 8 | 0 |

No run was stopped by the time or memory limit (40 s, 3 GB per file).

- A dropped line moves all lines after it, and the proof goes line by line, so
  Coq can refuse a drop or a swap that is harmless (8 rows: four comments
  dropped, four swaps). The in-place changes are the stronger evidence.
- The proved ones are real equivalents, not misses. The compiler emits a dead
  "row 0 of 1" test before each access, so its constant, its comparison and the
  row stride change nothing; `add` and `mul.lo` give the same bits signed or
  unsigned; and some neighbouring lines do not depend on each other.
- The in-place changes that ran the same and were still not proved:
  `cvt.u64.u32` made `cvt.s64.s32` on the three masked indices, and one mask
  compared as signed. They differ from the real kernel only for an index or an
  extent of 2^31 or more, which the contract excludes; `one_thread` covers those
  too, so it is right to refuse them.

**The statements.** 28 of 28 fail. Each of the 12 contract fields was
dropped (of the three `_fits` fields, the upper limit), the source's formula changed (another row, no column, one more term,
`V` unsigned, `P` signed, output unsigned, grid or arguments swapped), each
half of the race condition dropped, and so on. Each time a proof file failed.
That shows the proof uses the condition. That the condition is *needed* is shown
only for the ones with an example above.

## Found on the way

- **The first version accepted a swapped header.** It gave each thread its
  parameters by name and asked only for the proved *body*. A driver fills
  parameters by position. So a PTX with the right body, and `P` and `V` declared
  the other way round, passed the checker, though a launch of it reads the
  weights as values. The compiler never writes such a file and the checked
  launchers refuse it by its hash, but a checker is there for files somebody
  else hands over. It was found by rereading the certificate code while the
  suites ran, before any commit. Now the theorem passes parameters by position
  and asks for the same declared ones, the compiler compares them, the checker's
  own statement uses the file's own order, and header changes are among the
  breaks.
- **Unfolding the semantics does not scale.** The first proof of a thread let
  Coq unfold `step` at each line. Coq did not finish checking it: when a
  conversion fails, Coq unfolds everything, 2^64 included. One lemma per
  instruction, applied by name, takes 7 seconds for the whole file.
- **The judge of the breaks was wrong at first.** Its test memory was too small
  for one of the 16 threads, which made the real kernel fault too, so "differs"
  could not be told from "the judge is broken". The unchanged kernel is now a
  row of its own (`K.none`) that must come out as proved and the same.
- **A break that does not type-check tests nothing.** In the first full run one
  row (`K23.2`) changed predicate 0 into predicate -1, which is not a term. The
  script reports such a row as wrong, not as caught. It is predicate 1 now, and
  the numbers here are from a full run on the final proofs (one comment in
  `PtxSteps.v` was reworded after it).
- **`RLIMIT_AS` does not work as a memory cap for OCaml 5** (it reserves address
  space it never uses). The scripts cap `RLIMIT_DATA`.
- **The guarantee report was out of date.** It said nothing checks the licences
  at launch. The checked launchers have checked them since
  October. `tools/ydb/yverify.py` now credits the new theorem and says which
  launchers check its condition.

## Limits

- **One kernel.** The theorem is about `exact_pv`. `PtxSteps.v` and
  `PtxThreads.v` are general, but the subset has no shared memory, no barrier
  and no tensor-core instruction, which the int8 GEMM needs.
- **The PTX, not the machine code.** What `ptxas` makes of the PTX is checked
  separately, at `-O1` for sm_89, by `tools/ptxas_tval/loopval.py`, with the
  assumptions listed in `docs/ptxas_translation_validation.md`. Other targets
  and levels trust `ptxas`.
- **Memory is simpler than a GPU's.** Every thread sees each store at once. The
  proof shows no two threads touch the same byte with one of them storing, and
  assumes that is enough for a GPU to behave the same.
- **The source's meaning is written by hand.** Y has no formal semantics.
- **No GPU run in this stage.** The semantics was compared with the device in
  the stage before, and neither the PTX nor `exec` has changed since.
- **No speed is measured or claimed.** The PTX is the same byte for byte.

## Machine

AMD Ryzen 9 9950X, Linux 7.3.10 (CachyOS), Rocq 9.1.1, Python 3.14. The GPU
(RTX 4070 Ti SUPER) was only used by the test suites.

## Suites

All suites except zk (it runs once after the last stage; the user said to
leave it for now), in a worktree of ea28175 holding only this change (new files
marked with `git add -N` first), with the GPU visible, Gappa on the PATH and
`Y_REQUIRE_LEAN=1 Y_REQUIRE_GAPPA=1`, no game running, 2026-12-22 18:34:00 to
19:19:05 (`scripts/suites.sh`, `raw/suites/`):

| Suite | Result |
| --- | --- |
| `cargo test` | 1,682 passed, 1 failed, 30 ignored |
| `cargo test -p y-gpu` | 8 passed, 1 ignored |
| `python/tests` | 268 run, 1 failed |
| `python/y_lang/tests` | 204 OK |

The two failures (`raw/suites/failures.txt`, `raw/suites/reruns.txt`):

- `tests/ptx_portability.rs` `no_source_file_hardcodes_a_target_above_the_floor`:
  a real miss of this change. A unit test in `src/exact_pv_certificate.rs` had
  the literal `.target sm_89`, which the gate forbids in any source file. The
  test now finds the target line in the PTX. The gate is unchanged. Afterwards
  it passed 14 of 14, the library's own tests 289 of 289, and the test files of
  this stage passed again.
- `python/tests/test_exact_lora.py`
  `test_padding_compiles_once_for_every_length`: **not explained.** It counts
  the graphs `torch.compile` makes and found two where it expects one. This
  change touches no Python that the test uses, and torch is the version of the
  day before; the NVIDIA driver is newer (620.85.02, was 620.73.04). The file
  run alone right after failed the same way. Then the whole file passed 21 of
  21 times, five of its classes once, and the test alone 59 of 59 times: with
  empty and full kernel, Triton and torch caches, in parallel and alone, and
  with 48 fixed hash seeds. The whole `python/tests` suite, run again on the
  final code from 19:44:10 to 19:57:50, passed 268 of 268. The two failing runs
  had no recompile log, so the reason for the second graph is lost. It is
  listed in `docs/known_issues.md`.

So every test has passed on the final code. After the suites only the unit test
above, the new entry in `docs/known_issues.md` (`tests/source_surface.rs`, which
reads the documents, passed 6 of 6 after it), this section, `raw/suites/` and
`SHA256` were written.

## Files

- `raw/breaks/`: `breaks.tsv` (one row per break), `summary.txt`.
- `raw/coq/compile.txt`: the four new files compiled one after another, with
  times and every `Print Assumptions`.
- `raw/certificate.txt`: the compile that writes a certificate, and the
  checker's answer for it, for a PTX with one register changed, and for a forged
  pair with `P` and `V` exchanged in the header.
- `raw/suites/`: the suites' output.
- `scripts/commands.txt`, `scripts/suites.sh`.
- `SHA256`: every file here except itself.

No PTX file is kept here; `tests/exact_pv.ptx` is the file the theorem is about.
